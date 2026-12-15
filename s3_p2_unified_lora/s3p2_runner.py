"""Sprint 3 Phase 2 (P2) 통합 실행 파이프라인 (SPRINT3_P2_SPEC.ko.md §4).

CLI:
  python s3p2_runner.py --stage {build_data, tune, final, latency, all} [--locked_steps N] [--allow_rerun]

체크포인트 재개 및 봉인 규약:
- ckpts/{method}_L{24,36}_{mid,end}.pt, minilm_*.pt, tune/*.json, raw/ret_*.json, raw/qa_*.jsonl 존재 시
  reused_from_disk 로 재사용(--allow_rerun 미지정 시).
- holdout_eval 본평가는 final/p2_final_done.json 잠금 파일로 단 1회 실행을 보호한다.
- LoRA-RbS 종단 QA는 회수에 쓴 동일 resident Qwen3-4B+LoRA 인스턴스를 재적재 없이
  set_lora_enabled(False)로 전환해 실행하고 실측 peak_allocated_mib 를 기록한다.
"""
import argparse
import gc
import os
import sys
import time

S3P2_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if S3P2_CODE_DIR not in sys.path:
    sys.path.insert(0, S3P2_CODE_DIR)
if sys.path[0] != S3P2_CODE_DIR:
    sys.path.remove(S3P2_CODE_DIR)
    sys.path.insert(0, S3P2_CODE_DIR)

import numpy as np
import torch

import env_setup as E
import s3p2_data as D
import s3p2_lora_qwen as Q
import s3p2_qa_metrics as M

MAX_NEW_TOKENS_QA = 256
QA_MAX_BS = 8
QA_MAX_TOKENS_BATCH = 12000
QA_CHUNK_SIZE = 64
WM_BUDGET_MAIN = 2048
WM_BUDGET_AUX = 4096


def _reset_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _read_vram():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (2 ** 20), torch.cuda.max_memory_reserved() / (2 ** 20)


def _cleanup_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_locked_steps(cli_val):
    if cli_val is not None:
        return int(cli_val)
    smoke_p = E.CACHE_DIR + "/smoke_timing.json"
    if os.path.exists(smoke_p):
        st = E.jload(smoke_p)
        if "locked_steps" in st:
            return int(st["locked_steps"])
    locked_p = E.TUNE_DIR + "/locked_p2_config.json"
    if os.path.exists(locked_p):
        lk = E.jload(locked_p)
        if "locked_steps" in lk:
            return int(lk["locked_steps"])
    return 500


def _compute_tf_matrices(ctx, scorer):
    """ctx.trs 전체에 대해 S_tf [T, N] 및 S_q0 [T, N] 계산 (float16 -> float32)."""
    tf_items = []
    for qi, k in ctx.trs:
        q = ctx.qs[qi]
        path = tuple(int(q["chain_pool"][j]) for j in range(k - 1))
        tf_items.append((qi, path))
    tf_parts = []
    for c0 in range(0, len(tf_items), 256):
        tf_parts.append(scorer.logits(tf_items[c0:c0 + 256]).float().cpu())
    S_tf = torch.cat(tf_parts, dim=0) if tf_parts else None

    q0_mat = scorer.q0_cosine(list(range(ctx.nq)))
    S_q0 = torch.from_numpy(np.stack([q0_mat[qi] for qi, _k in ctx.trs], axis=0))
    return S_tf, S_q0


def _selection_key(row):
    """사전 잠금 선택 기준 (§4.2): 3+4홉 AWM-Comp -> 전체 AWM-Rec -> 1M TF strict R@5."""
    return (
        float(row["awm_comp_34h"]),
        float(row["awm_rec_all"]),
        float(row["tf_strict_r5"]),
    )


def _compact_tune_entry(tag, family, extra, ret_1m, extra_metrics=None):
    w2 = ret_1m["fixed_k4_wm"]["budgets"]["W2048"]
    tf = ret_1m.get("tf", {})
    # chains_k4 등 대용량 원시 경로는 JSON 요약에서 제외
    ret_summary = {k: v for k, v in ret_1m.items() if k != "chains_k4"}
    if "fixed_k4_wm" in ret_summary:
        fkw = dict(ret_summary["fixed_k4_wm"])
        fkw.pop("packed_pools", None)
        fkw.pop("per_question", None)
        ret_summary["fixed_k4_wm"] = fkw
    if extra_metrics:
        ret_summary.update(extra_metrics)
    return {
        "tag": tag,
        "family": family,
        **extra,
        "awm_comp_34h": float(w2["3+4hop"]["awm_comp"]),
        "awm_comp_all": float(w2["all"]["awm_comp"]),
        "awm_rec_all": float(w2["all"]["awm_rec"]),
        "tf_strict_r5": float(tf.get("all", {}).get("strict", {}).get("R@5", 0.0)),
        "tf_strict_r2": float(tf.get("all", {}).get("strict", {}).get("R@2", 0.0)),
        "tf_strict_r10": float(tf.get("all", {}).get("strict", {}).get("R@10", 0.0)),
        "metrics_1m": ret_summary,
    }


def stage_build_data(args):
    E.log("=== Stage: build_data ===", "p2")
    manifest = D.build_all_data(force=args.allow_rerun)
    E.log("build_data 완료: train_q=%d corpus=%d trs=%d" % (
        manifest.get("train_questions", -1), manifest.get("corpus_paragraphs", -1),
        manifest.get("train_transitions", -1)), "p2")
    return manifest


def stage_tune(args):
    locked_steps = resolve_locked_steps(args.locked_steps)
    E.log("=== Stage: tune (probe_dev n=300, LOCKED_STEPS=%d) ===" % locked_steps, "p2")
    D.build_all_data(force=False)
    ctx_p = D.load_eval_ctx("probe", allow_holdout=False)
    qsel = list(range(ctx_p.nq))
    train_data = D.load_train_16k()
    sched_data = D.load_schedule_16k()
    neg_data = train_data["neg"]

    all_results = []

    # 1. MiniLM-MDR-16K 8-config grid
    step_opts = sorted(set([int(locked_steps), 1500]))
    ml_runs = [(st, lr, tau) for st in step_opts for lr in (2e-5, 5e-5) for tau in (0.02, 0.05)]
    ml_entries = []
    for st, lr, tau in ml_runs:
        tag = "minilm_s%d_lr%.0e_tau%.2f" % (st, lr, tau)
        res_p = E.TUNE_DIR + "/" + tag + ".json"
        ckpt_p = E.CKPT_DIR + "/" + tag + ".pt"
        if os.path.exists(res_p) and not args.allow_rerun:
            ent = E.jload(res_p)
            ent["reused_from_disk"] = True
            ml_entries.append(ent)
            E.log("[tune reuse] %s 3+4h_Comp=%.2f%%" % (tag, ent["awm_comp_34h"]), "p2")
            continue

        _reset_vram()
        ml = Q.MiniLM16K(device="cuda")
        if os.path.exists(ckpt_p) and not args.allow_rerun:
            ml.model.load_state_dict(torch.load(ckpt_p, map_location="cuda"))
            tr_sec, last_loss = 0.0, None
        else:
            tr_sec, last_loss = Q.train_minilm_scheduled(ml, train_data, neg_data, sched_data, lr=lr, tau=tau, steps=st)
            torch.save({k: v.detach().cpu() for k, v in ml.model.state_dict().items()}, ckpt_p)

        t0 = time.time()
        Demb = ml.doc_matrix(ctx_p.paras, bs=256)
        idx_sec = time.time() - t0
        scorer = Q.MiniLM16KScorer(ml, Demb, tau=tau, ctx=ctx_p)
        S_tf, S_q0 = _compute_tf_matrices(ctx_p, scorer)
        ret = M.eval_retrieval_metrics(
            ctx_p, scorer, scales=("1m",), S_tf=S_tf, S_q0=S_q0,
            run_oracle_h=True, budgets=(WM_BUDGET_MAIN, WM_BUDGET_AUX), qsel=qsel, B=4, K_hops=4,
        )
        ent = _compact_tune_entry(
            tag, "minilm_16k",
            {"steps": int(st), "lr": float(lr), "tau": float(tau), "ckpt": ckpt_p},
            ret["scales"]["1m"],
            extra_metrics={
                "corpus_index_seconds": float(idx_sec),
                "train_seconds": float(tr_sec),
                "final_loss": last_loss,
                "minilm_trunc": dict(ml.trunc),
            },
        )
        E.jdump(ent, res_p)
        ml_entries.append(ent)
        E.log("[tune] %s 3+4h_Comp=%.2f%% AWM-Rec=%.2f%% TF-R5=%.2f%%" % (
            tag, ent["awm_comp_34h"], ent["awm_rec_all"], ent["tf_strict_r5"]), "p2")
        del scorer, Demb, S_tf, S_q0
        ml.close()
        _cleanup_vram()
    all_results.extend(ml_entries)

    # 2. Qwen3-4B 단일 적재 -> LoRA-RbS & TB-LoRA {L24, L36} 학습 + mid/end x tau_eval 탐색
    _reset_vram()
    qwen = Q.UnifiedQwenLoRA(device="cuda")
    probe_ext_cache_path = E.TUNE_DIR + "/probe_tb_ext_cache.json"
    probe_ext_cache = {}
    if os.path.exists(probe_ext_cache_path) and not args.allow_rerun:
        raw_ec = E.jload(probe_ext_cache_path)
        for k_str, val in raw_ec.items():
            qi_s, pi_s = k_str.split(":")
            probe_ext_cache[("probe", (int(qi_s), int(pi_s)))] = val

    pretok_cache = {}
    train_logs = {}
    rbs_entries = []
    tbp_entries = []

    for method in ("rbs", "tb"):
        pretok_cache[method] = Q._pretokenize_train_16k(qwen.tok, train_data, method)
        for L in (24, 36):
            mid_ckpt = "%s/%s_L%d_mid.pt" % (E.CKPT_DIR, method, L)
            end_ckpt = "%s/%s_L%d_end.pt" % (E.CKPT_DIR, method, L)
            if os.path.exists(mid_ckpt) and os.path.exists(end_ckpt) and not args.allow_rerun:
                E.log("[tune reuse ckpt] %s L%d mid/end" % (method, L), "p2")
                train_logs["%s_L%d" % (method, L)] = {"reused_from_disk": True}
            else:
                tr_out = Q.train_lora_gradcache(
                    qwen, train_data, neg_data, sched_data,
                    method=method, target_layer=L, steps=locked_steps,
                    bs=64, micro_bs=16, lr_lora=2e-4, lr_head=5e-4, tau=0.05,
                    ckpt_dir=E.CKPT_DIR, seed=E.SEED, pretok=pretok_cache[method],
                )
                train_logs["%s_L%d" % (method, L)] = {
                    "reused_from_disk": False,
                    "train_seconds": float(tr_out["train_seconds"]),
                    "sec_per_step": float(tr_out["sec_per_step"]),
                    "final_loss": float(tr_out["final_loss"]),
                    "mean_last20_loss": float(tr_out["mean_last20_loss"]),
                    "peak_allocated_mib": float(tr_out["peak_allocated_mib"]),
                    "losses_head5": tr_out.get("losses_head5", []),
                    "losses_tail5": tr_out.get("losses_tail5", []),
                }
                del tr_out["head"]
                _cleanup_vram()

            sc_method = "rbs" if method == "rbs" else "tbp"
            family = "lora_rbs" if method == "rbs" else "tb_lora_prac"
            for ck_stage in ("mid", "end"):
                ckpt_p = "%s/%s_L%d_%s.pt" % (E.CKPT_DIR, method, L, ck_stage)
                pending_taus = []
                for tau_ev in (0.03, 0.05, 0.07):
                    tag = "%s_L%d_%s_tau%.2f" % (sc_method, L, ck_stage, tau_ev)
                    res_p = E.TUNE_DIR + "/" + tag + ".json"
                    if os.path.exists(res_p) and not args.allow_rerun:
                        ent = E.jload(res_p)
                        ent["reused_from_disk"] = True
                        (rbs_entries if method == "rbs" else tbp_entries).append(ent)
                        E.log("[tune reuse] %s 3+4h_Comp=%.2f%%" % (tag, ent["awm_comp_34h"]), "p2")
                    else:
                        pending_taus.append((tau_ev, tag, res_p))

                if not pending_taus:
                    continue

                head, ck_cfg = qwen.load_adapter_head(ckpt_p)
                t0_idx = time.time()
                scorer_base = Q.QwenLoRAScorer(
                    sc_method, qwen, head, Demb=None, tau=0.05, target_layer=L, ctx=ctx_p,
                    ext_cache=probe_ext_cache if sc_method == "tbp" else None,
                )
                Demb = scorer_base.encode_corpus(ctx_p.paras, max_bs=32)
                idx_sec = time.time() - t0_idx
                # TF & q0_cos 는 tau_eval 에 무관하므로 체크포인트 당 1회 산출 (단, cosine 기준으로 tau_eval 별 scaling)
                S_tf_tau1, S_q0 = _compute_tf_matrices(ctx_p, scorer_base)
                S_tf_cos = S_tf_tau1 * 0.05

                for tau_ev, tag, res_p in pending_taus:
                    scorer_base.tau = float(tau_ev)
                    scorer_base.extract_seconds = 0.0
                    scorer_base.extract_calls = 0
                    ret = M.eval_retrieval_metrics(
                        ctx_p, scorer_base, scales=("1m",),
                        S_tf=(S_tf_cos / float(tau_ev)), S_q0=S_q0,
                        run_oracle_h=True, budgets=(WM_BUDGET_MAIN, WM_BUDGET_AUX),
                        qsel=qsel, B=4, K_hops=4,
                    )
                    ent = _compact_tune_entry(
                        tag, family,
                        {"method": sc_method, "target_layer": int(L), "ckpt_stage": ck_stage,
                         "step": int(ck_cfg.get("step", locked_steps)),
                         "tau_eval": float(tau_ev), "ckpt": ckpt_p},
                        ret["scales"]["1m"],
                        extra_metrics={
                            "corpus_index_seconds": float(idx_sec),
                            "extract_seconds": float(scorer_base.extract_seconds),
                            "extract_calls": int(scorer_base.extract_calls),
                            "qwen_query_truncation": dict(qwen.qwen_query_truncation),
                        },
                    )
                    E.jdump(ent, res_p)
                    (rbs_entries if method == "rbs" else tbp_entries).append(ent)
                    E.log("[tune] %s 3+4h_Comp=%.2f%% AWM-Rec=%.2f%% TF-R5=%.2f%%" % (
                        tag, ent["awm_comp_34h"], ent["awm_rec_all"], ent["tf_strict_r5"]), "p2")
                del scorer_base, Demb, head, S_tf_tau1, S_tf_cos, S_q0
                _cleanup_vram()

    ser_ec = {"%d:%d" % (qi, pi): v for (_ds, (qi, pi)), v in probe_ext_cache.items()}
    E.jdump(ser_ec, probe_ext_cache_path)

    qwen.close()
    _cleanup_vram()

    all_results.extend(rbs_entries)
    all_results.extend(tbp_entries)

    best_ml = max(ml_entries, key=_selection_key)
    ml_same_step = [x for x in ml_entries if int(x["steps"]) == int(locked_steps)]
    best_ml_same = max(ml_same_step, key=_selection_key) if ml_same_step else best_ml
    best_rbs = max(rbs_entries, key=_selection_key)
    best_tbp = max(tbp_entries, key=_selection_key)

    conv_summary = {}
    for fam, ents in (("lora_rbs", rbs_entries), ("tb_lora_prac", tbp_entries)):
        for L in (24, 36):
            mids = [x for x in ents if x["target_layer"] == L and x["ckpt_stage"] == "mid"]
            ends = [x for x in ents if x["target_layer"] == L and x["ckpt_stage"] == "end"]
            conv_summary["%s_L%d" % (fam, L)] = {
                "mid_best_comp34": max((x["awm_comp_34h"] for x in mids), default=0.0),
                "end_best_comp34": max((x["awm_comp_34h"] for x in ends), default=0.0),
                "mid_best_tfr5": max((x["tf_strict_r5"] for x in mids), default=0.0),
                "end_best_tfr5": max((x["tf_strict_r5"] for x in ends), default=0.0),
            }

    locked_cfg = {
        "locked_steps": int(locked_steps),
        "selection_criterion": "probe_dev 1M pack_unified_wm(W=2048) 3+4h AWM-Comp -> AWM-Rec -> 1M TF strict R@5",
        "minilm_16k": best_ml,
        "minilm_16k_locked_steps_best": best_ml_same,
        "lora_rbs": best_rbs,
        "tb_lora_prac": best_tbp,
        "mid_vs_end_convergence": conv_summary,
        "train_logs": train_logs,
        "all_tune_entries": [{k: v for k, v in e.items() if k != "metrics_1m"} for e in all_results],
    }
    E.jdump(locked_cfg, E.TUNE_DIR + "/locked_p2_config.json")
    E.log("=== tune 완료: MiniLM=%s (%.2f%%), TB-LoRA-prac=%s (%.2f%%), LoRA-RbS=%s (%.2f%%) ===" % (
        best_ml["tag"], best_ml["awm_comp_34h"],
        best_tbp["tag"], best_tbp["awm_comp_34h"],
        best_rbs["tag"], best_rbs["awm_comp_34h"]), "p2")
    return locked_cfg


def _run_qa_with_qwen(qwen: Q.UnifiedQwenLoRA, ctx_h, qsel, wm2k, cond_name, ret_sec_per_q, mem_map,
                      extract_sec_per_q=0.0, peak_ret_alloc_mib=None):
    """고정 P1a W=2048 프롬프트·파서로 LoRA OFF 단일 4B 독해 실행 (체크포인트 재사용 지원)."""
    raw_path = "%s/qa_%s_w2048_n600.jsonl" % (E.RAW_DIR, cond_name)
    expected_qids = [ctx_h.qs[qi]["qid"] for qi in qsel]
    if os.path.exists(raw_path):
        cached = E.load_jsonl(raw_path)
        if len(cached) == len(expected_qids) and [r["qid"] for r in cached] == expected_qids:
            summ = M.score_and_aggregate(
                cached, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
                extra={"cond": cond_name, "reused_from_disk": True},
            )
            E.log("[QA reuse] %s (n=%d) F1=%.2f%%" % (cond_name, len(cached), summ["overall"]["ans_f1"]), "p2")
            return cached, summ

    _reset_vram()
    t0 = time.time()
    prompts, prefills, pid_maps, pools = [], [], [], []
    for qi in qsel:
        pool_idxs, pas_toks = wm2k[qi]
        blocks, pid2pool = M.blocks_from_pool(ctx_h.paras, pool_idxs)
        pr, pf = M.build_final_prompt(ctx_h.qs[qi]["question"], blocks)
        prompts.append(pr)
        prefills.append(pf)
        pid_maps.append(pid2pool)
        pools.append((pool_idxs, pas_toks))

    outs, ptoks, secs = qwen.generate(
        prompts, max_new_tokens=MAX_NEW_TOKENS_QA,
        max_bs=QA_MAX_BS, max_tokens_batch=QA_MAX_TOKENS_BATCH, chunk_size=QA_CHUNK_SIZE,
        use_lora=False,
    )
    alloc, res = _read_vram()
    recs = []
    for k, qi in enumerate(qsel):
        q = ctx_h.qs[qi]
        pf = prefills[k]
        out = outs[k]
        ans_l, parsed_l = M.extract_lenient_a(pf, out)
        ans_s, cites, _facts, parsed_s = M.parse_final_output(pf, out)
        pool_idxs, pas_toks = pools[k]
        recs.append(M.score_qa_record(
            q, ans_l, ans_s, cites, pid_maps[k], pool_idxs, bool(parsed_s or parsed_l),
            ptoks[k], secs[k], WM_BUDGET_MAIN, pas_toks, ret_sec_per_q, cond_name,
            extract_sec=extract_sec_per_q,
        ))
    E.write_jsonl(recs, raw_path)
    summ = M.score_and_aggregate(
        recs, mem_map=mem_map, peak_alloc_mib=alloc, peak_res_mib=res,
        extra={
            "cond": cond_name,
            "wall_seconds": float(time.time() - t0),
            "qa_peak_allocated_mib": float(alloc),
            "retrieval_peak_allocated_mib": peak_ret_alloc_mib,
            "combined_peak_allocated_mib": max(float(alloc), float(peak_ret_alloc_mib or 0.0)),
            "reused_from_disk": False,
        },
    )
    E.log("[QA] %s n=%d F1=%.2f%% EM=%.2f%% qa_alloc=%.1fMiB" % (
        cond_name, len(recs), summ["overall"]["ans_f1"], summ["overall"]["ans_em"], alloc), "p2")
    return recs, summ


def _strip_chains_from_ret(ret):
    """저장 JSON용으로 대용량 chains_k4 를 제거한 요약 사본 생성."""
    out = {"scales": {}}
    for sc, sc_d in ret["scales"].items():
        d = {k: v for k, v in sc_d.items() if k != "chains_k4"}
        if "fixed_k4_wm" in d:
            fkw = dict(d["fixed_k4_wm"])
            fkw.pop("packed_pools", None)
            d["fixed_k4_wm"] = fkw
        out["scales"][sc] = d
    for k, v in ret.items():
        if k not in ("scales", "q0_by_qi"):
            out[k] = v
    return out


def _save_wm_cache(path, ret_all):
    wm2k = ret_all["scales"]["1m"]["fixed_k4_wm"]["packed_pools"]["W2048"]
    payload = {
        "metrics": _strip_chains_from_ret(ret_all),
        "wm2k": {str(qi): [list(map(int, idxs)), int(tok)] for qi, (idxs, tok) in wm2k.items()},
    }
    E.jdump(payload, path)


def _load_wm_cache(path):
    d = E.jload(path)
    wm2k = {int(k): (v[0], int(v[1])) for k, v in d["wm2k"].items()}
    return d["metrics"], wm2k


def _eval_holdout_scales(ctx_h, scorer, qsel, reset_ext_for_1m=False):
    """holdout_eval (32k, 256k, 1m) 회수 평가.

    패치 3: TB-LoRA-prac 는 주 배포 1M fixed_k4 시작 시 빈 ext_cache 로 출발해
    해당 1M fixed_k4 런 내부에서만 (qi, p) 를 재사용하며 extract_seconds_1m_online 을 정밀 계측한다.
    """
    S_tf, S_q0 = _compute_tf_matrices(ctx_h, scorer)

    # 1) 1M 주 배포 fixed_k4 먼저 순수 계측 (오라클 H 비실행 상태로 시간·추출 분리)
    if reset_ext_for_1m and hasattr(scorer, "reset_run_stats"):
        scorer.reset_run_stats(clear_ext_cache=True)
    elif hasattr(scorer, "q_cache"):
        scorer.q_cache.clear()
    elif hasattr(scorer, "cache"):
        scorer.cache.clear()

    ret_1m = M.eval_retrieval_metrics(
        ctx_h, scorer, scales=("1m",), S_tf=S_tf, S_q0=S_q0,
        run_oracle_h=False, budgets=(WM_BUDGET_MAIN, WM_BUDGET_AUX), qsel=qsel, B=4, K_hops=4,
    )
    ret_1m["scales"]["1m"]["extract_seconds_1m_online"] = float(getattr(scorer, "extract_seconds", 0.0))
    ret_1m["scales"]["1m"]["extract_calls_1m_online"] = int(getattr(scorer, "extract_calls", 0))
    # 1M oracle_h 보조 평가 (이미 추출된 단서 캐시 재사용)
    ret_1m["scales"]["1m"]["oracle_h"] = M.eval_oracle_h_chains(ctx_h, scorer, scale="1m", B=4, qsel=qsel)

    # 2) 보조 256k, 32k 평가 (단서 캐시 재사용)
    ret_aux = M.eval_retrieval_metrics(
        ctx_h, scorer, scales=("256k", "32k"), S_tf=S_tf, S_q0=S_q0,
        run_oracle_h=True, budgets=(WM_BUDGET_MAIN, WM_BUDGET_AUX), qsel=qsel, B=4, K_hops=4,
    )
    combined = {
        "scales": {
            "32k": ret_aux["scales"]["32k"],
            "256k": ret_aux["scales"]["256k"],
            "1m": ret_1m["scales"]["1m"],
        }
    }
    return combined


def _ret_pq_sec(ret_m, n_q):
    sc1m = ret_m["scales"]["1m"]
    ext = float(sc1m.get("extract_seconds_1m_online", 0.0))
    beam = float(sc1m.get("fixed_k4_seconds", 0.0))
    return beam / max(1, n_q), ext / max(1, n_q)


def _ret_boot_from_pq(ret_a, ret_b, ctx_h, qsel):
    pqa = ret_a["scales"]["1m"]["fixed_k4_wm"]["per_question"]["W2048"]
    pqb = ret_b["scales"]["1m"]["fixed_k4_wm"]["per_question"]["W2048"]
    qs_sel = [ctx_h.qs[qi] for qi in qsel]
    a = [float(pqa[q["qid"]]["awm_comp"]) for q in qs_sel]
    b = [float(pqb[q["qid"]]["awm_comp"]) for q in qs_sel]
    comps = [q["comp"] for q in qs_sel]
    return M.cluster_bootstrap_diff(a, b, comps, n_boot=10000)


def stage_final(args):
    lock_p = E.FINAL_DIR + "/p2_final_done.json"
    if os.path.exists(lock_p) and not args.allow_rerun:
        E.log("final/p2_final_done.json 잠금 존재 -> 재실행 생략 (--allow_rerun 미지정)", "p2")
        return E.jload(E.FINAL_DIR + "/final_summary.json")

    E.log("=== Stage: final (holdout_eval n=600 1회 본평가) ===", "p2")
    locked_cfg = E.jload(E.TUNE_DIR + "/locked_p2_config.json")
    ctx_h = D.load_eval_ctx("hold", allow_holdout=True)
    q600 = list(range(ctx_h.nq))
    mem_map = M.load_s2_non_memorized_map()
    p1a_ref = M.load_p1a_w2048_ref()

    ret_summary = {}
    wm2k_by_cond = {}
    ret_sec_per_q = {}
    ext_sec_per_q = {}
    ret_peak_alloc = {}

    # 1. MiniLM-MDR-16K holdout retrieval
    ml_cfg = locked_cfg["minilm_16k"]
    ml_ret_cache = E.RAW_DIR + "/ret_hold_minilm_16k.json"
    if os.path.exists(ml_ret_cache) and not args.allow_rerun:
        ret_summary["minilm_16k"], wm2k_by_cond["minilm_16k"] = _load_wm_cache(ml_ret_cache)
        ret_sec_per_q["minilm_16k"], ext_sec_per_q["minilm_16k"] = _ret_pq_sec(ret_summary["minilm_16k"], len(q600))
        ret_peak_alloc["minilm_16k"] = ret_summary["minilm_16k"].get("peak_allocated_mib")
        E.log("[final ret reuse] minilm_16k", "p2")
    else:
        _reset_vram()
        ml = Q.MiniLM16K(device="cuda")
        ml.model.load_state_dict(torch.load(ml_cfg["ckpt"], map_location="cuda"))
        t0_idx = time.time()
        Demb = ml.doc_matrix(ctx_h.paras, bs=256)
        idx_sec = time.time() - t0_idx
        scorer = Q.MiniLM16KScorer(ml, Demb, tau=float(ml_cfg["tau"]), ctx=ctx_h)
        ret_all = _eval_holdout_scales(ctx_h, scorer, q600, reset_ext_for_1m=False)
        alloc, _ = _read_vram()
        ret_all["corpus_index_seconds"] = float(idx_sec)
        ret_all["minilm_trunc"] = dict(ml.trunc)
        ret_all["peak_allocated_mib"] = float(alloc)
        _save_wm_cache(ml_ret_cache, ret_all)
        ret_summary["minilm_16k"], wm2k_by_cond["minilm_16k"] = _load_wm_cache(ml_ret_cache)
        ret_sec_per_q["minilm_16k"], ext_sec_per_q["minilm_16k"] = _ret_pq_sec(ret_summary["minilm_16k"], len(q600))
        ret_peak_alloc["minilm_16k"] = float(alloc)
        del scorer, Demb, ret_all
        ml.close()
        _cleanup_vram()

    # 2. 단일 상주 UnifiedQwenLoRA 적재
    _reset_vram()
    qwen = Q.UnifiedQwenLoRA(device="cuda")

    # 2a) TB-LoRA (동일 체크포인트로 tb_lora_prac + tb_lora_gold 회수)
    tb_cfg = locked_cfg["tb_lora_prac"]
    tbg_cache = E.RAW_DIR + "/ret_hold_tb_lora_gold.json"
    tbp_cache = E.RAW_DIR + "/ret_hold_tb_lora_prac.json"
    need_tbg = not (os.path.exists(tbg_cache) and not args.allow_rerun)
    need_tbp = not (os.path.exists(tbp_cache) and not args.allow_rerun)
    if not need_tbg:
        ret_summary["tb_lora_gold"], wm2k_by_cond["tb_lora_gold"] = _load_wm_cache(tbg_cache)
    if not need_tbp:
        ret_summary["tb_lora_prac"], wm2k_by_cond["tb_lora_prac"] = _load_wm_cache(tbp_cache)
        ret_sec_per_q["tb_lora_prac"], ext_sec_per_q["tb_lora_prac"] = _ret_pq_sec(
            ret_summary["tb_lora_prac"], len(q600)
        )
        ret_peak_alloc["tb_lora_prac"] = ret_summary["tb_lora_prac"].get("peak_allocated_mib")

    if need_tbg or need_tbp:
        head, _ = qwen.load_adapter_head(tb_cfg["ckpt"])
        t0_idx = time.time()
        sc_tmp = Q.QwenLoRAScorer("tbg", qwen, head, None, float(tb_cfg["tau_eval"]), int(tb_cfg["target_layer"]), ctx_h)
        Demb_tb = sc_tmp.encode_corpus(ctx_h.paras, max_bs=32)
        idx_sec_tb = time.time() - t0_idx
        del sc_tmp

        if need_tbp:
            _reset_vram()
            qwen.qwen_query_truncation = {"queries": 0, "truncated": 0}
            run_ext_cache = {}
            sc_tbp = Q.QwenLoRAScorer(
                "tbp", qwen, head, Demb_tb, float(tb_cfg["tau_eval"]),
                int(tb_cfg["target_layer"]), ctx_h, ext_cache=run_ext_cache,
            )
            ret_all = _eval_holdout_scales(ctx_h, sc_tbp, q600, reset_ext_for_1m=True)
            alloc, _ = _read_vram()
            ret_all["corpus_index_seconds"] = float(idx_sec_tb)
            ret_all["peak_allocated_mib"] = float(alloc)
            ret_all["qwen_query_truncation"] = dict(qwen.qwen_query_truncation)
            _save_wm_cache(tbp_cache, ret_all)
            ret_summary["tb_lora_prac"], wm2k_by_cond["tb_lora_prac"] = _load_wm_cache(tbp_cache)
            ret_sec_per_q["tb_lora_prac"], ext_sec_per_q["tb_lora_prac"] = _ret_pq_sec(
                ret_summary["tb_lora_prac"], len(q600)
            )
            ret_peak_alloc["tb_lora_prac"] = float(alloc)
            del sc_tbp, ret_all

        if need_tbg:
            sc_tbg = Q.QwenLoRAScorer(
                "tbg", qwen, head, Demb_tb, float(tb_cfg["tau_eval"]),
                int(tb_cfg["target_layer"]), ctx_h,
            )
            ret_all = _eval_holdout_scales(ctx_h, sc_tbg, q600, reset_ext_for_1m=False)
            ret_all["corpus_index_seconds"] = float(idx_sec_tb)
            _save_wm_cache(tbg_cache, ret_all)
            ret_summary["tb_lora_gold"], wm2k_by_cond["tb_lora_gold"] = _load_wm_cache(tbg_cache)
            del sc_tbg, ret_all

        del Demb_tb, head
        _cleanup_vram()

    # 2b) LoRA-RbS 회수 + 동일 resident 인스턴스 LoRA OFF 전환 무재적재 종단 QA (§4.3)
    rbs_cfg = locked_cfg["lora_rbs"]
    rbs_cache = E.RAW_DIR + "/ret_hold_lora_rbs.json"
    if os.path.exists(rbs_cache) and not args.allow_rerun:
        ret_summary["lora_rbs"], wm2k_by_cond["lora_rbs"] = _load_wm_cache(rbs_cache)
        ret_sec_per_q["lora_rbs"], ext_sec_per_q["lora_rbs"] = _ret_pq_sec(ret_summary["lora_rbs"], len(q600))
        ret_peak_alloc["lora_rbs"] = ret_summary["lora_rbs"].get("peak_allocated_mib")
        E.log("[final ret reuse] lora_rbs", "p2")
    else:
        _reset_vram()
        head, _ = qwen.load_adapter_head(rbs_cfg["ckpt"])
        t0_idx = time.time()
        sc_rbs = Q.QwenLoRAScorer(
            "rbs", qwen, head, None, float(rbs_cfg["tau_eval"]), int(rbs_cfg["target_layer"]), ctx_h
        )
        Demb_rbs = sc_rbs.encode_corpus(ctx_h.paras, max_bs=32)
        idx_sec_rbs = time.time() - t0_idx
        qwen.qwen_query_truncation = {"queries": 0, "truncated": 0}
        ret_all = _eval_holdout_scales(ctx_h, sc_rbs, q600, reset_ext_for_1m=False)
        alloc_ret, _ = _read_vram()
        ret_all["corpus_index_seconds"] = float(idx_sec_rbs)
        ret_all["peak_allocated_mib"] = float(alloc_ret)
        ret_all["qwen_query_truncation"] = dict(qwen.qwen_query_truncation)
        _save_wm_cache(rbs_cache, ret_all)
        ret_summary["lora_rbs"], wm2k_by_cond["lora_rbs"] = _load_wm_cache(rbs_cache)
        ret_sec_per_q["lora_rbs"], ext_sec_per_q["lora_rbs"] = _ret_pq_sec(ret_summary["lora_rbs"], len(q600))
        ret_peak_alloc["lora_rbs"] = float(alloc_ret)
        del sc_rbs, Demb_rbs, head, ret_all
        _cleanup_vram()

    # 동일 resident Qwen3-4B+LoRA 인스턴스에서 재적재 없이 set_lora_enabled(False)로 3종 종단 QA 실행
    qwen.set_lora_enabled(False)
    qa_recs = {}
    qa_summs = {}
    for cname in ("lora_rbs", "minilm_16k", "tb_lora_prac"):
        recs_c, summ_c = _run_qa_with_qwen(
            qwen, ctx_h, q600, wm2k_by_cond[cname], cname,
            ret_sec_per_q.get(cname, 0.0), mem_map,
            extract_sec_per_q=ext_sec_per_q.get(cname, 0.0),
            peak_ret_alloc_mib=ret_peak_alloc.get(cname),
        )
        qa_recs[cname] = recs_c
        qa_summs[cname] = summ_c

    qwen.close()
    _cleanup_vram()

    # 3. 53성분 군집 부트스트랩 (10,000회) + 사전 판정 경계 플래그
    qs_600 = [ctx_h.qs[qi] for qi in q600]
    boot_qa = {}
    pairs_qa = [
        ("lora_rbs_vs_minilm_16k", qa_recs["lora_rbs"], qa_recs["minilm_16k"]),
        ("lora_rbs_vs_tb_lora_prac", qa_recs["lora_rbs"], qa_recs["tb_lora_prac"]),
        ("tb_lora_prac_vs_minilm_16k", qa_recs["tb_lora_prac"], qa_recs["minilm_16k"]),
    ]
    if p1a_ref is not None and len(p1a_ref) == len(q600):
        pairs_qa.append(("lora_rbs_vs_p1a_w2048", qa_recs["lora_rbs"], p1a_ref))
        pairs_qa.append(("minilm_16k_vs_p1a_w2048", qa_recs["minilm_16k"], p1a_ref))

    for pname, ra, rb in pairs_qa:
        boot_qa[pname] = {
            "f1": M.bootstrap_vs(ra, rb, qs_600, metric="f1", n_boot=10000),
            "em": M.bootstrap_vs(ra, rb, qs_600, metric="em", n_boot=10000),
            "sup_rec": M.bootstrap_vs(ra, rb, qs_600, metric="sup_rec", n_boot=10000),
        }

    q34 = [qi for qi in q600 if ctx_h.qs[qi]["hop"] >= 3]
    boot_ret = {
        "lora_rbs_vs_minilm_16k_awm_comp_all": _ret_boot_from_pq(ret_summary["lora_rbs"], ret_summary["minilm_16k"], ctx_h, q600),
        "lora_rbs_vs_minilm_16k_awm_comp_34h": _ret_boot_from_pq(ret_summary["lora_rbs"], ret_summary["minilm_16k"], ctx_h, q34),
        "lora_rbs_vs_tb_lora_prac_awm_comp_all": _ret_boot_from_pq(ret_summary["lora_rbs"], ret_summary["tb_lora_prac"], ctx_h, q600),
        "lora_rbs_vs_tb_lora_prac_awm_comp_34h": _ret_boot_from_pq(ret_summary["lora_rbs"], ret_summary["tb_lora_prac"], ctx_h, q34),
    }

    p1a_f1_cmp = boot_qa.get("lora_rbs_vs_p1a_w2048", {}).get("f1", {
        "superior": False, "non_inferior": False, "inferior": False, "diff_pp": 0.0, "ci95": [0.0, 0.0]
    })
    decision_flags = M.evaluate_p2_decision_flags(
        boot_ret["lora_rbs_vs_tb_lora_prac_awm_comp_34h"],
        boot_qa["lora_rbs_vs_tb_lora_prac"]["f1"],
        boot_ret["lora_rbs_vs_minilm_16k_awm_comp_34h"],
        boot_qa["lora_rbs_vs_minilm_16k"]["f1"],
        p1a_f1_cmp,
    )

    summary = {
        "locked_config_summary": {
            k: {sk: sv for sk, sv in locked_cfg[k].items() if sk != "metrics_1m"}
            for k in ("minilm_16k", "tb_lora_prac", "lora_rbs")
        },
        "retrieval": ret_summary,
        "qa_w2048": qa_summs,
        "bootstrap_qa_53comp": boot_qa,
        "bootstrap_ret_53comp": boot_ret,
        "decision_flags": decision_flags,
    }
    E.jdump(summary, E.FINAL_DIR + "/final_summary.json")
    E.jdump({"done": True, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}, lock_p)
    _write_run_draft(summary)
    E.log("=== final 완료: final_summary.json & p2_final_done.json 저장 ===", "p2")
    return summary


def _dist_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "mean": float(arr.mean()),
        "p50": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def _single_q_qa(qwen, ctx_h, qi, pool_idxs):
    blocks, _ = M.blocks_from_pool(ctx_h.paras, pool_idxs)
    pr, pf = M.build_final_prompt(ctx_h.qs[qi]["question"], blocks)
    outs, ptoks, secs = qwen.generate(
        [pr], max_new_tokens=MAX_NEW_TOKENS_QA, max_bs=1, max_tokens_batch=12000, chunk_size=1, use_lora=False
    )
    return float(secs[0]), int(ptoks[0]), pf, outs[0]


def stage_latency(args):
    """N_30 bs=1 단건 지연 & 상주 메모리 실측 -> LATENCY_P2_BS1_N30.json."""
    out_p = E.FINAL_DIR + "/LATENCY_P2_BS1_N30.json"
    if os.path.exists(out_p) and not args.allow_rerun:
        E.log("LATENCY_P2_BS1_N30.json 이미 존재 -> 재사용", "p2")
        return E.jload(out_p)

    E.log("=== Stage: latency (N_30, bs=1) ===", "p2")
    locked_cfg = E.jload(E.TUNE_DIR + "/locked_p2_config.json")
    ctx_h = D.load_eval_ctx("hold", allow_holdout=True)
    n30 = ctx_h.stratified_n30()
    results = {"n": len(n30), "qids": [ctx_h.qs[qi]["qid"] for qi in n30], "systems": {}}

    # 1) MiniLM-MDR-16K + Qwen3-4B (2모델 동시 상주)
    _reset_vram()
    ml = Q.MiniLM16K(device="cuda")
    ml.model.load_state_dict(torch.load(locked_cfg["minilm_16k"]["ckpt"], map_location="cuda"))
    qwen = Q.UnifiedQwenLoRA(device="cuda")
    qwen.set_lora_enabled(False)
    resident_2model_mib = float(torch.cuda.memory_allocated() / (2 ** 20)) if torch.cuda.is_available() else 0.0
    t0 = time.time()
    Demb_ml = ml.doc_matrix(ctx_h.paras, bs=256)
    idx_sec_ml = time.time() - t0
    sc_ml = Q.MiniLM16KScorer(ml, Demb_ml, tau=float(locked_cfg["minilm_16k"]["tau"]), ctx=ctx_h)
    ret_s, qa_s, tot_s = [], [], []
    _reset_vram()
    for qi in n30:
        sc_ml.cache.clear()
        tr0 = time.time()
        ch = M.beam_search_fixed_k4(ctx_h, sc_ml, "1m", B=4, K_hops=4, qsel=[qi])
        q0 = sc_ml.q0_cosine([qi])[0]
        pool_idxs, _ = D.pack_unified_wm(ctx_h, qi, ch[qi], q0, WM_BUDGET_MAIN, scale="1m")
        rsec = time.time() - tr0
        qsec, _, _, _ = _single_q_qa(qwen, ctx_h, qi, pool_idxs)
        ret_s.append(rsec)
        qa_s.append(qsec)
        tot_s.append(rsec + qsec)
    alloc_ml, _ = _read_vram()
    results["systems"]["minilm_16k_plus_qwen4b"] = {
        "corpus_index_seconds": float(idx_sec_ml),
        "resident_models_mib": resident_2model_mib,
        "peak_allocated_mib": float(alloc_ml),
        "retrieval_seconds": _dist_stats(ret_s),
        "reader_seconds": _dist_stats(qa_s),
        "total_seconds": _dist_stats(tot_s),
    }
    del sc_ml, Demb_ml
    ml.close()
    qwen.close()
    _cleanup_vram()

    # 2) 단일 4B TB-LoRA-prac (문항별 빈 ext_cache -> 단건 온라인 추출 포함) & 3) 단일 4B LoRA-RbS
    for sname, cfg_key, sc_mode in (
        ("tb_lora_prac", "tb_lora_prac", "tbp"),
        ("lora_rbs", "lora_rbs", "rbs"),
    ):
        _reset_vram()
        qwen = Q.UnifiedQwenLoRA(device="cuda")
        cfg = locked_cfg[cfg_key]
        head, _ = qwen.load_adapter_head(cfg["ckpt"])
        resident_1model_mib = float(torch.cuda.memory_allocated() / (2 ** 20)) if torch.cuda.is_available() else 0.0
        sc = Q.QwenLoRAScorer(sc_mode, qwen, head, None, float(cfg["tau_eval"]), int(cfg["target_layer"]), ctx_h)
        t0 = time.time()
        sc.encode_corpus(ctx_h.paras, max_bs=32)
        idx_sec = time.time() - t0

        ret_s, ext_s, qa_s, tot_s = [], [], [], []
        _reset_vram()
        for qi in n30:
            sc.reset_run_stats(clear_ext_cache=True)
            tr0 = time.time()
            ch = M.beam_search_fixed_k4(ctx_h, sc, "1m", B=4, K_hops=4, qsel=[qi])
            q0 = sc.q0_cosine([qi])[0]
            pool_idxs, _ = D.pack_unified_wm(ctx_h, qi, ch[qi], q0, WM_BUDGET_MAIN, scale="1m")
            rsec = time.time() - tr0
            esec = float(sc.extract_seconds)
            qwen.set_lora_enabled(False)
            qsec, _, _, _ = _single_q_qa(qwen, ctx_h, qi, pool_idxs)
            qwen.set_lora_enabled(True)
            ret_s.append(rsec)
            ext_s.append(esec)
            qa_s.append(qsec)
            tot_s.append(rsec + qsec)
        alloc, _ = _read_vram()
        results["systems"][sname] = {
            "corpus_index_seconds": float(idx_sec),
            "resident_models_mib": resident_1model_mib,
            "peak_allocated_mib": float(alloc),
            "retrieval_seconds": _dist_stats(ret_s),
            "extract_seconds": _dist_stats(ext_s),
            "reader_seconds": _dist_stats(qa_s),
            "total_seconds": _dist_stats(tot_s),
        }
        del sc, head
        qwen.close()
        _cleanup_vram()

    E.jdump(results, out_p)
    E.log("=== latency 완료 -> LATENCY_P2_BS1_N30.json 저장 ===", "p2")
    return results


def _write_run_draft(summary):
    qa = summary.get("qa_w2048", {})
    ret = summary.get("retrieval", {})
    lines = [
        "# Sprint 3 Phase 2 실행 요약 초안 (자동 생성)",
        "",
        "## 1. 잠금 설정 (`probe_dev` n=300 선택)",
    ]
    for k, v in summary.get("locked_config_summary", {}).items():
        lines.append("- `%s`: `%s` (3+4홉 AWM-Comp %.2f%%, AWM-Rec %.2f%%)" % (
            k, v.get("tag"), v.get("awm_comp_34h", 0.0), v.get("awm_rec_all", 0.0)))
    lines.extend(["", "## 2. `holdout_eval` 1M 회수 (W=2048) & 종단 QA (n=600)"])
    for k in ("minilm_16k", "tb_lora_prac", "lora_rbs"):
        w2 = ret.get(k, {}).get("scales", {}).get("1m", {}).get("fixed_k4_wm", {}).get("budgets", {}).get("W2048", {})
        ov = qa.get(k, {}).get("overall", {})
        lines.append("- `%s`: 3+4h AWM-Comp=%.2f%%, AWM-Rec=%.2f%% | QA F1=%.2f%%, EM=%.2f%%" % (
            k, w2.get("3+4hop", {}).get("awm_comp", 0.0), w2.get("all", {}).get("awm_rec", 0.0),
            ov.get("ans_f1", 0.0), ov.get("ans_em", 0.0)))
    draft_p = E.WORK_D + "/RUN_DRAFT.ko.md"
    with open(draft_p, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Sprint 3 Phase 2 통합 실행기")
    ap.add_argument("--stage", required=True, choices=["build_data", "tune", "final", "latency", "all"])
    ap.add_argument("--locked_steps", type=int, default=None)
    ap.add_argument("--allow_rerun", action="store_true")
    args = ap.parse_args()

    if args.stage in ("build_data", "all"):
        stage_build_data(args)
    if args.stage in ("tune", "all"):
        stage_tune(args)
    if args.stage in ("final", "all"):
        stage_final(args)
    if args.stage in ("latency", "all"):
        stage_latency(args)


if __name__ == "__main__":
    main()
