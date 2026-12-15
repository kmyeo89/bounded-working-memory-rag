"""Sprint 4 Track 3 실행 드라이버: 2WikiMultiHopQA-1M & HotpotQA-1M 오픈 서고 일반화 (G1~G7+, Zone G).

SPRINT4_ADVISOR_SPEC.ko.md §3 준수:
- 비학습 범용 검색기: 순정 frozen sentence-transformers/all-MiniLM-L6-v2 + BM25 (추가 학습 0스텝).
- G1 단회 개봉 금고: tune_dev (n=100) 스모크 게이트(locked_track3_cfg.json["go"]==True) 통과 전
  blind_holdout 접근 시 PermissionError, OPEN_COUNTER <= 1 강제.
- G3 물리 박리: 추론 경로는 오직 E.to_inference_input(row) 만 전달 (오라클 키 AST 접근 0건).
- 실행 조건:
  * Qwen3-4B on 2Wiki-1M (n=300, 32K n=120) & HotpotQA-1M (n=300, 32K n=120):
    Closed-Book, Oracle-Gold, 1-Pass 2K, 1-Pass 32K, RECOMP-2K, IRCoT-2K, IRCoT-Native,
    Iter-RetGen-2K, P3-Gen (-Note), P4-Gen (+Note, @R2), Zero-Shot P4_SINGLE4B (무재학습 전이).
  * Model x Dataset 교차 검증 (Phi-4-mini-3.8B on 2Wiki-1M):
    Closed-Book, 1-Pass 2K, 1-Pass 32K (n=120), IRCoT-Native, P4-Gen.
- 무수정 R_max=4 동결 상태에서 홉별 종료 라운드 히스토그램 및 Joint F1/EM + CR1/Wilcoxon/Holm-4 보고.

CLI:
  python s4_run_track3.py --dry_run
  python s4_run_track3.py --smoke
  python s4_run_track3.py --stage {tune,final,latency,all} [--datasets 2wiki,hotpot] [--resume]
"""
import argparse
import gc
import hashlib
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

import s4_env as E
import s4_backbone_adapter as BA
import s4_eval_scoring as EV
import s4_p4_gen as P4G
import s4_phi4_lora_rbs as PHI4
import s4_stats_cr1 as ST
import s4_track1_baselines as T1

LOCKED_T3_PATH = E.TUNE_DIR + "/locked_track3_cfg.json"
SMOKE_T3_PATH = E.TUNE_DIR + "/smoke_track3.json"
SUMMARY_T3_PATH = E.FINAL_DIR + "/s4_track3_summary.json"
FROZEN_MINILM_DIR = E.MODELS_DIR + "/all-MiniLM-L6-v2"
CHUNK_SIZE = 32
ZONE_G_MNT = BA.MAX_NEW_TOKENS_ZONE_G


def _manifest_32k_indices(qs: Sequence[Dict]) -> List[int]:
    """[R-5a] SPLIT_MANIFEST_S4 의 봉인 in_32k_subset 플래그를 그대로 사용 (G=120, G_eff=120.0)."""
    idxs = [i for i, q in enumerate(qs) if bool(q.get("in_32k_subset", False))]
    assert len(idxs) > 0, "R-5a: 분할 데이터에 in_32k_subset 플래그가 없음"
    return idxs


def _run_batched_pass(cond_name: str, qs: Sequence[Dict], paras: Sequence[Dict],
                      pools: Sequence[Sequence[int]], ntok_arr: Sequence[int],
                      adapter: Any, out_jsonl: str, batch_size: int = 8,
                      resume: bool = True) -> List[Dict[str, Any]]:
    expected_qids = [str(q["qid"]) for q in qs]
    if not resume and os.path.exists(out_jsonl):
        os.remove(out_jsonl)
    ckpt = EV.ChunkCheckpointer(out_jsonl, expected_qids, chunk_size=CHUNK_SIZE)
    pending = ckpt.pending_indices()
    if pending:
        E.log(f"[Track3 {cond_name}] 시작: 남은 {len(pending)}/{len(qs)} (bs={batch_size})", "track3")
        for s0 in range(0, len(pending), CHUNK_SIZE):
            idxs = pending[s0 : s0 + CHUNK_SIZE]
            prompts, prefills, pid_maps, used_toks = [], [], [], []
            for qi in idxs:
                inp = E.to_inference_input(qs[qi])
                pool_i = [int(x) for x in pools[qi]]
                blocks, pid2pool = BA.blocks_from_pool(paras, pool_i)
                u, pf = BA.build_qa_user_content(inp.question, blocks, zone="G")
                prompts.append(adapter.format_prompt(u, assistant_prefill=pf))
                prefills.append(pf)
                pid_maps.append(pid2pool)
                used_toks.append(int(sum(int(ntok_arr[pi]) for pi in pool_i)))

            gens = adapter.generate_batch(prompts, max_new_tokens=ZONE_G_MNT, batch_size=batch_size)
            chunk_recs = []
            for qi, pf, pid2pool, pt, g in zip(idxs, prefills, pid_maps, used_toks, gens):
                parsed = BA.parse_structured_output(pf, g.text)
                pred = {
                    "qid": str(qs[qi]["qid"]),
                    "cond": cond_name,
                    "answer_pred": parsed["answer"],
                    "citations": parsed["citations"],
                    "pid2pool": pid2pool,
                    "pool_idxs": [int(x) for x in pools[qi]],
                    "opened_pool_idxs": [int(x) for x in pools[qi]],
                    "passage_tokens": pt,
                    "note_tokens": 0,
                    "json_ok": bool(parsed["json_ok"]),
                    "parse_ok": bool(parsed["parse_ok"]),
                    "truncated": bool(g.truncated),
                    "rounds_used": 1,
                    "peak_active_prompt_tokens": int(g.prompt_tokens),
                    "peak_theoretical_kv_mib": float(g.kv_mib_theoretical),
                    "total_compute_tokens": int(g.prompt_tokens + g.generated_tokens),
                    "total_seconds": float(g.seconds),
                }
                chunk_recs.append(EV.score_prediction_row(pred, qs[qi]))
            ckpt.save_chunk(chunk_recs)
    return ckpt.ordered_records()


def run_tune_gate(datasets: Sequence[str] = ("2wiki", "hotpot"), n_gate: int = 100,
                  out_cfg_path: str = LOCKED_T3_PATH, resume: bool = True,
                  check_p4_batched: bool = False) -> Dict[str, Any]:
    """[R-5b] G1 금고 해제 선행 게이트: tune_dev (n=100) 검증. --smoke 시 별도 smoke_track3.json 만 기록."""
    gate_report = {}
    all_ok = True
    ad = BA.BackboneAdapter("qwen3_4b", device="cuda", load_model=True)
    try:
        for ds in datasets:
            qs_dev, paras = EV.load_track3_archive_and_split(ds, "tune_dev")
            sub_qs = list(qs_dev[: min(int(n_gate), len(qs_dev))])
            ntok_arr = ad.passage_token_lengths(paras)
            ret = EV.DenseMiniLMRetriever(FROZEN_MINILM_DIR, paras, ckpt_path=None, device="cuda", local_files_only=True)
            try:
                pools_2k = [ret.pack_budget_pool(q["question"], ntok_arr, 2048)[0] for q in sub_qs]
                recs = _run_batched_pass(
                    f"tune_gate_{ds}", sub_qs, paras, pools_2k, ntok_arr, ad,
                    f"{E.TUNE_DIR}/track3_gate_{ds}_n{len(sub_qs)}.jsonl", batch_size=8, resume=resume,
                )
                p4_info = None
                if check_p4_batched:
                    inps = [E.to_inference_input(q) for q in sub_qs]
                    ret_fns = [ret.make_p4_retriever_fn(inp.question) for inp in inps]
                    eps = P4G.run_episodes_batched(
                        inps, paras, ntok_arr, pools_2k, ad, ret_fns,
                        mode="p4_gen", W=2048, R_max=4, zone="G", batch_size=8, max_tokens_batch=20000,
                    )
                    p4_j_ok = float(np.mean([bool(e["json_ok"]) for e in eps]))
                    p4_w_viol = int(sum(1 for e in eps if int(e["passage_tokens"]) + int(e.get("note_tokens", 0)) > 2048))
                    p4_info = {"json_ok_rate": p4_j_ok, "w_2048_violations": p4_w_viol, "passed": bool(p4_j_ok >= 0.95 and p4_w_viol == 0)}
            finally:
                ret.close()
            j_ok = float(np.mean([bool(r["json_ok"]) for r in recs]))
            trunc = float(np.mean([bool(r.get("truncated", False)) for r in recs]))
            w_viol = int(sum(1 for r in recs if int(r["passage_tokens"]) + int(r.get("note_tokens", 0)) > 2048))
            ok = bool(j_ok >= 0.95 and trunc <= 0.05 and w_viol == 0)
            if p4_info is not None:
                ok = ok and bool(p4_info["passed"])
            all_ok = all_ok and ok
            gate_report[ds] = {
                "n": len(sub_qs),
                "json_ok_rate": j_ok,
                "truncation_rate": trunc,
                "w_2048_violations": w_viol,
                "p4_batched_smoke": p4_info,
                "passed": ok,
            }
    finally:
        ad.close()
    cfg = {
        "go": bool(all_ok),
        "tune_n": int(n_gate),
        "retriever": "frozen all-MiniLM-L6-v2 + BM25 (0 training steps)",
        "R_max": 4,
        "W": 2048,
        "gates": gate_report,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    E.jdump(cfg, out_cfg_path)
    E.log(f"[Track3 tune gate 완료] n={n_gate} go={cfg['go']} -> {out_cfg_path}", "track3")
    return cfg


def _run_zero_shot_p4_single4b(dataset: str, qwen_adapter: Any, qs_hold: Sequence[Dict],
                               paras: Sequence[Dict], ntok_arr: Sequence[int],
                               mem_map: Dict[str, float], resume: bool = True) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """[R-3] Zero-Shot P4_SINGLE4B: 기봉인 Exp 3 MuSiQue Qwen3-4B L24 LoRA-RbS 무재학습 전이 (0% MiniLM, bs=8 배치)."""
    wrapper, head, meta = PHI4.attach_sealed_qwen3_exp3_rbs(qwen_adapter)
    bm25 = EV.BM25Index(paras)
    sret = PHI4.SingleBackboneRbSRetriever(
        qwen_adapter.tok, wrapper, head, paras, bm25,
        tau=meta["best_tau"], beta_q0=meta["best_beta_q0"],
    )
    out_p = f"{E.RAW_DIR}/t3_{dataset}_zero_shot_p4_single4b.jsonl"
    if not resume and os.path.exists(out_p):
        os.remove(out_p)
    ck = EV.ChunkCheckpointer(out_p, [str(q["qid"]) for q in qs_hold], chunk_size=CHUNK_SIZE)
    pend = ck.pending_indices()
    for s0 in range(0, len(pend), CHUNK_SIZE):
        idxs = pend[s0 : s0 + CHUNK_SIZE]
        inps = [E.to_inference_input(qs_hold[qi]) for qi in idxs]
        pools_ch = [sret.beam_pack_wm(inp.question, ntok_arr, budget=2048)[0] for inp in inps]
        ret_fns = [sret.make_p4_retriever_fn(inp.question) for inp in inps]
        eps = P4G.run_episodes_batched(
            inps, paras, ntok_arr, pools_ch, qwen_adapter, ret_fns,
            mode="p4_gen", W=2048, R_max=4, zone="G", batch_size=8, max_tokens_batch=20000,
        )
        ck.save_chunk([EV.score_prediction_row(ep, qs_hold[qi]) for ep, qi in zip(eps, idxs)])
    recs = ck.ordered_records()
    summ = EV.aggregate_scored_records(recs, mem_map=mem_map)
    summ["exp3_zero_shot_meta"] = meta
    return recs, summ


def run_dataset_cell(dataset: str, backbone_key: str, adapter: Any, retriever: Any,
                     qs_hold: Sequence[Dict], paras: Sequence[Dict],
                     full_suite: bool = True, resume: bool = True) -> Dict[str, Any]:
    """단일 (dataset x backbone) 셀의 전 조건 실행 및 Holm-4 / Answer F1 & Joint F1 / 종료 라운드 분포 산출."""
    ntok_arr = adapter.passage_token_lengths(paras)
    idx_120 = _manifest_32k_indices(qs_hold)
    qs_120 = [qs_hold[i] for i in idx_120]
    q120_qids = [str(q["qid"]) for q in qs_120]
    pools_2k = [retriever.pack_budget_pool(q["question"], ntok_arr, 2048)[0] for q in qs_hold]

    tag = f"{dataset}_{backbone_key}"
    # 1) Closed-Book -> 비암기 맵
    cb_recs = _run_batched_pass(f"{tag}_cb", qs_hold, paras, [[] for _ in qs_hold], ntok_arr, adapter, f"{E.RAW_DIR}/t3_{tag}_cb.jsonl", batch_size=8, resume=resume)
    mem_map = {str(r["qid"]): float(r["em"]) for r in cb_recs}

    # 2) 1-Pass 2K (bs=8)
    c0_recs = _run_batched_pass(f"{tag}_2k", qs_hold, paras, pools_2k, ntok_arr, adapter, f"{E.RAW_DIR}/t3_{tag}_2k.jsonl", batch_size=8, resume=resume)

    # 3) 1-Pass 32K (내포 n=120, bs=1, RoPE 안전 캡)
    rope_cap = adapter.rope_safe_32k_cap(zone="G", max_new_tokens=ZONE_G_MNT)
    pools_32k = [retriever.pack_budget_pool(q["question"], ntok_arr, rope_cap)[0] for q in qs_120]
    c32_recs = _run_batched_pass(f"{tag}_32k", qs_120, paras, pools_32k, ntok_arr, adapter, f"{E.RAW_DIR}/t3_{tag}_32k_n120.jsonl", batch_size=1, resume=resume)

    # 4) P4-Gen (+Note, R_max=4 동결, bs=8) & (full_suite 시) P3-Gen (-Note, R=2, Shared R1/Aud1)
    p4_out = f"{E.RAW_DIR}/t3_{tag}_p4gen.jsonl"
    p3_out = f"{E.RAW_DIR}/t3_{tag}_p3gen.jsonl"
    if not resume:
        for p in (p4_out, p3_out):
            if os.path.exists(p):
                os.remove(p)
    p4_ck = EV.ChunkCheckpointer(p4_out, [str(q["qid"]) for q in qs_hold], chunk_size=CHUNK_SIZE)
    p3_ck = EV.ChunkCheckpointer(p3_out, [str(q["qid"]) for q in qs_hold], chunk_size=CHUNK_SIZE)
    pend = p4_ck.pending_indices()
    for s0 in range(0, len(pend), CHUNK_SIZE):
        idxs = pend[s0 : s0 + CHUNK_SIZE]
        inps = [E.to_inference_input(qs_hold[qi]) for qi in idxs]
        ret_fns = [retriever.make_p4_retriever_fn(inp.question) for inp in inps]
        pools_ch = [pools_2k[qi] for qi in idxs]
        ep4_list, r1_caches = P4G.run_episodes_batched(
            inps, paras, ntok_arr, pools_ch, adapter, ret_fns,
            mode="p4_gen", W=2048, R_max=4, zone="G",
            batch_size=8, max_tokens_batch=20000, return_r1_cache=True,
        )
        p4_ck.save_chunk([EV.score_prediction_row(ep, qs_hold[qi]) for ep, qi in zip(ep4_list, idxs)])
        if full_suite:
            ep3_list = P4G.run_episodes_batched(
                inps, paras, ntok_arr, pools_ch, adapter, ret_fns,
                mode="p3_gen", W=2048, R_max=2, zone="G",
                batch_size=8, max_tokens_batch=20000, shared_r1_cache=r1_caches,
            )
            p3_ck.save_chunk([EV.score_prediction_row(ep, qs_hold[qi]) for ep, qi in zip(ep3_list, idxs)])

    if full_suite:
        rem_p3 = p3_ck.pending_indices()
        for s0 in range(0, len(rem_p3), CHUNK_SIZE):
            idxs = rem_p3[s0 : s0 + CHUNK_SIZE]
            inps = [E.to_inference_input(qs_hold[qi]) for qi in idxs]
            ret_fns = [retriever.make_p4_retriever_fn(inp.question) for inp in inps]
            pools_ch = [pools_2k[qi] for qi in idxs]
            ep3_list = P4G.run_episodes_batched(
                inps, paras, ntok_arr, pools_ch, adapter, ret_fns,
                mode="p3_gen", W=2048, R_max=2, zone="G", batch_size=8, max_tokens_batch=20000,
            )
            p3_ck.save_chunk([EV.score_prediction_row(ep, qs_hold[qi]) for ep, qi in zip(ep3_list, idxs)])

    p4_recs = p4_ck.ordered_records()

    # 5) IRCoT-Native (전 셀 공통, bs=4 라운드 동기 배치)
    txt_ret = lambda q, mask: retriever.score_text_hybrid(q, mask, alpha_bm25=0.3)
    sent_sc = lambda q, sents: retriever.sentence_cosine_scores(q, sents)
    ircot_nat_out = f"{E.RAW_DIR}/t3_{tag}_ircot_native.jsonl"
    if not resume and os.path.exists(ircot_nat_out):
        os.remove(ircot_nat_out)
    ircot_nat_ck = EV.ChunkCheckpointer(ircot_nat_out, [str(q["qid"]) for q in qs_hold], chunk_size=CHUNK_SIZE)
    pend_ir = ircot_nat_ck.pending_indices()
    for s0 in range(0, len(pend_ir), CHUNK_SIZE):
        idxs = pend_ir[s0 : s0 + CHUNK_SIZE]
        inps = [E.to_inference_input(qs_hold[qi]) for qi in idxs]
        pools_ch = [pools_2k[qi] for qi in idxs]
        preds = T1.run_ircot_batch(
            inps, paras, ntok_arr, pools_ch, adapter, txt_ret,
            regime="native", W=2048, R_max=4, k_step=3, zone="G", max_new_tokens=ZONE_G_MNT,
            batch_size=4, max_tokens_batch=20000,
        )
        ircot_nat_ck.save_chunk([EV.score_prediction_row(pred, qs_hold[qi]) for pred, qi in zip(preds, idxs)])
    ircot_nat_recs = ircot_nat_ck.ordered_records()

    cond_summaries = {
        "closed_book": EV.aggregate_scored_records(cb_recs),
        "1pass_2k": EV.aggregate_scored_records(c0_recs, mem_map=mem_map),
        "1pass_32k_n120": EV.aggregate_scored_records(c32_recs, mem_map=mem_map),
        "ircot_native": EV.aggregate_scored_records(ircot_nat_recs, mem_map=mem_map),
        "p4_gen": EV.aggregate_scored_records(p4_recs, mem_map=mem_map),
    }

    iter_recs = None
    if full_suite:
        # Oracle-Gold 상한 (s4_eval_scoring.extract_gold_chain 경유 -> 추론 함수에 오라클 키 직접 노출 0건)
        gold_pools = [EV.extract_gold_chain(q) for q in qs_hold]
        og_recs = _run_batched_pass(f"{tag}_oracle_gold", qs_hold, paras, gold_pools, ntok_arr, adapter, f"{E.RAW_DIR}/t3_{tag}_oracle_gold.jsonl", batch_size=8, resume=resume)
        cond_summaries["oracle_gold"] = EV.aggregate_scored_records(og_recs, mem_map=mem_map)
        cond_summaries["p3_gen"] = EV.aggregate_scored_records(p3_ck.ordered_records(), mem_map=mem_map)

        # RECOMP-2K, IRCoT-2K, Iter-RetGen-2K (bs=8 라운드 동기 배치)
        for cname, batch_make in (
            ("recomp_2k", lambda inps, p1s, t30s: T1.run_recomp_extractive_batch(
                inps, paras, t30s, adapter, sent_sc, W=2048, zone="G", max_new_tokens=ZONE_G_MNT, batch_size=8, max_tokens_batch=20000
            )),
            ("ircot_2k", lambda inps, p1s, t30s: T1.run_ircot_batch(
                inps, paras, ntok_arr, p1s, adapter, txt_ret, regime="2k", W=2048, R_max=4, k_step=3, zone="G", max_new_tokens=ZONE_G_MNT, batch_size=8, max_tokens_batch=20000
            )),
            ("iter_retgen_2k", lambda inps, p1s, t30s: T1.run_iter_retgen_batch(
                inps, paras, ntok_arr, p1s, adapter, txt_ret, regime="2k", W=2048, R_max=4, k_step=3, zone="G", max_new_tokens=ZONE_G_MNT, batch_size=8, max_tokens_batch=20000
            )),
        ):
            out_c = f"{E.RAW_DIR}/t3_{tag}_{cname}.jsonl"
            if not resume and os.path.exists(out_c):
                os.remove(out_c)
            ck = EV.ChunkCheckpointer(out_c, [str(q["qid"]) for q in qs_hold], chunk_size=CHUNK_SIZE)
            pd = ck.pending_indices()
            for s0 in range(0, len(pd), CHUNK_SIZE):
                idxs = pd[s0 : s0 + CHUNK_SIZE]
                inps = [E.to_inference_input(qs_hold[qi]) for qi in idxs]
                p1s = [pools_2k[qi] for qi in idxs]
                t30s = [list(dict.fromkeys(list(p1) + retriever.topk_initial_pool(inp.question, k=30)))[:30] for inp, p1 in zip(inps, p1s)] if cname == "recomp_2k" else []
                preds = batch_make(inps, p1s, t30s)
                ck.save_chunk([EV.score_prediction_row(pred, qs_hold[qi]) for pred, qi in zip(preds, idxs)])
            recs_c = ck.ordered_records()
            cond_summaries[cname] = EV.aggregate_scored_records(recs_c, mem_map=mem_map)
            if cname == "iter_retgen_2k":
                iter_recs = recs_c

        # [R-3] Zero-Shot P4_SINGLE4B (Qwen3-4B MuSiQue 어댑터 무재학습 전이, 0% 외부 MiniLM)
        if backbone_key == "qwen3_4b":
            zs_recs, zs_summ = _run_zero_shot_p4_single4b(dataset, adapter, qs_hold, paras, ntok_arr, mem_map, resume=resume)
            cond_summaries["zero_shot_p4_single4b"] = zs_summ

    # [R-5b] CR1 + Wilcoxon + Holm-4 확증 검정 (Answer F1 및 Joint F1 공동 산출)
    comps_all = [str(q["comp"]) for q in qs_hold]
    comps_120 = [str(q["comp"]) for q in qs_120]
    p4_by_q = {str(r["qid"]): r for r in p4_recs}
    pair_f1 = {
        "p4gen_vs_2k": ST.paired_significance_report([r["f1"] for r in p4_recs], [r["f1"] for r in c0_recs], comps_all),
        "p4gen_vs_32k_n120": ST.paired_significance_report([p4_by_q[q]["f1"] for q in q120_qids], [r["f1"] for r in c32_recs], comps_120),
        "p4gen_vs_ircot_native": ST.paired_significance_report([r["f1"] for r in p4_recs], [r["f1"] for r in ircot_nat_recs], comps_all),
    }
    pair_joint_f1 = {
        "p4gen_vs_2k": ST.paired_significance_report([r["joint_f1"] for r in p4_recs], [r["joint_f1"] for r in c0_recs], comps_all),
        "p4gen_vs_32k_n120": ST.paired_significance_report([p4_by_q[q]["joint_f1"] for q in q120_qids], [r["joint_f1"] for r in c32_recs], comps_120),
        "p4gen_vs_ircot_native": ST.paired_significance_report([r["joint_f1"] for r in p4_recs], [r["joint_f1"] for r in ircot_nat_recs], comps_all),
    }
    if iter_recs is not None:
        pair_f1["p4gen_vs_iter_retgen_2k"] = ST.paired_significance_report([r["f1"] for r in p4_recs], [r["f1"] for r in iter_recs], comps_all)
        pair_joint_f1["p4gen_vs_iter_retgen_2k"] = ST.paired_significance_report([r["joint_f1"] for r in p4_recs], [r["joint_f1"] for r in iter_recs], comps_all)
    holm_f1 = ST.holm_family_compare(pair_f1, p_key="cr1_t", alpha=0.05)
    holm_jf1 = ST.holm_family_compare(pair_joint_f1, p_key="cr1_t", alpha=0.05)

    return {
        "dataset": dataset,
        "backbone": backbone_key,
        "n_holdout": len(qs_hold),
        "n_32k_nested": len(qs_120),
        "conditions": cond_summaries,
        "pair_reports_f1": pair_f1,
        "holm_fwer": holm_f1,
        "pair_reports_joint_f1": pair_joint_f1,
        "holm_joint_f1": holm_jf1,
    }


def _assert_valid_t3_lock_for_holdout(locked_cfg_path: str) -> Dict[str, Any]:
    """[R-5b] blind_holdout 개봉 직전 정식 tune_n >= 100 및 go == True 검증."""
    if not os.path.exists(locked_cfg_path):
        raise PermissionError(f"G1 금고 잠금: 잠금 파일 없음 ({locked_cfg_path})")
    cfg = E.jload(locked_cfg_path)
    if cfg.get("go") is not True or int(cfg.get("tune_n", 0)) < 100:
        raise PermissionError(
            f"G1 금고 잠금(R-5b): 정식 tune_dev(n>=100) 게이트 미충족 (go={cfg.get('go')!r}, tune_n={cfg.get('tune_n')!r})"
        )
    return cfg


def run_dry_run_cpu() -> None:
    """GPU 0초 CPU 드라이런: G1 금고 잠금(smoke 비오염 포함), Exp 3 체크포인트 경로, tune_dev 2종 아카이브 검증."""
    # R-1/R-3 Exp 3 봉인 체크포인트 실존 확인
    le3 = E.jload(E.resolve_archive_path(E.S3P4_WORK + "/tune/locked_exp3_config.json", must_exist=True))
    _ = E.resolve_archive_path(str(le3["ckpt_path"]), must_exist=True)

    for ds in ("2wiki", "hotpot"):
        qs_dev, paras = EV.load_track3_archive_and_split(ds, "tune_dev")
        assert len(qs_dev) == 100 and len(paras) >= 8000
        # G1 금고가 잠금 설정 없이 blind_holdout 접근 시 PermissionError 발생하는지 검증
        blocked = False
        try:
            EV.load_track3_archive_and_split(ds, "blind_holdout", locked_cfg_path=E.TUNE_DIR + "/nonexistent_lock.json")
        except PermissionError:
            blocked = True
        assert blocked, f"G1 금고 차단 실패 ({ds})"
    print("TRACK3_DRY_RUN_OK (2wiki & hotpot tune_dev + Exp3 ckpt verified, G1 vault locked, 0 GPU)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", choices=("tune", "final", "latency", "all"), default="all")
    ap.add_argument("--datasets", default="2wiki,hotpot")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run_cpu()
        return

    assert "+cu" in torch.__version__, f"CUDA PyTorch 필요: {torch.__version__}"
    E.set_offline(True)
    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]

    if args.smoke:
        # [R-5b] --smoke 는 별도 smoke_track3.json 에만 기록 (LOCKED_T3_PATH 절대 덮어쓰기 금지!)
        rep = run_tune_gate(
            datasets=ds_list[:1], n_gate=8, out_cfg_path=SMOKE_T3_PATH, resume=False, check_p4_batched=True
        )
        if not rep.get("go", False):
            raise RuntimeError(f"Track3 smoke gate failed: {rep}")
        E.log(f"TRACK3_SMOKE_OK: {rep} (after_smi={E.gpu_memory_used_mib()} MiB)", "track3")
        return

    if args.stage in ("tune", "all"):
        run_tune_gate(datasets=ds_list, n_gate=100, out_cfg_path=LOCKED_T3_PATH)

    if args.stage in ("final", "all"):
        _assert_valid_t3_lock_for_holdout(LOCKED_T3_PATH)
        summary = {"track": "Track 3 (2Wiki-1M & HotpotQA-1M, Zone G, Frozen all-MiniLM-L6-v2)", "seed": E.SEED, "cells": {}}
        # G1 단회 개봉 금고: 데이터셋당 딱 1회만 blind_holdout 로드 후 메모리에 보관하여 전 백본 공유
        opened_holdout = {}
        for ds in ds_list:
            opened_holdout[ds] = EV.load_track3_archive_and_split(ds, "blind_holdout", locked_cfg_path=LOCKED_T3_PATH)

        # 1) Qwen3-4B on 2wiki & hotpot
        ad_qwen = BA.BackboneAdapter("qwen3_4b", device="cuda", load_model=True)
        try:
            for ds in ds_list:
                qs_h, paras = opened_holdout[ds]
                ret = EV.DenseMiniLMRetriever(FROZEN_MINILM_DIR, paras, ckpt_path=None, device="cuda", local_files_only=True)
                try:
                    summary["cells"][f"{ds}_qwen3_4b"] = run_dataset_cell(
                        ds, "qwen3_4b", ad_qwen, ret, qs_h, paras, full_suite=True, resume=args.resume
                    )
                finally:
                    ret.close()
        finally:
            ad_qwen.close()

        # 2) Model x Dataset 교차셀: Phi-4-mini-3.8B on 2WikiMultiHopQA-1M
        if "2wiki" in opened_holdout:
            qs_2w, paras_2w = opened_holdout["2wiki"]
            ad_phi4 = BA.BackboneAdapter("phi4_mini", device="cuda", load_model=True)
            ret_2w = EV.DenseMiniLMRetriever(FROZEN_MINILM_DIR, paras_2w, ckpt_path=None, device="cuda", local_files_only=True)
            try:
                summary["cells"]["2wiki_phi4_mini"] = run_dataset_cell(
                    "2wiki", "phi4_mini", ad_phi4, ret_2w, qs_2w, paras_2w, full_suite=False, resume=args.resume
                )
            finally:
                ret_2w.close()
                ad_phi4.close()

        summary["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        E.jdump(summary, SUMMARY_T3_PATH)
        E.log(f"[Track3 final 완료] -> {SUMMARY_T3_PATH} (after_smi={E.gpu_memory_used_mib()} MiB)", "track3")


if __name__ == "__main__":
    main()
