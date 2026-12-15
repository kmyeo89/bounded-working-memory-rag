"""Sprint 3 Phase 3 (verify_re_retrieve_s3_p3) 통합 실행기 (SPRINT3_P3_SPEC.ko.md).

단계:
  --stage tune    : probe_dev (n=300, allow_holdout=False) 전용 Stage A 감사 + 6종 재회수 격자 + 2종 채택 정책 잠금
  --stage final   : holdout_eval (n=600) 단 1회 평가 (C0 재사용·비트 단언, C2 W=4096, C1 자기검산, P3 앵커·재회수)
                    + 53성분 군집 부트스트랩 10,000회 + 보존/구제 행렬 + H3-3a/b/c 플래그 (p3_final_done.json 잠금)
  --stage latency : N_30 (hops 10/10/10) bs=1 단건 end-to-end 지연 및 peak_allocated_mib 계측
  --stage all     : tune -> final -> latency 순차 실행

S1/S2/S3P1/S3P2 기존 파일은 읽기 전용으로만 참조한다.
"""
import argparse
import gc
import os
import sys
import time

P3_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if P3_CODE_DIR not in sys.path:
    sys.path.insert(0, P3_CODE_DIR)
if sys.path[0] != P3_CODE_DIR:
    sys.path.remove(P3_CODE_DIR)
    sys.path.insert(0, P3_CODE_DIR)

import numpy as np
import torch

import env_setup as E
import s3p2_data as D2
import s3p2_lora_qwen as Q2
import s3p2_qa_metrics as M2
if sys.path[0] != P3_CODE_DIR:
    if P3_CODE_DIR in sys.path:
        sys.path.remove(P3_CODE_DIR)
    sys.path.insert(0, P3_CODE_DIR)
import s3p3_prompts_metrics as PM
import s3p3_retrieval as R3
from metrics.answer import normalize_answer

assert "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), \
    "PYTORCH_CUDA_ALLOC_CONF 에 expandable_segments 가 남아 있음"

MAX_NEW_TOKENS = 256
WM_BUDGET_P1 = 2048
WM_BUDGET_C2 = 4096
MAX_CITED_TOKENS = 1200
MAX_ANCHOR_TOKENS = 900
MAX_KEEP_TOKENS = 1100

TUNE_K_KEEPS = (0, 3, 4)
TUNE_MODES = ("single_hybrid", "beam2_hybrid")
TUNE_ALPHAS = (0.0, 0.3, 0.6)
ACCEPT_POLICIES = ("direct", "verified_upgrade")


def _reset_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cleanup_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _read_vram():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        torch.cuda.max_memory_allocated() / (2 ** 20),
        torch.cuda.max_memory_reserved() / (2 ** 20),
    )


def _load_jsonl_if_complete(path, expected_qids):
    if not path or not os.path.exists(path):
        return None
    try:
        recs = E.load_jsonl(path)
    except Exception:
        return None
    if len(recs) != len(expected_qids):
        return None
    if {r.get("qid") for r in recs} != set(expected_qids):
        return None
    return recs


# ------------------------------ MiniLM 1M 회수 (wm2k, wm4k, q0_sim) ------------------------------
def compute_minilm_1m_retrieval(ctx, ml, Demb, tau, qsel, cache_path=None, allow_rerun=False):
    """P2 잠금 MiniLM-MDR-16K 로 1M fixed_k4 빔 및 W=2048 / W=4096 작업기억 풀 산출.

    s3p2_runner.py 와 정확히 동일한 호출 순서(q0_cosine -> beam_search_fixed_k4 -> pack_unified_wm)를 유지한다.
    """
    qsel = [int(qi) for qi in qsel]
    expected_qids = [ctx.qs[qi]["qid"] for qi in qsel]
    scorer = Q2.MiniLM16KScorer(ml, Demb, tau, ctx)
    scorer.cache.clear()

    if (not allow_rerun) and cache_path and os.path.exists(cache_path):
        try:
            d = E.jload(cache_path)
            if d.get("qids") == expected_qids and d.get("ds") == ctx.ds:
                # q0_sim 은 빠르므로(~0.3s) 메모리 캐시용 재계산, wm2k/wm4k/chains 는 디스크 복원
                q0_mat = scorer.q0_cosine(qsel)
                q0_by_qi = {qi: np.asarray(q0_mat[r], dtype=np.float32) for r, qi in enumerate(qsel)}
                return {
                    "wm2k": {int(k): (v[0], int(v[1])) for k, v in d["wm2k"].items()},
                    "wm4k": {int(k): (v[0], int(v[1])) for k, v in d["wm4k"].items()},
                    "q0_by_qi": q0_by_qi,
                    "ret_sec_per_q": float(d["ret_sec_per_q"]),
                    "scorer": scorer,
                    "from_cache": True,
                }
        except Exception:
            pass

    t0 = time.time()
    q0_mat = scorer.q0_cosine(qsel)
    q0_by_qi = {qi: np.asarray(q0_mat[r], dtype=np.float32) for r, qi in enumerate(qsel)}
    chains = M2.beam_search_fixed_k4(ctx, scorer, "1m", B=4, K_hops=4, qsel=qsel)
    ret_sec_per_q = (time.time() - t0) / max(1, len(qsel))

    wm2k, wm4k = {}, {}
    for qi in qsel:
        wm2k[qi] = D2.pack_unified_wm(ctx, qi, chains[qi], q0_by_qi[qi], WM_BUDGET_P1, scale="1m")
        wm4k[qi] = D2.pack_unified_wm(ctx, qi, chains[qi], q0_by_qi[qi], WM_BUDGET_C2, scale="1m")

    if cache_path:
        E.jdump({
            "ds": ctx.ds,
            "qids": expected_qids,
            "ret_sec_per_q": float(ret_sec_per_q),
            "wm2k": {str(qi): [wm2k[qi][0], int(wm2k[qi][1])] for qi in qsel},
            "wm4k": {str(qi): [wm4k[qi][0], int(wm4k[qi][1])] for qi in qsel},
        }, cache_path)
    return {
        "wm2k": wm2k,
        "wm4k": wm4k,
        "q0_by_qi": q0_by_qi,
        "ret_sec_per_q": float(ret_sec_per_q),
        "scorer": scorer,
        "from_cache": False,
    }


# ------------------------------ 단일 독해 패스 (C0_probe / C2 W=4096) ------------------------------
def run_single_qa_pass(qwen, ctx, qsel, pools_by_qi, ret_sec_per_q, cond_name, budget,
                       max_bs=8, max_tokens_batch=12000, chunk_size=64,
                       raw_path=None, allow_rerun=False, mem_map=None):
    qsel = [int(qi) for qi in qsel]
    expected_qids = [ctx.qs[qi]["qid"] for qi in qsel]
    if not allow_rerun:
        cached = _load_jsonl_if_complete(raw_path, expected_qids)
        if cached is not None:
            summ = M2.score_and_aggregate(
                cached, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
                extra={"cond": cond_name, "budget": int(budget), "reused_from_disk": True},
            )
            E.log("[QA reuse] %s (n=%d) F1=%.2f%% EM=%.2f%%" % (
                cond_name, len(cached), summ["overall"]["ans_f1"], summ["overall"]["ans_em"]), "p3")
            return cached, summ

    _reset_vram()
    t0 = time.time()
    prompts, prefills, pid_maps, pool_info = [], [], [], []
    for qi in qsel:
        pool_idxs, pas_toks = pools_by_qi[qi]
        blocks, pid2pool = M2.blocks_from_pool(ctx.paras, pool_idxs)
        pr, pf = M2.build_final_prompt(ctx.qs[qi]["question"], blocks)
        prompts.append(pr)
        prefills.append(pf)
        pid_maps.append(pid2pool)
        pool_info.append((pool_idxs, int(pas_toks)))

    outs, ptoks, secs = qwen.generate(
        prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=max_bs,
        max_tokens_batch=max_tokens_batch, chunk_size=chunk_size, use_lora=False,
    )
    recs = []
    for k, qi in enumerate(qsel):
        q = ctx.qs[qi]
        pf, out = prefills[k], outs[k]
        ans_l, parsed_l = M2.extract_lenient_a(pf, out)
        ans_s, cites, _facts, parsed_s = M2.parse_final_output(pf, out)
        pool_idxs, pas_toks = pool_info[k]
        recs.append(M2.score_qa_record(
            q, ans_l, ans_s, cites, pid_maps[k], pool_idxs, parsed_s or parsed_l,
            ptoks[k], secs[k], budget, pas_toks, ret_sec_per_q, cond_name,
        ))
    alloc, res = _read_vram()
    _cleanup_vram()
    if raw_path:
        E.write_jsonl(recs, raw_path)
    summ = M2.score_and_aggregate(
        recs, mem_map=mem_map, peak_alloc_mib=alloc, peak_res_mib=res,
        extra={"cond": cond_name, "budget": int(budget), "wall_seconds": time.time() - t0, "reused_from_disk": False},
    )
    E.log("[QA] %s n=%d F1=%.2f%% EM=%.2f%% json=%.1f%% alloc=%.1fMiB (%.1fs)" % (
        cond_name, len(recs), summ["overall"]["ans_f1"], summ["overall"]["ans_em"],
        summ["overall"]["json_ok"], alloc, time.time() - t0), "p3")
    return recs, summ


# ------------------------------ Stage A 감사 ------------------------------
def run_stage_a_audit(qwen, ctx, qsel, c0_by_qid, wm2k_by_qi, raw_path=None, allow_rerun=False,
                      max_bs=8, max_tokens_batch=12000, chunk_size=64):
    """1차 인용 문단(P_cited, <=1200 토큰)만으로 중간 지식조각 연쇄 정합성 감사 실행."""
    qsel = [int(qi) for qi in qsel]
    expected_qids = [ctx.qs[qi]["qid"] for qi in qsel]
    if not allow_rerun:
        cached = _load_jsonl_if_complete(raw_path, expected_qids)
        if cached is not None:
            by_qi = {int(r["qi"]): r for r in cached}
            if set(by_qi.keys()) == set(qsel):
                E.log("[Audit reuse] n=%d json_ok=%.1f%% triggered=%.1f%%" % (
                    len(cached),
                    100.0 * np.mean([r["json_ok"] for r in cached]),
                    100.0 * np.mean([r["triggered"] for r in cached]),
                ), "p3")
                return cached, by_qi, {"reused_from_disk": True, "peak_allocated_mib": None, "peak_reserved_mib": None}

    _reset_vram()
    t0 = time.time()
    prompts, prefills, meta = [], [], []
    for qi in qsel:
        q = ctx.qs[qi]
        c0_r = c0_by_qid[q["qid"]]
        pool_p1, _ = wm2k_by_qi[qi]
        _, pid2pool_p1 = M2.blocks_from_pool(ctx.paras, pool_p1)
        cited_blocks, audit_pid2pool, cited_pool_idxs = PM.build_audit_cited_blocks(
            ctx.paras, pool_p1, c0_r.get("citations", []),
            max_cited_tokens=MAX_CITED_TOKENS, pid2pool_p1=pid2pool_p1,
        )
        pr, pf = PM.build_audit_prompt(q["question"], cited_blocks, c0_r["answer_pred"])
        prompts.append(pr)
        prefills.append(pf)
        meta.append((qi, audit_pid2pool, cited_pool_idxs, c0_r["answer_pred"]))

    outs, ptoks, secs = qwen.generate(
        prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=max_bs,
        max_tokens_batch=max_tokens_batch, chunk_size=chunk_size, use_lora=False,
    )
    recs = []
    by_qi = {}
    for k, (qi, audit_pid2pool, cited_pool_idxs, ans_p1) in enumerate(meta):
        q = ctx.qs[qi]
        aud = PM.parse_audit_output(prefills[k], outs[k], audit_pid2pool, ans_p1, cited_pool_idxs, q["question"])
        trig = PM.is_trigger_needed(aud, ans_p1)
        rec = {
            "qid": q["qid"],
            "qi": int(qi),
            "hop": int(q["hop"]),
            "cited_pool_idxs": [int(x) for x in cited_pool_idxs],
            "audit_prompt_tokens": int(ptoks[k]),
            "audit_seconds": float(secs[k]),
            "triggered": bool(trig),
            **aud,
        }
        recs.append(rec)
        by_qi[qi] = rec

    alloc, res = _read_vram()
    _cleanup_vram()
    if raw_path:
        E.write_jsonl(recs, raw_path)
    stats = {
        "n": len(recs),
        "stage_a_json_ok_pct": float(np.mean([r["json_ok"] for r in recs])) * 100.0,
        "trigger_rate_pct": float(np.mean([r["triggered"] for r in recs])) * 100.0,
        "triggered_by_hop": {
            str(h): float(np.mean([r["triggered"] for r in recs if r["hop"] == h])) * 100.0
            for h in (2, 3, 4) if any(r["hop"] == h for r in recs)
        },
        "mean_audit_prompt_tokens": float(np.mean([r["audit_prompt_tokens"] for r in recs])),
        "wall_seconds": time.time() - t0,
        "peak_allocated_mib": alloc,
        "peak_reserved_mib": res,
        "reused_from_disk": False,
    }
    E.log("[Audit] n=%d json_ok=%.1f%% triggered=%.1f%% mean_tok=%.0f alloc=%.1fMiB (%.1fs)" % (
        len(recs), stats["stage_a_json_ok_pct"], stats["trigger_rate_pct"],
        stats["mean_audit_prompt_tokens"], alloc, time.time() - t0), "p3")
    return recs, by_qi, stats


# ------------------------------ Pass-2 채택 정책 및 최종 레코드 조합 ------------------------------
def _assemble_p3_records(qwen, ctx, qsel, c0_by_qid, wm2k_by_qi, audit_p1_by_qi,
                         pass2_cand_by_qi, policy, extra_prefix_by_qi, cond_name,
                         ret_sec_per_q, max_bs=8, max_tokens_batch=12000, chunk_size=64):
    """Stage B 보존 게이트 + Stage C 채택 정책(direct | verified_upgrade)으로 전 문항 최종 레코드 조합.

    pass2_cand_by_qi[qi] (트리거 문항만 존재):
      dict(pool_p2, passage_tokens_p2, pid2pool_p2, ans_p2, ans_p2_strict, cites_p2, json_ok_p2,
           pass2_prompt_tokens, pass2_seconds, reret_seconds)
    """
    qsel = [int(qi) for qi in qsel]
    # verified_upgrade 시 2차 Stage A 감사가 필요한 문항 선별
    need_aud2 = []
    if policy == "verified_upgrade":
        for qi in qsel:
            if qi not in pass2_cand_by_qi:
                continue
            q = ctx.qs[qi]
            c0_r = c0_by_qid[q["qid"]]
            p2 = pass2_cand_by_qi[qi]
            a1 = str(c0_r["answer_pred"]).strip()
            a2 = str(p2["ans_p2"]).strip()
            a1_bad = a1.lower() in ("", "unknown")
            a2_bad = a2.lower() in ("", "unknown")
            if (not a1_bad) and (not a2_bad) and (normalize_answer(a2) != normalize_answer(a1)):
                need_aud2.append(qi)

    aud2_by_qi = {}
    aud2_alloc, aud2_res = 0.0, 0.0
    if need_aud2:
        _reset_vram()
        prompts, prefills, meta = [], [], []
        for qi in need_aud2:
            q = ctx.qs[qi]
            p2 = pass2_cand_by_qi[qi]
            extra_pref = extra_prefix_by_qi.get(qi, [])
            c_blocks, a_pid2pool, c_pool_idxs = PM.build_audit_cited_blocks(
                ctx.paras, p2["pool_p2"], p2["cites_p2"],
                max_cited_tokens=MAX_CITED_TOKENS, pid2pool_p1=p2["pid2pool_p2"],
                extra_prefix_pool_idxs=extra_pref,
            )
            pr, pf = PM.build_audit_prompt(q["question"], c_blocks, p2["ans_p2"])
            prompts.append(pr)
            prefills.append(pf)
            meta.append((qi, a_pid2pool, c_pool_idxs, p2["ans_p2"]))
        outs, ptoks, secs = qwen.generate(
            prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=max_bs,
            max_tokens_batch=max_tokens_batch, chunk_size=chunk_size, use_lora=False,
        )
        for k, (qi, a_pid2pool, c_pool_idxs, ans_p2) in enumerate(meta):
            aud2 = PM.parse_audit_output(prefills[k], outs[k], a_pid2pool, ans_p2, c_pool_idxs, ctx.qs[qi]["question"])
            aud2["audit2_prompt_tokens"] = int(ptoks[k])
            aud2["audit2_seconds"] = float(secs[k])
            aud2_by_qi[qi] = aud2
        aud2_alloc, aud2_res = _read_vram()
        _cleanup_vram()

    recs = []
    for qi in qsel:
        q = ctx.qs[qi]
        c0_r = c0_by_qid[q["qid"]]
        pool_p1, pas_tok_p1 = wm2k_by_qi[qi]
        _, pid2pool_p1 = M2.blocks_from_pool(ctx.paras, pool_p1)
        aud1 = audit_p1_by_qi[qi]
        triggered = bool(aud1["triggered"])

        a1 = str(c0_r["answer_pred"]).strip()
        a1_s = str(c0_r.get("answer_strict", a1)).strip()
        cites_p1 = list(c0_r.get("citations", []))
        p1_ptok = int(c0_r.get("active_prompt_tokens", c0_r.get("final_prompt_tokens", 0)))
        r1_sec = float(c0_r.get("reader_seconds", 0.0))
        ret1_sec = float(c0_r.get("retrieval_seconds", ret_sec_per_q))
        aud1_ptok = int(aud1["audit_prompt_tokens"])
        aud1_sec = float(aud1["audit_seconds"])

        if (not triggered) or (qi not in pass2_cand_by_qi):
            rec = PM.score_p3_record(
                q=q, ans_final=a1, ans_strict=a1_s, cites_final=cites_p1,
                pid2pool_final=pid2pool_p1, pool_final=pool_p1, pool_p1=pool_p1, pool_p2=None,
                parsed_ok=bool(c0_r.get("json_ok", True)),
                pass1_prompt_tokens=p1_ptok, audit_prompt_tokens=aud1_ptok, pass2_prompt_tokens=0,
                passage_tokens_final=int(pas_tok_p1), triggered=False, adopted_pass2=False,
                cond_name=cond_name, retrieval_seconds=ret1_sec, audit_seconds=aud1_sec,
                pass2_seconds=0.0, reader1_seconds=r1_sec, budget=WM_BUDGET_P1,
            )
            rec["audit2_prompt_tokens"] = 0
            rec["audit2_seconds"] = 0.0
            rec["reret_seconds"] = 0.0
            recs.append(rec)
            continue

        p2 = pass2_cand_by_qi[qi]
        a2 = str(p2["ans_p2"]).strip()
        a2_s = str(p2["ans_p2_strict"]).strip()
        a1_bad = a1.lower() in ("", "unknown")
        a2_bad = a2.lower() in ("", "unknown")

        aud2 = aud2_by_qi.get(qi)
        aud2_ptok = int(aud2["audit2_prompt_tokens"]) if aud2 else 0
        aud2_sec = float(aud2["audit2_seconds"]) if aud2 else 0.0

        if policy == "direct":
            adopt = (not a2_bad)
        elif policy == "verified_upgrade":
            if a1_bad:
                adopt = (not a2_bad)
            elif a2_bad or (normalize_answer(a2) == normalize_answer(a1)):
                adopt = False
            else:
                assert aud2 is not None
                adopt = bool(aud2["chain_closed"]) or (
                    len(aud2["verified_pool_idxs"]) > len(aud1["verified_pool_idxs"])
                )
        else:
            raise ValueError("알 수 없는 accept_policy: " + str(policy))

        if adopt:
            ans_f, ans_fs, cites_f = a2, a2_s, p2["cites_p2"]
            pid2pool_f, pool_f, pas_tok_f = p2["pid2pool_p2"], p2["pool_p2"], int(p2["passage_tokens_p2"])
            ok_f = bool(p2["json_ok_p2"])
        else:
            ans_f, ans_fs, cites_f = a1, a1_s, cites_p1
            pid2pool_f, pool_f, pas_tok_f = pid2pool_p1, pool_p1, int(pas_tok_p1)
            ok_f = bool(c0_r.get("json_ok", True))

        reret_sec = float(p2.get("reret_seconds", 0.0))
        rec = PM.score_p3_record(
            q=q, ans_final=ans_f, ans_strict=ans_fs, cites_final=cites_f,
            pid2pool_final=pid2pool_f, pool_final=pool_f, pool_p1=pool_p1, pool_p2=p2["pool_p2"],
            parsed_ok=ok_f,
            pass1_prompt_tokens=p1_ptok, audit_prompt_tokens=aud1_ptok,
            pass2_prompt_tokens=int(p2["pass2_prompt_tokens"]),
            passage_tokens_final=pas_tok_f, triggered=True, adopted_pass2=bool(adopt),
            cond_name=cond_name, retrieval_seconds=ret1_sec + reret_sec,
            audit_seconds=aud1_sec + aud2_sec, pass2_seconds=float(p2["pass2_seconds"]),
            reader1_seconds=r1_sec, budget=WM_BUDGET_P1,
        )
        # 2차 감사 호출이 있었다면 누적 토큰/FLOPs/피크 토큰에도 정확 반영
        if aud2_ptok > 0:
            rec["peak_active_prompt_tokens"] = max(int(rec["peak_active_prompt_tokens"]), aud2_ptok)
            rec["active_prompt_tokens"] = rec["peak_active_prompt_tokens"]
            rec["peak_theoretical_kv_mib"] = M2.kv_mib_from_tokens(rec["peak_active_prompt_tokens"])
            rec["theoretical_kv_mib"] = rec["peak_theoretical_kv_mib"]
            rec["cumulative_active_prompt_tokens"] = int(rec["cumulative_active_prompt_tokens"]) + aud2_ptok
            rec["cumulative_attn_flops_proxy"] = int(rec["cumulative_attn_flops_proxy"]) + aud2_ptok * aud2_ptok
            rec["attn_flops_proxy"] = rec["cumulative_attn_flops_proxy"]
        rec["audit2_prompt_tokens"] = aud2_ptok
        rec["audit2_seconds"] = aud2_sec
        rec["audit2_chain_closed"] = bool(aud2["chain_closed"]) if aud2 else None
        rec["reret_seconds"] = reret_sec
        recs.append(rec)

    return recs, aud2_alloc, aud2_res, len(need_aud2)


def _run_pass2_generation(qwen, ctx, triggered_qis, pools_p2_by_qi, prompt_fn,
                          max_bs=8, max_tokens_batch=12000, chunk_size=64, reret_sec_by_qi=None):
    """트리거 문항에 대해 Pass-2 독해(P3 또는 C1) 생성 및 원후보 딕셔너리 반환."""
    if not triggered_qis:
        return {}, 0.0, 0.0
    _reset_vram()
    prompts, prefills, meta = [], [], []
    for qi in triggered_qis:
        pool_p2, pas_tok2 = pools_p2_by_qi[qi]
        blocks2, pid2pool2 = M2.blocks_from_pool(ctx.paras, pool_p2)
        pr, pf = prompt_fn(qi, blocks2)
        prompts.append(pr)
        prefills.append(pf)
        meta.append((qi, pool_p2, int(pas_tok2), pid2pool2))

    outs, ptoks, secs = qwen.generate(
        prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=max_bs,
        max_tokens_batch=max_tokens_batch, chunk_size=chunk_size, use_lora=False,
    )
    cand = {}
    for k, (qi, pool_p2, pas_tok2, pid2pool2) in enumerate(meta):
        pf, out = prefills[k], outs[k]
        ans_l, ok_l = M2.extract_lenient_a(pf, out)
        ans_s, cites, _facts, ok_s = M2.parse_final_output(pf, out)
        cand[qi] = {
            "pool_p2": [int(x) for x in pool_p2],
            "passage_tokens_p2": pas_tok2,
            "pid2pool_p2": pid2pool2,
            "ans_p2": ans_l,
            "ans_p2_strict": ans_s,
            "cites_p2": list(cites),
            "json_ok_p2": bool(ok_s or ok_l),
            "pass2_prompt_tokens": int(ptoks[k]),
            "pass2_seconds": float(secs[k]),
            "reret_seconds": float((reret_sec_by_qi or {}).get(qi, 0.0)),
        }
    alloc, res = _read_vram()
    _cleanup_vram()
    return cand, alloc, res


def _extra_p3_stats(recs):
    if not recs:
        return {}
    s34 = [r for r in recs if r["hop"] in (3, 4)]
    return {
        "trigger_rate_pct": float(np.mean([r.get("triggered", False) for r in recs])) * 100.0,
        "adopted_pass2_rate_pct": float(np.mean([r.get("adopted_pass2", False) for r in recs])) * 100.0,
        "pass2_awm_comp_all": float(np.mean([r.get("pass2_awm_complete", r["active_wm_complete"]) for r in recs])) * 100.0,
        "pass2_awm_rec_all": float(np.mean([r.get("pass2_awm_rec", r["active_wm_sup_rec"]) for r in recs])) * 100.0,
        "pass2_awm_comp_34h": float(np.mean([r.get("pass2_awm_complete", r["active_wm_complete"]) for r in s34])) * 100.0 if s34 else 0.0,
        "pass2_awm_rec_34h": float(np.mean([r.get("pass2_awm_rec", r["active_wm_sup_rec"]) for r in s34])) * 100.0 if s34 else 0.0,
        "opened_comp_all": float(np.mean([r["opened_complete"] for r in recs])) * 100.0,
        "opened_comp_34h": float(np.mean([r["opened_complete"] for r in s34])) * 100.0 if s34 else 0.0,
        "mean_peak_active_prompt_tokens": float(np.mean([r.get("peak_active_prompt_tokens", r["active_prompt_tokens"]) for r in recs])),
        "mean_cumulative_active_prompt_tokens": float(np.mean([r.get("cumulative_active_prompt_tokens", r["active_prompt_tokens"]) for r in recs])),
        "mean_cumulative_attn_flops_proxy": float(np.mean([r.get("cumulative_attn_flops_proxy", r["attn_flops_proxy"]) for r in recs])),
    }


def _eval_reret_grid_metrics(ctx, qsel, wm2k_by_qi, pools_p2_by_qi):
    """6종 재회수 격자 평가: 2차 W=2048 AWM-Comp/Rec 및 누적 Opened-Comp 산출."""
    p2_comp, p2_rec, op_comp = {}, {}, {}
    for qi in qsel:
        cp = set(ctx.qs[qi]["chain_pool"])
        p1 = set(wm2k_by_qi[qi][0])
        p2 = set(pools_p2_by_qi[qi][0]) if qi in pools_p2_by_qi else p1
        op = p1 | p2
        p2_comp[qi] = float(cp <= p2)
        p2_rec[qi] = len(cp & p2) / max(1, len(cp))
        op_comp[qi] = float(cp <= op)

    q34 = [qi for qi in qsel if ctx.qs[qi]["hop"] in (3, 4)]
    return {
        "pass2_awm_comp_34h": float(np.mean([p2_comp[qi] for qi in q34])) * 100.0,
        "pass2_awm_comp_all": float(np.mean([p2_comp[qi] for qi in qsel])) * 100.0,
        "pass2_awm_rec_34h": float(np.mean([p2_rec[qi] for qi in q34])) * 100.0,
        "pass2_awm_rec_all": float(np.mean([p2_rec[qi] for qi in qsel])) * 100.0,
        "opened_comp_34h": float(np.mean([op_comp[qi] for qi in q34])) * 100.0,
        "opened_comp_all": float(np.mean([op_comp[qi] for qi in qsel])) * 100.0,
    }


# ------------------------------ Stage: tune (probe_dev n=300) ------------------------------
def stage_tune(args):
    t_all = time.time()
    lock_path = E.TUNE_DIR + "/locked_p3_config.json"
    if (not args.allow_rerun) and os.path.exists(lock_path):
        lk = E.jload(lock_path)
        if "best_k_keep" in lk:
            E.log("[tune reuse] locked_p3_config.json 존재: k_keep=%d mode=%s alpha=%g policy=%s" % (
                int(lk["best_k_keep"]), lk["best_mode"], lk["best_alpha"], lk["best_accept_policy"]), "p3")
            return lk
        E.log("[tune upgrade] 구 locked_p3_config.json 에 best_k_keep 없음 -> 캐시(C0/Stage A) 재사용 후 18종 재탐색", "p3")

    E.log("=== Stage: tune (probe_dev n=300, allow_holdout=False) ===", "p3")
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    all_idx = list(range(ctx_p.nq))

    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_p.paras)
    ret_p = compute_minilm_1m_retrieval(
        ctx_p, ml, Demb, tau, all_idx,
        cache_path=E.RAW_DIR + "/ret_probe_c0.json", allow_rerun=args.allow_rerun,
    )
    wm2k = ret_p["wm2k"]
    q0_by_qi = ret_p["q0_by_qi"]
    scorer = ret_p["scorer"]
    ret_sec_per_q = ret_p["ret_sec_per_q"]

    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    try:
        # 1) C0_probe (W=2048) & Stage A 감사
        c0_recs, c0_summ = run_single_qa_pass(
            qwen, ctx_p, all_idx, wm2k, ret_sec_per_q, "c0_probe_w2048", WM_BUDGET_P1,
            max_bs=8, max_tokens_batch=12000, chunk_size=64,
            raw_path=E.RAW_DIR + "/qa_probe_c0.jsonl", allow_rerun=args.allow_rerun,
        )
        c0_by_qid = {r["qid"]: r for r in c0_recs}
        aud_recs, aud_by_qi, aud_stats = run_stage_a_audit(
            qwen, ctx_p, all_idx, c0_by_qid, wm2k,
            raw_path=E.RAW_DIR + "/audit_probe_p1.jsonl", allow_rerun=args.allow_rerun,
        )
        triggered_qis = [qi for qi in all_idx if aud_by_qi[qi]["triggered"]]
        E.log("[tune] Stage A 진단: json_ok=%.1f%% triggered=%d/%d (%.1f%%)" % (
            100.0 * np.mean([r["json_ok"] for r in aud_recs]),
            len(triggered_qis), len(all_idx), 100.0 * len(triggered_qis) / max(1, len(all_idx))), "p3")

        # 2) 앵커 산출 및 18종 재회수 격자 ({0, 3, 4} x {single_hybrid, beam2_hybrid} x {0.0, 0.3, 0.6})
        anchors_by_qi = {}
        for qi in triggered_qis:
            anc, _ = R3.select_anchor_pool(
                aud_by_qi[qi], aud_by_qi[qi]["cited_pool_idxs"], ctx_p.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
            )
            anchors_by_qi[qi] = anc

        c0_ret_base = _eval_reret_grid_metrics(ctx_p, all_idx, wm2k, {})
        all_tune_ret = []
        pools_by_combo = {}
        reret_sec_by_combo = {}
        for k_keep in TUNE_K_KEEPS:
            for mode in TUNE_MODES:
                for alpha in TUNE_ALPHAS:
                    t_g = time.time()
                    pools_p2 = {}
                    sec_map = {}
                    for qi in triggered_qis:
                        t_q = time.time()
                        p2, u2 = R3.re_retrieve_missing_link(
                            ctx_p, scorer, qi, wm2k[qi][0], anchors_by_qi[qi],
                            aud_by_qi[qi]["missing_query"], q0_by_qi[qi],
                            mode=mode, alpha=alpha, budget=WM_BUDGET_P1,
                            verified_steps=aud_by_qi[qi].get("verified_steps"),
                            k_keep=k_keep, max_keep_tokens=MAX_KEEP_TOKENS,
                        )
                        pools_p2[qi] = (p2, u2)
                        sec_map[qi] = time.time() - t_q
                    m = _eval_reret_grid_metrics(ctx_p, all_idx, wm2k, pools_p2)
                    entry = {
                        "k_keep": int(k_keep), "mode": mode, "alpha": float(alpha), "seconds": time.time() - t_g, **m,
                    }
                    all_tune_ret.append(entry)
                    pools_by_combo[(int(k_keep), mode, alpha)] = pools_p2
                    reret_sec_by_combo[(int(k_keep), mode, alpha)] = sec_map
                    E.log("[tune ret] k=%d %s a=%.1f -> p2_34h=%.2f%% p2_all=%.2f%% p2_rec=%.2f%% op_34h=%.2f%% (%.1fs)" % (
                        k_keep, mode, alpha, m["pass2_awm_comp_34h"], m["pass2_awm_comp_all"],
                        m["pass2_awm_rec_all"], m["opened_comp_34h"], entry["seconds"]), "p3")

        # 1위 선택: pass2_awm_comp_34h -> pass2_awm_comp_all -> pass2_awm_rec_all (동률 시 k_keep=4, beam2_hybrid, 0.3)
        def _ret_rank_key(e):
            pref = 1 if (int(e["k_keep"]) == 4 and e["mode"] == "beam2_hybrid" and abs(e["alpha"] - 0.3) < 1e-9) else 0
            return (round(e["pass2_awm_comp_34h"], 6), round(e["pass2_awm_comp_all"], 6),
                    round(e["pass2_awm_rec_all"], 6), pref)

        best_ret = max(all_tune_ret, key=_ret_rank_key)
        best_k_keep = int(best_ret["k_keep"])
        best_mode, best_alpha = best_ret["mode"], float(best_ret["alpha"])
        E.log("[tune] 1위 재회수 잠금: k_keep=%d mode=%s alpha=%.1f (p2_34h=%.2f%% vs C0 %.2f%%)" % (
            best_k_keep, best_mode, best_alpha, best_ret["pass2_awm_comp_34h"], c0_ret_base["pass2_awm_comp_34h"]), "p3")
        assert best_ret["pass2_awm_comp_34h"] >= c0_ret_base["pass2_awm_comp_34h"] + 3.0, (
            "probe_dev 재계획 게이트 미달: pass2_34h=%.2f%% < C0(%.2f%%) + 3.0%%p"
            % (best_ret["pass2_awm_comp_34h"], c0_ret_base["pass2_awm_comp_34h"])
        )

        # MiniLM 해제 후 Qwen Pass-2 독해
        ml.close()
        del Demb, scorer
        _cleanup_vram()

        # 3) 잠긴 (best_k_keep, best_mode, best_alpha) 로 트리거 문항 Pass-2 독해 -> direct vs verified_upgrade 비교
        best_pools_p2 = pools_by_combo[(best_k_keep, best_mode, best_alpha)]
        best_reret_sec = reret_sec_by_combo[(best_k_keep, best_mode, best_alpha)]

        p2_cand, p2_alloc, p2_res = _run_pass2_generation(
            qwen, ctx_p, triggered_qis, best_pools_p2,
            prompt_fn=lambda qi, blocks: M2.build_final_prompt(ctx_p.qs[qi]["question"], blocks),
            max_bs=8, max_tokens_batch=12000, chunk_size=64, reret_sec_by_qi=best_reret_sec,
        )

        policy_results = {}
        for pol in ACCEPT_POLICIES:
            recs_pol, a2_alloc, a2_res, n_aud2 = _assemble_p3_records(
                qwen, ctx_p, all_idx, c0_by_qid, wm2k, aud_by_qi, p2_cand,
                policy=pol, extra_prefix_by_qi=anchors_by_qi,
                cond_name="p3_probe_" + pol, ret_sec_per_q=ret_sec_per_q,
            )
            summ_pol = M2.score_and_aggregate(
                recs_pol, peak_alloc_mib=max(p2_alloc, a2_alloc), peak_res_mib=max(p2_res, a2_res),
                extra={"policy": pol, "n_audit2_calls": n_aud2, **_extra_p3_stats(recs_pol)},
            )
            pr_mat = PM.compute_preservation_rescue_matrix(recs_pol, c0_recs)
            policy_results[pol] = {
                "overall": summ_pol["overall"],
                "by_hop_34": summ_pol["by_hop"].get("3+4"),
                "n_audit2_calls": n_aud2,
                "preservation_rescue": pr_mat,
                **_extra_p3_stats(recs_pol),
            }
            E.log("[tune policy] %s -> F1=%.2f%% EM=%.2f%% (C0 %.2f%%) pres=%.1f%% resc=%.1f%% aud2=%d" % (
                pol, summ_pol["overall"]["ans_f1"], summ_pol["overall"]["ans_em"],
                c0_summ["overall"]["ans_f1"], pr_mat["preservation_rate"], pr_mat["rescue_rate"], n_aud2), "p3")

        def _pol_key(pol):
            ov = policy_results[pol]["overall"]
            pref = 1 if pol == "verified_upgrade" else 0
            return (round(ov["ans_f1"], 6), round(ov["ans_em"], 6), pref)

        best_policy = max(ACCEPT_POLICIES, key=_pol_key)

        locked = {
            "spec": "SPRINT3_P3_SPEC.ko.md",
            "seed": E.SEED,
            "best_k_keep": int(best_k_keep),
            "best_mode": best_mode,
            "best_alpha": best_alpha,
            "best_accept_policy": best_policy,
            "max_cited_tokens": MAX_CITED_TOKENS,
            "max_anchor_tokens": MAX_ANCHOR_TOKENS,
            "max_keep_tokens": MAX_KEEP_TOKENS,
            "wm_budget_p1": WM_BUDGET_P1,
            "wm_budget_c2": WM_BUDGET_C2,
            "probe_c0_overall": c0_summ["overall"],
            "probe_c0_ret_baseline": c0_ret_base,
            "probe_stage_a_diagnostics": {
                "stage_a_json_ok_pct": float(np.mean([r["json_ok"] for r in aud_recs])) * 100.0,
                "trigger_rate_pct": float(np.mean([r["triggered"] for r in aud_recs])) * 100.0,
                "n_triggered": len(triggered_qis),
                "n_total": len(all_idx),
            },
            "all_tune_ret": all_tune_ret,
            "policy_comparison": policy_results,
            "wall_seconds": time.time() - t_all,
        }
        E.jdump(locked, lock_path)
        E.jdump(locked, E.TUNE_DIR + "/TUNE_P3_RESULT.json")
        E.log("=== tune 완료: k_keep=%d mode=%s alpha=%.1f policy=%s (%.1fs) ===" % (
            best_k_keep, best_mode, best_alpha, best_policy, time.time() - t_all), "p3")
        return locked
    finally:
        qwen.close()
        _cleanup_vram()


# ------------------------------ Stage: final (holdout_eval n=600 단 1회) ------------------------------
def stage_final(args):
    lock_done = E.FINAL_DIR + "/p3_final_done.json"
    if (not args.allow_rerun) and os.path.exists(lock_done):
        E.log("final/p3_final_done.json 잠금 존재 -> 재실행 생략 (--allow_rerun 미지정)", "p3")
        return E.jload(E.FINAL_DIR + "/final_summary.json")

    locked = E.jload(E.TUNE_DIR + "/locked_p3_config.json")
    best_k_keep = int(locked["best_k_keep"])
    max_keep_tok = int(locked.get("max_keep_tokens", MAX_KEEP_TOKENS))
    best_mode = locked["best_mode"]
    best_alpha = float(locked["best_alpha"])
    best_policy = locked["best_accept_policy"]

    t_all = time.time()
    E.log("=== Stage: final (holdout_eval n=600, k_keep=%d mode=%s alpha=%.1f policy=%s) ===" % (
        best_k_keep, best_mode, best_alpha, best_policy), "p3")

    ctx_h = D2.load_eval_ctx("hold", allow_holdout=True)
    all_idx = list(range(ctx_h.nq))
    q600 = [ctx_h.qs[qi] for qi in all_idx]
    q34 = [ctx_h.qs[qi] for qi in all_idx if ctx_h.qs[qi]["hop"] in (3, 4)]
    mem_map = M2.load_s2_non_memorized_map()
    q_nm = [q for q in q600 if mem_map and mem_map.get(q["qid"], 0.0) < 1.0]

    # 1) C0 읽기 전용 로드 및 MiniLM-16K wm2k 600문항 전수 비트 일치 단언
    p2_ret_path = E.P2_WORK + "/raw/ret_hold_minilm_16k.json"
    p2_c0_qa_path = E.P2_WORK + "/raw/qa_minilm_16k_w2048_n600.jsonl"
    p2_ret = E.jload(p2_ret_path)
    c0_wm2k_stored = {int(k): (v[0], int(v[1])) for k, v in p2_ret["wm2k"].items()}
    c0_recs = E.load_jsonl(p2_c0_qa_path)
    assert len(c0_recs) == 600, "P2 C0 QA 행수 불일치: %d" % len(c0_recs)
    c0_by_qid = {r["qid"]: r for r in c0_recs}

    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_h.paras)
    ret_h = compute_minilm_1m_retrieval(
        ctx_h, ml, Demb, tau, all_idx,
        cache_path=E.RAW_DIR + "/ret_hold_p3_minilm.json", allow_rerun=args.allow_rerun,
    )
    wm2k = ret_h["wm2k"]
    wm4k = ret_h["wm4k"]
    q0_by_qi = ret_h["q0_by_qi"]
    scorer = ret_h["scorer"]
    ret_sec_per_q = ret_h["ret_sec_per_q"]

    mismatches = [qi for qi in all_idx if wm2k[qi][0] != c0_wm2k_stored[qi][0] or wm2k[qi][1] != c0_wm2k_stored[qi][1]]
    assert not mismatches, "C0 wm2k 재계산 불일치 문항 %d건 (예: %s)" % (len(mismatches), mismatches[:5])
    E.log("[final] C0 wm2k 600문항 전수 비트 일치 확인 완료 (mismatches=0)", "p3")

    c0_summ = M2.score_and_aggregate(
        c0_recs, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
        extra={"cond": "c0_w2048", "budget": WM_BUDGET_P1, "reused_from_p2": True,
               "source_path": p2_c0_qa_path, "source_sha256": E.sha256_file(p2_c0_qa_path)},
    )

    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    try:
        # 2) C2: 1-Pass Static W=4096 (max_bs=4, chunk_size=32)
        c2_recs, c2_summ = run_single_qa_pass(
            qwen, ctx_h, all_idx, wm4k, ret_sec_per_q, "c2_w4096", WM_BUDGET_C2,
            max_bs=4, max_tokens_batch=12000, chunk_size=32,
            raw_path=E.RAW_DIR + "/qa_c2_w4096_n600.jsonl", allow_rerun=args.allow_rerun, mem_map=mem_map,
        )

        # 3) 공통 Stage A 감사 (C0 출력에 1회)
        aud_recs, aud_by_qi, aud_stats = run_stage_a_audit(
            qwen, ctx_h, all_idx, c0_by_qid, wm2k,
            raw_path=E.RAW_DIR + "/audit_hold_p1_n600.jsonl", allow_rerun=args.allow_rerun,
        )
        triggered_qis = [qi for qi in all_idx if aud_by_qi[qi]["triggered"]]
        E.log("[final] Stage A 감사: json_ok=%.1f%% triggered=%d/600 (%.1f%%)" % (
            100.0 * np.mean([r["json_ok"] for r in aud_recs]),
            len(triggered_qis), 100.0 * len(triggered_qis) / 600.0), "p3")

        # 4) P3 앵커 선정 및 미열람 1M 서고 재회수 (MiniLM 해제 전 완료)
        anchors_by_qi = {}
        p3_pools_p2 = {}
        p3_reret_sec = {}
        t_rr = time.time()
        for qi in triggered_qis:
            anc, _ = R3.select_anchor_pool(
                aud_by_qi[qi], aud_by_qi[qi]["cited_pool_idxs"], ctx_h.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
            )
            anchors_by_qi[qi] = anc
            t_q = time.time()
            p2, u2 = R3.re_retrieve_missing_link(
                ctx_h, scorer, qi, wm2k[qi][0], anc,
                aud_by_qi[qi]["missing_query"], q0_by_qi[qi],
                mode=best_mode, alpha=best_alpha, budget=WM_BUDGET_P1,
                verified_steps=aud_by_qi[qi].get("verified_steps"),
                k_keep=best_k_keep, max_keep_tokens=max_keep_tok,
            )
            p3_pools_p2[qi] = (p2, u2)
            p3_reret_sec[qi] = time.time() - t_q
        p3_reret_metrics = _eval_reret_grid_metrics(ctx_h, all_idx, wm2k, p3_pools_p2)
        c0_ret_metrics = _eval_reret_grid_metrics(ctx_h, all_idx, wm2k, {})
        E.log("[final] P3 재회수 완료 (%.1fs): p2_34h=%.2f%% (C0 %.2f%%) op_34h=%.2f%%" % (
            time.time() - t_rr, p3_reret_metrics["pass2_awm_comp_34h"],
            c0_ret_metrics["pass2_awm_comp_34h"], p3_reret_metrics["opened_comp_34h"]), "p3")

        ml.close()
        del Demb, scorer
        _cleanup_vram()

        # 5) C1: 2-Pass Same-WM Self-Verify (동일 pool_p1, 동일 Stage A/B/accept_policy)
        c1_raw_path = E.RAW_DIR + "/qa_c1_samewm_w2048_n600.jsonl"
        c1_cached = None if args.allow_rerun else _load_jsonl_if_complete(c1_raw_path, [q["qid"] for q in q600])
        if c1_cached is not None:
            c1_recs = c1_cached
            c1_summ = M2.score_and_aggregate(
                c1_recs, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
                extra={"cond": "c1_samewm_w2048", "budget": WM_BUDGET_P1, "reused_from_disk": True,
                       **_extra_p3_stats(c1_recs)},
            )
            E.log("[final reuse] C1 F1=%.2f%% EM=%.2f%%" % (
                c1_summ["overall"]["ans_f1"], c1_summ["overall"]["ans_em"]), "p3")
        else:
            t_c1 = time.time()
            c1_pools = {qi: wm2k[qi] for qi in triggered_qis}
            c1_cand, c1_p2_alloc, c1_p2_res = _run_pass2_generation(
                qwen, ctx_h, triggered_qis, c1_pools,
                prompt_fn=lambda qi, blocks: PM.build_c1_self_verify_prompt(
                    ctx_h.qs[qi]["question"], blocks, c0_by_qid[ctx_h.qs[qi]["qid"]]["answer_pred"], aud_by_qi[qi],
                ),
                max_bs=8, max_tokens_batch=12000, chunk_size=64,
            )
            verified_p1_by_qi = {qi: list(aud_by_qi[qi]["verified_pool_idxs"]) for qi in triggered_qis}
            c1_recs, c1_a2_alloc, c1_a2_res, c1_n_aud2 = _assemble_p3_records(
                qwen, ctx_h, all_idx, c0_by_qid, wm2k, aud_by_qi, c1_cand,
                policy=best_policy, extra_prefix_by_qi=verified_p1_by_qi,
                cond_name="c1_samewm_w2048", ret_sec_per_q=ret_sec_per_q,
            )
            E.write_jsonl(c1_recs, c1_raw_path)
            c1_summ = M2.score_and_aggregate(
                c1_recs, mem_map=mem_map,
                peak_alloc_mib=max(c1_p2_alloc, c1_a2_alloc), peak_res_mib=max(c1_p2_res, c1_a2_res),
                extra={"cond": "c1_samewm_w2048", "budget": WM_BUDGET_P1, "n_audit2_calls": c1_n_aud2,
                       "wall_seconds": time.time() - t_c1, "reused_from_disk": False, **_extra_p3_stats(c1_recs)},
            )
            E.log("[final] C1 F1=%.2f%% EM=%.2f%% adopted=%.1f%% aud2=%d (%.1fs)" % (
                c1_summ["overall"]["ans_f1"], c1_summ["overall"]["ans_em"],
                c1_summ["adopted_pass2_rate_pct"], c1_n_aud2, time.time() - t_c1), "p3")

        # 6) P3: 2-Pass Audit + Anchor + 1M Re-Retrieval (W<=2048)
        p3_raw_path = E.RAW_DIR + "/qa_p3_reret_w2048_n600.jsonl"
        p3_cached = None if args.allow_rerun else _load_jsonl_if_complete(p3_raw_path, [q["qid"] for q in q600])
        if p3_cached is not None:
            p3_recs = p3_cached
            p3_summ = M2.score_and_aggregate(
                p3_recs, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
                extra={"cond": "p3_reret_w2048", "budget": WM_BUDGET_P1, "reused_from_disk": True,
                       **_extra_p3_stats(p3_recs)},
            )
            E.log("[final reuse] P3 F1=%.2f%% EM=%.2f%%" % (
                p3_summ["overall"]["ans_f1"], p3_summ["overall"]["ans_em"]), "p3")
        else:
            t_p3 = time.time()
            p3_cand, p3_p2_alloc, p3_p2_res = _run_pass2_generation(
                qwen, ctx_h, triggered_qis, p3_pools_p2,
                prompt_fn=lambda qi, blocks: M2.build_final_prompt(ctx_h.qs[qi]["question"], blocks),
                max_bs=8, max_tokens_batch=12000, chunk_size=64, reret_sec_by_qi=p3_reret_sec,
            )
            p3_recs, p3_a2_alloc, p3_a2_res, p3_n_aud2 = _assemble_p3_records(
                qwen, ctx_h, all_idx, c0_by_qid, wm2k, aud_by_qi, p3_cand,
                policy=best_policy, extra_prefix_by_qi=anchors_by_qi,
                cond_name="p3_reret_w2048", ret_sec_per_q=ret_sec_per_q,
            )
            E.write_jsonl(p3_recs, p3_raw_path)
            p3_summ = M2.score_and_aggregate(
                p3_recs, mem_map=mem_map,
                peak_alloc_mib=max(p3_p2_alloc, p3_a2_alloc), peak_res_mib=max(p3_p2_res, p3_a2_res),
                extra={"cond": "p3_reret_w2048", "budget": WM_BUDGET_P1, "n_audit2_calls": p3_n_aud2,
                       "wall_seconds": time.time() - t_p3, "reused_from_disk": False, **_extra_p3_stats(p3_recs)},
            )
            E.log("[final] P3 F1=%.2f%% EM=%.2f%% adopted=%.1f%% aud2=%d (%.1fs)" % (
                p3_summ["overall"]["ans_f1"], p3_summ["overall"]["ans_em"],
                p3_summ["adopted_pass2_rate_pct"], p3_n_aud2, time.time() - t_p3), "p3")

        # 7) 53성분 군집 부트스트랩 (10,000회, seed=20261207) + 보존·구제 행렬 + H3-3a/b/c 플래그
        boot = {
            "p3_vs_c0_all_f1": M2.bootstrap_vs(p3_recs, c0_recs, q600, metric="f1", n_boot=10000),
            "p3_vs_c0_34h_f1": M2.bootstrap_vs(p3_recs, c0_recs, q34, metric="f1", n_boot=10000),
            "p3_vs_c0_nm_f1": M2.bootstrap_vs(p3_recs, c0_recs, q_nm, metric="f1", n_boot=10000) if q_nm else None,
            "p3_vs_c0_all_em": M2.bootstrap_vs(p3_recs, c0_recs, q600, metric="em", n_boot=10000),
            "p3_vs_c1_all_f1": M2.bootstrap_vs(p3_recs, c1_recs, q600, metric="f1", n_boot=10000),
            "p3_vs_c1_34h_f1": M2.bootstrap_vs(p3_recs, c1_recs, q34, metric="f1", n_boot=10000),
            "p3_vs_c1_nm_f1": M2.bootstrap_vs(p3_recs, c1_recs, q_nm, metric="f1", n_boot=10000) if q_nm else None,
            "p3_vs_c2_all_f1": M2.bootstrap_vs(p3_recs, c2_recs, q600, metric="f1", n_boot=10000),
            "p3_vs_c2_34h_f1": M2.bootstrap_vs(p3_recs, c2_recs, q34, metric="f1", n_boot=10000),
            "p3_vs_c2_nm_f1": M2.bootstrap_vs(p3_recs, c2_recs, q_nm, metric="f1", n_boot=10000) if q_nm else None,
            "c1_vs_c0_all_f1": M2.bootstrap_vs(c1_recs, c0_recs, q600, metric="f1", n_boot=10000),
            "c2_vs_c0_all_f1": M2.bootstrap_vs(c2_recs, c0_recs, q600, metric="f1", n_boot=10000),
            "c2_vs_c0_34h_f1": M2.bootstrap_vs(c2_recs, c0_recs, q34, metric="f1", n_boot=10000),
            "p3_pass2_vs_c0_awm_comp_34h": M2.bootstrap_vs(
                [{"qid": r["qid"], "awm_c": r["pass2_awm_complete"]} for r in p3_recs],
                [{"qid": r["qid"], "awm_c": r["active_wm_complete"]} for r in c0_recs],
                q34, metric="awm_c", n_boot=10000,
            ),
            "p3_opened_vs_c0_comp_34h": M2.bootstrap_vs(
                [{"qid": r["qid"], "op_c": r["opened_complete"]} for r in p3_recs],
                [{"qid": r["qid"], "op_c": r["active_wm_complete"]} for r in c0_recs],
                q34, metric="op_c", n_boot=10000,
            ),
        }

        def _pr_slices(recs_cond):
            out = {"all": PM.compute_preservation_rescue_matrix(recs_cond, c0_recs)}
            q34_set = {q["qid"] for q in q34}
            out["3+4hop"] = PM.compute_preservation_rescue_matrix(
                [r for r in recs_cond if r["qid"] in q34_set],
                [r for r in c0_recs if r["qid"] in q34_set],
            )
            if q_nm:
                nm_set = {q["qid"] for q in q_nm}
                out["non_memorized"] = PM.compute_preservation_rescue_matrix(
                    [r for r in recs_cond if r["qid"] in nm_set],
                    [r for r in c0_recs if r["qid"] in nm_set],
                )
            return out

        decision_flags = PM.evaluate_p3_decision_flags(
            boot["p3_vs_c0_all_f1"], boot["p3_vs_c0_34h_f1"],
            boot["p3_vs_c1_all_f1"], boot["p3_vs_c2_all_f1"],
        )

        summary = {
            "spec": "SPRINT3_P3_SPEC.ko.md",
            "seed": E.SEED,
            "locked_config": {
                "best_k_keep": best_k_keep, "max_keep_tokens": max_keep_tok,
                "best_mode": best_mode, "best_alpha": best_alpha, "best_accept_policy": best_policy,
            },
            "c0_wm2k_bit_exact_verified": True,
            "stage_a_holdout": {
                "n": len(aud_recs),
                "stage_a_json_ok_pct": float(np.mean([r["json_ok"] for r in aud_recs])) * 100.0,
                "trigger_rate_pct": float(np.mean([r["triggered"] for r in aud_recs])) * 100.0,
                "n_triggered": len(triggered_qis),
                "triggered_by_hop": {
                    str(h): float(np.mean([r["triggered"] for r in aud_recs if r["hop"] == h])) * 100.0
                    for h in (2, 3, 4)
                },
                "mean_audit_prompt_tokens": float(np.mean([r["audit_prompt_tokens"] for r in aud_recs])),
            },
            "retrieval_comparison_1m": {
                "c0_w2048": c0_ret_metrics,
                "p3_pass2_w2048": p3_reret_metrics,
            },
            "conditions": {
                "C0_w2048": c0_summ,
                "C1_samewm_w2048": c1_summ,
                "C2_w4096": c2_summ,
                "P3_reret_w2048": p3_summ,
            },
            "preservation_rescue": {
                "C1_vs_C0": _pr_slices(c1_recs),
                "P3_vs_C0": _pr_slices(p3_recs),
            },
            "bootstraps": boot,
            "decision_flags": decision_flags,
            "wall_seconds": time.time() - t_all,
        }
        E.jdump(summary, E.FINAL_DIR + "/final_summary.json")
        E.jdump({"done": True, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "locked": summary["locked_config"]}, lock_done)
        E.log("=== final 완료 (%.1fs): C0=%.2f%% C1=%.2f%% C2=%.2f%% P3=%.2f%% ===" % (
            time.time() - t_all,
            c0_summ["overall"]["ans_f1"], c1_summ["overall"]["ans_f1"],
            c2_summ["overall"]["ans_f1"], p3_summ["overall"]["ans_f1"]), "p3")
        return summary
    finally:
        qwen.close()
        _cleanup_vram()


# ------------------------------ Stage: latency (N_30 bs=1) ------------------------------
def stage_latency(args):
    out_path = E.FINAL_DIR + "/LATENCY_P3_BS1_N30.json"
    if (not args.allow_rerun) and os.path.exists(out_path):
        E.log("[latency reuse] LATENCY_P3_BS1_N30.json 존재", "p3")
        return E.jload(out_path)

    locked = E.jload(E.TUNE_DIR + "/locked_p3_config.json")
    best_k_keep = int(locked["best_k_keep"])
    max_keep_tok = int(locked.get("max_keep_tokens", MAX_KEEP_TOKENS))
    best_mode = locked["best_mode"]
    best_alpha = float(locked["best_alpha"])
    best_policy = locked["best_accept_policy"]

    E.log("=== Stage: latency (N_30, bs=1, k_keep=%d mode=%s alpha=%.1f policy=%s) ===" % (
        best_k_keep, best_mode, best_alpha, best_policy), "p3")
    ctx_h = D2.load_eval_ctx("hold", allow_holdout=True)
    n30_idx = ctx_h.stratified_n30()
    qids = [ctx_h.qs[qi]["qid"] for qi in n30_idx]

    # BM25 색인 사전 준비(지연에 1회 코퍼스 색인 비용 분리)
    _ = ctx_h.bm25

    t_enc = time.time()
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_h.paras)
    corpus_enc_sec = time.time() - t_enc
    scorer = Q2.MiniLM16KScorer(ml, Demb, tau, ctx_h)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")

    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max()),
        }

    def _run_c0_item(qi):
        scorer.cache.clear()
        t0 = time.time()
        q0 = scorer.q0_cosine([qi])[0]
        ch = M2.beam_search_fixed_k4(ctx_h, scorer, "1m", B=4, K_hops=4, qsel=[qi])[qi]
        p1, u1 = D2.pack_unified_wm(ctx_h, qi, ch, q0, WM_BUDGET_P1, scale="1m")
        ret_s = time.time() - t0
        blocks1, pid2pool1 = M2.blocks_from_pool(ctx_h.paras, p1)
        pr1, pf1 = M2.build_final_prompt(ctx_h.qs[qi]["question"], blocks1)
        outs1, ptoks1, secs1 = qwen.generate([pr1], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1)
        ans1, _ = M2.extract_lenient_a(pf1, outs1[0])
        _, cites1, _, _ = M2.parse_final_output(pf1, outs1[0])
        return {
            "q0": q0, "ch": ch, "p1": p1, "blocks1": blocks1, "pid2pool1": pid2pool1,
            "ans1": ans1, "cites1": cites1, "ret_s": ret_s, "r1_s": float(secs1[0]), "ptok1": int(ptoks1[0]),
        }

    def _run_audit_item(qi, pool_idxs, cites, pid2pool, ans_str, extra_pref=None):
        c_blocks, a_p2p, c_pidxs = PM.build_audit_cited_blocks(
            ctx_h.paras, pool_idxs, cites, max_cited_tokens=MAX_CITED_TOKENS,
            pid2pool_p1=pid2pool, extra_prefix_pool_idxs=extra_pref,
        )
        pr, pf = PM.build_audit_prompt(ctx_h.qs[qi]["question"], c_blocks, ans_str)
        outs, ptoks, secs = qwen.generate([pr], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1)
        aud = PM.parse_audit_output(pf, outs[0], a_p2p, ans_str, c_pidxs, ctx_h.qs[qi]["question"])
        return aud, c_pidxs, float(secs[0]), int(ptoks[0])

    results = {}
    try:
        # 1) C0 (bs=1)
        _reset_vram()
        c0_cache = {}
        c0_tot, c0_ret, c0_r1 = [], [], []
        for qi in n30_idx:
            d = _run_c0_item(qi)
            c0_cache[qi] = d
            c0_ret.append(d["ret_s"])
            c0_r1.append(d["r1_s"])
            c0_tot.append(d["ret_s"] + d["r1_s"])
        alloc, res = _read_vram()
        _cleanup_vram()
        results["C0_w2048"] = {
            "n": len(n30_idx), "total_seconds": _stats(c0_tot), "retrieval_seconds": _stats(c0_ret),
            "reader1_seconds": _stats(c0_r1), "peak_allocated_mib": alloc, "peak_reserved_mib": res,
        }

        # 2) C2 (W=4096, bs=1)
        _reset_vram()
        c2_tot, c2_ret, c2_r1 = [], [], []
        for qi in n30_idx:
            scorer.cache.clear()
            t0 = time.time()
            q0 = scorer.q0_cosine([qi])[0]
            ch = M2.beam_search_fixed_k4(ctx_h, scorer, "1m", B=4, K_hops=4, qsel=[qi])[qi]
            p4, _ = D2.pack_unified_wm(ctx_h, qi, ch, q0, WM_BUDGET_C2, scale="1m")
            rs = time.time() - t0
            b4, _ = M2.blocks_from_pool(ctx_h.paras, p4)
            pr4, _ = M2.build_final_prompt(ctx_h.qs[qi]["question"], b4)
            _, _, s4 = qwen.generate([pr4], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1)
            c2_ret.append(rs)
            c2_r1.append(float(s4[0]))
            c2_tot.append(rs + float(s4[0]))
        alloc, res = _read_vram()
        _cleanup_vram()
        results["C2_w4096"] = {
            "n": len(n30_idx), "total_seconds": _stats(c2_tot), "retrieval_seconds": _stats(c2_ret),
            "reader1_seconds": _stats(c2_r1), "peak_allocated_mib": alloc, "peak_reserved_mib": res,
        }

        # 3) C1 (2-Pass Same-WM, bs=1)
        _reset_vram()
        c1_tot, c1_aud1, c1_p2, c1_aud2 = [], [], [], []
        c1_trigs = 0
        for qi in n30_idx:
            d = _run_c0_item(qi)
            aud1, _, a1_s, _ = _run_audit_item(qi, d["p1"], d["cites1"], d["pid2pool1"], d["ans1"])
            trig = PM.is_trigger_needed(aud1, d["ans1"])
            p2_s, a2_s = 0.0, 0.0
            if trig:
                c1_trigs += 1
                pr2, pf2 = PM.build_c1_self_verify_prompt(ctx_h.qs[qi]["question"], d["blocks1"], d["ans1"], aud1)
                o2, _, s2 = qwen.generate([pr2], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1)
                p2_s = float(s2[0])
                ans2, _ = M2.extract_lenient_a(pf2, o2[0])
                _, cites2, _, _ = M2.parse_final_output(pf2, o2[0])
                if (best_policy == "verified_upgrade"
                        and d["ans1"].strip().lower() not in ("", "unknown")
                        and ans2.strip().lower() not in ("", "unknown")
                        and normalize_answer(ans2) != normalize_answer(d["ans1"])):
                    _, _, a2_s, _ = _run_audit_item(
                        qi, d["p1"], cites2, d["pid2pool1"], ans2, extra_pref=aud1["verified_pool_idxs"],
                    )
            c1_aud1.append(a1_s)
            c1_p2.append(p2_s)
            c1_aud2.append(a2_s)
            c1_tot.append(d["ret_s"] + d["r1_s"] + a1_s + p2_s + a2_s)
        alloc, res = _read_vram()
        _cleanup_vram()
        results["C1_samewm_w2048"] = {
            "n": len(n30_idx), "trigger_rate_pct": c1_trigs / max(1, len(n30_idx)) * 100.0,
            "total_seconds": _stats(c1_tot), "audit1_seconds": _stats(c1_aud1),
            "pass2_seconds": _stats(c1_p2), "audit2_seconds": _stats(c1_aud2),
            "peak_allocated_mib": alloc, "peak_reserved_mib": res,
        }

        # 4) P3 (2-Pass Audit + Anchor + Re-Retrieval, bs=1)
        _reset_vram()
        p3_tot, p3_aud1, p3_rr, p3_p2, p3_aud2 = [], [], [], [], []
        p3_trigs = 0
        for qi in n30_idx:
            d = _run_c0_item(qi)
            aud1, c_pidxs, a1_s, _ = _run_audit_item(qi, d["p1"], d["cites1"], d["pid2pool1"], d["ans1"])
            trig = PM.is_trigger_needed(aud1, d["ans1"])
            rr_s, p2_s, a2_s = 0.0, 0.0, 0.0
            if trig:
                p3_trigs += 1
                t_rr = time.time()
                anc, _ = R3.select_anchor_pool(aud1, c_pidxs, ctx_h.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS)
                pool_p2, _ = R3.re_retrieve_missing_link(
                    ctx_h, scorer, qi, d["p1"], anc, aud1["missing_query"], d["q0"],
                    mode=best_mode, alpha=best_alpha, budget=WM_BUDGET_P1,
                    verified_steps=aud1.get("verified_steps"),
                    k_keep=best_k_keep, max_keep_tokens=max_keep_tok,
                )
                rr_s = time.time() - t_rr
                b2, p2p2 = M2.blocks_from_pool(ctx_h.paras, pool_p2)
                pr2, pf2 = M2.build_final_prompt(ctx_h.qs[qi]["question"], b2)
                o2, _, s2 = qwen.generate([pr2], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1)
                p2_s = float(s2[0])
                ans2, _ = M2.extract_lenient_a(pf2, o2[0])
                _, cites2, _, _ = M2.parse_final_output(pf2, o2[0])
                if (best_policy == "verified_upgrade"
                        and d["ans1"].strip().lower() not in ("", "unknown")
                        and ans2.strip().lower() not in ("", "unknown")
                        and normalize_answer(ans2) != normalize_answer(d["ans1"])):
                    _, _, a2_s, _ = _run_audit_item(qi, pool_p2, cites2, p2p2, ans2, extra_pref=anc)
            p3_aud1.append(a1_s)
            p3_rr.append(rr_s)
            p3_p2.append(p2_s)
            p3_aud2.append(a2_s)
            p3_tot.append(d["ret_s"] + d["r1_s"] + a1_s + rr_s + p2_s + a2_s)
        alloc, res = _read_vram()
        _cleanup_vram()
        results["P3_reret_w2048"] = {
            "n": len(n30_idx), "trigger_rate_pct": p3_trigs / max(1, len(n30_idx)) * 100.0,
            "total_seconds": _stats(p3_tot), "audit1_seconds": _stats(p3_aud1),
            "reret_seconds": _stats(p3_rr), "pass2_seconds": _stats(p3_p2),
            "audit2_seconds": _stats(p3_aud2), "peak_allocated_mib": alloc, "peak_reserved_mib": res,
        }

        payload = {
            "spec": "SPRINT3_P3_SPEC.ko.md",
            "n": len(n30_idx),
            "bs": 1,
            "max_new_tokens": MAX_NEW_TOKENS,
            "qids": qids,
            "corpus_index_seconds": corpus_enc_sec,
            "locked_config": {
                "best_k_keep": best_k_keep, "max_keep_tokens": max_keep_tok,
                "best_mode": best_mode, "best_alpha": best_alpha, "best_accept_policy": best_policy,
            },
            "conditions": results,
        }
        E.jdump(payload, out_path)
        E.log("=== latency 완료: C0=%.3fs C1=%.3fs C2=%.3fs P3=%.3fs ===" % (
            results["C0_w2048"]["total_seconds"]["mean"],
            results["C1_samewm_w2048"]["total_seconds"]["mean"],
            results["C2_w4096"]["total_seconds"]["mean"],
            results["P3_reret_w2048"]["total_seconds"]["mean"]), "p3")
        return payload
    finally:
        ml.close()
        qwen.close()
        _cleanup_vram()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "latency", "all"], default="all")
    ap.add_argument("--allow_rerun", action="store_true")
    args = ap.parse_args()

    if args.stage in ("tune", "all"):
        stage_tune(args)
    if args.stage in ("final", "all"):
        stage_final(args)
    if args.stage in ("latency", "all"):
        stage_latency(args)
    E.log("s3p3_runner 종료. GPU 프로세스: %s" % (E.gpu_compute_procs(),), "p3")


if __name__ == "__main__":
    main()
