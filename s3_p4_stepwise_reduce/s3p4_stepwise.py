"""Sprint 3 Phase 4 (Experiment 2 / P4): 다중 라운드 검증·상태축약(M2)·재회수 통합 모듈.

SPRINT3_P4_SPEC.ko.md 및 #194 패치 6건(직교 2x2 P4b@R2 스냅샷, ban_kept_and_rejected & anchor_plus_mq,
M2 2단계 ID 재매핑 및 2048 엄수, 850 대역폭·비축소 앵커·단조 best_so_far·조기 종료,
probe_dev 2x2 튜닝, 53성분 부트스트랩 + 4h_non_C16205 정밀검정 + N30 bs=1 지연) 준수.
"""
import argparse
import gc
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

import env_setup as E  # noqa: E402  (반드시 최우선 임포트)
import s3p2_data as D2  # noqa: E402
import s3p2_qa_metrics as M2  # noqa: E402
import s3p2_lora_qwen as Q2  # noqa: E402
import s3p3_prompts_metrics as PM  # noqa: E402
import s3p3_retrieval as R3  # noqa: E402

if E.CODE_DIR in sys.path:
    sys.path.remove(E.CODE_DIR)
sys.path.insert(0, E.CODE_DIR)

from metrics.answer import normalize_answer  # noqa: E402

P3_RAW_DIR = E.P3_WORK + "/raw"
R_MAX = 4
WM_BUDGET = 2048
MAX_CITED_TOKENS = 1200
MAX_ANCHOR_TOKENS = 900
MAX_NOTE_TOKENS = 240
RESERVE_SAFE_FLOOR = 850
MAX_KEEP_CAP = 1100
MAX_NEW_TOKENS = 256

TUNE_CELLS = [
    ("ban_all_opened", "anchor_only"),
    ("ban_all_opened", "anchor_plus_mq"),
    ("ban_kept_and_rejected", "anchor_only"),
    ("ban_kept_and_rejected", "anchor_plus_mq"),
]

NON_C16205_COMPS = ("C19422", "C15118", "C18846")

# M2 상태/질의 축약 추가 지침: 미검증 Provisional answer 금지, 중간 다리 조기 종료 금지, 양쪽 ID 인용 강제
M2_EXTRA_INSTR = (
    "- State Reduction Guide: Treat Verified Intermediate Facts as solved sub-steps; "
    "NEVER answer with an intermediate bridge entity.\n"
    "- Resolve the Remaining Missing Link from the passages above and cite BOTH retained "
    'verified premise IDs and newly retrieved passage IDs in "facts" and "citations".\n'
)


# ------------------------------ VRAM · 캐시 유틸리티 ------------------------------
def _read_vram():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        float(torch.cuda.max_memory_reserved() / (1024 ** 2)),
    )


def _reset_vram():
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cleanup_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _is_bad_ans(ans):
    return str(ans or "").strip().lower() in ("", "unknown")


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


def _load_p3_locked_cfg():
    p = E.P3_WORK + "/tune/locked_p3_config.json"
    if os.path.exists(p):
        d = E.jload(p)
        return {
            "k_keep": int(d["best_k_keep"]),
            "max_keep_tokens": int(d.get("max_keep_tokens", MAX_KEEP_CAP)),
            "mode": str(d["best_mode"]),
            "alpha": float(d["best_alpha"]),
            "accept_policy": str(d["best_accept_policy"]),
        }
    return {
        "k_keep": 4,
        "max_keep_tokens": MAX_KEEP_CAP,
        "mode": "single_hybrid",
        "alpha": 0.3,
        "accept_policy": "verified_upgrade",
    }


def _load_q0_by_qi(ctx, ml, Demb, tau, qsel):
    scorer = Q2.MiniLM16KScorer(ml, Demb, tau, ctx)
    scorer.cache.clear()
    q0_mat = scorer.q0_cosine(qsel)
    q0_by_qi = {int(qi): np.asarray(q0_mat[r], dtype=np.float32) for r, qi in enumerate(qsel)}
    return scorer, q0_by_qi


def _load_probe_sealed(ctx_p, qsel):
    expected_qids = [ctx_p.qs[qi]["qid"] for qi in qsel]
    ret_p = E.jload(P3_RAW_DIR + "/ret_probe_c0.json")
    assert ret_p.get("qids") == expected_qids, "P3 probe ret qids 불일치"
    wm2k = {int(k): (list(v[0]), int(v[1])) for k, v in ret_p["wm2k"].items()}

    c0_recs = _load_jsonl_if_complete(P3_RAW_DIR + "/qa_probe_c0.jsonl", expected_qids)
    assert c0_recs is not None, "봉인 probe C0 QA 누락"
    aud1_recs = _load_jsonl_if_complete(P3_RAW_DIR + "/audit_probe_p1.jsonl", expected_qids)
    assert aud1_recs is not None, "봉인 probe Stage A 감사 누락"

    return {
        "wm2k": wm2k,
        "ret_sec_per_q": float(ret_p["ret_sec_per_q"]),
        "c0_by_qid": {r["qid"]: r for r in c0_recs},
        "aud1_by_qi": {int(r["qi"]): r for r in aud1_recs},
    }


def _load_hold_sealed(ctx_h, all_idx):
    expected_qids = [ctx_h.qs[qi]["qid"] for qi in all_idx]
    p2_ret = E.jload(E.P2_WORK + "/raw/ret_hold_minilm_16k.json")
    p3_ret = E.jload(P3_RAW_DIR + "/ret_hold_p3_minilm.json")
    assert ("qids" not in p2_ret or p2_ret["qids"] == expected_qids) and len(p2_ret.get("wm2k", {})) == len(expected_qids) and p3_ret.get("qids") == expected_qids, "holdout ret qids 불일치"

    wm2k_p2 = {int(k): (list(v[0]), int(v[1])) for k, v in p2_ret["wm2k"].items()}
    wm2k_p3 = {int(k): (list(v[0]), int(v[1])) for k, v in p3_ret["wm2k"].items()}
    mismatch = [qi for qi in all_idx if wm2k_p2[qi] != wm2k_p3[qi]]
    assert not mismatch, "P2/P3 C0 wm2k 비트 불일치: %s" % mismatch[:5]

    c0_recs = _load_jsonl_if_complete(E.P2_WORK + "/raw/qa_minilm_16k_w2048_n600.jsonl", expected_qids)
    c1_recs = _load_jsonl_if_complete(P3_RAW_DIR + "/qa_c1_samewm_w2048_n600.jsonl", expected_qids)
    c2_recs = _load_jsonl_if_complete(P3_RAW_DIR + "/qa_c2_w4096_n600.jsonl", expected_qids)
    p3_recs = _load_jsonl_if_complete(P3_RAW_DIR + "/qa_p3_reret_w2048_n600.jsonl", expected_qids)
    aud1_recs = _load_jsonl_if_complete(P3_RAW_DIR + "/audit_hold_p1_n600.jsonl", expected_qids)
    assert all(x is not None for x in (c0_recs, c1_recs, c2_recs, p3_recs, aud1_recs)), "봉인 holdout 캐시 누락"

    p3_summary_path = E.P3_WORK + "/final/final_summary.json"
    p3_summary = E.jload(p3_summary_path) if os.path.exists(p3_summary_path) else None

    return {
        "wm2k": wm2k_p3,
        "ret_sec_per_q": float(p3_ret["ret_sec_per_q"]),
        "c0_recs": c0_recs,
        "c1_recs": c1_recs,
        "c2_recs": c2_recs,
        "p3_recs": p3_recs,
        "c0_by_qid": {r["qid"]: r for r in c0_recs},
        "aud1_by_qi": {int(r["qi"]): r for r in aud1_recs},
        "p3_summary": p3_summary,
    }


# ------------------------------ M2 상태 축약 · 2단계 ID 재매핑 · 예산 검증 ------------------------------
def _format_m2_note_block(remapped_steps, missing_link, missing_query):
    """M2 상태 축약 블록 문자열 생성(Provisional answer 절대 비포함)."""
    if remapped_steps:
        fact_lines = "\n".join("- [%s] %s" % (pid, fact) for pid, fact in remapped_steps)
    else:
        fact_lines = "- (none)"
    ml = str(missing_link or "").strip()
    mq = str(missing_query or "").strip()
    if ml.lower() in ("", "none", "n/a", "null", "parse_fallback"):
        gap_txt = mq if mq else "resolve remaining bridge"
    elif mq and (mq.lower() not in ml.lower()):
        gap_txt = "%s (Focus: %s)" % (ml, mq)
    else:
        gap_txt = ml
    return (
        "Verified Intermediate Facts (do NOT stop here; resolve the remaining link):\n"
        + fact_lines
        + "\nRemaining Missing Link: "
        + gap_txt
        + "\n"
    )


def build_p4_reduced_prompt(question, blocks, note_block=None, use_m2=True):
    """use_m2=False 시 M2.build_final_prompt 와 100% 동일, True 시 M2 상태 축약 프롬프트 생성."""
    if not use_m2:
        return M2.build_final_prompt(question, blocks)
    if blocks:
        ps = "Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks) + "\n"
        prefill = '{"facts": ['
    else:
        ps = "Passages: (none; answer from your own knowledge)\n"
        prefill = '{"facts": [], "answer": "'
    instr = M2.INSTR_FINAL + M2_EXTRA_INSTR
    body = (
        instr
        + "\n"
        + M2.FEWSHOT_FINAL
        + "\nNow the real task.\n"
        + ps
        + str(note_block or "")
        + "Question: "
        + str(question)
        + "\nOutput:"
    )
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


def _remap_steps_two_stage(verified_steps, cited_pool_idxs_prev, pool_r):
    """2단계 ID 재매핑: audit_pid -> cited_pool_idxs_prev[k] (global_pi) -> pool_r P000x 또는 (unretained)."""
    audit_pid2global = {"P%04d" % (k + 1): int(pi) for k, pi in enumerate(cited_pool_idxs_prev or [])}
    global2pid_r = {int(pi): "P%04d" % (k + 1) for k, pi in enumerate(pool_r or [])}
    out = []
    for st in (verified_steps or []):
        if not isinstance(st, dict):
            continue
        fact = str(st.get("fact", "")).strip()
        if not fact:
            continue
        src = str(st.get("source", "")).strip()
        gpi = audit_pid2global.get(src)
        pid_r = global2pid_r.get(gpi, "(unretained)") if gpi is not None else "(unretained)"
        out.append((pid_r, fact))
    return out


def estimate_m2_passage_budget(tok, verified_steps, cited_pool_idxs_prev, missing_link, missing_query, anchor_idxs):
    """재회수 전 M2 노트 토큰 상한 예약 및 keep_cap = min(1100, passage_budget - 850) 산출."""
    anchor_set = {int(x) for x in (anchor_idxs or [])}
    audit_pid2global = {"P%04d" % (k + 1): int(pi) for k, pi in enumerate(cited_pool_idxs_prev or [])}
    est_steps = []
    for st in (verified_steps or []):
        if not isinstance(st, dict):
            continue
        fact = str(st.get("fact", "")).strip()
        if not fact:
            continue
        gpi = audit_pid2global.get(str(st.get("source", "")).strip())
        est_steps.append(("P0001" if (gpi in anchor_set) else "(unretained)", fact))

    # 최악 경계 병합 여유(+8 토큰) 포함, 실제 주입 가능한 노트 분량만 예약(상한 240)
    steps_cur = list(est_steps)
    note_blk = _format_m2_note_block(steps_cur, missing_link, missing_query)
    tok_est = E.token_len(tok, M2_EXTRA_INSTR + note_blk) + 8
    while tok_est > MAX_NOTE_TOKENS and steps_cur:
        steps_cur.pop(0)
        note_blk = _format_m2_note_block(steps_cur, missing_link, missing_query)
        tok_est = E.token_len(tok, M2_EXTRA_INSTR + note_blk) + 8
    reserve_tok = min(MAX_NOTE_TOKENS, tok_est)
    passage_budget = WM_BUDGET - reserve_tok
    keep_cap = min(MAX_KEEP_CAP, passage_budget - RESERVE_SAFE_FLOOR)
    return int(passage_budget), int(keep_cap), int(reserve_tok)


def remap_and_format_m2_note(tok, question, blocks, verified_steps, cited_pool_idxs_prev,
                             missing_link, missing_query, pool_r, passage_tokens_r):
    """2단계 ID 재매핑 + 실토큰 기준 <=240 및 passage_tokens_r + actual_note_tok <= 2048 강제."""
    steps_cur = _remap_steps_two_stage(verified_steps, cited_pool_idxs_prev, pool_r)
    base_prompt, _ = M2.build_final_prompt(question, blocks)
    base_tok = E.token_len(tok, base_prompt)

    def _measure(st_list, ml_str, mq_str):
        nb = _format_m2_note_block(st_list, ml_str, mq_str)
        pm2, pf = build_p4_reduced_prompt(question, blocks, nb, use_m2=True)
        ntok = max(0, E.token_len(tok, pm2) - base_tok)
        return pm2, pf, nb, ntok

    ml_cur = str(missing_link or "")
    mq_cur = str(missing_query or "")
    pm2, pf, nb, actual_note_tok = _measure(steps_cur, ml_cur, mq_cur)

    # 1차: 가장 오래된 검증 사실(FIFO)부터 제거
    while (actual_note_tok > MAX_NOTE_TOKENS or (int(passage_tokens_r) + actual_note_tok > WM_BUDGET)) and steps_cur:
        steps_cur.pop(0)
        pm2, pf, nb, actual_note_tok = _measure(steps_cur, ml_cur, mq_cur)

    # 2차: 여전히 초과 시 missing_link/missing_query 축약
    while (actual_note_tok > MAX_NOTE_TOKENS or (int(passage_tokens_r) + actual_note_tok > WM_BUDGET)) and (
        len(ml_cur) > 16 or len(mq_cur) > 16
    ):
        ml_cur = ml_cur[: max(8, len(ml_cur) // 2)]
        mq_cur = mq_cur[: max(8, len(mq_cur) // 2)]
        pm2, pf, nb, actual_note_tok = _measure(steps_cur, ml_cur, mq_cur)

    assert actual_note_tok <= MAX_NOTE_TOKENS, "actual_note_tok=%d > %d" % (actual_note_tok, MAX_NOTE_TOKENS)
    assert int(passage_tokens_r) + actual_note_tok <= WM_BUDGET, (
        "예산 초과: passage_tokens_r(%d) + actual_note_tok(%d) = %d > %d"
        % (passage_tokens_r, actual_note_tok, int(passage_tokens_r) + actual_note_tok, WM_BUDGET)
    )
    return pm2, pf, nb, int(actual_note_tok), len(steps_cur)


# ------------------------------ 비축소 앵커 · 루프 방지 마스크 · 다중라운드 재회수 ------------------------------
def select_non_shrinking_anchor(aud_r, cited_pool_idxs_r, prev_anchor, ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS):
    """비축소 앵커 규칙: chain_closed 또는 len(new_verified) >= len(prev_anchor) 일 때만 합집합 갱신(<=900 tok)."""
    cand_r, _ = R3.select_anchor_pool(aud_r, cited_pool_idxs_r, ntok, max_anchor_tokens=max_anchor_tokens)
    prev = [int(x) for x in (prev_anchor or [])]
    if not prev:
        return cand_r, True
    new_v = list(aud_r.get("verified_pool_idxs", []))
    if bool(aud_r.get("chain_closed", False)) or (len(new_v) >= len(prev)):
        out, seen, used = [], set(), 0
        for pi in list(cand_r) + prev:
            pi = int(pi)
            if pi in seen:
                continue
            nt = int(ntok[pi])
            if used + nt > int(max_anchor_tokens):
                continue
            seen.add(pi)
            out.append(pi)
            used += nt
        return out, True
    return list(prev), False


def re_retrieve_p4(ctx, scorer, qi, pool_1, cited_1_pool, opened_later_pools, anchor_idxs,
                   missing_query, q0_sim_row, mask_mode, dense_mode,
                   passage_budget=WM_BUDGET, keep_cap=MAX_KEEP_CAP,
                   alpha=0.3, k_keep=4, verified_steps=None):
    """P4 마스킹(ban_all_opened / ban_kept_and_rejected) 및 밀집 질의(anchor_only / anchor_plus_mq) 재회수."""
    if mask_mode not in ("ban_all_opened", "ban_kept_and_rejected"):
        raise ValueError("알 수 없는 mask_mode: %s" % (mask_mode,))
    if dense_mode not in ("anchor_only", "anchor_plus_mq"):
        raise ValueError("알 수 없는 dense_mode: %s" % (dense_mode,))

    W = int(passage_budget)
    keep_lim = min(W, int(keep_cap))
    ntok = ctx.ntok

    if mask_mode == "ban_all_opened":
        banned = {int(x) for x in (pool_1 or [])}
    else:
        banned = {int(x) for x in (pool_1 or [])[:4]} | {int(x) for x in (cited_1_pool or [])}
    for prev_pool in (opened_later_pools or []):
        banned |= {int(x) for x in prev_pool}

    valid_new = ctx.cand["1m"][qi].copy()
    if banned:
        valid_new[list(banned)] = False

    q_text = str(ctx.qs[qi]["question"])
    mq_text = str(missing_query or "").strip()

    # 1) s_dense: P_anchor(+선택적 standalone missing_query, question 원문 불변)
    if len(anchor_idxs) >= 2:
        ev_rev = [(ctx.paras[p]["title"], ctx.paras[p]["text"]) for p in reversed(anchor_idxs)]
        ev_last = [(ctx.paras[anchor_idxs[-1]]["title"], ctx.paras[anchor_idxs[-1]]["text"])]
        s_rev = R3._dense_cosine_for_query(scorer, q_text, ev_rev, scorer.Demb)
        s_last = R3._dense_cosine_for_query(scorer, q_text, ev_last, scorer.Demb)
        s_anchor = np.maximum(s_rev, s_last)
    elif len(anchor_idxs) == 1:
        ev1 = [(ctx.paras[anchor_idxs[0]]["title"], ctx.paras[anchor_idxs[0]]["text"])]
        s_anchor = R3._dense_cosine_for_query(scorer, q_text, ev1, scorer.Demb)
    else:
        q0_arr = np.asarray(q0_sim_row, dtype=np.float64)
        if mq_text:
            s_qmq = R3._dense_cosine_for_query(scorer, (q_text + " " + mq_text).strip(), [], scorer.Demb)
            s_anchor = np.maximum(q0_arr, s_qmq)
        else:
            s_anchor = q0_arr

    if dense_mode == "anchor_plus_mq" and mq_text:
        s_mq_only = R3._dense_cosine_for_query(scorer, mq_text, [], scorer.Demb)
        s_dense = np.maximum(s_anchor, s_mq_only)
    else:
        s_dense = s_anchor

    # 2) s_bm25 & z-score 하이브리드 결합
    bm25_q = R3.build_bm25_query(q_text, mq_text, verified_steps=verified_steps)
    s_bm25 = ctx.bm25.score(bm25_q)
    s_comb = R3.combine_ml_bm25_scores(s_dense, s_bm25, valid_new, float(alpha))

    # 3) P_keep = dedup(P_anchor + pool_1[:k_keep]) <= keep_cap 선배치 후 잔여 예산 신규 회수
    selected, seen, used = [], set(), 0
    k_int = max(0, int(k_keep))
    keep_cands = list(anchor_idxs or []) + (list(pool_1[:k_int]) if (k_int > 0 and pool_1) else [])
    for pi in keep_cands:
        pi = int(pi)
        if pi in seen:
            continue
        nt = int(ntok[pi])
        if used + nt > keep_lim:
            continue
        seen.add(pi)
        selected.append(pi)
        used += nt

    if used < W - 100 and bool(valid_new.any()):
        order = np.argsort(-np.where(valid_new, s_comb, -np.inf), kind="mergesort")
        stop_hi = int(W * 0.94)
        for p in order:
            p = int(p)
            if not valid_new[p]:
                break
            if p in seen:
                continue
            nt = int(ntok[p])
            if used + nt > W:
                if used >= stop_hi:
                    break
                continue
            seen.add(p)
            selected.append(p)
            used += nt
            if used >= W - 100:
                break

    return selected, int(used), int(keep_lim)


# ------------------------------ 다중 라운드 실행 루프 & 채점 레코드 ------------------------------
def _score_p4_record(q, best, opened_pools, cond_name, r_max, use_m2, mask_mode, dense_mode,
                     triggered, stopped_at_round, closed_best, last_pool,
                     peak_ptok, cum_ptok, cum_flops, ret_sec_tot, aud_sec_tot,
                     later_reader_sec, reader1_sec, note_toks_by_r, pas_toks_by_r):
    opened_flat = []
    seen_op = set()
    for plist in opened_pools:
        for pi in plist:
            pi = int(pi)
            if pi not in seen_op:
                seen_op.add(pi)
                opened_flat.append(pi)

    sc_l = M2.score_one(
        q, best["ans"], best["cites"], best["pid2pool"], best["pool"], opened_pool_idxs=opened_flat,
    )
    sc_s = M2.score_one(
        q, best["ans_strict"], best["cites"], best["pid2pool"], best["pool"], opened_pool_idxs=opened_flat,
    )
    gold_set = set(q["chain_pool"])
    last_set = set(int(x) for x in last_pool)
    last_rec = len(gold_set & last_set) / max(1, len(gold_set))
    last_comp = 1.0 if gold_set <= last_set else 0.0

    tot_sec = float(ret_sec_tot + reader1_sec + aud_sec_tot + later_reader_sec)
    return {
        "qid": q["qid"],
        "hop": int(q["hop"]),
        "comp": q["comp"],
        "cond": str(cond_name),
        "r_max": int(r_max),
        "use_m2": bool(use_m2),
        "mask_mode": str(mask_mode),
        "dense_mode": str(dense_mode),
        "budget": WM_BUDGET,
        "passage_tokens": int(best["pas_tok"]),
        "answer_pred": best["ans"],
        "answer_strict": best["ans_strict"],
        "em_strict": float(sc_s["em"]),
        "f1_strict": float(sc_s["f1"]),
        "citations": list(best["cites"]),
        "json_ok": bool(best["json_ok"]),
        "gold": q["answer"],
        "triggered": bool(triggered),
        "adopted_later_round": bool(best["round"] > 1),
        "best_round": int(best["round"]),
        "stopped_at_round": int(stopped_at_round),
        "closed_best": bool(closed_best),
        "last_pool_awm_rec": float(last_rec),
        "last_pool_awm_complete": float(last_comp),
        "active_prompt_tokens": int(peak_ptok),
        "final_prompt_tokens": int(peak_ptok),
        "peak_active_prompt_tokens": int(peak_ptok),
        "cumulative_active_prompt_tokens": int(cum_ptok),
        "attn_flops_proxy": int(cum_flops),
        "cumulative_attn_flops_proxy": int(cum_flops),
        "theoretical_kv_mib": M2.kv_mib_from_tokens(peak_ptok),
        "peak_theoretical_kv_mib": M2.kv_mib_from_tokens(peak_ptok),
        "note_tokens_by_round": dict(note_toks_by_r),
        "passage_tokens_by_round": dict(pas_toks_by_r),
        "retrieval_seconds": float(ret_sec_tot),
        "audit_seconds": float(aud_sec_tot),
        "reader_seconds": float(reader1_sec + later_reader_sec),
        "later_reader_seconds": float(later_reader_sec),
        "extract_seconds": 0.0,
        "total_seconds": tot_sec,
        **sc_l,
    }


def run_p4_loop(ctx, qsel, wm2k_by_qi, c0_by_qid, aud1_by_qi, q0_by_qi, scorer, tok,
                r_max, use_m2, mask_mode, dense_mode, cond_name, ret_sec_per_q,
                p3_cfg=None, qwen=None, snapshot_r2_cond_name=None,
                batch_reader_fn=None, batch_audit_fn=None):
    """P4 / P4a / P4b(+P4b@R2 스냅샷) 통합 다중 라운드 실행기."""
    cfg = p3_cfg or _load_p3_locked_cfg()
    k_keep = int(cfg["k_keep"])
    alpha = float(cfg["alpha"])

    if batch_reader_fn is None:
        assert qwen is not None, "qwen 또는 batch_reader_fn 필수"

        def batch_reader_fn(items):
            prompts = [it["prompt"] for it in items]
            outs, ptoks, secs = qwen.generate(
                prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=8, max_tokens_batch=12000, chunk_size=64,
            )
            res = []
            for k, it in enumerate(items):
                pf = it["prefill"]
                ans_l, ok_l = M2.extract_lenient_a(pf, outs[k])
                ans_s, cites, _, ok_s = M2.parse_final_output(pf, outs[k])
                res.append({
                    "ans": ans_l, "ans_strict": ans_s, "cites": list(cites),
                    "json_ok": bool(ok_s or ok_l), "ptok": int(ptoks[k]), "sec": float(secs[k]),
                })
            return res

    if batch_audit_fn is None:
        assert qwen is not None, "qwen 또는 batch_audit_fn 필수"

        def batch_audit_fn(items):
            prompts, pfs, a_p2ps, c_pidxs_list = [], [], [], []
            for it in items:
                cb, a_p2p, c_pidxs = PM.build_audit_cited_blocks(
                    ctx.paras, it["pool"], it["cites"], max_cited_tokens=MAX_CITED_TOKENS,
                    pid2pool_p1=it["pid2pool"], extra_prefix_pool_idxs=it["extra_pref"],
                )
                pr, pf = PM.build_audit_prompt(ctx.qs[it["qi"]]["question"], cb, it["ans"])
                prompts.append(pr)
                pfs.append(pf)
                a_p2ps.append(a_p2p)
                c_pidxs_list.append(c_pidxs)
            outs, ptoks, secs = qwen.generate(
                prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=8, max_tokens_batch=12000, chunk_size=64,
            )
            res = []
            for k, it in enumerate(items):
                aud = PM.parse_audit_output(
                    pfs[k], outs[k], a_p2ps[k], it["ans"], c_pidxs_list[k], ctx.qs[it["qi"]]["question"],
                )
                aud["cited_pool_idxs"] = c_pidxs_list[k]
                aud["audit_prompt_tokens"] = int(ptoks[k])
                aud["audit_seconds"] = float(secs[k])
                res.append(aud)
            return res

    # Round 1 (C0 + Stage A 감사) 상태 초기화
    states = {}
    for qi in qsel:
        q = ctx.qs[qi]
        c0_r = c0_by_qid[q["qid"]]
        pool_1, pas_tok_1 = wm2k_by_qi[qi]
        _, pid2pool_1 = M2.blocks_from_pool(ctx.paras, pool_1)
        aud1 = aud1_by_qi[qi]
        a1 = str(c0_r["answer_pred"]).strip()
        a1_s = str(c0_r.get("answer_strict", a1)).strip()
        cites_1 = list(c0_r.get("citations", []))
        cited_1_pool = [pid2pool_1[c] for c in cites_1 if c in pid2pool_1]
        p1_ptok = int(c0_r.get("active_prompt_tokens", c0_r.get("final_prompt_tokens", 0)))
        aud1_ptok = int(aud1["audit_prompt_tokens"])
        trig = bool(aud1["triggered"])

        anchor_1 = []
        if trig:
            anchor_1, _ = R3.select_anchor_pool(
                aud1, aud1["cited_pool_idxs"], ctx.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
            )

        states[qi] = {
            "pool_1": list(pool_1),
            "cited_1_pool": cited_1_pool,
            "opened_pools": [list(pool_1)],
            "opened_later_pools": [],
            "last_pool": list(pool_1),
            "triggered": trig,
            "active": trig,
            "stopped_at_round": 1,
            "closed_best": bool(aud1["chain_closed"]) if not trig else False,
            "anchor": anchor_1,
            "state_aud": aud1,
            "mq_next": str(aud1.get("missing_query", "")),
            "best": {
                "round": 1, "ans": a1, "ans_strict": a1_s, "cites": cites_1,
                "pool": list(pool_1), "pid2pool": pid2pool_1, "pas_tok": int(pas_tok_1),
                "json_ok": bool(c0_r.get("json_ok", True)),
                "vcount": len(aud1.get("verified_pool_idxs", [])),
                "closed": bool(aud1["chain_closed"]),
            },
            "peak_ptok": max(p1_ptok, aud1_ptok),
            "cum_ptok": p1_ptok + aud1_ptok,
            "cum_flops": p1_ptok * p1_ptok + aud1_ptok * aud1_ptok,
            "ret_sec_tot": float(c0_r.get("retrieval_seconds", ret_sec_per_q)),
            "aud_sec_tot": float(aud1["audit_seconds"]),
            "reader1_sec": float(c0_r.get("reader_seconds", 0.0)),
            "later_reader_sec": 0.0,
            "note_toks_by_r": {"1": 0},
            "pas_toks_by_r": {"1": int(pas_tok_1)},
        }

    r2_snapshot_recs = None
    peak_alloc, peak_res = 0.0, 0.0
    n_audit_calls = 0

    for r in range(2, int(r_max) + 1):
        active_qis = [qi for qi in qsel if states[qi]["active"]]
        if not active_qis:
            break

        # 1) 재회수 및 프롬프트 구성
        round_items = []
        round_meta = {}
        for qi in active_qis:
            st = states[qi]
            saud = st["state_aud"]
            t_rr = time.time()
            if use_m2:
                pas_budget, keep_cap, _ = estimate_m2_passage_budget(
                    tok, saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                    saud.get("missing_link", ""), st["mq_next"], st["anchor"],
                )
            else:
                pas_budget = WM_BUDGET
                keep_cap = min(MAX_KEEP_CAP, pas_budget - RESERVE_SAFE_FLOOR)

            pool_r, pas_tok_r, _ = re_retrieve_p4(
                ctx, scorer, qi, st["pool_1"], st["cited_1_pool"], st["opened_later_pools"],
                st["anchor"], st["mq_next"], q0_by_qi[qi],
                mask_mode=mask_mode, dense_mode=dense_mode,
                passage_budget=pas_budget, keep_cap=keep_cap, alpha=alpha, k_keep=k_keep,
                verified_steps=saud.get("verified_steps"),
            )
            rr_sec = time.time() - t_rr
            blocks_r, pid2pool_r = M2.blocks_from_pool(ctx.paras, pool_r)
            if use_m2:
                prompt_r, prefill_r, _, actual_note_tok_r, _ = remap_and_format_m2_note(
                    tok, ctx.qs[qi]["question"], blocks_r,
                    saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                    saud.get("missing_link", ""), st["mq_next"],
                    pool_r, pas_tok_r,
                )
            else:
                prompt_r, prefill_r = build_p4_reduced_prompt(ctx.qs[qi]["question"], blocks_r, None, use_m2=False)
                actual_note_tok_r = 0

            round_items.append({"qi": qi, "prompt": prompt_r, "prefill": prefill_r})
            round_meta[qi] = {
                "pool": pool_r, "pid2pool": pid2pool_r, "pas_tok": pas_tok_r,
                "rr_sec": rr_sec, "note_tok": actual_note_tok_r,
            }

        # 2) 독해 생성
        gen_outs = batch_reader_fn(round_items)
        a_alloc, a_res = _read_vram()
        peak_alloc, peak_res = max(peak_alloc, a_alloc), max(peak_res, a_res)

        reader_by_qi = {}
        audit_items = []
        audit_need_flags = {}  # (qi -> (need_promote_audit, same_ans, best_bad, ar_bad))
        for k, it in enumerate(round_items):
            qi = it["qi"]
            st = states[qi]
            rm = round_meta[qi]
            go = gen_outs[k]
            reader_by_qi[qi] = go

            st["opened_pools"].append(list(rm["pool"]))
            st["opened_later_pools"].append(list(rm["pool"]))
            st["last_pool"] = list(rm["pool"])
            st["ret_sec_tot"] += float(rm["rr_sec"])
            st["later_reader_sec"] += float(go["sec"])
            pt = int(go["ptok"])
            st["peak_ptok"] = max(st["peak_ptok"], pt)
            st["cum_ptok"] += pt
            st["cum_flops"] += pt * pt
            st["note_toks_by_r"][str(r)] = int(rm["note_tok"])
            st["pas_toks_by_r"][str(r)] = int(rm["pas_tok"])

            best_bad = _is_bad_ans(st["best"]["ans"])
            ar_bad = _is_bad_ans(go["ans"])
            same_ans = (not best_bad) and (not ar_bad) and (
                normalize_answer(go["ans"]) == normalize_answer(st["best"]["ans"])
            )
            need_promote_audit = (not best_bad) and (not ar_bad) and (not same_ans)
            need_round_audit = (r < int(r_max)) or need_promote_audit
            audit_need_flags[qi] = (need_promote_audit, same_ans, best_bad, ar_bad)
            if need_round_audit:
                audit_items.append({
                    "qi": qi, "pool": rm["pool"], "cites": go["cites"],
                    "pid2pool": rm["pid2pool"], "ans": go["ans"],
                    "extra_pref": st["anchor"],
                })

        # 3) Stage A 연쇄 감사
        aud_by_qi_r = {}
        if audit_items:
            if r == 2 and snapshot_r2_cond_name is not None:
                # P4b@R2 == P3 배치·패딩 결정론 일치를 위해 승격 검정 하위배치를 P3와 동일 순서로 분리 실행
                prom_items = [it for it in audit_items if audit_need_flags[it["qi"]][0]]
                cont_items = [it for it in audit_items if not audit_need_flags[it["qi"]][0]]
                aud_pairs = []
                if prom_items:
                    for it, ao in zip(prom_items, batch_audit_fn(prom_items)):
                        aud_pairs.append((it, ao))
                if cont_items:
                    for it, ao in zip(cont_items, batch_audit_fn(cont_items)):
                        aud_pairs.append((it, ao))
                n_audit_calls += len(audit_items)
                a_alloc2, a_res2 = _read_vram()
                peak_alloc, peak_res = max(peak_alloc, a_alloc2), max(peak_res, a_res2)
                for it, ao in aud_pairs:
                    aud_by_qi_r[it["qi"]] = ao
            else:
                aud_outs = batch_audit_fn(audit_items)
                n_audit_calls += len(audit_items)
                a_alloc2, a_res2 = _read_vram()
                peak_alloc, peak_res = max(peak_alloc, a_alloc2), max(peak_res, a_res2)
                for k, it in enumerate(audit_items):
                    aud_by_qi_r[it["qi"]] = aud_outs[k]

        # 4) 단조 best_so_far 승격 + P4b@R2 스냅샷 + 비축소 앵커 + 조기 종료
        snap_extra = {}
        for qi in active_qis:
            st = states[qi]
            rm = round_meta[qi]
            go = reader_by_qi[qi]
            need_promote_audit, same_ans, best_bad, ar_bad = audit_need_flags[qi]
            aud_r = aud_by_qi_r.get(qi)

            # P4b@R2 스냅샷용 (r==2 직후 P3 verified_upgrade 와 정확히 같은 자원/승격 기록 보존)
            if r == 2 and snapshot_r2_cond_name is not None:
                snap_extra[qi] = {
                    "aud_sec": float(aud_r["audit_seconds"]) if (need_promote_audit and aud_r) else 0.0,
                    "aud_ptok": int(aud_r["audit_prompt_tokens"]) if (need_promote_audit and aud_r) else 0,
                }

            if aud_r is not None:
                apt = int(aud_r["audit_prompt_tokens"])
                st["aud_sec_tot"] += float(aud_r["audit_seconds"])
                st["peak_ptok"] = max(st["peak_ptok"], apt)
                st["cum_ptok"] += apt
                st["cum_flops"] += apt * apt

            # 단조 best_so_far 승격 (verified_upgrade 규칙)
            promote = False
            if best_bad and (not ar_bad):
                promote = True
            elif need_promote_audit and aud_r is not None:
                promote = bool(aud_r["chain_closed"]) or (
                    len(aud_r.get("verified_pool_idxs", [])) > int(st["best"]["vcount"])
                )

            if promote:
                new_vc = len(aud_r.get("verified_pool_idxs", [])) if aud_r is not None else st["best"]["vcount"]
                new_cl = bool(aud_r["chain_closed"]) if aud_r is not None else False
                st["best"] = {
                    "round": r, "ans": go["ans"], "ans_strict": go["ans_strict"],
                    "cites": list(go["cites"]), "pool": list(rm["pool"]),
                    "pid2pool": rm["pid2pool"], "pas_tok": int(rm["pas_tok"]),
                    "json_ok": bool(go["json_ok"]), "vcount": int(new_vc), "closed": bool(new_cl),
                }

            # 조기 종료 및 다음 라운드 상태 갱신
            if aud_r is not None and bool(aud_r["chain_closed"]):
                st["closed_best"] = True
                st["active"] = False
                st["stopped_at_round"] = r
            elif r == int(r_max):
                st["active"] = False
                st["stopped_at_round"] = r
            elif aud_r is not None:
                prev_anc_len = len(st["anchor"])
                new_anc, updated = select_non_shrinking_anchor(
                    aud_r, aud_r["cited_pool_idxs"], st["anchor"], ctx.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
                )
                st["anchor"] = new_anc
                if updated:
                    st["state_aud"] = aud_r
                    st["mq_next"] = str(aud_r.get("missing_query", st["mq_next"]))
                elif bool(aud_r.get("json_ok", False)) and str(aud_r.get("missing_query", "")).strip():
                    st["mq_next"] = str(aud_r["missing_query"]).strip()

        # P4b@R2 스냅샷 직렬화 (r==2 종료 시점)
        if r == 2 and snapshot_r2_cond_name is not None:
            r2_recs = []
            for qi in qsel:
                st = states[qi]
                q = ctx.qs[qi]
                if not st["triggered"]:
                    rec2 = _score_p4_record(
                        q, st["best"], st["opened_pools"][:1], snapshot_r2_cond_name, 2, False,
                        mask_mode, dense_mode, False, 1, st["closed_best"], st["pool_1"],
                        st["peak_ptok"], st["cum_ptok"], st["cum_flops"],
                        st["ret_sec_tot"], st["aud_sec_tot"], 0.0, st["reader1_sec"],
                        {"1": 0}, {"1": st["pas_toks_by_r"]["1"]},
                    )
                else:
                    c0_r = c0_by_qid[q["qid"]]
                    aud1 = aud1_by_qi[qi]
                    p1_ptok = int(c0_r.get("active_prompt_tokens", c0_r.get("final_prompt_tokens", 0)))
                    a1_ptok = int(aud1["audit_prompt_tokens"])
                    p2_ptok = int(reader_by_qi[qi]["ptok"])
                    a2_ptok = int(snap_extra[qi]["aud_ptok"])
                    pk2 = max(p1_ptok, a1_ptok, p2_ptok, a2_ptok)
                    cm2 = p1_ptok + a1_ptok + p2_ptok + a2_ptok
                    fl2 = p1_ptok ** 2 + a1_ptok ** 2 + p2_ptok ** 2 + a2_ptok ** 2
                    rec2 = _score_p4_record(
                        q, st["best"], st["opened_pools"][:2], snapshot_r2_cond_name, 2, False,
                        mask_mode, dense_mode, True, 2, st["best"]["closed"], round_meta[qi]["pool"],
                        pk2, cm2, fl2,
                        float(c0_r.get("retrieval_seconds", ret_sec_per_q)) + float(round_meta[qi]["rr_sec"]),
                        float(aud1["audit_seconds"]) + float(snap_extra[qi]["aud_sec"]),
                        float(reader_by_qi[qi]["sec"]), st["reader1_sec"],
                        {"1": 0, "2": 0}, {"1": st["pas_toks_by_r"]["1"], "2": round_meta[qi]["pas_tok"]},
                    )
                r2_recs.append(rec2)
            r2_snapshot_recs = r2_recs

    final_recs = [
        _score_p4_record(
            ctx.qs[qi], states[qi]["best"], states[qi]["opened_pools"], cond_name, r_max, use_m2,
            mask_mode, dense_mode, states[qi]["triggered"], states[qi]["stopped_at_round"],
            states[qi]["closed_best"], states[qi]["last_pool"],
            states[qi]["peak_ptok"], states[qi]["cum_ptok"], states[qi]["cum_flops"],
            states[qi]["ret_sec_tot"], states[qi]["aud_sec_tot"],
            states[qi]["later_reader_sec"], states[qi]["reader1_sec"],
            states[qi]["note_toks_by_r"], states[qi]["pas_toks_by_r"],
        )
        for qi in qsel
    ]
    return {
        "recs": final_recs,
        "r2_snapshot_recs": r2_snapshot_recs,
        "peak_alloc_mib": peak_alloc,
        "peak_res_mib": peak_res,
        "n_audit_calls": n_audit_calls,
    }


# ------------------------------ 통계 검정 · 라운드 진단 · 가설 판정 ------------------------------
def _exact_binom_one_sided(k, n):
    if n <= 0:
        return 1.0
    p = 0.0
    for i in range(int(k), int(n) + 1):
        p += math.comb(int(n), i) * (0.5 ** int(n))
    return float(min(1.0, p))


def _exact_binom_two_sided(k1, k2):
    n = int(k1) + int(k2)
    if n <= 0:
        return 1.0
    return float(min(1.0, 2.0 * _exact_binom_one_sided(max(int(k1), int(k2)), n)))


def compute_paired_wlt_sign_mcnemar(recs_a, recs_b, qlist):
    ma = {r["qid"]: r for r in recs_a}
    mb = {r["qid"]: r for r in recs_b}
    f1_a = np.asarray([float(ma[q["qid"]]["f1"]) for q in qlist], dtype=np.float64)
    f1_b = np.asarray([float(mb[q["qid"]]["f1"]) for q in qlist], dtype=np.float64)
    em_a = np.asarray([float(ma[q["qid"]]["em"]) for q in qlist], dtype=np.float64)
    em_b = np.asarray([float(mb[q["qid"]]["em"]) for q in qlist], dtype=np.float64)

    f1_w = int((f1_a > f1_b + 1e-9).sum())
    f1_l = int((f1_b > f1_a + 1e-9).sum())
    f1_t = int(len(qlist) - f1_w - f1_l)

    em_10 = int(((em_a >= 1.0) & (em_b < 1.0)).sum())
    em_01 = int(((em_a < 1.0) & (em_b >= 1.0)).sum())
    em_tie = int(len(qlist) - em_10 - em_01)

    return {
        "n": int(len(qlist)),
        "f1": {
            "mean_a": float(f1_a.mean() * 100.0) if len(qlist) else 0.0,
            "mean_b": float(f1_b.mean() * 100.0) if len(qlist) else 0.0,
            "diff_pp": float((f1_a - f1_b).mean() * 100.0) if len(qlist) else 0.0,
            "wins": f1_w,
            "losses": f1_l,
            "ties": f1_t,
            "p_sign_one_sided": _exact_binom_one_sided(f1_w, f1_w + f1_l),
            "p_sign_two_sided": _exact_binom_two_sided(f1_w, f1_l),
        },
        "em": {
            "mean_a": float(em_a.mean() * 100.0) if len(qlist) else 0.0,
            "mean_b": float(em_b.mean() * 100.0) if len(qlist) else 0.0,
            "diff_pp": float((em_a - em_b).mean() * 100.0) if len(qlist) else 0.0,
            "wins_10": em_10,
            "losses_01": em_01,
            "ties": em_tie,
            "p_mcnemar_exact_one_sided": _exact_binom_one_sided(em_10, em_10 + em_01),
            "p_mcnemar_exact_two_sided": _exact_binom_two_sided(em_10, em_01),
        },
    }


def compute_4h_non_c16205_breakdown(recs_a, recs_b, q600):
    q_sub = [q for q in q600 if int(q["hop"]) == 4 and q["comp"] != "C16205"]
    ma = {r["qid"]: r for r in recs_a}
    mb = {r["qid"]: r for r in recs_b}
    by_comp = {}
    for comp_id in NON_C16205_COMPS:
        qc = [q for q in q_sub if q["comp"] == comp_id]
        if not qc:
            continue
        stat = compute_paired_wlt_sign_mcnemar(recs_a, recs_b, qc)
        stat["awm_comp_a"] = float(np.mean([ma[q["qid"]]["active_wm_complete"] for q in qc])) * 100.0
        stat["awm_comp_b"] = float(np.mean([mb[q["qid"]]["active_wm_complete"] for q in qc])) * 100.0
        stat["opened_comp_a"] = float(np.mean([ma[q["qid"]]["opened_complete"] for q in qc])) * 100.0
        stat["opened_comp_b"] = float(np.mean([mb[q["qid"]]["opened_complete"] for q in qc])) * 100.0
        by_comp[comp_id] = stat
    return {
        "n": len(q_sub),
        "overall": compute_paired_wlt_sign_mcnemar(recs_a, recs_b, q_sub),
        "by_component": by_comp,
    }


def compute_round_diagnostics(recs):
    if not recs:
        return {}

    def _dist(rs, key):
        n = max(1, len(rs))
        return {
            str(r): {
                "count": int(sum(1 for x in rs if int(x.get(key, 1)) == r)),
                "pct": float(sum(1 for x in rs if int(x.get(key, 1)) == r) / n * 100.0),
            }
            for r in (1, 2, 3, 4)
        }

    def _slice_diag(rs):
        trig = [x for x in rs if x.get("triggered", False)]
        return {
            "n": len(rs),
            "trigger_rate_pct": float(np.mean([x.get("triggered", False) for x in rs])) * 100.0 if rs else 0.0,
            "adopted_later_rate_pct": float(np.mean([x.get("adopted_later_round", False) for x in rs])) * 100.0 if rs else 0.0,
            "closed_best_rate_pct": float(np.mean([x.get("closed_best", False) for x in rs])) * 100.0 if rs else 0.0,
            "mean_rounds_all": float(np.mean([x.get("stopped_at_round", 1) for x in rs])) if rs else 0.0,
            "mean_rounds_triggered": float(np.mean([x.get("stopped_at_round", 1) for x in trig])) if trig else 0.0,
            "stopped_at_round_dist": _dist(rs, "stopped_at_round"),
            "best_round_dist": _dist(rs, "best_round"),
            "mean_peak_active_prompt_tokens": float(np.mean([x["peak_active_prompt_tokens"] for x in rs])) if rs else 0.0,
            "mean_cumulative_active_prompt_tokens": float(np.mean([x["cumulative_active_prompt_tokens"] for x in rs])) if rs else 0.0,
            "mean_cumulative_attn_flops_proxy": float(np.mean([x["cumulative_attn_flops_proxy"] for x in rs])) if rs else 0.0,
            "last_pool_awm_comp_pct": float(np.mean([x.get("last_pool_awm_complete", x["active_wm_complete"]) for x in rs])) * 100.0 if rs else 0.0,
            "opened_comp_pct": float(np.mean([x["opened_complete"] for x in rs])) * 100.0 if rs else 0.0,
        }

    out = {"overall": _slice_diag(recs), "by_hop": {}}
    for h in (2, 3, 4):
        out["by_hop"][str(h)] = _slice_diag([x for x in recs if x["hop"] == h])
    out["by_hop"]["3+4"] = _slice_diag([x for x in recs if x["hop"] in (3, 4)])
    out["4h_non_C16205"] = _slice_diag([x for x in recs if x["hop"] == 4 and x["comp"] != "C16205"])
    return out


def _aggregate_p4_cond(recs, mem_map, cond_name, r_max, use_m2, mask_mode, dense_mode,
                       peak_alloc=None, peak_res=None, extra=None):
    diag = compute_round_diagnostics(recs)
    ov = diag["overall"]
    h34 = diag["by_hop"]["3+4"]
    merged_extra = {
        "cond": cond_name,
        "r_max": int(r_max),
        "use_m2": bool(use_m2),
        "mask_mode": mask_mode,
        "dense_mode": dense_mode,
        "budget": WM_BUDGET,
        "round_diagnostics": diag,
        "trigger_rate_pct": ov["trigger_rate_pct"],
        "adopted_later_rate_pct": ov["adopted_later_rate_pct"],
        "opened_comp_all": ov["opened_comp_pct"],
        "opened_comp_34h": h34["opened_comp_pct"],
        "mean_rounds_all": ov["mean_rounds_all"],
        "mean_rounds_triggered": ov["mean_rounds_triggered"],
        "mean_peak_active_prompt_tokens": ov["mean_peak_active_prompt_tokens"],
        "mean_cumulative_active_prompt_tokens": ov["mean_cumulative_active_prompt_tokens"],
        "mean_cumulative_attn_flops_proxy": ov["mean_cumulative_attn_flops_proxy"],
    }
    if extra:
        merged_extra.update(extra)
    return M2.score_and_aggregate(
        recs, mem_map=mem_map, peak_alloc_mib=peak_alloc, peak_res_mib=peak_res, extra=merged_extra,
    )


def build_p4_bootstrap_suite(cond_recs, q600, mem_map):
    """53성분 군집 부트스트랩 (10,000회, seed=20261207) 전 슬라이스 비교 산출."""
    nm_set = {qid for qid, em in mem_map.items() if em < 1.0} if mem_map else set()
    slices = {
        "overall": q600,
        "non_memorized": [q for q in q600 if q["qid"] in nm_set] if nm_set else [],
        "3+4h": [q for q in q600 if int(q["hop"]) in (3, 4)],
        "non_memorized_3+4h": [q for q in q600 if int(q["hop"]) in (3, 4) and q["qid"] in nm_set] if nm_set else [],
        "2h": [q for q in q600 if int(q["hop"]) == 2],
        "3h": [q for q in q600 if int(q["hop"]) == 3],
        "4h": [q for q in q600 if int(q["hop"]) == 4],
        "4h_C16205": [q for q in q600 if int(q["hop"]) == 4 and q["comp"] == "C16205"],
        "4h_non_C16205": [q for q in q600 if int(q["hop"]) == 4 and q["comp"] != "C16205"],
    }
    pairs = [
        ("P4_vs_P3", "P4", "P3"),
        ("P4a_vs_P3", "P4a", "P3"),
        ("P4a_vs_P4b_R2", "P4a", "P4b@R2"),
        ("P4b_vs_P4b_R2", "P4b", "P4b@R2"),
        ("P4_vs_P4a", "P4", "P4a"),
        ("P4_vs_P4b", "P4", "P4b"),
        ("P4_vs_P4b_R2", "P4", "P4b@R2"),
        ("P4_vs_C0", "P4", "C0"),
        ("P4_vs_C1", "P4", "C1"),
        ("P4_vs_C2", "P4", "C2"),
    ]
    out = {}
    for pname, ka, kb in pairs:
        ra, rb = cond_recs[ka], cond_recs[kb]
        entry = {}
        for sname, qsub in slices.items():
            if not qsub:
                continue
            entry[sname + "_f1"] = M2.bootstrap_vs(ra, rb, qsub, metric="f1", n_boot=10000)
            entry[sname + "_em"] = M2.bootstrap_vs(ra, rb, qsub, metric="em", n_boot=10000)
        entry["overall_awm_comp"] = M2.bootstrap_vs(ra, rb, slices["overall"], metric="active_wm_complete", n_boot=10000)
        entry["3+4h_awm_comp"] = M2.bootstrap_vs(ra, rb, slices["3+4h"], metric="active_wm_complete", n_boot=10000)
        entry["overall_opened_comp"] = M2.bootstrap_vs(ra, rb, slices["overall"], metric="opened_complete", n_boot=10000)
        entry["3+4h_opened_comp"] = M2.bootstrap_vs(ra, rb, slices["3+4h"], metric="opened_complete", n_boot=10000)
        out[pname] = entry
    return out


def evaluate_p4_hypotheses(boot, non_c16205_p4_vs_p3):
    return {
        "H4_1a_p4_vs_p3_overall_superior": bool(boot["P4_vs_P3"]["overall_f1"]["superior"]),
        "H4_1a_p4_vs_p3_34h_superior": bool(boot["P4_vs_P3"]["3+4h_f1"]["superior"]),
        "H4_1a_p4_vs_p3_4h_non_c16205_f1_diff_pp": float(non_c16205_p4_vs_p3["overall"]["f1"]["diff_pp"]),
        "H4_1a_p4_vs_p3_4h_non_c16205_p_sign_two": float(non_c16205_p4_vs_p3["overall"]["f1"]["p_sign_two_sided"]),
        "H4_1b_m2_at_r2_p4a_vs_p4b_r2_34h_superior": bool(boot["P4a_vs_P4b_R2"]["3+4h_f1"]["superior"]),
        "H4_1b_m2_at_r2_p4a_vs_p3_34h_superior": bool(boot["P4a_vs_P3"]["3+4h_f1"]["superior"]),
        "H4_1c_rmax4_no_m2_p4b_vs_p4b_r2_34h_superior": bool(boot["P4b_vs_P4b_R2"]["3+4h_f1"]["superior"]),
        "H4_2a_p4_vs_p4a_34h_superior": bool(boot["P4_vs_P4a"]["3+4h_f1"]["superior"]),
        "H4_2a_p4_vs_p4b_34h_superior": bool(boot["P4_vs_P4b"]["3+4h_f1"]["superior"]),
        "p4_vs_c2_overall_superior": bool(boot["P4_vs_C2"]["overall_f1"]["superior"]),
        "p4_vs_c2_34h_superior": bool(boot["P4_vs_C2"]["3+4h_f1"]["superior"]),
    }


def _pr_slices(recs_cond, recs_ref, q34, q_nm):
    out = {"all": PM.compute_preservation_rescue_matrix(recs_cond, recs_ref)}
    q34_set = {q["qid"] for q in q34}
    out["3+4hop"] = PM.compute_preservation_rescue_matrix(
        [r for r in recs_cond if r["qid"] in q34_set],
        [r for r in recs_ref if r["qid"] in q34_set],
    )
    if q_nm:
        nm_set = {q["qid"] for q in q_nm}
        out["non_memorized"] = PM.compute_preservation_rescue_matrix(
            [r for r in recs_cond if r["qid"] in nm_set],
            [r for r in recs_ref if r["qid"] in nm_set],
        )
    return out


# ------------------------------ Stage: tune (probe_dev 2x2) ------------------------------
def stage_tune(args):
    lock_path = E.TUNE_DIR + "/locked_p4_config.json"
    if (not args.allow_rerun) and os.path.exists(lock_path):
        lk = E.jload(lock_path)
        E.log("[tune reuse] locked_p4_config.json 존재: mask=%s dense=%s" % (
            lk["best_mask_mode"], lk["best_dense_mode"]), "p4")
        return lk

    t0 = time.time()
    E.log("=== Stage: tune (probe_dev n=300, 2x2 grid, allow_holdout=False) ===", "p4")
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    qsel = list(range(len(ctx_p.qs)))
    sealed = _load_probe_sealed(ctx_p, qsel)
    p3_cfg = _load_p3_locked_cfg()
    tok = E.get_tokenizer()

    _ = ctx_p.bm25
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_p.paras)
    scorer, q0_by_qi = _load_q0_by_qi(ctx_p, ml, Demb, tau, qsel)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")

    cells = []
    expected_qids = [ctx_p.qs[qi]["qid"] for qi in qsel]
    try:
        for mask_mode, dense_mode in TUNE_CELLS:
            cell_raw = E.RAW_DIR + "/probe_tune_%s_%s.jsonl" % (mask_mode, dense_mode)
            cached = None if args.allow_rerun else _load_jsonl_if_complete(cell_raw, expected_qids)
            t_c = time.time()
            if cached is not None:
                recs = cached
                n_aud = 0
                pk_a, pk_r = None, None
                reused = True
            else:
                res = run_p4_loop(
                    ctx_p, qsel, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"],
                    q0_by_qi, scorer, tok,
                    r_max=R_MAX, use_m2=True, mask_mode=mask_mode, dense_mode=dense_mode,
                    cond_name="p4_tune_%s_%s" % (mask_mode, dense_mode),
                    ret_sec_per_q=sealed["ret_sec_per_q"], p3_cfg=p3_cfg, qwen=qwen,
                )
                recs = res["recs"]
                E.write_jsonl(recs, cell_raw)
                n_aud = res["n_audit_calls"]
                pk_a, pk_r = res["peak_alloc_mib"], res["peak_res_mib"]
                reused = False

            summ = _aggregate_p4_cond(
                recs, None, "p4_%s_%s" % (mask_mode, dense_mode),
                R_MAX, True, mask_mode, dense_mode, peak_alloc=pk_a, peak_res=pk_r,
                extra={"n_audit_calls": n_aud, "wall_seconds": time.time() - t_c, "reused": reused},
            )
            cells.append({
                "mask_mode": mask_mode,
                "dense_mode": dense_mode,
                "overall": summ["overall"],
                "by_hop_34": summ["by_hop"]["3+4"],
                "round_diagnostics": summ["round_diagnostics"],
                "n_audit_calls": n_aud,
                "wall_seconds": summ["wall_seconds"],
                "reused": reused,
            })
            E.log("[tune cell] (%s, %s): 3+4h_F1=%.2f%% all_F1=%.2f%% 3+4h_AWM=%.2f%% (%.1fs)" % (
                mask_mode, dense_mode, summ["by_hop"]["3+4"]["ans_f1"],
                summ["overall"]["ans_f1"], summ["by_hop"]["3+4"]["active_wm_complete"],
                summ["wall_seconds"]), "p4")
    finally:
        qwen.close()
        ml.close()
        del Demb, scorer
        _cleanup_vram()

    # 선정 순위: 1) 3+4h ans_F1 -> 2) overall ans_F1 -> 3) final_awm_comp_34h
    best_cell = max(
        cells,
        key=lambda c: (
            float(c["by_hop_34"]["ans_f1"]),
            float(c["overall"]["ans_f1"]),
            float(c["by_hop_34"]["active_wm_complete"]),
        ),
    )
    c0_probe_list = [sealed["c0_by_qid"][q["qid"]] for q in ctx_p.qs]
    c0_probe_summ = M2.score_and_aggregate(c0_probe_list)

    locked = {
        "spec": "SPRINT3_P4_SPEC.ko.md",
        "seed": E.SEED,
        "best_mask_mode": best_cell["mask_mode"],
        "best_dense_mode": best_cell["dense_mode"],
        "selection_priority": ["3+4h ans_F1", "overall ans_F1", "final_awm_comp_34h"],
        "p3_base_config": p3_cfg,
        "r_max": R_MAX,
        "max_note_tokens": MAX_NOTE_TOKENS,
        "reserve_safe_floor": RESERVE_SAFE_FLOOR,
        "probe_c0_overall": c0_probe_summ["overall"],
        "probe_c0_34h": c0_probe_summ["by_hop"]["3+4"],
        "all_cells": cells,
        "wall_seconds": time.time() - t0,
    }
    E.jdump(locked, lock_path)
    E.log("=== tune 완료: best=(%s, %s) 3+4h_F1=%.2f%% ===" % (
        locked["best_mask_mode"], locked["best_dense_mode"], best_cell["by_hop_34"]["ans_f1"]), "p4")
    return locked


# ------------------------------ Stage: final (holdout_eval n=600) ------------------------------
def stage_final(args):
    lock_done = E.FINAL_DIR + "/p4_final_done.json"
    out_path = E.FINAL_DIR + "/exp2_p4_final_summary.json"
    if (not args.allow_rerun) and os.path.exists(lock_done) and os.path.exists(out_path):
        E.log("[final reuse] exp2_p4_final_summary.json 존재", "p4")
        return E.jload(out_path)

    locked = E.jload(E.TUNE_DIR + "/locked_p4_config.json")
    best_mask = str(locked["best_mask_mode"])
    best_dense = str(locked["best_dense_mode"])
    p3_cfg = locked["p3_base_config"]

    t_all = time.time()
    E.log("=== Stage: final (holdout_eval n=600, mask=%s dense=%s) ===" % (best_mask, best_dense), "p4")
    ctx_h = D2.load_eval_ctx("hold", allow_holdout=True)
    q600 = ctx_h.qs
    all_idx = list(range(len(q600)))
    expected_qids = [q["qid"] for q in q600]
    sealed = _load_hold_sealed(ctx_h, all_idx)
    mem_map = M2.load_s2_non_memorized_map()
    tok = E.get_tokenizer()

    _ = ctx_h.bm25
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_h.paras)
    scorer, q0_by_qi = _load_q0_by_qi(ctx_h, ml, Demb, tau, all_idx)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")

    def _run_or_load(raw_path, cond_name, r_max, use_m2, snap_path=None, snap_name=None):
        cached = None if args.allow_rerun else _load_jsonl_if_complete(raw_path, expected_qids)
        snap_cached = (
            None if (args.allow_rerun or not snap_path)
            else _load_jsonl_if_complete(snap_path, expected_qids)
        )
        if cached is not None and (snap_path is None or snap_cached is not None):
            return {
                "recs": cached,
                "r2_snapshot_recs": snap_cached,
                "peak_alloc_mib": None,
                "peak_res_mib": None,
                "n_audit_calls": 0,
                "reused": True,
                "wall_seconds": 0.0,
            }
        t_c = time.time()
        res = run_p4_loop(
            ctx_h, all_idx, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"],
            q0_by_qi, scorer, tok,
            r_max=r_max, use_m2=use_m2, mask_mode=best_mask, dense_mode=best_dense,
            cond_name=cond_name, ret_sec_per_q=sealed["ret_sec_per_q"],
            p3_cfg=p3_cfg, qwen=qwen, snapshot_r2_cond_name=snap_name,
        )
        E.write_jsonl(res["recs"], raw_path)
        if snap_path and res["r2_snapshot_recs"] is not None:
            E.write_jsonl(res["r2_snapshot_recs"], snap_path)
        res["reused"] = False
        res["wall_seconds"] = time.time() - t_c
        return res

    try:
        res_p4a = _run_or_load(
            E.RAW_DIR + "/qa_p4a_r2_m2_n600.jsonl", "p4a_r2_m2", r_max=2, use_m2=True,
        )
        res_p4b = _run_or_load(
            E.RAW_DIR + "/qa_p4b_r4_nom2_n600.jsonl", "p4b_r4_nom2", r_max=R_MAX, use_m2=False,
            snap_path=E.RAW_DIR + "/qa_p4b_r2_snapshot_n600.jsonl", snap_name="p4b_r2_snapshot",
        )
        res_p4 = _run_or_load(
            E.RAW_DIR + "/qa_p4_r4_m2_n600.jsonl", "p4_r4_m2", r_max=R_MAX, use_m2=True,
        )
    finally:
        qwen.close()
        ml.close()
        del Demb, scorer
        _cleanup_vram()

    p4b_r2_recs = res_p4b["r2_snapshot_recs"]
    p3_recs = sealed["p3_recs"]

    # (ban_all_opened, anchor_only) 선정 시 P4b@R2 == P3 600/600 전수 일치 단언
    p4b_r2_matches_p3_exact = None
    if best_mask == "ban_all_opened" and best_dense == "anchor_only":
        diffs = []
        p3_by_qid = {r["qid"]: r for r in p3_recs}
        for r2 in p4b_r2_recs:
            rp3 = p3_by_qid[r2["qid"]]
            if (r2["answer_pred"] != rp3["answer_pred"]
                    or list(r2["citations"]) != list(rp3["citations"])
                    or abs(float(r2["f1"]) - float(rp3["f1"])) > 1e-9
                    or abs(float(r2["active_wm_complete"]) - float(rp3["active_wm_complete"])) > 1e-9):
                diffs.append(r2["qid"])
        assert not diffs, "P4b@R2 != P3 불일치 %d건 (예: %s)" % (len(diffs), diffs[:5])
        p4b_r2_matches_p3_exact = True
        E.log("[final] (ban_all_opened, anchor_only) -> P4b@R2 == P3 600/600 전수 일치 확인 완료", "p4")

    cond_recs = {
        "C0": sealed["c0_recs"],
        "C1": sealed["c1_recs"],
        "C2": sealed["c2_recs"],
        "P3": p3_recs,
        "P4a": res_p4a["recs"],
        "P4b@R2": p4b_r2_recs,
        "P4b": res_p4b["recs"],
        "P4": res_p4["recs"],
    }

    cond_summaries = {
        "C0_w2048": M2.score_and_aggregate(sealed["c0_recs"], mem_map=mem_map),
        "C1_samewm_w2048": M2.score_and_aggregate(sealed["c1_recs"], mem_map=mem_map),
        "C2_w4096": M2.score_and_aggregate(sealed["c2_recs"], mem_map=mem_map),
        "P3_reret_w2048": M2.score_and_aggregate(p3_recs, mem_map=mem_map),
        "P4a_r2_m2": _aggregate_p4_cond(
            res_p4a["recs"], mem_map, "p4a_r2_m2", 2, True, best_mask, best_dense,
            peak_alloc=res_p4a["peak_alloc_mib"], peak_res=res_p4a["peak_res_mib"],
            extra={"n_audit_calls": res_p4a["n_audit_calls"], "wall_seconds": res_p4a["wall_seconds"]},
        ),
        "P4b_r2_snapshot": _aggregate_p4_cond(
            p4b_r2_recs, mem_map, "p4b_r2_snapshot", 2, False, best_mask, best_dense,
        ),
        "P4b_r4_nom2": _aggregate_p4_cond(
            res_p4b["recs"], mem_map, "p4b_r4_nom2", R_MAX, False, best_mask, best_dense,
            peak_alloc=res_p4b["peak_alloc_mib"], peak_res=res_p4b["peak_res_mib"],
            extra={"n_audit_calls": res_p4b["n_audit_calls"], "wall_seconds": res_p4b["wall_seconds"]},
        ),
        "P4_r4_m2": _aggregate_p4_cond(
            res_p4["recs"], mem_map, "p4_r4_m2", R_MAX, True, best_mask, best_dense,
            peak_alloc=res_p4["peak_alloc_mib"], peak_res=res_p4["peak_res_mib"],
            extra={"n_audit_calls": res_p4["n_audit_calls"], "wall_seconds": res_p4["wall_seconds"]},
        ),
    }

    boot = build_p4_bootstrap_suite(cond_recs, q600, mem_map)
    non_c16205 = {
        "P4_vs_P3": compute_4h_non_c16205_breakdown(res_p4["recs"], p3_recs, q600),
        "P4_vs_C0": compute_4h_non_c16205_breakdown(res_p4["recs"], sealed["c0_recs"], q600),
        "P4a_vs_P4b_R2": compute_4h_non_c16205_breakdown(res_p4a["recs"], p4b_r2_recs, q600),
        "P4b_vs_P4b_R2": compute_4h_non_c16205_breakdown(res_p4b["recs"], p4b_r2_recs, q600),
        "P4_vs_P4a": compute_4h_non_c16205_breakdown(res_p4["recs"], res_p4a["recs"], q600),
        "P4_vs_P4b": compute_4h_non_c16205_breakdown(res_p4["recs"], res_p4b["recs"], q600),
    }

    q34 = [q for q in q600 if int(q["hop"]) in (3, 4)]
    nm_set = {qid for qid, em in mem_map.items() if em < 1.0} if mem_map else set()
    q_nm = [q for q in q600 if q["qid"] in nm_set] if nm_set else []

    summary = {
        "spec": "SPRINT3_P4_SPEC.ko.md",
        "seed": E.SEED,
        "locked_config": locked,
        "c0_wm2k_bit_exact_verified": True,
        "p4b_r2_matches_p3_exact_600": p4b_r2_matches_p3_exact,
        "conditions": cond_summaries,
        "bootstraps": boot,
        "4h_non_C16205_diagnostics": non_c16205,
        "preservation_rescue": {
            "P4_vs_C0": _pr_slices(res_p4["recs"], sealed["c0_recs"], q34, q_nm),
            "P4_vs_P3": _pr_slices(res_p4["recs"], p3_recs, q34, q_nm),
            "P4a_vs_P3": _pr_slices(res_p4a["recs"], p3_recs, q34, q_nm),
            "P4b_vs_P3": _pr_slices(res_p4b["recs"], p3_recs, q34, q_nm),
        },
        "decision_flags": evaluate_p4_hypotheses(boot, non_c16205["P4_vs_P3"]),
        "wall_seconds": time.time() - t_all,
    }
    E.jdump(summary, out_path)
    E.jdump({"done": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, lock_done)
    E.log("=== final 완료 (%.1fs): P3=%.2f%% P4a=%.2f%% P4b@R2=%.2f%% P4b=%.2f%% P4=%.2f%% ===" % (
        summary["wall_seconds"],
        cond_summaries["P3_reret_w2048"]["overall"]["ans_f1"],
        cond_summaries["P4a_r2_m2"]["overall"]["ans_f1"],
        cond_summaries["P4b_r2_snapshot"]["overall"]["ans_f1"],
        cond_summaries["P4b_r4_nom2"]["overall"]["ans_f1"],
        cond_summaries["P4_r4_m2"]["overall"]["ans_f1"],
    ), "p4")
    return summary


# ------------------------------ Stage: latency (N_30 bs=1) ------------------------------
def stage_latency(args):
    out_path = E.FINAL_DIR + "/LATENCY_P4_BS1_N30.json"
    if (not args.allow_rerun) and os.path.exists(out_path):
        E.log("[latency reuse] LATENCY_P4_BS1_N30.json 존재", "p4")
        return E.jload(out_path)

    locked = E.jload(E.TUNE_DIR + "/locked_p4_config.json")
    best_mask = str(locked["best_mask_mode"])
    best_dense = str(locked["best_dense_mode"])
    p3_cfg = locked["p3_base_config"]
    k_keep = int(p3_cfg["k_keep"])
    alpha = float(p3_cfg["alpha"])

    E.log("=== Stage: latency (N_30, bs=1, mask=%s dense=%s) ===" % (best_mask, best_dense), "p4")
    ctx_h = D2.load_eval_ctx("hold", allow_holdout=True)
    n30_idx = ctx_h.stratified_n30()
    qids = [ctx_h.qs[qi]["qid"] for qi in n30_idx]
    _ = ctx_h.bm25

    t_enc = time.time()
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_h.paras)
    corpus_enc_sec = time.time() - t_enc
    scorer = Q2.MiniLM16KScorer(ml, Demb, tau, ctx_h)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    tok = E.get_tokenizer()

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
        p1, _ = D2.pack_unified_wm(ctx_h, qi, ch, q0, WM_BUDGET, scale="1m")
        ret_s = time.time() - t0
        b1, p2p1 = M2.blocks_from_pool(ctx_h.paras, p1)
        pr1, pf1 = M2.build_final_prompt(ctx_h.qs[qi]["question"], b1)
        o1, _, s1 = qwen.generate([pr1], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1)
        ans1, _ = M2.extract_lenient_a(pf1, o1[0])
        _, cites1, _, _ = M2.parse_final_output(pf1, o1[0])
        return {
            "q0": q0, "p1": p1, "p2p1": p2p1, "ans1": ans1, "cites1": cites1,
            "ret_s": ret_s, "r1_s": float(s1[0]),
        }

    def _run_aud_item(qi, pool, cites, p2p, ans, extra_pref=None):
        cb, a_p2p, c_pidxs = PM.build_audit_cited_blocks(
            ctx_h.paras, pool, cites, max_cited_tokens=MAX_CITED_TOKENS,
            pid2pool_p1=p2p, extra_prefix_pool_idxs=extra_pref,
        )
        pr, pf = PM.build_audit_prompt(ctx_h.qs[qi]["question"], cb, ans)
        o, _, s = qwen.generate([pr], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1)
        aud = PM.parse_audit_output(pf, o[0], a_p2p, ans, c_pidxs, ctx_h.qs[qi]["question"])
        aud["cited_pool_idxs"] = c_pidxs
        return aud, float(s[0])

    def _bench_p4(r_max, use_m2):
        _reset_vram()
        tots, aud1_s, rrs, later_rs, later_as, rounds_l = [], [], [], [], [], []
        trigs = 0
        for qi in n30_idx:
            d = _run_c0_item(qi)
            aud1, a1s = _run_aud_item(qi, d["p1"], d["cites1"], d["p2p1"], d["ans1"])
            trig = PM.is_trigger_needed(aud1, d["ans1"])
            rr_s, lr_s, la_s, stop_r = 0.0, 0.0, 0.0, 1
            if trig:
                trigs += 1
                cited_1 = [d["p2p1"][c] for c in d["cites1"] if c in d["p2p1"]]
                opened_later = []
                anc, _ = R3.select_anchor_pool(
                    aud1, aud1["cited_pool_idxs"], ctx_h.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
                )
                saud, mq = aud1, str(aud1.get("missing_query", ""))
                best_ans, best_vc = d["ans1"], len(aud1.get("verified_pool_idxs", []))
                for r in range(2, r_max + 1):
                    stop_r = r
                    tr0 = time.time()
                    if use_m2:
                        p_bud, k_cap, _ = estimate_m2_passage_budget(
                            tok, saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                            saud.get("missing_link", ""), mq, anc,
                        )
                    else:
                        p_bud, k_cap = WM_BUDGET, min(MAX_KEEP_CAP, WM_BUDGET - RESERVE_SAFE_FLOOR)
                    pool_r, pas_tok_r, _ = re_retrieve_p4(
                        ctx_h, scorer, qi, d["p1"], cited_1, opened_later, anc, mq, d["q0"],
                        mask_mode=best_mask, dense_mode=best_dense,
                        passage_budget=p_bud, keep_cap=k_cap, alpha=alpha, k_keep=k_keep,
                        verified_steps=saud.get("verified_steps"),
                    )
                    opened_later.append(pool_r)
                    br, p2pr = M2.blocks_from_pool(ctx_h.paras, pool_r)
                    if use_m2:
                        pr_r, pf_r, _, _, _ = remap_and_format_m2_note(
                            tok, ctx_h.qs[qi]["question"], br,
                            saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                            saud.get("missing_link", ""), mq, pool_r, pas_tok_r,
                        )
                    else:
                        pr_r, pf_r = build_p4_reduced_prompt(ctx_h.qs[qi]["question"], br, None, use_m2=False)
                    rr_s += time.time() - tr0
                    o_r, _, s_r = qwen.generate(
                        [pr_r], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1,
                    )
                    lr_s += float(s_r[0])
                    ans_r, _ = M2.extract_lenient_a(pf_r, o_r[0])
                    _, cites_r, _, _ = M2.parse_final_output(pf_r, o_r[0])

                    b_bad, a_bad = _is_bad_ans(best_ans), _is_bad_ans(ans_r)
                    same_a = (not b_bad) and (not a_bad) and (normalize_answer(ans_r) == normalize_answer(best_ans))
                    need_p = (not b_bad) and (not a_bad) and (not same_a)
                    aud_r = None
                    if (r < r_max) or need_p:
                        aud_r, a_sec = _run_aud_item(qi, pool_r, cites_r, p2pr, ans_r, extra_pref=anc)
                        la_s += a_sec
                    if b_bad and (not a_bad):
                        best_ans = ans_r
                        if aud_r is not None:
                            best_vc = len(aud_r.get("verified_pool_idxs", []))
                    elif need_p and aud_r is not None:
                        if bool(aud_r["chain_closed"]) or len(aud_r.get("verified_pool_idxs", [])) > best_vc:
                            best_ans = ans_r
                            best_vc = len(aud_r.get("verified_pool_idxs", []))
                    if aud_r is not None and bool(aud_r["chain_closed"]):
                        break
                    if r < r_max and aud_r is not None:
                        anc, upd = select_non_shrinking_anchor(
                            aud_r, aud_r["cited_pool_idxs"], anc, ctx_h.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
                        )
                        if upd:
                            saud = aud_r
                            mq = str(aud_r.get("missing_query", mq))
                        elif bool(aud_r.get("json_ok", False)) and str(aud_r.get("missing_query", "")).strip():
                            mq = str(aud_r["missing_query"]).strip()
            aud1_s.append(a1s)
            rrs.append(rr_s)
            later_rs.append(lr_s)
            later_as.append(la_s)
            rounds_l.append(stop_r)
            tots.append(d["ret_s"] + d["r1_s"] + a1s + rr_s + lr_s + la_s)
        alloc, res = _read_vram()
        _cleanup_vram()
        return {
            "n": len(n30_idx),
            "trigger_rate_pct": float(trigs / max(1, len(n30_idx)) * 100.0),
            "mean_rounds": float(np.mean(rounds_l)),
            "total_seconds": _stats(tots),
            "audit1_seconds": _stats(aud1_s),
            "reret_seconds": _stats(rrs),
            "later_reader_seconds": _stats(later_rs),
            "later_audit_seconds": _stats(later_as),
            "peak_allocated_mib": alloc,
            "peak_reserved_mib": res,
        }

    try:
        # C0 baseline bs=1
        _reset_vram()
        c0_t, c0_r, c0_r1 = [], [], []
        for qi in n30_idx:
            d = _run_c0_item(qi)
            c0_r.append(d["ret_s"])
            c0_r1.append(d["r1_s"])
            c0_t.append(d["ret_s"] + d["r1_s"])
        c0_a, c0_res = _read_vram()
        _cleanup_vram()
        results = {
            "C0_w2048": {
                "n": len(n30_idx), "total_seconds": _stats(c0_t),
                "retrieval_seconds": _stats(c0_r), "reader1_seconds": _stats(c0_r1),
                "peak_allocated_mib": c0_a, "peak_reserved_mib": c0_res,
            },
            "P4a_r2_m2": _bench_p4(2, True),
            "P4b_r4_nom2": _bench_p4(R_MAX, False),
            "P4_r4_m2": _bench_p4(R_MAX, True),
        }
    finally:
        qwen.close()
        ml.close()
        del Demb, scorer
        _cleanup_vram()

    payload = {
        "spec": "SPRINT3_P4_SPEC.ko.md",
        "n": len(n30_idx),
        "bs": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "qids": qids,
        "corpus_index_seconds": float(corpus_enc_sec),
        "locked_config": {"mask_mode": best_mask, "dense_mode": best_dense, **p3_cfg},
        "conditions": results,
    }
    E.jdump(payload, out_path)
    E.log("=== latency 완료: C0=%.2fs P4a=%.2fs P4b=%.2fs P4=%.2fs ===" % (
        results["C0_w2048"]["total_seconds"]["mean"],
        results["P4a_r2_m2"]["total_seconds"]["mean"],
        results["P4b_r4_nom2"]["total_seconds"]["mean"],
        results["P4_r4_m2"]["total_seconds"]["mean"],
    ), "p4")
    return payload


# ------------------------------ Smoke (GPU 2문항) & CPU-Check (CPU 전용 단위검증) ------------------------------
def run_smoke():
    E.log("=== Smoke 시작 (probe_dev 첫 2문항, R_max=4, allow_holdout=False) ===", "p4")
    _reset_vram()
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    qsel = [0, 1]
    sealed = _load_probe_sealed(ctx_p, list(range(len(ctx_p.qs))))
    p3_cfg = _load_p3_locked_cfg()
    tok = E.get_tokenizer()

    _ = ctx_p.bm25
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_p.paras)
    scorer, q0_by_qi = _load_q0_by_qi(ctx_p, ml, Demb, tau, qsel)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    try:
        res_p4 = run_p4_loop(
            ctx_p, qsel, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"],
            q0_by_qi, scorer, tok,
            r_max=R_MAX, use_m2=True, mask_mode="ban_kept_and_rejected", dense_mode="anchor_plus_mq",
            cond_name="smoke_p4", ret_sec_per_q=sealed["ret_sec_per_q"], p3_cfg=p3_cfg, qwen=qwen,
        )
        res_p4b = run_p4_loop(
            ctx_p, qsel, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"],
            q0_by_qi, scorer, tok,
            r_max=R_MAX, use_m2=False, mask_mode="ban_all_opened", dense_mode="anchor_only",
            cond_name="smoke_p4b", ret_sec_per_q=sealed["ret_sec_per_q"], p3_cfg=p3_cfg, qwen=qwen,
            snapshot_r2_cond_name="smoke_p4b_r2",
        )
    finally:
        qwen.close()
        ml.close()
        del Demb, scorer
        _cleanup_vram()

    pk_res = max(res_p4["peak_res_mib"], res_p4b["peak_res_mib"])
    assert pk_res < 14336.0, "VRAM 상한 초과: %.1f MiB >= 14336 MiB" % pk_res
    out = {
        "qids": [ctx_p.qs[i]["qid"] for i in qsel],
        "peak_reserved_mib": pk_res,
        "p4_rounds": [r["stopped_at_round"] for r in res_p4["recs"]],
        "p4b_rounds": [r["stopped_at_round"] for r in res_p4b["recs"]],
        "p4b_r2_count": len(res_p4b["r2_snapshot_recs"] or []),
    }
    E.jdump(out, E.CACHE_DIR + "/smoke_s3p4.json")
    E.log("[smoke PASS] peak_reserved=%.1f MiB (<14336 MiB) p4_rounds=%s" % (pk_res, out["p4_rounds"]), "p4")


def run_cpu_check():
    print("=== s3p4_stepwise.py --cpu-check 시작 ===")
    assert E.CODE_DIR == sys.path[0], "sys.path[0] 우선순위 오류: %s" % sys.path[0]
    assert E.SEED == 20261207

    # 1) Holdout 비허용 가드 확인
    blocked = False
    try:
        D2.load_eval_ctx("hold", allow_holdout=False)
    except Exception:
        blocked = True
    assert blocked, "holdout allow_holdout=False 가드 실패"
    print("[PASS 1/6] holdout allow_holdout=False 차단 및 sys.path/SEED 검증")

    # 2) probe_dev + 봉인 캐시 스키마 정합 검증 (holdout 미접근)
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    qsel_all = list(range(len(ctx_p.qs)))
    sealed_p = _load_probe_sealed(ctx_p, qsel_all)
    assert len(sealed_p["wm2k"]) == 300 and len(sealed_p["c0_by_qid"]) == 300 and len(sealed_p["aud1_by_qi"]) == 300
    print("[PASS 2/6] probe_dev(n=300) 및 봉인 C0/Stage-A 캐시 300/300 정렬 확인")

    # 3) M2 2단계 ID 재매핑, Provisional answer 비노출, 240/2048 예산 및 keep_cap 불변식
    tok = E.get_tokenizer()
    qi0 = 0
    pool_1 = list(sealed_p["wm2k"][qi0][0])
    cited_prev = [pool_1[3], pool_1[1]]  # 역순 배치: audit P0001 -> pool_1[3], audit P0002 -> pool_1[1]
    long_fact = " ".join(["AlphaEntity_%d" % i for i in range(45)])
    vsteps = [
        {"source": "P0001", "fact": long_fact},
        {"source": "P0001", "fact": "BridgeX founded OrganizationY in 1990."},
        {"source": "P0002", "fact": "Unretained entity Z fact."},
    ]
    pool_r = [pool_1[0], pool_1[3], pool_1[2]]  # pool_1[3] 은 pool_r 의 P0002 로 이동, pool_1[1] 은 (unretained)
    pas_tok_r = sum(int(ctx_p.ntok[p]) for p in pool_r)
    pas_budget, keep_cap, res_tok = estimate_m2_passage_budget(
        tok, vsteps, cited_prev, "Who leads OrganizationY?", "OrganizationY leader", [pool_1[3]],
    )
    assert keep_cap == min(1100, pas_budget - 850) and res_tok <= 240
    blocks_r, _ = M2.blocks_from_pool(ctx_p.paras, pool_r)
    pm2, pf, nb, act_tok, kept_cnt = remap_and_format_m2_note(
        tok, ctx_p.qs[qi0]["question"], blocks_r, vsteps, cited_prev,
        "Who leads OrganizationY?", "OrganizationY leader", pool_r, pas_tok_r,
    )
    assert "Provisional" not in pm2
    assert "[P0002] BridgeX founded OrganizationY in 1990." in nb
    assert "[(unretained)] Unretained entity Z fact." in nb
    assert act_tok <= 240 and pas_tok_r + act_tok <= 2048
    # 극한 패킹: 1850토큰 본문 + 긴 사실 -> FIFO 절삭으로 <=2048 엄수 확인
    heavy_pool = list(pool_1[:-1])[:9]
    heavy_pas = sum(int(ctx_p.ntok[p]) for p in heavy_pool)
    while heavy_pas > 1808 and heavy_pool:
        heavy_pool.pop()
        heavy_pas = sum(int(ctx_p.ntok[p]) for p in heavy_pool)
    hb, _ = M2.blocks_from_pool(ctx_p.paras, heavy_pool)
    _, _, _, h_note_tok, _ = remap_and_format_m2_note(
        tok, ctx_p.qs[qi0]["question"], hb, vsteps * 3, cited_prev,
        "Find final headquarters", "OrganizationY headquarters", heavy_pool, heavy_pas,
    )
    assert h_note_tok <= 240 and heavy_pas + h_note_tok <= 2048
    print("[PASS 3/6] M2 2단계 ID 재매핑 + keep_cap=%d + 예산(%d<=240, %d<=2048)" % (
        keep_cap, h_note_tok, heavy_pas + h_note_tok))

    # 4) 비축소 앵커, ban_kept_and_rejected 마스크, anchor_plus_mq 질의 불변성 검증
    anc_prev = [pool_1[0], pool_1[1]]
    aud_shrink = {"json_ok": True, "chain_closed": False, "verified_pool_idxs": [pool_1[2]]}
    anc_kept, upd1 = select_non_shrinking_anchor(aud_shrink, pool_1, anc_prev, ctx_p.ntok)
    assert (not upd1) and anc_kept == anc_prev, "축소 감사에서 앵커가 줄어들면 안 됨"
    aud_grow = {"json_ok": True, "chain_closed": False, "verified_pool_idxs": [pool_1[2], pool_1[3]]}
    anc_grown, upd2 = select_non_shrinking_anchor(aud_grow, pool_1, anc_prev, ctx_p.ntok)
    assert upd2 and set(anc_prev) <= set(anc_grown) and sum(int(ctx_p.ntok[p]) for p in anc_grown) <= 900

    # 모의 스코어러 + 모의 4라운드 루프(단조 승격, 조기 종료, P4b@R2 == P3 일관성)
    class _MockScorer:
        def __init__(self, n_docs):
            self.Demb = np.zeros((n_docs, 4), dtype=np.float32)

    orig_dense = R3._dense_cosine_for_query
    try:
        dense_calls = []

        def _mock_dense(sc, q_str, ev_pairs, Demb):
            dense_calls.append((q_str, len(ev_pairs)))
            arr = np.zeros(Demb.shape[0], dtype=np.float32)
            # un-cited tail(pool_1[-1]) 에 고득점 부여해 ban_kept_and_rejected 복구 테스트
            if pool_1:
                arr[pool_1[-1]] = 5.0
            arr[0:50] += 0.1
            return arr

        R3._dense_cosine_for_query = _mock_dense
        sub_qis = [0, 1, 2]
        mock_sc = _MockScorer(ctx_p.N)
        q0_mock = {qi: np.zeros(ctx_p.N, dtype=np.float32) for qi in sub_qis}
        q_orig_texts = {qi: ctx_p.qs[qi]["question"] for qi in sub_qis}

        # ban_kept_and_rejected vs ban_all_opened 차이 확인
        p_all, _, _ = re_retrieve_p4(
            ctx_p, mock_sc, 0, pool_1, cited_prev, [], [pool_1[0]], "missing entity Z",
            q0_mock[0], "ban_all_opened", "anchor_plus_mq", 2048, 1100,
        )
        p_kr, _, _ = re_retrieve_p4(
            ctx_p, mock_sc, 0, pool_1, cited_prev, [], [pool_1[0]], "missing entity Z",
            q0_mock[0], "ban_kept_and_rejected", "anchor_plus_mq", 2048, 1100,
        )
        assert ctx_p.qs[0]["question"] == q_orig_texts[0], "anchor_plus_mq 가 question 을 변형함"
        assert any(q == "missing entity Z" and ev == 0 for q, ev in dense_calls), "mq 단독 밀집 질의 미호출"
        if len(pool_1) > 4 and pool_1[-1] not in set(pool_1[:4]) | set(cited_prev) and ctx_p.cand["1m"][0][pool_1[-1]]:
            assert (pool_1[-1] not in p_all) and (pool_1[-1] in p_kr), "ban_kept_and_rejected 비인용 꼬리 복구 실패"

        # 5) 4라운드 단조 best_so_far · 조기종료 · P4b@R2 스냅샷 단위 검증
        c0_mock = {
            ctx_p.qs[0]["qid"]: {"qid": ctx_p.qs[0]["qid"], "answer_pred": "unknown", "citations": ["P0001"], "active_prompt_tokens": 2000, "reader_seconds": 0.1, "retrieval_seconds": 0.01, "json_ok": True},
            ctx_p.qs[1]["qid"]: {"qid": ctx_p.qs[1]["qid"], "answer_pred": "InitAns1", "citations": ["P0001"], "active_prompt_tokens": 2000, "reader_seconds": 0.1, "retrieval_seconds": 0.01, "json_ok": True},
            ctx_p.qs[2]["qid"]: {"qid": ctx_p.qs[2]["qid"], "answer_pred": "InitAns2", "citations": ["P0001"], "active_prompt_tokens": 2000, "reader_seconds": 0.1, "retrieval_seconds": 0.01, "json_ok": True},
        }
        aud1_mock = {
            0: {"qi": 0, "triggered": True, "chain_closed": False, "verified_pool_idxs": [], "verified_steps": [], "cited_pool_idxs": [sealed_p["wm2k"][0][0][0]], "missing_link": "m0", "missing_query": "mq0", "audit_prompt_tokens": 500, "audit_seconds": 0.05, "json_ok": True},
            1: {"qi": 1, "triggered": True, "chain_closed": False, "verified_pool_idxs": [sealed_p["wm2k"][1][0][0]], "verified_steps": [{"source": "P0001", "fact": "f1"}], "cited_pool_idxs": [sealed_p["wm2k"][1][0][0]], "missing_link": "m1", "missing_query": "mq1", "audit_prompt_tokens": 500, "audit_seconds": 0.05, "json_ok": True},
            2: {"qi": 2, "triggered": False, "chain_closed": True, "verified_pool_idxs": [sealed_p["wm2k"][2][0][0]], "verified_steps": [{"source": "P0001", "fact": "f2"}], "cited_pool_idxs": [sealed_p["wm2k"][2][0][0]], "missing_link": "none", "missing_query": "", "audit_prompt_tokens": 500, "audit_seconds": 0.05, "json_ok": True},
        }
        r_calls = {0: 1, 1: 1}

        def _mock_reader(items):
            out = []
            for it in items:
                qi = it["qi"]
                r_calls[qi] += 1
                rnd = r_calls[qi]
                if qi == 0:
                    ans = "FixedAtR2"
                elif qi == 1:
                    ans = "WrongR2" if rnd == 2 else ("BetterR3" if rnd == 3 else "RegressR4")
                else:
                    ans = "Never"
                out.append({"ans": ans, "ans_strict": ans, "cites": ["P0001"], "json_ok": True, "ptok": 2100, "sec": 0.05})
            return out

        def _mock_audit(items):
            out = []
            for it in items:
                qi, rnd = it["qi"], r_calls[it["qi"]]
                if qi == 0:
                    # r=2 에서 즉시 닫힘 -> 조기 종료
                    out.append({"json_ok": True, "chain_closed": True, "verified_pool_idxs": [it["pool"][0]], "verified_steps": [{"source": "P0001", "fact": "closed0"}], "cited_pool_idxs": [it["pool"][0]], "missing_link": "none", "missing_query": "", "audit_prompt_tokens": 600, "audit_seconds": 0.02})
                elif qi == 1:
                    if rnd == 2:
                        # vcount=1 <= best(1) -> 승격 금지! P4b@R2 는 InitAns1 유지
                        out.append({"json_ok": True, "chain_closed": False, "verified_pool_idxs": [it["pool"][0]], "verified_steps": [{"source": "P0001", "fact": "r2"}], "cited_pool_idxs": [it["pool"][0]], "missing_link": "m1_r2", "missing_query": "mq1_r2", "audit_prompt_tokens": 600, "audit_seconds": 0.02})
                    elif rnd == 3:
                        # vcount=2 > 1 -> BetterR3 승격! (closed=False 라 r=4 진행)
                        out.append({"json_ok": True, "chain_closed": False, "verified_pool_idxs": it["pool"][:2], "verified_steps": [{"source": "P0001", "fact": "r3"}], "cited_pool_idxs": it["pool"][:2], "missing_link": "m1_r3", "missing_query": "mq1_r3", "audit_prompt_tokens": 600, "audit_seconds": 0.02})
                    else:
                        # r=4 에서 vcount=1 < best(2) -> 단조 best(BetterR3) 유지!
                        out.append({"json_ok": True, "chain_closed": False, "verified_pool_idxs": [it["pool"][0]], "verified_steps": [], "cited_pool_idxs": [it["pool"][0]], "missing_link": "m1_r4", "missing_query": "mq1_r4", "audit_prompt_tokens": 600, "audit_seconds": 0.02})
            return out

        loop_res = run_p4_loop(
            ctx_p, sub_qis, sealed_p["wm2k"], c0_mock, aud1_mock, q0_mock, mock_sc, tok,
            r_max=4, use_m2=False, mask_mode="ban_kept_and_rejected", dense_mode="anchor_plus_mq",
            cond_name="mock_p4b", ret_sec_per_q=0.01, p3_cfg=_load_p3_locked_cfg(),
            snapshot_r2_cond_name="mock_p4b_r2", batch_reader_fn=_mock_reader, batch_audit_fn=_mock_audit,
        )
        rmap = {r["qid"]: r for r in loop_res["recs"]}
        smap = {r["qid"]: r for r in loop_res["r2_snapshot_recs"]}
        q0_id, q1_id, q2_id = ctx_p.qs[0]["qid"], ctx_p.qs[1]["qid"], ctx_p.qs[2]["qid"]
        assert rmap[q0_id]["stopped_at_round"] == 2 and rmap[q0_id]["closed_best"] and rmap[q0_id]["answer_pred"] == "FixedAtR2"
        assert smap[q1_id]["answer_pred"] == "InitAns1"  # r=2 비승격 보존
        assert rmap[q1_id]["answer_pred"] == "BetterR3" and rmap[q1_id]["best_round"] == 3 and rmap[q1_id]["stopped_at_round"] == 4
        assert rmap[q2_id]["stopped_at_round"] == 1 and not rmap[q2_id]["triggered"]
        print("[PASS 4/6] 비축소 앵커 · 루프 마스크 · anchor_plus_mq · 단조 best_so_far · 조기 종료 검증")
    finally:
        R3._dense_cosine_for_query = orig_dense

    # 6) 4h_non_C16205 (n=65) 정확 부호/McNemar 검정, 3성분 분해, 53성분 부트스트랩 산출 검증
    syn_q600 = []
    syn_a, syn_b = [], []
    comp_spec = [("C19422", 31), ("C15118", 25), ("C18846", 9), ("C16205", 85)]
    idx_c = 0
    for c_name, cnt in comp_spec:
        for _ in range(cnt):
            qid = "syn_%d" % idx_c
            syn_q600.append({"qid": qid, "hop": 4, "comp": c_name})
            win = (idx_c % 5 == 0)
            syn_a.append({"qid": qid, "hop": 4, "comp": c_name, "f1": 1.0 if win else 0.2, "em": 1.0 if win else 0.0,
                          "active_wm_complete": 1.0 if win else 0.0, "opened_complete": 1.0,
                          "stopped_at_round": 2 if win else 4, "best_round": 2 if win else 1, "triggered": True,
                          "peak_active_prompt_tokens": 2400, "cumulative_active_prompt_tokens": 4800,
                          "cumulative_attn_flops_proxy": 10000000})
            syn_b.append({"qid": qid, "hop": 4, "comp": c_name, "f1": 0.2, "em": 0.0,
                          "active_wm_complete": 0.0, "opened_complete": 0.0})
            idx_c += 1
    # 53개 군집 모사를 위해 2h/3h 더미 450개 추가
    for j in range(450):
        qid = "syn_other_%d" % j
        comp_id = "C_EXTRA_%02d" % (j % 49)
        hop_id = 2 if j < 200 else 3
        syn_q600.append({"qid": qid, "hop": hop_id, "comp": comp_id})
        syn_a.append({"qid": qid, "hop": hop_id, "comp": comp_id, "f1": 0.5, "em": 0.0,
                      "active_wm_complete": 0.0, "opened_complete": 0.0,
                      "stopped_at_round": 1, "best_round": 1, "triggered": False,
                      "peak_active_prompt_tokens": 2300, "cumulative_active_prompt_tokens": 3300,
                      "cumulative_attn_flops_proxy": 6000000})
        syn_b.append({"qid": qid, "hop": hop_id, "comp": comp_id, "f1": 0.5, "em": 0.0,
                      "active_wm_complete": 0.0, "opened_complete": 0.0})

    nc = compute_4h_non_c16205_breakdown(syn_a, syn_b, syn_q600)
    assert nc["n"] == 65 and set(nc["by_component"].keys()) == set(NON_C16205_COMPS)
    assert nc["overall"]["f1"]["wins"] == 13 and nc["overall"]["f1"]["p_sign_two_sided"] < 0.001
    rd = compute_round_diagnostics(syn_a)
    assert rd["4h_non_C16205"]["n"] == 65
    cond_m = {k: syn_a if k.startswith("P4") else syn_b for k in ("C0", "C1", "C2", "P3", "P4a", "P4b@R2", "P4b", "P4")}
    bt = build_p4_bootstrap_suite(cond_m, syn_q600, None)
    assert bt["P4_vs_P3"]["overall_f1"]["clusters"] == 53
    flags = evaluate_p4_hypotheses(bt, nc)
    assert flags["H4_1a_p4_vs_p3_overall_superior"] is True
    print("[PASS 5/6] 4h_non_C16205(n=65) 정확 검정·3성분 분해·53성분 부트스트랩 검증")

    # 7) GPU 미사용 확인
    assert len(E.gpu_compute_procs()) == 0 or not torch.cuda.is_available(), "CPU 체크 중 GPU 사용 탐지"
    print("[PASS 6/6] GPU 미점유 확인 완료 — S3P4_CPU_CHECK_OK")


def _run_smoke_subprocess():
    cmd = [sys.executable, os.path.abspath(__file__), "--smoke-worker"]
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit(rc)
    procs = E.gpu_compute_procs()
    assert not procs, "GPU 프로세스 잔류 감지: %s" % procs
    E.log("[smoke] 자식 프로세스 종료 및 GPU 잔류 0 MiB 확인 완료", "p4")


def main():
    parser = argparse.ArgumentParser(description="Sprint 3 P4 (Exp 2) 다중 라운드 검증·상태축약·재회수")
    parser.add_argument("--cpu-check", action="store_true", help="CPU 전용 단위·불변식 검증")
    parser.add_argument("--smoke", action="store_true", help="probe_dev 첫 2문항 GPU 스모크 (VRAM<14GiB, 0 MiB 종료)")
    parser.add_argument("--smoke-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=["tune", "final", "latency", "all"], default=None, help="실행 단계")
    parser.add_argument("--allow_rerun", action="store_true", help="기존 캐시 무시 재실행")
    args = parser.parse_args()

    if args.cpu_check:
        run_cpu_check()
        return
    if args.smoke_worker:
        run_smoke()
        return
    if args.smoke:
        _run_smoke_subprocess()
        return
    if args.stage is None:
        parser.print_help()
        return

    if args.stage in ("tune", "all"):
        stage_tune(args)
    if args.stage in ("final", "all"):
        stage_final(args)
    if args.stage in ("latency", "all"):
        stage_latency(args)


if __name__ == "__main__":
    main()
