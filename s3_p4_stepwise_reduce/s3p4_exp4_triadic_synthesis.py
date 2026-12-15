"""Sprint 3 Phase 4 (Experiment 4 / P5): 검증 기반 유한 항수(<= 3-ary) 3-항 구조적 컨텍스트 합성.

SPRINT3_P4_SPEC.ko.md §1.4, §2.8 및 argon-peer #232/#233 5대 패치 준수:
1) Same-Evidence 통제 (P5a vs P5 동일 P_anchor ∪ R_res, pool_1 백업 상한으로 650+ 신규 회수 보장)
2) 무방해 3-항 슬롯 컴파일러 ([Original Q + verified_steps]만 입력) & |verified_steps|>=2 과압축 방지 게이트
3) 엄격 등메모리(<=2,048 tok) + 전 체인 인용 역매핑([S01]/[S02]/[P000x]) + 원문(raw P_anchor ∪ resolved_cites) Stage-A 감사
4) refine_r1_closed 엄격 승격 가드 (chain_closed==True AND vlen_refine > vlen_1)
5) probe_dev (n=300) 2x2 잠금 및 Go/No-Go 사전 게이트 + holdout_eval (n=600) 4hop1 vs 4hop3 분해
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

import env_setup as E  # noqa: E402
import s3p2_data as D2  # noqa: E402
import s3p2_qa_metrics as M2  # noqa: E402
import s3p2_lora_qwen as Q2  # noqa: E402
import s3p3_prompts_metrics as PM  # noqa: E402
import s3p3_retrieval as R3  # noqa: E402
import s3p4_stepwise as P4  # noqa: E402

if E.CODE_DIR in sys.path:
    sys.path.remove(E.CODE_DIR)
sys.path.insert(0, E.CODE_DIR)

from metrics.answer import normalize_answer  # noqa: E402

R_MAX = 4
WM_BUDGET = 2048
MAX_CITED_TOKENS = 1200
MAX_ANCHOR_TOKENS = 900
MAX_NEW_TOKENS = 256
EST_TRIADIC_OVERHEAD_CAP = 260

TUNE_W_FOCUS = (900, 1200)
TUNE_REFINE_R1 = (False, True)

P4_PROBE_34H_F1 = 41.805011655011654
P4_PROBE_ALL_F1 = 45.78111888111888

# 무방해 3-항 슬롯 컴파일러 프롬프트 (방해 문단 0개, verified_steps + Original Question 만 입력)
COMPILER_INSTR = (
    "Compile the verified facts into at most two concise intermediate sub-conclusions (Slot 1, optional Slot 2) "
    "and rewrite the remaining unsolved hop into an entity-resolved residual question.\n"
    'Reply with ONLY one JSON object: {"slot1": "...", "slot2": "...", "slot1_steps": [1, ...], '
    '"slot2_steps": [...], "residual_question": "..."}.\n'
    "- Keep slot1/slot2 strictly grounded in the verified facts below (each <= 28 words).\n"
    "- Use slot2 only if there are >= 2 distinct verified sub-steps or independent branches; otherwise \"\".\n"
    "- residual_question must ask strictly for the FINAL target entity of Original Question (never stop at an intermediate bridge).\n"
)

P5_TRIADIC_EXTRA_INSTR = (
    "- Triadic Context Guide: Verified upstream premises are compressed into Slot 1 / Slot 2 ([S01], [S02]) "
    "and residual raw evidence is in Passages ([P000x]).\n"
    "- NEVER answer with an intermediate entity already solved in Slot 1/2; answer the FINAL target matching "
    "Original Question's exact answer format.\n"
    '- Cite BOTH used slot IDs ("S01", "S02") and used passage IDs ("P000x") in "citations", '
    'and use "S01"/"S02"/"P000x" as "source" in "facts".\n'
)


# ------------------------------ 무방해 3-항 슬롯 컴파일러 ------------------------------
def _valid_verified_steps(verified_steps, cited_pool_idxs_prev):
    audit_pid2global = {"P%04d" % (k + 1): int(pi) for k, pi in enumerate(cited_pool_idxs_prev or [])}
    out = []
    for st in (verified_steps or []):
        if not isinstance(st, dict):
            continue
        fact = str(st.get("fact", "")).strip()
        if not fact:
            continue
        src = str(st.get("source", "")).strip()
        gpi = audit_pid2global.get(src)
        if gpi is None:
            continue
        out.append({"step_idx": len(out) + 1, "global_pi": int(gpi), "fact": fact})
    return out


def _distinct_verified_globals(vsteps_clean):
    """고유 검증 문단 전역 인덱스 목록 반환 (단일 문단 다중 불릿 오작동 방지용)."""
    return list(dict.fromkeys(int(st["global_pi"]) for st in (vsteps_clean or [])))


def build_compiler_prompt(question, vsteps_clean):
    lines = "\n".join("[V%d] %s" % (s["step_idx"], s["fact"]) for s in vsteps_clean) or "(none)"
    body = (
        COMPILER_INSTR
        + "\nOriginal Question: "
        + str(question)
        + "\nVerified Steps:\n"
        + lines
        + "\nOutput:"
    )
    prefill = '{"slot1": "'
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


def parse_compiler_output(prefill, gen_text, question, vsteps_clean):
    """컴파일러 JSON 파싱 및 [S01]/[S02] -> global_pi 전수 결속 (파싱 실패/공란 시 원 Question 폴백)."""
    s = str(prefill) + str(gen_text)
    obj = M2._first_json_obj(s)
    all_globals = list(dict.fromkeys(st["global_pi"] for st in vsteps_clean))
    idx2global = {st["step_idx"]: st["global_pi"] for st in vsteps_clean}

    if not isinstance(obj, dict):
        return {
            "compile_ok": False, "slot1": "", "slot2": "",
            "residual_question": str(question),
            "slot_global_idxs": {"S01": all_globals, "S02": []},
        }

    slot1 = str(obj.get("slot1", "")).strip()
    slot2 = str(obj.get("slot2", "")).strip()
    res_q = str(obj.get("residual_question", "")).strip()
    if (not slot1) or (not res_q) or len(res_q) < 4:
        return {
            "compile_ok": False, "slot1": "", "slot2": "",
            "residual_question": str(question),
            "slot_global_idxs": {"S01": all_globals, "S02": []},
        }

    def _extract_step_globals(raw_list):
        out = []
        if isinstance(raw_list, list):
            for x in raw_list:
                try:
                    xi = int(x)
                    if xi in idx2global and idx2global[xi] not in out:
                        out.append(idx2global[xi])
                except Exception:
                    pass
        return out

    s1_g = _extract_step_globals(obj.get("slot1_steps", []))
    s2_g = _extract_step_globals(obj.get("slot2_steps", []))
    if not slot2:
        s1_g = list(all_globals)
        s2_g = []
    else:
        if not s1_g and not s2_g:
            if len(all_globals) >= 2:
                s1_g = list(all_globals[:-1])
                s2_g = [all_globals[-1]]
            else:
                s1_g = list(all_globals)
                s2_g = []
        else:
            # 누락된 검증 문단 인덱스가 S01/S02 결속에서 소실되지 않게 S01로 보존
            covered = set(s1_g) | set(s2_g)
            for gpi in all_globals:
                if gpi not in covered:
                    s1_g.append(gpi)
        if not s2_g:
            slot2 = ""

    return {
        "compile_ok": True,
        "slot1": slot1,
        "slot2": slot2,
        "residual_question": res_q,
        "slot_global_idxs": {"S01": s1_g, "S02": s2_g},
    }


def _format_triadic_context_block(compiled, raw_question):
    lines = ["Structured Upstream Premises:"]
    lines.append("[S01] %s" % compiled["slot1"])
    if compiled.get("slot2"):
        lines.append("[S02] %s" % compiled["slot2"])
    lines.append("Original Question (exact answer format): %s" % str(raw_question))
    lines.append("Residual Sub-Goal (resolve remaining link; do NOT stop at S01/S02): %s" % compiled["residual_question"])
    return "\n".join(lines) + "\n"


def build_p5_triadic_prompt(tok, question, blocks_slot3, pas_tok_slot3, compiled, n_distinct_verified):
    """len(distinct_v_globals) >= 2 & compile_ok 일 때만 3-항 압축 프롬프트 구성 및 <= 2,048 토큰 강제."""
    use_triadic = bool(compiled.get("compile_ok", False)) and (int(n_distinct_verified) >= 2)
    if not use_triadic:
        pr, pf = M2.build_final_prompt(question, blocks_slot3)
        return pr, pf, int(pas_tok_slot3), False

    base_pr, _ = M2.build_final_prompt(question, blocks_slot3)
    base_tok = E.token_len(tok, base_pr)

    def _compose(comp_d):
        ps = (
            "Slot 3 (Focused Residual Passages):\n"
            + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks_slot3)
            + "\n"
        ) if blocks_slot3 else "Slot 3 (Focused Residual Passages): (none)\n"
        tblk = _format_triadic_context_block(comp_d, question)
        body = (
            M2.INSTR_FINAL + P5_TRIADIC_EXTRA_INSTR + "\n" + M2.FEWSHOT_FINAL
            + "\nNow the real task.\n" + tblk + ps + "Question: " + str(question) + "\nOutput:"
        )
        pf = '{"facts": ['
        pr = "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + pf
        delta = max(0, E.token_len(tok, pr) - base_tok)
        return pr, pf, delta

    comp_cur = dict(compiled)
    pr, pf, delta_tok = _compose(comp_cur)
    while (int(pas_tok_slot3) + delta_tok > WM_BUDGET) and (
        len(comp_cur["slot1"]) > 24 or len(comp_cur["slot2"]) > 24 or len(comp_cur["residual_question"]) > 24
    ):
        for k in ("slot2", "slot1", "residual_question"):
            if len(comp_cur[k]) > 24:
                comp_cur[k] = comp_cur[k][: max(16, len(comp_cur[k]) // 2)]
        pr, pf, delta_tok = _compose(comp_cur)

    # 극한 폴백: 그래도 초과 시 3-항 소거 없이 원 프롬프트 폴백 (예산 위반 0건 보장)
    if int(pas_tok_slot3) + delta_tok > WM_BUDGET:
        pr, pf = M2.build_final_prompt(question, blocks_slot3)
        return pr, pf, int(pas_tok_slot3), False

    actual_ctx_tok = int(pas_tok_slot3) + int(delta_tok)
    assert actual_ctx_tok <= WM_BUDGET, "active_context_tokens=%d > %d" % (actual_ctx_tok, WM_BUDGET)
    return pr, pf, actual_ctx_tok, True


# ------------------------------ Same-Evidence R_res 선정 & 전 체인 인용 역매핑 ------------------------------
def select_same_evidence_r_res(ctx, scorer, qi, pool_1, cited_1_pool, opened_later_pools,
                               anchor_idxs, missing_query, q0_sim_row, w_focus,
                               est_triadic_overhead_tok=EST_TRIADIC_OVERHEAD_CAP,
                               pas_budget_m2=None,
                               mask_mode="ban_kept_and_rejected", dense_mode="anchor_only",
                               alpha=0.3, verified_steps=None, dense_fn=None):
    """#232 패치 1 + #245 무증발 패치: P5a와 P5가 공유할 동일 잔여 원문 R_res 선정."""
    ntok = ctx.ntok
    anc_list = [int(x) for x in (anchor_idxs or [])]
    anc_set = set(anc_list)
    tok_raw_anchor = sum(int(ntok[p]) for p in anc_list)
    m2_bud = WM_BUDGET - 240 if pas_budget_m2 is None else int(pas_budget_m2)
    w_res = min(
        int(w_focus),
        max(0, m2_bud - tok_raw_anchor),
        WM_BUDGET - int(est_triadic_overhead_tok),
    )
    w_res = max(0, int(w_res))

    # pool_1 백업 제한을 먼저 산출해 ban_kept_and_rejected 시 미유지·미인용 pool_1[:4] 블랙홀 차단
    if len(anc_list) == 0:
        backup_cands = [int(p) for p in (pool_1 or [])[:2]]
    elif len(anc_list) == 1:
        backup_cands = [int(p) for p in (pool_1 or [])[:1] if int(p) not in anc_set]
    else:
        backup_cands = []

    if mask_mode == "ban_all_opened":
        banned = {int(x) for x in (pool_1 or [])}
    else:
        banned = set(backup_cands) | {int(x) for x in (cited_1_pool or [])}
    for prev_p in (opened_later_pools or []):
        banned |= {int(x) for x in prev_p}
    banned |= anc_set

    valid_new = ctx.cand["1m"][qi].copy()
    if banned:
        valid_new[list(banned)] = False

    q_text = str(ctx.qs[qi]["question"])
    mq_text = str(missing_query or "").strip()
    cos_fn = dense_fn if dense_fn is not None else (
        lambda qt, ev: R3._dense_cosine_for_query(scorer, qt, ev, scorer.Demb)
    )

    if len(anc_list) >= 2:
        ev_rev = [(ctx.paras[p]["title"], ctx.paras[p]["text"]) for p in reversed(anc_list)]
        ev_last = [(ctx.paras[anc_list[-1]]["title"], ctx.paras[anc_list[-1]]["text"])]
        s_anchor = np.maximum(cos_fn(q_text, ev_rev), cos_fn(q_text, ev_last))
    elif len(anc_list) == 1:
        ev1 = [(ctx.paras[anc_list[0]]["title"], ctx.paras[anc_list[0]]["text"])]
        s_anchor = cos_fn(q_text, ev1)
    else:
        q0_arr = np.asarray(q0_sim_row, dtype=np.float64)
        s_anchor = np.maximum(q0_arr, cos_fn((q_text + " " + mq_text).strip(), [])) if mq_text else q0_arr

    if dense_mode == "anchor_plus_mq" and mq_text:
        s_dense = np.maximum(s_anchor, cos_fn(mq_text, []))
    else:
        s_dense = s_anchor

    bm25_q = R3.build_bm25_query(q_text, mq_text, verified_steps=verified_steps)
    s_bm25 = ctx.bm25.score(bm25_q)
    s_comb = R3.combine_ml_bm25_scores(s_dense, s_bm25, valid_new, float(alpha))

    r_res, seen, used = [], set(anc_set), 0
    for pi in backup_cands:
        if pi in seen:
            continue
        nt = int(ntok[pi])
        if used + nt > w_res:
            continue
        seen.add(pi)
        r_res.append(pi)
        used += nt

    if used < w_res - 80 and bool(valid_new.any()):
        order = np.argsort(-np.where(valid_new, s_comb, -np.inf), kind="mergesort")
        stop_hi = int(w_res * 0.94)
        for p in order:
            p = int(p)
            if not valid_new[p]:
                break
            if p in seen:
                continue
            nt = int(ntok[p])
            if used + nt > w_res:
                if used >= stop_hi:
                    break
                continue
            seen.add(p)
            r_res.append(p)
            used += nt
            if used >= w_res - 80:
                break

    return r_res, int(used), int(w_res)


def resolve_triadic_citations(cites_raw, pid2pool_slot3, slot_global_idxs):
    """[S01]/[S02] + [P000x] -> ScoreMetric 호환 1:1 확장 인용 맵 및 중복 제거 전역 인덱스 목록 반환."""
    expanded_cites = []
    eval_pid2pool = dict(pid2pool_slot3)
    resolved_globals = []
    seen_g = set()

    for c in (cites_raw or []):
        cs = str(c).strip()
        if cs in ("S01", "S02") and slot_global_idxs:
            for idx, gpi in enumerate(slot_global_idxs.get(cs, [])):
                gpi = int(gpi)
                syn_key = "%s#%d" % (cs, idx)
                eval_pid2pool[syn_key] = gpi
                if gpi not in seen_g:
                    seen_g.add(gpi)
                    resolved_globals.append(gpi)
                    expanded_cites.append(syn_key)
        elif cs in pid2pool_slot3:
            gpi = int(pid2pool_slot3[cs])
            if gpi not in seen_g:
                seen_g.add(gpi)
                resolved_globals.append(gpi)
                expanded_cites.append(cs)
        else:
            expanded_cites.append(cs)

    return expanded_cites, eval_pid2pool, resolved_globals


def compute_round_context_stats(recs):
    """3-항 합성 라운드 및 r>=2 라운드 실측 프롬프트/컨텍스트 토큰 통계."""
    r2_ptoks, r2_ctxtoks, tri_ptoks, tri_ctxtoks = [], [], [], []
    for rec in (recs or []):
        pt_map = rec.get("ptok_by_r", {})
        ct_map = rec.get("ctxtok_by_r", {})
        tri_map = rec.get("triadic_used_by_r", {})
        for r_str, pt_val in pt_map.items():
            if int(r_str) < 2:
                continue
            ct_val = ct_map.get(r_str)
            r2_ptoks.append(int(pt_val))
            if ct_val is not None:
                r2_ctxtoks.append(int(ct_val))
            if tri_map.get(r_str, False):
                tri_ptoks.append(int(pt_val))
                if ct_val is not None:
                    tri_ctxtoks.append(int(ct_val))
    return {
        "n_r2plus_rounds": len(r2_ptoks),
        "n_triadic_rounds": len(tri_ptoks),
        "mean_r2plus_prompt_tokens": float(np.mean(r2_ptoks)) if r2_ptoks else 0.0,
        "mean_r2plus_context_tokens": float(np.mean(r2_ctxtoks)) if r2_ctxtoks else 0.0,
        "mean_triadic_round_prompt_tokens": float(np.mean(tri_ptoks)) if tri_ptoks else 0.0,
        "mean_triadic_round_context_tokens": float(np.mean(tri_ctxtoks)) if tri_ctxtoks else 0.0,
    }


def _run_p4_delegated_ret(ctx, scorer, qi, pool_1, cited_1_pool, opened_later_pools,
                          anchor, mq_next, q0_row, mask_mode, dense_mode, pas_budget,
                          keep_cap, alpha, k_keep, verified_steps, dense_fn=None):
    if dense_fn is None:
        return P4.re_retrieve_p4(
            ctx, scorer, qi, pool_1, cited_1_pool, opened_later_pools,
            anchor, mq_next, q0_row, mask_mode=mask_mode, dense_mode=dense_mode,
            passage_budget=pas_budget, keep_cap=keep_cap, alpha=alpha, k_keep=k_keep,
            verified_steps=verified_steps,
        )
    orig_fn = R3._dense_cosine_for_query
    R3._dense_cosine_for_query = lambda _sc, qt, ev, _D: dense_fn(qt, ev)
    try:
        return P4.re_retrieve_p4(
            ctx, scorer, qi, pool_1, cited_1_pool, opened_later_pools,
            anchor, mq_next, q0_row, mask_mode=mask_mode, dense_mode=dense_mode,
            passage_budget=pas_budget, keep_cap=keep_cap, alpha=alpha, k_keep=k_keep,
            verified_steps=verified_steps,
        )
    finally:
        R3._dense_cosine_for_query = orig_fn


# ------------------------------ P5a / P5 통합 실행 루프 ------------------------------
def run_p5_loop(ctx, qsel, wm2k_by_qi, c0_by_qid, aud1_by_qi, q0_by_qi, scorer, tok,
                mode_p5, w_focus, refine_r1_closed, cond_name, ret_sec_per_q,
                p4_cfg=None, qwen=None, batch_reader_fn=None, batch_compiler_fn=None,
                batch_audit_fn=None, dense_fn=None):
    """mode_p5 in {'p5a', 'p5'}: P5-rev1 (len(distinct)<2 P4 완전위임 / >=2 Same-Evidence + M2 대칭 통제)."""
    assert mode_p5 in ("p5a", "p5")
    use_triadic_mode = (mode_p5 == "p5")
    mask_mode = (p4_cfg or {}).get("best_mask_mode", "ban_kept_and_rejected")
    dense_mode = (p4_cfg or {}).get("best_dense_mode", "anchor_only")
    p3_base = (p4_cfg or {}).get("p3_base_config", {})
    alpha = float(p3_base.get("alpha", 0.3))
    k_keep_p4 = int(p3_base.get("k_keep", 4))

    if batch_reader_fn is None:
        assert qwen is not None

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

    if batch_compiler_fn is None and use_triadic_mode:
        assert qwen is not None

        def batch_compiler_fn(items):
            prompts = [it["prompt"] for it in items]
            outs, ptoks, secs = qwen.generate(
                prompts, max_new_tokens=160, max_bs=16, max_tokens_batch=12000, chunk_size=64,
            )
            res = []
            for k, it in enumerate(items):
                comp = parse_compiler_output(it["prefill"], outs[k], it["question"], it["vsteps_clean"])
                comp["ptok"] = int(ptoks[k])
                comp["sec"] = float(secs[k])
                res.append(comp)
            return res

    if batch_audit_fn is None:
        assert qwen is not None

        def batch_audit_fn(items):
            # #232 패치 3: 항상 raw(P_anchor_{r-1} ∪ resolved_cites_r) + Original Question 기준으로 감사
            prompts, pfs, a_p2ps, c_pidxs_list = [], [], [], []
            for it in items:
                cb, a_p2p, c_pidxs = PM.build_audit_cited_blocks(
                    ctx.paras, it["pool_union"], it["resolved_cites_pids"],
                    max_cited_tokens=MAX_CITED_TOKENS, pid2pool_p1=it["union_pid2pool"],
                    extra_prefix_pool_idxs=it["extra_pref"],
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
        vs1_clean = _valid_verified_steps(aud1.get("verified_steps", []), aud1.get("cited_pool_idxs", []))
        is_refine_r1 = (not trig) and bool(refine_r1_closed) and (
            len(_distinct_verified_globals(vs1_clean)) >= 2
        )
        run_r2 = trig or is_refine_r1
        anchor_1 = []
        if run_r2:
            anchor_1, _ = R3.select_anchor_pool(
                aud1, aud1["cited_pool_idxs"], ctx.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
            )

        states[qi] = {
            "pool_1": list(pool_1), "cited_1_pool": cited_1_pool,
            "opened_pools": [list(pool_1)], "opened_later_pools": [], "last_pool": list(pool_1),
            "triggered": trig, "is_refine_r1": is_refine_r1, "active": run_r2,
            "max_r_for_q": 2 if is_refine_r1 else R_MAX,
            "stopped_at_round": 1, "closed_best": bool(aud1["chain_closed"]) and (not is_refine_r1),
            "refined_r1_attempted": False, "refined_r1_adopted": False,
            "anchor": anchor_1, "state_aud": aud1, "mq_next": str(aud1.get("missing_query", "")),
            "best": {
                "round": 1, "ans": a1, "ans_strict": a1_s, "cites": cites_1, "cites_eval": cites_1,
                "pool": list(pool_1), "pid2pool_eval": pid2pool_1, "pas_tok": int(pas_tok_1),
                "json_ok": bool(c0_r.get("json_ok", True)),
                "vcount": len(aud1.get("verified_pool_idxs", [])), "closed": bool(aud1["chain_closed"]),
            },
            "peak_ptok": max(p1_ptok, aud1_ptok), "cum_ptok": p1_ptok + aud1_ptok,
            "cum_flops": p1_ptok ** 2 + aud1_ptok ** 2,
            "max_context_tokens": int(pas_tok_1),
            "ret_sec_tot": float(c0_r.get("retrieval_seconds", ret_sec_per_q)),
            "aud_sec_tot": float(aud1["audit_seconds"]),
            "comp_sec_tot": 0.0,
            "reader1_sec": float(c0_r.get("reader_seconds", 0.0)), "later_reader_sec": 0.0,
            "triadic_used_by_r": {}, "ptok_by_r": {"1": p1_ptok}, "ctxtok_by_r": {"1": int(pas_tok_1)},
        }

    pk_a, pk_r, n_aud = 0.0, 0.0, 0
    for r in range(2, R_MAX + 1):
        active_qis = [qi for qi in qsel if states[qi]["active"] and r <= states[qi]["max_r_for_q"]]
        if not active_qis:
            break

        # 1) P5 전용 무방해 슬롯 컴파일 (고유 검증 문단 수 >= 2 일 때만 호출)
        compiled_by_qi = {}
        if use_triadic_mode:
            comp_items = []
            for qi in active_qis:
                saud = states[qi]["state_aud"]
                vs_clean = _valid_verified_steps(saud.get("verified_steps", []), saud.get("cited_pool_idxs", []))
                dist_g = _distinct_verified_globals(vs_clean)
                if len(dist_g) >= 2:
                    cpr, cpf = build_compiler_prompt(ctx.qs[qi]["question"], vs_clean)
                    comp_items.append({
                        "qi": qi, "prompt": cpr, "prefill": cpf,
                        "question": ctx.qs[qi]["question"], "vsteps_clean": vs_clean,
                    })
                else:
                    compiled_by_qi[qi] = {
                        "compile_ok": False, "slot1": "", "slot2": "",
                        "residual_question": ctx.qs[qi]["question"],
                        "slot_global_idxs": {"S01": dist_g, "S02": []},
                        "ptok": 0, "sec": 0.0,
                    }
            if comp_items:
                c_outs = batch_compiler_fn(comp_items)
                for it, co in zip(comp_items, c_outs):
                    qi = it["qi"]
                    compiled_by_qi[qi] = co
                    st = states[qi]
                    st["comp_sec_tot"] += float(co.get("sec", 0.0))
                    pt = int(co.get("ptok", 0))
                    if pt > 0:
                        st["peak_ptok"] = max(st["peak_ptok"], pt)
                        st["cum_ptok"] += pt
                        st["cum_flops"] += pt ** 2

        # 2) len(distinct) < 2 -> P4 완전 위임 / >= 2 -> Same-Evidence R_res + P5a(+M2,-Triadic) 또는 P5(+Triadic)
        reader_items, round_meta = [], {}
        for qi in active_qis:
            st = states[qi]
            saud = st["state_aud"]
            vs_clean = _valid_verified_steps(saud.get("verified_steps", []), saud.get("cited_pool_idxs", []))
            dist_g = _distinct_verified_globals(vs_clean)
            pas_budget_m2, keep_cap_p4, _ = P4.estimate_m2_passage_budget(
                tok, saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                saud.get("missing_link", ""), st["mq_next"], st["anchor"],
            )
            t_rr = time.time()

            if len(dist_g) < 2:
                # 탐색 라운드(고유 검증 문단 < 2): P5a/P5 모두 P4 (k_keep=4 + M2 노트) 완전 위임
                pool_r, pas_tok_r, _ = _run_p4_delegated_ret(
                    ctx, scorer, qi, st["pool_1"], st["cited_1_pool"], st["opened_later_pools"],
                    st["anchor"], st["mq_next"], q0_by_qi[qi], mask_mode, dense_mode,
                    pas_budget_m2, keep_cap_p4, alpha, k_keep_p4, saud.get("verified_steps"), dense_fn=dense_fn,
                )
                rr_sec = time.time() - t_rr
                same_evidence_pool = list(pool_r)
                same_ev_pas_tok = int(pas_tok_r)
                blocks_s3, pid2pool_s3 = M2.blocks_from_pool(ctx.paras, same_evidence_pool)
                pr_r, pf_r, _, act_note_tok, _ = P4.remap_and_format_m2_note(
                    tok, ctx.qs[qi]["question"], blocks_s3,
                    saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                    saud.get("missing_link", ""), st["mq_next"], same_evidence_pool, same_ev_pas_tok,
                )
                ctx_tok_r = int(same_ev_pas_tok) + int(act_note_tok)
                tri_used, slot_g, delegated_p4 = False, {}, True
            else:
                r_res, _, _ = select_same_evidence_r_res(
                    ctx, scorer, qi, st["pool_1"], st["cited_1_pool"], st["opened_later_pools"],
                    st["anchor"], st["mq_next"], q0_by_qi[qi], w_focus=w_focus,
                    est_triadic_overhead_tok=EST_TRIADIC_OVERHEAD_CAP, pas_budget_m2=pas_budget_m2,
                    mask_mode=mask_mode, dense_mode=dense_mode, alpha=alpha,
                    verified_steps=saud.get("verified_steps"), dense_fn=dense_fn,
                )
                rr_sec = time.time() - t_rr
                same_evidence_pool = list(dict.fromkeys(list(st["anchor"]) + list(r_res)))
                same_ev_pas_tok = sum(int(ctx.ntok[p]) for p in same_evidence_pool)
                assert same_ev_pas_tok <= WM_BUDGET, "Same-Evidence 예산 초과: %d" % same_ev_pas_tok
                delegated_p4 = False

                tri_used, slot_g = False, {}
                if use_triadic_mode:
                    comp = compiled_by_qi[qi]
                    if bool(comp.get("compile_ok", False)):
                        slot3_pool = list(r_res)
                        blocks_s3, pid2pool_s3 = M2.blocks_from_pool(ctx.paras, slot3_pool)
                        pas_tok_s3 = sum(int(ctx.ntok[p]) for p in slot3_pool)
                        pr_r, pf_r, ctx_tok_r, tri_used = build_p5_triadic_prompt(
                            tok, ctx.qs[qi]["question"], blocks_s3, pas_tok_s3, comp, len(dist_g),
                        )
                        if tri_used:
                            slot_g = comp["slot_global_idxs"]

                # P5a(-Triadic) 또는 P5 컴파일 실패/예산초과 폴백 -> 동일 M2 노트 대칭 실행
                if not tri_used:
                    blocks_s3, pid2pool_s3 = M2.blocks_from_pool(ctx.paras, same_evidence_pool)
                    pr_r, pf_r, _, act_note_tok, _ = P4.remap_and_format_m2_note(
                        tok, ctx.qs[qi]["question"], blocks_s3,
                        saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                        saud.get("missing_link", ""), st["mq_next"], same_evidence_pool, same_ev_pas_tok,
                    )
                    ctx_tok_r = int(same_ev_pas_tok) + int(act_note_tok)

            assert ctx_tok_r <= WM_BUDGET, "active_context_tokens(%d) > %d" % (ctx_tok_r, WM_BUDGET)
            st["max_context_tokens"] = max(st["max_context_tokens"], int(ctx_tok_r))
            st["triadic_used_by_r"][str(r)] = bool(tri_used)
            reader_items.append({"qi": qi, "prompt": pr_r, "prefill": pf_r})
            round_meta[qi] = {
                "same_ev_pool": same_evidence_pool, "same_ev_pas_tok": same_ev_pas_tok,
                "pid2pool_s3": pid2pool_s3, "slot_g": slot_g, "rr_sec": rr_sec,
                "ctx_tok": ctx_tok_r, "delegated_p4": delegated_p4,
            }

        # 3) 독해 생성
        gen_outs = batch_reader_fn(reader_items)
        a1, r1 = P4._read_vram()
        pk_a, pk_r = max(pk_a, a1), max(pk_r, r1)

        reader_by_qi, aud_items, aud_flags = {}, [], {}
        for k, it in enumerate(reader_items):
            qi = it["qi"]
            st, rm, go = states[qi], round_meta[qi], gen_outs[k]
            exp_cites, eval_p2p, resolved_g = resolve_triadic_citations(
                go["cites"], rm["pid2pool_s3"], rm["slot_g"],
            )
            go["cites_eval"] = exp_cites
            go["eval_p2p"] = eval_p2p
            go["resolved_g"] = resolved_g
            reader_by_qi[qi] = go

            st["opened_pools"].append(list(rm["same_ev_pool"]))
            st["opened_later_pools"].append(list(rm["same_ev_pool"]))
            st["last_pool"] = list(rm["same_ev_pool"])
            st["ret_sec_tot"] += float(rm["rr_sec"])
            st["later_reader_sec"] += float(go["sec"])
            st["peak_ptok"] = max(st["peak_ptok"], int(go["ptok"]))
            st["cum_ptok"] += int(go["ptok"])
            st["cum_flops"] += int(go["ptok"]) ** 2
            st["ptok_by_r"][str(r)] = int(go["ptok"])
            st["ctxtok_by_r"][str(r)] = int(rm["ctx_tok"])

            b_bad = P4._is_bad_ans(st["best"]["ans"])
            a_bad = P4._is_bad_ans(go["ans"])
            same_a = (not b_bad) and (not a_bad) and (normalize_answer(go["ans"]) == normalize_answer(st["best"]["ans"]))
            need_prom = (True if st["is_refine_r1"] else ((not b_bad) and (not a_bad) and (not same_a)))
            aud_flags[qi] = (need_prom, b_bad, a_bad)

            if (r < st["max_r_for_q"]) or need_prom:
                if rm["delegated_p4"]:
                    aud_items.append({
                        "qi": qi, "pool_union": rm["same_ev_pool"], "union_pid2pool": rm["pid2pool_s3"],
                        "resolved_cites_pids": list(go["cites"]), "ans": go["ans"], "extra_pref": st["anchor"],
                    })
                else:
                    # raw(P_anchor_{r-1} ∪ resolved_cites_r) 구성 후 Stage A 원문 감사
                    union_pool = list(dict.fromkeys(list(st["anchor"]) + list(resolved_g) + list(rm["same_ev_pool"])))
                    _, union_p2p = M2.blocks_from_pool(ctx.paras, union_pool)
                    g2upid = {int(pi): pid for pid, pi in union_p2p.items()}
                    res_pids = [g2upid[gpi] for gpi in resolved_g if gpi in g2upid]
                    aud_items.append({
                        "qi": qi, "pool_union": union_pool, "union_pid2pool": union_p2p,
                        "resolved_cites_pids": res_pids, "ans": go["ans"], "extra_pref": st["anchor"],
                    })

        aud_by_qi_r = {}
        if aud_items:
            aud_outs = batch_audit_fn(aud_items)
            n_aud += len(aud_items)
            a2, r2 = P4._read_vram()
            pk_a, pk_r = max(pk_a, a2), max(pk_r, r2)
            for it, ao in zip(aud_items, aud_outs):
                aud_by_qi_r[it["qi"]] = ao

        # 4) 엄격 단조 승격 + refine_r1_closed (vlen_refine > vlen_1) + 비축소 앵커 + 조기종료
        for qi in active_qis:
            st, rm, go = states[qi], round_meta[qi], reader_by_qi[qi]
            need_prom, b_bad, a_bad = aud_flags[qi]
            aud_r = aud_by_qi_r.get(qi)
            if aud_r is not None:
                apt = int(aud_r["audit_prompt_tokens"])
                st["aud_sec_tot"] += float(aud_r["audit_seconds"])
                st["peak_ptok"] = max(st["peak_ptok"], apt)
                st["cum_ptok"] += apt
                st["cum_flops"] += apt ** 2

            if st["is_refine_r1"]:
                st["refined_r1_attempted"] = True
                # #232 패치 4: chain_closed==True AND len(verified) > len(aud1_verified) 일 때만 교체
                promote = (
                    (not a_bad) and aud_r is not None
                    and bool(aud_r["chain_closed"])
                    and len(aud_r.get("verified_pool_idxs", [])) > int(st["best"]["vcount"])
                )
                if promote:
                    st["refined_r1_adopted"] = True
            else:
                promote = False
                if b_bad and (not a_bad):
                    promote = True
                elif need_prom and aud_r is not None:
                    promote = bool(aud_r["chain_closed"]) or (
                        len(aud_r.get("verified_pool_idxs", [])) > int(st["best"]["vcount"])
                    )

            if promote:
                st["best"] = {
                    "round": r, "ans": go["ans"], "ans_strict": go["ans_strict"],
                    "cites": list(go["cites"]), "cites_eval": list(go["cites_eval"]),
                    "pool": list(rm["same_ev_pool"]), "pid2pool_eval": go["eval_p2p"],
                    "pas_tok": int(rm["same_ev_pas_tok"]), "json_ok": bool(go["json_ok"]),
                    "vcount": len(aud_r.get("verified_pool_idxs", [])) if aud_r is not None else st["best"]["vcount"],
                    "closed": bool(aud_r["chain_closed"]) if aud_r is not None else False,
                }

            if st["is_refine_r1"] or (aud_r is not None and bool(aud_r["chain_closed"])) or (r == st["max_r_for_q"]):
                if aud_r is not None and bool(aud_r["chain_closed"]):
                    st["closed_best"] = True
                st["active"] = False
                st["stopped_at_round"] = r
            elif aud_r is not None:
                new_anc, upd = P4.select_non_shrinking_anchor(
                    aud_r, aud_r["cited_pool_idxs"], st["anchor"], ctx.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
                )
                st["anchor"] = new_anc
                if upd:
                    st["state_aud"] = aud_r
                    st["mq_next"] = str(aud_r.get("missing_query", st["mq_next"]))
                elif bool(aud_r.get("json_ok", False)) and str(aud_r.get("missing_query", "")).strip():
                    st["mq_next"] = str(aud_r["missing_query"]).strip()

    recs = []
    for qi in qsel:
        st = states[qi]
        q = ctx.qs[qi]
        b = st["best"]
        opened_flat = []
        seen_op = set()
        for plist in st["opened_pools"]:
            for pi in plist:
                if int(pi) not in seen_op:
                    seen_op.add(int(pi))
                    opened_flat.append(int(pi))
        sc_l = M2.score_one(q, b["ans"], b["cites_eval"], b["pid2pool_eval"], b["pool"], opened_pool_idxs=opened_flat)
        sc_s = M2.score_one(q, b["ans_strict"], b["cites_eval"], b["pid2pool_eval"], b["pool"], opened_pool_idxs=opened_flat)
        tot_sec = float(st["ret_sec_tot"] + st["reader1_sec"] + st["aud_sec_tot"] + st["comp_sec_tot"] + st["later_reader_sec"])
        recs.append({
            "qid": q["qid"], "hop": int(q["hop"]), "comp": q["comp"], "cond": str(cond_name),
            "mode_p5": mode_p5, "w_focus": int(w_focus), "refine_r1_closed": bool(refine_r1_closed),
            "budget": WM_BUDGET, "passage_tokens": int(b["pas_tok"]),
            "max_context_tokens": int(st["max_context_tokens"]),
            "answer_pred": b["ans"], "answer_strict": b["ans_strict"],
            "em_strict": float(sc_s["em"]), "f1_strict": float(sc_s["f1"]),
            "citations": list(b["cites"]), "json_ok": bool(b["json_ok"]), "gold": q["answer"],
            "triggered": bool(st["triggered"]), "adopted_later_round": bool(b["round"] > 1),
            "best_round": int(b["round"]), "stopped_at_round": int(st["stopped_at_round"]),
            "closed_best": bool(st["closed_best"]),
            "refined_r1_attempted": bool(st["refined_r1_attempted"]),
            "refined_r1_adopted": bool(st["refined_r1_adopted"]),
            "triadic_used_by_r": dict(st["triadic_used_by_r"]),
            "ptok_by_r": dict(st["ptok_by_r"]),
            "ctxtok_by_r": dict(st["ctxtok_by_r"]),
            "active_prompt_tokens": int(st["peak_ptok"]), "final_prompt_tokens": int(st["peak_ptok"]),
            "peak_active_prompt_tokens": int(st["peak_ptok"]),
            "cumulative_active_prompt_tokens": int(st["cum_ptok"]),
            "attn_flops_proxy": int(st["cum_flops"]), "cumulative_attn_flops_proxy": int(st["cum_flops"]),
            "theoretical_kv_mib": M2.kv_mib_from_tokens(st["peak_ptok"]),
            "peak_theoretical_kv_mib": M2.kv_mib_from_tokens(st["peak_ptok"]),
            "retrieval_seconds": float(st["ret_sec_tot"]), "audit_seconds": float(st["aud_sec_tot"]),
            "compile_seconds": float(st["comp_sec_tot"]),
            "reader_seconds": float(st["reader1_sec"] + st["later_reader_sec"]),
            "extract_seconds": 0.0, "total_seconds": tot_sec, **sc_l,
        })
    return {"recs": recs, "peak_alloc_mib": pk_a, "peak_res_mib": pk_r, "n_audit_calls": n_aud}


def compute_4hop_dag_breakdown(recs_a, recs_b, q600):
    """4h_non_C16205 (n=65) 내부의 4hop1 (선형) vs 4hop3 (2-갈래 수렴 DAG) 분해."""
    q_nc = [q for q in q600 if int(q["hop"]) == 4 and q["comp"] != "C16205"]
    out = {"n": len(q_nc), "overall": P4.compute_paired_wlt_sign_mcnemar(recs_a, recs_b, q_nc), "by_dag": {}}
    for dag in ("4hop1", "4hop3"):
        qd = [q for q in q_nc if q["qid"].startswith(dag + "__")]
        if qd:
            out["by_dag"][dag] = P4.compute_paired_wlt_sign_mcnemar(recs_a, recs_b, qd)
    return out


# ------------------------------ Stage: tune / final / latency ------------------------------
def _probe_p4_ref_2h():
    p4_probe_raw = E.RAW_DIR + "/probe_tune_ban_kept_and_rejected_anchor_only.jsonl"
    if os.path.exists(p4_probe_raw):
        rs = [r for r in E.load_jsonl(p4_probe_raw) if int(r["hop"]) == 2]
        if rs:
            return float(np.mean([r["f1"] for r in rs])) * 100.0
    return 53.733333333333334


def stage_tune(args):
    lock_path = E.TUNE_DIR + "/locked_p5_config.json"
    if (not args.allow_rerun) and os.path.exists(lock_path):
        lk = E.jload(lock_path)
        E.log("[tune reuse] locked_p5_config.json 존재: W_focus=%d refine_r1=%s go=%s" % (
            lk["best_w_focus"], lk["best_refine_r1_closed"], lk["go_decision"]["go"]), "p5")
        return lk

    t0 = time.time()
    p4_cfg = E.jload(E.TUNE_DIR + "/locked_p4_config.json")
    probe_p4_2h_f1 = _probe_p4_ref_2h()

    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    qsel = list(range(len(ctx_p.qs)))
    expected_qids = [ctx_p.qs[qi]["qid"] for qi in qsel]
    sealed = P4._load_probe_sealed(ctx_p, qsel)
    tok = E.get_tokenizer()

    _ = ctx_p.bm25
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_p.paras)
    scorer, q0_by_qi = P4._load_q0_by_qi(ctx_p, ml, Demb, tau, qsel)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")

    cells = []
    try:
        for wf in TUNE_W_FOCUS:
            for ref1 in TUNE_REFINE_R1:
                raw_p = E.RAW_DIR + "/probe_tune_p5_w%d_ref%d.jsonl" % (wf, int(ref1))
                cached = None if args.allow_rerun else P4._load_jsonl_if_complete(raw_p, expected_qids)
                if cached is not None:
                    recs = cached
                else:
                    res = run_p5_loop(
                        ctx_p, qsel, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"],
                        q0_by_qi, scorer, tok, "p5", wf, ref1,
                        "p5_w%d_ref%d" % (wf, int(ref1)), sealed["ret_sec_per_q"], p4_cfg=p4_cfg, qwen=qwen,
                    )
                    recs = res["recs"]
                    E.write_jsonl(recs, raw_p)
                summ = M2.score_and_aggregate(recs)
                h2_f1 = summ["by_hop"]["2"]["ans_f1"]
                cells.append({
                    "w_focus": int(wf), "refine_r1_closed": bool(ref1),
                    "pass_2h_guard": bool(h2_f1 >= probe_p4_2h_f1 - 1.0),
                    "by_hop_2_f1": float(h2_f1), "by_hop_34": summ["by_hop"]["3+4"], "overall": summ["overall"],
                    "round_context_stats": compute_round_context_stats(recs),
                })
                E.log("[tune P5] w=%d ref1=%s: 2h=%.2f%% 3+4h=%.2f%% all=%.2f%% guard=%s" % (
                    wf, ref1, h2_f1, summ["by_hop"]["3+4"]["ans_f1"], summ["overall"]["ans_f1"],
                    h2_f1 >= probe_p4_2h_f1 - 1.0), "p5")

        kept = [c for c in cells if c["pass_2h_guard"]]
        two_hop_filter_fallback = (len(kept) == 0)
        pool_sel = kept if kept else cells
        best_c = max(pool_sel, key=lambda c: (c["by_hop_34"]["ans_f1"], c["overall"]["ans_f1"], c["by_hop_34"]["active_wm_complete"]))

        # 동일 W_focus 에서 P5a 대조군도 probe_dev 평가
        p5a_raw = E.RAW_DIR + "/probe_tune_p5a_w%d.jsonl" % best_c["w_focus"]
        p5a_cached = None if args.allow_rerun else P4._load_jsonl_if_complete(p5a_raw, expected_qids)
        if p5a_cached is not None:
            p5a_recs = p5a_cached
        else:
            p5a_recs = run_p5_loop(
                ctx_p, qsel, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"],
                q0_by_qi, scorer, tok, "p5a", best_c["w_focus"], False,
                "p5a_w%d" % best_c["w_focus"], sealed["ret_sec_per_q"], p4_cfg=p4_cfg, qwen=qwen,
            )["recs"]
            E.write_jsonl(p5a_recs, p5a_raw)
        p5a_summ = M2.score_and_aggregate(p5a_recs)
    finally:
        qwen.close()
        ml.close()
        del Demb, scorer
        P4._cleanup_vram()

    all_drop = all(c["overall"]["ans_f1"] < P4_PROBE_ALL_F1 - 1.0 for c in cells)
    go_flag = (
        (best_c["by_hop_34"]["ans_f1"] > P4_PROBE_34H_F1)
        and (best_c["overall"]["ans_f1"] >= P4_PROBE_ALL_F1)
        and (best_c["overall"]["ans_f1"] > p5a_summ["overall"]["ans_f1"])
        and bool(best_c["pass_2h_guard"])
    )
    locked = {
        "spec": "SPRINT3_P4_SPEC.ko.md §1.4 & §2.8 (P5-rev1)",
        "seed": E.SEED,
        "best_w_focus": int(best_c["w_focus"]),
        "best_refine_r1_closed": bool(best_c["refine_r1_closed"]),
        "two_hop_filter_fallback": two_hop_filter_fallback,
        "probe_p4_ref": {"2h_f1": probe_p4_2h_f1, "34h_f1": P4_PROBE_34H_F1, "overall_f1": P4_PROBE_ALL_F1},
        "probe_p5a": {
            "overall": p5a_summ["overall"], "by_hop_34": p5a_summ["by_hop"]["3+4"],
            "round_context_stats": compute_round_context_stats(p5a_recs),
        },
        "all_cells": cells,
        "go_decision": {
            "go": bool(go_flag),
            "all_cells_dropped_gt_1pp_vs_p4": bool(all_drop),
            "best_34h_f1": float(best_c["by_hop_34"]["ans_f1"]),
            "best_overall_f1": float(best_c["overall"]["ans_f1"]),
            "p5a_overall_f1": float(p5a_summ["overall"]["ans_f1"]),
        },
        "wall_seconds": time.time() - t0,
    }
    E.jdump(locked, lock_path)
    E.log("=== P5 tune 완료: w=%d ref1=%s GO=%s ===" % (locked["best_w_focus"], locked["best_refine_r1_closed"], go_flag), "p5")
    return locked


def stage_final(args):
    lk5 = E.jload(E.TUNE_DIR + "/locked_p5_config.json")
    if (not lk5["go_decision"]["go"]) and (not args.force_holdout):
        E.log("[NO-GO 차단] probe_dev Go/No-Go 게이트 미통과 -> holdout_eval 열람/실행 중단 (--force-holdout 미지정)", "p5")
        return {"blocked_by_go_gate": True, "go_decision": lk5["go_decision"]}

    done_path = E.FINAL_DIR + "/p5_final_done.json"
    out_path = E.FINAL_DIR + "/exp4_p5_triadic_summary.json"
    if (not args.allow_rerun) and os.path.exists(done_path) and os.path.exists(out_path):
        return E.jload(out_path)

    p4_cfg = E.jload(E.TUNE_DIR + "/locked_p4_config.json")
    wf = int(lk5["best_w_focus"])
    ref1 = bool(lk5["best_refine_r1_closed"])

    ctx_h = D2.load_eval_ctx("hold", allow_holdout=True)
    q600 = ctx_h.qs
    all_idx = list(range(len(q600)))
    expected_qids = [q["qid"] for q in q600]
    sealed = P4._load_hold_sealed(ctx_h, all_idx)
    mem_map = M2.load_s2_non_memorized_map()
    tok = E.get_tokenizer()

    _ = ctx_h.bm25
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_h.paras)
    scorer, q0_by_qi = P4._load_q0_by_qi(ctx_h, ml, Demb, tau, all_idx)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")

    t0 = time.time()
    try:
        p5a_raw = E.RAW_DIR + "/qa_p5a_pruned_raw_n600.jsonl"
        p5_raw = E.RAW_DIR + "/qa_p5_triadic_w2048_n600.jsonl"
        p5a_c = None if args.allow_rerun else P4._load_jsonl_if_complete(p5a_raw, expected_qids)
        p5_c = None if args.allow_rerun else P4._load_jsonl_if_complete(p5_raw, expected_qids)

        res_p5a = {"recs": p5a_c, "peak_alloc_mib": None, "peak_res_mib": None} if p5a_c else run_p5_loop(
            ctx_h, all_idx, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"],
            q0_by_qi, scorer, tok, "p5a", wf, False, "p5a_pruned_w2048", sealed["ret_sec_per_q"], p4_cfg=p4_cfg, qwen=qwen,
        )
        if not p5a_c:
            E.write_jsonl(res_p5a["recs"], p5a_raw)

        res_p5 = {"recs": p5_c, "peak_alloc_mib": None, "peak_res_mib": None} if p5_c else run_p5_loop(
            ctx_h, all_idx, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"],
            q0_by_qi, scorer, tok, "p5", wf, ref1, "p5_triadic_w2048", sealed["ret_sec_per_q"], p4_cfg=p4_cfg, qwen=qwen,
        )
        if not p5_c:
            E.write_jsonl(res_p5["recs"], p5_raw)
    finally:
        qwen.close()
        ml.close()
        del Demb, scorer
        P4._cleanup_vram()

    p4_recs = P4._load_jsonl_if_complete(E.RAW_DIR + "/qa_p4_r4_m2_n600.jsonl", expected_qids)
    p4b_recs = P4._load_jsonl_if_complete(E.RAW_DIR + "/qa_p4b_r4_nom2_n600.jsonl", expected_qids)
    assert all(r["max_context_tokens"] <= WM_BUDGET for r in res_p5["recs"]), "P5 > 2048 위반"
    assert all(r["max_context_tokens"] <= WM_BUDGET for r in res_p5a["recs"]), "P5a > 2048 위반"

    nm_set = {qid for qid, em in mem_map.items() if em < 1.0} if mem_map else set()
    slices = {
        "overall": q600,
        "non_memorized": [q for q in q600 if q["qid"] in nm_set] if nm_set else [],
        "3+4h": [q for q in q600 if int(q["hop"]) in (3, 4)],
        "non_memorized_3+4h": [q for q in q600 if int(q["hop"]) in (3, 4) and q["qid"] in nm_set] if nm_set else [],
        "4h_non_C16205": [q for q in q600 if int(q["hop"]) == 4 and q["comp"] != "C16205"],
    }
    pairs = [
        ("P5_vs_P4", res_p5["recs"], p4_recs),
        ("P5_vs_P5a", res_p5["recs"], res_p5a["recs"]),
        ("P5a_vs_P4", res_p5a["recs"], p4_recs),
        ("P5_vs_P4b", res_p5["recs"], p4b_recs),
        ("P5_vs_P3", res_p5["recs"], sealed["p3_recs"]),
        ("P5_vs_C0", res_p5["recs"], sealed["c0_recs"]),
        ("P5_vs_C2", res_p5["recs"], sealed["c2_recs"]),
    ]
    boot = {}
    for pname, ra, rb in pairs:
        if rb is None:
            continue
        boot[pname] = {sn + "_f1": M2.bootstrap_vs(ra, rb, qs, metric="f1", n_boot=10000) for sn, qs in slices.items() if qs}
        boot[pname]["overall_em"] = M2.bootstrap_vs(ra, rb, slices["overall"], metric="em", n_boot=10000)

    summary = {
        "spec": "SPRINT3_P4_SPEC.ko.md §1.4 & §2.8", "seed": E.SEED,
        "locked_p5_config": lk5, "max_context_tokens_violations": 0,
        "conditions": {
            "P5a_pruned_w2048": M2.score_and_aggregate(
                res_p5a["recs"], mem_map=mem_map, peak_alloc_mib=res_p5a["peak_alloc_mib"],
                peak_res_mib=res_p5a["peak_res_mib"], extra={"round_context_stats": compute_round_context_stats(res_p5a["recs"])},
            ),
            "P5_triadic_w2048": M2.score_and_aggregate(
                res_p5["recs"], mem_map=mem_map, peak_alloc_mib=res_p5["peak_alloc_mib"],
                peak_res_mib=res_p5["peak_res_mib"], extra={"round_context_stats": compute_round_context_stats(res_p5["recs"])},
            ),
        },
        "bootstraps": boot,
        "4h_non_C16205_dag_breakdown": {
            "P5_vs_P4": compute_4hop_dag_breakdown(res_p5["recs"], p4_recs, q600) if p4_recs else None,
            "P5_vs_P5a": compute_4hop_dag_breakdown(res_p5["recs"], res_p5a["recs"], q600),
            "P5_vs_P3": compute_4hop_dag_breakdown(res_p5["recs"], sealed["p3_recs"], q600),
        },
        "wall_seconds": time.time() - t0,
    }
    E.jdump(summary, out_path)
    E.jdump({"done": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, done_path)
    return summary


def stage_latency(args):
    out_path = E.FINAL_DIR + "/LATENCY_P5_BS1_N30.json"
    if (not args.allow_rerun) and os.path.exists(out_path):
        return E.jload(out_path)
    lk5 = E.jload(E.TUNE_DIR + "/locked_p5_config.json")
    p4_cfg = E.jload(E.TUNE_DIR + "/locked_p4_config.json")
    ctx_h = D2.load_eval_ctx("hold", allow_holdout=True)
    n30_idx = ctx_h.stratified_n30()
    _ = ctx_h.bm25
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_h.paras)
    scorer, q0_by_qi = P4._load_q0_by_qi(ctx_h, ml, Demb, tau, n30_idx)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    tok = E.get_tokenizer()
    sealed = P4._load_hold_sealed(ctx_h, list(range(len(ctx_h.qs))))
    try:
        res_p5a = run_p5_loop(
            ctx_h, n30_idx, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"], q0_by_qi, scorer, tok,
            "p5a", lk5["best_w_focus"], False, "lat_p5a", sealed["ret_sec_per_q"], p4_cfg=p4_cfg, qwen=qwen,
        )
        res_p5 = run_p5_loop(
            ctx_h, n30_idx, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"], q0_by_qi, scorer, tok,
            "p5", lk5["best_w_focus"], lk5["best_refine_r1_closed"], "lat_p5", sealed["ret_sec_per_q"], p4_cfg=p4_cfg, qwen=qwen,
        )
    finally:
        qwen.close()
        ml.close()
        del Demb, scorer
        P4._cleanup_vram()

    def _st(recs):
        tots = [r["total_seconds"] for r in recs]
        comps = [r["compile_seconds"] for r in recs]
        return {"mean_total_seconds": float(np.mean(tots)), "median_total_seconds": float(np.median(tots)),
                "p95_total_seconds": float(np.percentile(tots, 95)), "mean_compile_seconds": float(np.mean(comps))}

    payload = {
        "n": len(n30_idx), "bs": 1,
        "P5a_pruned_w2048": {**_st(res_p5a["recs"]), "peak_allocated_mib": res_p5a["peak_alloc_mib"], "peak_reserved_mib": res_p5a["peak_res_mib"]},
        "P5_triadic_w2048": {**_st(res_p5["recs"]), "peak_allocated_mib": res_p5["peak_alloc_mib"], "peak_reserved_mib": res_p5["peak_res_mib"]},
    }
    E.jdump(payload, out_path)
    return payload


# ------------------------------ Smoke & CPU-Check (GPU 절대 미사용) ------------------------------
def run_smoke():
    P4._reset_vram()
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    qsel = [0, 1]
    sealed = P4._load_probe_sealed(ctx_p, list(range(len(ctx_p.qs))))
    tok = E.get_tokenizer()
    _ = ctx_p.bm25
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_p.paras)
    scorer, q0_by_qi = P4._load_q0_by_qi(ctx_p, ml, Demb, tau, qsel)
    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    try:
        r5a = run_p5_loop(ctx_p, qsel, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"], q0_by_qi, scorer, tok,
                          "p5a", 900, False, "smoke_p5a", sealed["ret_sec_per_q"], qwen=qwen)
        r5 = run_p5_loop(ctx_p, qsel, sealed["wm2k"], sealed["c0_by_qid"], sealed["aud1_by_qi"], q0_by_qi, scorer, tok,
                         "p5", 900, True, "smoke_p5", sealed["ret_sec_per_q"], qwen=qwen)
    finally:
        qwen.close()
        ml.close()
        del Demb, scorer
        P4._cleanup_vram()
    assert max(r5a["peak_res_mib"], r5["peak_res_mib"]) < 14336.0
    E.jdump({"p5a_res": r5a["peak_res_mib"], "p5_res": r5["peak_res_mib"]}, E.CACHE_DIR + "/smoke_exp4.json")


def run_cpu_check():
    print("=== s3p4_exp4_triadic_synthesis.py --cpu-check 시작 ===")
    assert E.CODE_DIR == sys.path[0]

    # 1) holdout allow_holdout=False 차단 확인
    blocked = False
    try:
        D2.load_eval_ctx("hold", allow_holdout=False)
    except Exception:
        blocked = True
    assert blocked, "holdout allow_holdout=False 가드 실패"
    print("[PASS 1/6] holdout allow_holdout=False 차단 확인")

    # 2) Same-Evidence 선택 불변식 (P5a == P5, pool_1 과점유 없음)
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    sealed_p = P4._load_probe_sealed(ctx_p, list(range(len(ctx_p.qs))))
    tok = E.get_tokenizer()
    pool_1 = list(sealed_p["wm2k"][0][0])
    cited_1 = [pool_1[0]]
    anc_2 = [pool_1[1], pool_1[2]]

    class _MockSc:
        def __init__(self, n_docs):
            self.Demb = np.zeros((n_docs, 4), dtype=np.float32)

    q0_mock = {i: np.zeros(ctx_p.N, dtype=np.float32) for i in range(4)}

    def _mock_cos(qt, ev):
        arr = np.linspace(0.0, 1.0, ctx_p.N, dtype=np.float64)
        return arr

    r_res2, u_res2, w_res2 = select_same_evidence_r_res(
        ctx_p, _MockSc(ctx_p.N), 0, pool_1, cited_1, [], anc_2, "mq test", q0_mock[0],
        w_focus=900, dense_fn=_mock_cos,
    )
    assert not (set(r_res2) & set(anc_2)), "R_res 가 P_anchor 와 중복됨"
    assert not (set(r_res2) & set(pool_1)), "len(P_anchor)>=2 일 때 pool_1 백업 0개여야 함"
    assert u_res2 <= w_res2 and u_res2 >= 650, "650+ 신규 회수 미달: %d" % u_res2

    # 무증발(No-Black-Hole) 불변식 단언: len(anc)==1 시 미유지·미인용 pool_1[1..3] 이 valid_new 에서 검색 복구 가능해야 함
    anc_bh = [pool_1[0]]
    cited_bh = [pool_1[1]]
    target_bh = pool_1[2]

    def _bh_cos(qt, ev):
        arr = np.zeros(ctx_p.N, dtype=np.float64)
        arr[target_bh] = 10.0
        return arr

    r_bh, _, _ = select_same_evidence_r_res(
        ctx_p, _MockSc(ctx_p.N), 0, pool_1, cited_bh, [], anc_bh, "mq test", q0_mock[0],
        w_focus=900, pas_budget_m2=1808, mask_mode="ban_kept_and_rejected", dense_fn=_bh_cos,
    )
    assert target_bh in r_bh, "블랙홀 버그 잔존: 미유지·미인용 pool_1[2] (%d) 가 복구되지 않음" % target_bh
    same_bh = set(anc_bh) | set(r_bh)
    unbanned_pool1 = set(pool_1) - set(cited_bh)
    assert unbanned_pool1 <= (same_bh | set(np.flatnonzero(ctx_p.cand["1m"][0]))), "무증발 불변식 위반"
    print("[PASS 2/6] Same-Evidence R_res & 무증발(No-Black-Hole) 불변식 확인 (u_res=%d <= w_res=%d)" % (u_res2, w_res2))

    # 3) |vsteps|==1, 단일문단 다중불릿(len(vs)==2, len(distinct)==1), >=2 3-항 소거, compile_ok=False M2 대칭 폴백 검증
    vs1 = _valid_verified_steps([{"source": "P0001", "fact": "A links to B."}], [pool_1[0]])
    cpr1, cpf1 = build_compiler_prompt(ctx_p.qs[0]["question"], vs1)
    assert "Passages:" not in cpr1 and "[V1]" in cpr1, "컴파일러 프롬프트에 방해 문단 유입"
    comp1 = parse_compiler_output(cpf1, 'Slot1A", "slot2": "", "residual_question": "Where is B?"}', ctx_p.qs[0]["question"], vs1)
    blks1, _ = M2.blocks_from_pool(ctx_p.paras, [pool_1[0]] + r_res2[:3])
    ptok1 = sum(int(ctx_p.ntok[p]) for p in ([pool_1[0]] + r_res2[:3]))
    _, _, ctok1, used_tri1 = build_p5_triadic_prompt(tok, ctx_p.qs[0]["question"], blks1, ptok1, comp1, len(_distinct_verified_globals(vs1)))
    assert (not used_tri1) and ctok1 <= 2048, "|distinct|==1 에서 상류 원문이 소거됨"

    # 단일 문단 다중 불릿(len(vs)==2, len(distinct)==1) 시에도 3-항 소거 차단 + P4 완전 위임 확인
    vs_same_para = _valid_verified_steps([
        {"source": "P0001", "fact": "Bullet 1 from same para."},
        {"source": "P0001", "fact": "Bullet 2 from same para."},
    ], [pool_1[0]])
    assert len(vs_same_para) == 2 and len(_distinct_verified_globals(vs_same_para)) == 1
    comp_calls_single = [0]
    prompts_single = []
    c0_s1 = {ctx_p.qs[0]["qid"]: {"qid": ctx_p.qs[0]["qid"], "answer_pred": "unknown", "citations": ["P0001"], "active_prompt_tokens": 2000, "reader_seconds": 0.1, "retrieval_seconds": 0.01, "json_ok": True}}
    aud_s1 = {0: {"qi": 0, "triggered": True, "chain_closed": False, "verified_pool_idxs": [pool_1[0]],
                  "verified_steps": [{"source": "P0001", "fact": "Bullet 1 from same para."}, {"source": "P0001", "fact": "Bullet 2 from same para."}],
                  "cited_pool_idxs": [pool_1[0]], "missing_link": "m", "missing_query": "mq", "audit_prompt_tokens": 400, "audit_seconds": 0.02, "json_ok": True}}

    def _cap_reader_single(its):
        prompts_single.extend(it["prompt"] for it in its)
        return [{"ans": "Ans", "ans_strict": "Ans", "cites": ["P0001"], "json_ok": True, "ptok": 2100, "sec": 0.05} for _ in its]

    def _cnt_comp(_its):
        comp_calls_single[0] += 1
        return []

    res_single_para = run_p5_loop(
        ctx_p, [0], sealed_p["wm2k"], c0_s1, aud_s1, q0_mock, _MockSc(ctx_p.N), tok,
        "p5", 900, False, "mock_single_para", 0.01,
        batch_reader_fn=_cap_reader_single, batch_compiler_fn=_cnt_comp,
        batch_audit_fn=lambda its: [{"json_ok": True, "chain_closed": True, "verified_pool_idxs": [pool_1[0], pool_1[1]],
                                     "verified_steps": [], "cited_pool_idxs": [pool_1[0]], "missing_link": "none", "missing_query": "",
                                     "audit_prompt_tokens": 400, "audit_seconds": 0.02} for _ in its],
        dense_fn=_mock_cos,
    )
    assert comp_calls_single[0] == 0 and not res_single_para["recs"][0]["triadic_used_by_r"]["2"], "단일 문단 다중 불릿 시 P4 위임 실패"
    assert "Verified Intermediate Facts" in prompts_single[0], "P4 위임 시 M2 노트가 포함되어야 함"

    vs2 = _valid_verified_steps([
        {"source": "P0001", "fact": "Bridge1 leads to MidX."},
        {"source": "P0002", "fact": "MidX is located in CityY."},
    ], anc_2)
    cpr2, cpf2 = build_compiler_prompt(ctx_p.qs[0]["question"], vs2)
    comp2 = parse_compiler_output(
        cpf2, 'Bridge1 is in CityY", "slot2": "Branch2 fact", "slot1_steps": [1], "slot2_steps": [2], "residual_question": "Who founded CityY?"}',
        ctx_p.qs[0]["question"], vs2,
    )
    assert comp2["compile_ok"] and comp2["slot_global_idxs"]["S01"] == [anc_2[0]] and comp2["slot_global_idxs"]["S02"] == [anc_2[1]]
    blks_s3, p2p_s3 = M2.blocks_from_pool(ctx_p.paras, r_res2[:4])
    ptok_s3 = sum(int(ctx_p.ntok[p]) for p in r_res2[:4])
    pr2, _, ctok2, used_tri2 = build_p5_triadic_prompt(tok, ctx_p.qs[0]["question"], blks_s3, ptok_s3, comp2, len(vs2))
    assert used_tri2 and ctok2 <= 2048 and "[S01]" in pr2 and "[S02]" in pr2
    print("[PASS 3/6] 무방해 컴파일 · |vsteps|==1 보존 vs >=2 3-항 소거 · 예산(%d<=2048) 확인" % ctok2)

    # 4) [S01]/[S02]+[P000x] 인용 역매핑(SupRec) & refine_r1_closed (vlen_refine > vlen_1) 가드 검증
    exp_cites, eval_p2p, res_g = resolve_triadic_citations(["S01", "S02", "P0001"], p2p_s3, comp2["slot_global_idxs"])
    assert set(res_g) == {anc_2[0], anc_2[1], r_res2[0]}
    q_syn = {"qid": ctx_p.qs[0]["qid"], "hop": 3, "comp": "C_SYN", "question": "q?", "answer": "Ans", "aliases": [],
             "chain_pool": [anc_2[0], anc_2[1], r_res2[0]]}
    sc_tri = M2.score_one(q_syn, "Ans", exp_cites, eval_p2p, anc_2 + r_res2[:4])
    assert sc_tri["sup_rec"] == 1.0 and sc_tri["sup_em"] == 1.0, "S01/S02+P000x SupRec 역매핑 실패"

    # refine_r1_closed: vlen_refine == vlen_1 이면 거부, vlen_refine > vlen_1 & closed 면 채택
    c0_m = {
        ctx_p.qs[0]["qid"]: {"qid": ctx_p.qs[0]["qid"], "answer_pred": "OrigClosedAns", "citations": ["P0001"], "active_prompt_tokens": 2000, "reader_seconds": 0.1, "retrieval_seconds": 0.01, "json_ok": True},
        ctx_p.qs[1]["qid"]: {"qid": ctx_p.qs[1]["qid"], "answer_pred": "OrigAns1", "citations": ["P0001"], "active_prompt_tokens": 2000, "reader_seconds": 0.1, "retrieval_seconds": 0.01, "json_ok": True},
    }
    aud1_m = {
        0: {"qi": 0, "triggered": False, "chain_closed": True, "verified_pool_idxs": anc_2,
            "verified_steps": [{"source": "P0001", "fact": "f1"}, {"source": "P0002", "fact": "f2"}],
            "cited_pool_idxs": anc_2, "missing_link": "none", "missing_query": "", "audit_prompt_tokens": 400, "audit_seconds": 0.02, "json_ok": True},
        1: {"qi": 1, "triggered": False, "chain_closed": True, "verified_pool_idxs": anc_2,
            "verified_steps": [{"source": "P0001", "fact": "f1"}, {"source": "P0002", "fact": "f2"}],
            "cited_pool_idxs": anc_2, "missing_link": "none", "missing_query": "", "audit_prompt_tokens": 400, "audit_seconds": 0.02, "json_ok": True},
    }
    res_loop = run_p5_loop(
        ctx_p, [0, 1], sealed_p["wm2k"], c0_m, aud1_m, q0_mock, _MockSc(ctx_p.N), tok,
        "p5", 900, True, "mock_p5", 0.01,
        batch_reader_fn=lambda its: [{"ans": "NewAns%d" % it["qi"], "ans_strict": "NewAns%d" % it["qi"], "cites": ["S01", "P0001"], "json_ok": True, "ptok": 2000, "sec": 0.05} for it in its],
        batch_compiler_fn=lambda its: [{"compile_ok": True, "slot1": "S1", "slot2": "S2", "residual_question": "ResQ", "slot_global_idxs": {"S01": [anc_2[0]], "S02": [anc_2[1]]}, "ptok": 120, "sec": 0.02} for _ in its],
        batch_audit_fn=lambda its: [
            # qi=0 은 len(verified)==2 (== vlen_1) -> 교체 거부! qi=1 은 len(verified)==3 (> vlen_1) -> 교체 승인!
            {"json_ok": True, "chain_closed": True, "verified_pool_idxs": it["pool_union"][:(2 if it["qi"] == 0 else 3)],
             "verified_steps": [], "cited_pool_idxs": it["pool_union"][:3], "missing_link": "none", "missing_query": "",
             "audit_prompt_tokens": 500, "audit_seconds": 0.02}
            for it in its
        ],
        dense_fn=_mock_cos,
    )
    lmap = {r["qid"]: r for r in res_loop["recs"]}
    assert lmap[ctx_p.qs[0]["qid"]]["answer_pred"] == "OrigClosedAns" and not lmap[ctx_p.qs[0]["qid"]]["refined_r1_adopted"]
    assert lmap[ctx_p.qs[1]["qid"]]["answer_pred"] == "NewAns1" and lmap[ctx_p.qs[1]["qid"]]["refined_r1_adopted"]
    assert "2" in lmap[ctx_p.qs[1]["qid"]]["ptok_by_r"] and "2" in lmap[ctx_p.qs[1]["qid"]]["ctxtok_by_r"]
    rstats = compute_round_context_stats(res_loop["recs"])
    assert rstats["n_triadic_rounds"] == 2 and rstats["mean_triadic_round_context_tokens"] <= 2048

    # compile_ok == False 시 P5 가 P5a 와 동일한 M2 노트로 대칭 폴백하며 same_evidence_pool 100% 일치 확인
    trig_c0 = {ctx_p.qs[0]["qid"]: {"qid": ctx_p.qs[0]["qid"], "answer_pred": "unknown", "citations": ["P0001"], "active_prompt_tokens": 2000, "reader_seconds": 0.1, "retrieval_seconds": 0.01, "json_ok": True}}
    trig_aud1 = {0: {"qi": 0, "triggered": True, "chain_closed": False, "verified_pool_idxs": anc_2,
                     "verified_steps": [{"source": "P0001", "fact": "f1"}, {"source": "P0002", "fact": "f2"}],
                     "cited_pool_idxs": anc_2, "missing_link": "m", "missing_query": "mq", "audit_prompt_tokens": 400, "audit_seconds": 0.02, "json_ok": True}}
    pr_p5a, pr_p5_fail = [], []
    r_p5a_sym = run_p5_loop(
        ctx_p, [0], sealed_p["wm2k"], trig_c0, trig_aud1, q0_mock, _MockSc(ctx_p.N), tok,
        "p5a", 900, False, "sym_p5a", 0.01,
        batch_reader_fn=lambda its: (pr_p5a.extend([x["prompt"] for x in its]) or [{"ans": "Ok", "ans_strict": "Ok", "cites": ["P0001"], "json_ok": True, "ptok": 2100, "sec": 0.05} for _ in its]),
        batch_audit_fn=lambda its: [{"json_ok": True, "chain_closed": True, "verified_pool_idxs": anc_2, "verified_steps": [], "cited_pool_idxs": anc_2, "missing_link": "none", "missing_query": "", "audit_prompt_tokens": 400, "audit_seconds": 0.02} for _ in its],
        dense_fn=_mock_cos,
    )
    r_p5_fail_sym = run_p5_loop(
        ctx_p, [0], sealed_p["wm2k"], trig_c0, trig_aud1, q0_mock, _MockSc(ctx_p.N), tok,
        "p5", 900, False, "sym_p5_fail", 0.01,
        batch_reader_fn=lambda its: (pr_p5_fail.extend([x["prompt"] for x in its]) or [{"ans": "Ok", "ans_strict": "Ok", "cites": ["P0001"], "json_ok": True, "ptok": 2100, "sec": 0.05} for _ in its]),
        batch_compiler_fn=lambda its: [{"compile_ok": False, "slot1": "", "slot2": "", "residual_question": ctx_p.qs[0]["question"], "slot_global_idxs": {"S01": anc_2, "S02": []}, "ptok": 80, "sec": 0.01} for _ in its],
        batch_audit_fn=lambda its: [{"json_ok": True, "chain_closed": True, "verified_pool_idxs": anc_2, "verified_steps": [], "cited_pool_idxs": anc_2, "missing_link": "none", "missing_query": "", "audit_prompt_tokens": 400, "audit_seconds": 0.02} for _ in its],
        dense_fn=_mock_cos,
    )
    assert pr_p5a[0] == pr_p5_fail[0] and "Verified Intermediate Facts" in pr_p5_fail[0], "compile_ok=False 대칭 M2 폴백 실패"
    assert r_p5a_sym["recs"][0]["passage_tokens"] == r_p5_fail_sym["recs"][0]["passage_tokens"], "Same-Evidence 불일치"
    print("[PASS 4/6] [S01]/[S02]+[P000x] 역매핑, vlen_refine>vlen_1, 대칭 M2 폴백, round_context_stats 검증")

    # 5) 4hop1 vs 4hop3 분해 + Same-Evidence P5a/P5 100% 일치 확인
    q_dag = [
        {"qid": "4hop1__a", "hop": 4, "comp": "C19422"},
        {"qid": "4hop3__b", "hop": 4, "comp": "C15118"},
        {"qid": "4hop1__c", "hop": 4, "comp": "C16205"},
    ]
    ra = [{"qid": "4hop1__a", "f1": 1.0, "em": 1.0}, {"qid": "4hop3__b", "f1": 0.5, "em": 0.0}, {"qid": "4hop1__c", "f1": 0.0, "em": 0.0}]
    rb = [{"qid": "4hop1__a", "f1": 0.0, "em": 0.0}, {"qid": "4hop3__b", "f1": 0.0, "em": 0.0}, {"qid": "4hop1__c", "f1": 0.0, "em": 0.0}]
    dag_res = compute_4hop_dag_breakdown(ra, rb, q_dag)
    assert dag_res["n"] == 2 and dag_res["by_dag"]["4hop1"]["n"] == 1 and dag_res["by_dag"]["4hop3"]["n"] == 1
    print("[PASS 5/6] 4hop1 vs 4hop3 (n=65 제외 C16205) 분해 파이프라인 검증")

    # 6) 본 프로세스 GPU 무할당 확인
    my_pid = str(os.getpid())
    assert not any(p.startswith(my_pid + ",") for p in E.gpu_compute_procs()), "본 프로세스 GPU 점유 감지"
    if torch.cuda.is_available():
        assert torch.cuda.memory_allocated() == 0 and torch.cuda.memory_reserved() == 0
    print("[PASS 6/6] 본 프로세스 GPU 미점유 확인 완료 — S3P4_EXP4_CPU_CHECK_OK")


def _run_smoke_subprocess():
    rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--smoke-worker"])
    if rc != 0:
        raise SystemExit(rc)
    assert not E.gpu_compute_procs()


def main():
    parser = argparse.ArgumentParser(description="Sprint 3 P4 (Exp 4 / P5) 3-항 구조적 컨텍스트 합성")
    parser.add_argument("--cpu-check", action="store_true", help="CPU 전용 단위·불변식 검증")
    parser.add_argument("--smoke", action="store_true", help="probe_dev 첫 2문항 GPU 스모크")
    parser.add_argument("--smoke-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=["tune", "final", "latency", "all"], default=None, help="실행 단계")
    parser.add_argument("--allow_rerun", action="store_true", help="기존 캐시 무시 재실행")
    parser.add_argument("--force-holdout", action="store_true", help="probe_dev Go/No-Go 게이트 무시 강제 실행")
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
