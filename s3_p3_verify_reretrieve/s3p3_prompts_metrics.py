"""Sprint 3 Phase 3 (P3) Stage A 감사·C1 자기검산·Pass-2 채점·보존/구제 행렬·판정 경계 모듈.

SPRINT3_P3_SPEC.ko.md §2~§3 규약 준수.
"""
import os
import re
import sys

P3_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if P3_CODE_DIR not in sys.path:
    sys.path.insert(0, P3_CODE_DIR)
if sys.path[0] != P3_CODE_DIR:
    sys.path.remove(P3_CODE_DIR)
    sys.path.insert(0, P3_CODE_DIR)

import env_setup as E
import s3p2_qa_metrics as M2
from metrics.answer import normalize_answer

# ------------------------------ Stage A 감사 프롬프트 & 파서 ------------------------------
AUDIT_INSTR = (
    "Audit whether the cited passages alone logically connect to support the provisional answer for the multi-hop question.\n"
    "Reply with exactly one JSON object and nothing else, in the form:\n"
    '{"verified_steps": [{"source": "Pxxxx", "fact": "..."}], "verified_sources": ["Pxxxx", ...], '
    '"missing_link": "none|...", "missing_query": "...", "chain_closed": true|false}.\n'
    "- Only put passages in verified_steps / verified_sources if they form a valid, connected reasoning step for the question.\n"
    "- Exclude unrelated or disconnected passages from verified_steps.\n"
    "- Set chain_closed to true ONLY if every required reasoning hop from question to provisional answer is grounded in verified_steps and nothing is missing.\n"
    "- If any bridge fact is missing or the provisional answer is unknown/unsupported, set chain_closed to false, describe the missing bridge in missing_link, and write a concise search query in missing_query.\n"
)

AUDIT_FEWSHOT = """Example 1 (complete chain)
Passages:
[P0001] Lake Alder
Lake Alder is a freshwater lake in Norlandia. It was named after the explorer Mira Venn.
[P0002] Mira Venn
Mira Venn (born 1802) was a cartographer who charted the northern coast of Norlandia.
Question: In what year was the person after whom Lake Alder is named born?
Provisional Answer: 1802
Output: {"verified_steps": [{"source": "P0001", "fact": "Lake Alder was named after Mira Venn."}, {"source": "P0002", "fact": "Mira Venn was born in 1802."}], "verified_sources": ["P0001", "P0002"], "missing_link": "none", "missing_query": "", "chain_closed": true}

Example 2 (incomplete chain with partial anchor)
Passages:
[P0001] Harbor Bell
The Harbor Bell is a ship built at Tarsa Shipyard.
[P0002] Tomas Rell
Tomas Rell was a painter born in Brava.
Question: In which country is the shipyard where the Harbor Bell was built located?
Provisional Answer: Brava
Output: {"verified_steps": [{"source": "P0001", "fact": "The Harbor Bell was built at Tarsa Shipyard."}], "verified_sources": ["P0001"], "missing_link": "the country where Tarsa Shipyard is located", "missing_query": "Tarsa Shipyard country location", "chain_closed": false}
"""


def build_audit_cited_blocks(paras, pool_idxs, cites, max_cited_tokens=1200,
                             pid2pool_p1=None, extra_prefix_pool_idxs=None):
    """1차 인용(또는 extra_prefix ∪ cites) 문단 원문만(최대 max_cited_tokens 이내) 추려 P0001..P000m 로 재번호 부여.

    반환: (blocks, audit_pid2pool, cited_pool_idxs)
    """
    if pid2pool_p1 is None:
        _, pid2pool_p1 = M2.blocks_from_pool(paras, pool_idxs)

    raw_idxs = []
    seen = set()
    for pi in (extra_prefix_pool_idxs or []):
        pi = int(pi)
        if 0 <= pi < len(paras) and pi not in seen:
            seen.add(pi)
            raw_idxs.append(pi)
    for c in (cites or []):
        if c in pid2pool_p1:
            pi = int(pid2pool_p1[c])
            if pi not in seen:
                seen.add(pi)
                raw_idxs.append(pi)
    if not raw_idxs:
        for pi in pool_idxs[:2]:
            pi = int(pi)
            if pi not in seen:
                seen.add(pi)
                raw_idxs.append(pi)

    cited_pool_idxs = []
    used = 0
    for pi in raw_idxs:
        nt = int(paras[pi].get("ntok", 0))
        if cited_pool_idxs and (used + nt > int(max_cited_tokens)):
            continue
        cited_pool_idxs.append(pi)
        used += nt

    blocks = []
    audit_pid2pool = {}
    for k, pi in enumerate(cited_pool_idxs):
        pid = "P%04d" % (k + 1)
        p = paras[pi]
        blocks.append((pid, p["title"], p["text"]))
        audit_pid2pool[pid] = pi
    return blocks, audit_pid2pool, cited_pool_idxs


def build_audit_prompt(question, cited_blocks, ans_p1):
    """Stage A 연쇄 정합성 감사 프롬프트 생성. 반환 (prompt, prefill)."""
    if cited_blocks:
        ps = "Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in cited_blocks) + "\n"
    else:
        ps = "Passages: (none)\n"
    prefill = '{"verified_steps": ['
    body = (
        AUDIT_INSTR
        + "\n"
        + AUDIT_FEWSHOT
        + "\nNow the real task.\n"
        + ps
        + "Question: " + str(question) + "\n"
        + "Provisional Answer: " + str(ans_p1).strip() + "\n"
        + "Output:"
    )
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


def _dedup_valid_sources(sources, audit_pid2pool):
    out = []
    seen = set()
    for s in sources:
        if isinstance(s, str) and s in audit_pid2pool:
            pi = int(audit_pid2pool[s])
            if pi not in seen:
                seen.add(pi)
                out.append(pi)
    return out


def parse_audit_output(prefill, gen_text, audit_pid2pool, ans_p1, cited_pool_idxs, question):
    """Stage A JSON 파서 및 SPEC §2 일관성 가드 적용."""
    s = str(prefill) + str(gen_text)
    obj = M2._first_json_obj(s)
    if isinstance(obj, dict):
        vsteps_raw = obj.get("verified_steps", [])
        vsteps = [st for st in vsteps_raw if isinstance(st, dict)] if isinstance(vsteps_raw, list) else []
        step_srcs = [st.get("source") for st in vsteps]
        verified_pool_idxs = _dedup_valid_sources(step_srcs, audit_pid2pool)
        vsources_raw = obj.get("verified_sources", [])
        vsources = [x for x in vsources_raw if isinstance(x, str)] if isinstance(vsources_raw, list) else []
        if not verified_pool_idxs:
            verified_pool_idxs = _dedup_valid_sources(vsources, audit_pid2pool)

        missing_link = str(obj.get("missing_link", "")).strip()
        missing_query = str(obj.get("missing_query", "")).strip()
        raw_closed = obj.get("chain_closed", False)
        if not isinstance(raw_closed, bool):
            raw_closed = str(raw_closed).strip().lower() == "true"

        ans_bad = str(ans_p1).strip().lower() in ("", "unknown")
        has_missing = missing_link.lower() not in ("none", "", "n/a", "null")
        chain_closed = bool(raw_closed) and (not ans_bad) and (len(verified_pool_idxs) > 0) and (not has_missing)
        if not chain_closed and not missing_query:
            missing_query = (str(question) + " " + (missing_link if has_missing else "")).strip()
        return {
            "json_ok": True,
            "verified_steps": vsteps,
            "verified_sources": vsources,
            "verified_pool_idxs": verified_pool_idxs,
            "missing_link": missing_link if missing_link else "none",
            "missing_query": missing_query,
            "chain_closed": bool(chain_closed),
        }

    # 정규식 폴백 실패 시 안전 기본값 (SPEC §2)
    m_q = re.search(r'"missing_query"\s*:\s*"([^"\n]*)', s)
    mq = m_q.group(1).strip() if (m_q and m_q.group(1).strip()) else str(question)
    return {
        "json_ok": False,
        "verified_steps": [],
        "verified_sources": [],
        "verified_pool_idxs": list(cited_pool_idxs)[:2],
        "missing_link": "parse_fallback",
        "missing_query": mq,
        "chain_closed": False,
    }


def is_trigger_needed(audit_res, ans_p1):
    """Stage B 보존 게이트: chain_closed=False 또는 ans_p1 공란/unknown 이면 재조사 트리거."""
    return (not bool(audit_res.get("chain_closed", False))) or (str(ans_p1).strip().lower() in ("", "unknown"))


# ------------------------------ C1 자기검산 프롬프트 ------------------------------
def build_c1_self_verify_prompt(question, blocks_p1, ans_p1, audit_res):
    """C1 (동일 W=2048 내 추가 추론·자기검산) 프롬프트. 반환 (prompt, prefill)."""
    if blocks_p1:
        ps = "Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks_p1) + "\n"
        prefill = '{"facts": ['
    else:
        ps = "Passages: (none)\n"
        prefill = '{"facts": [], "answer": "'

    vsteps = audit_res.get("verified_steps", [])
    v_txt = "; ".join(
        "%s: %s" % (st.get("source", ""), st.get("fact", ""))
        for st in vsteps if isinstance(st, dict)
    ) or "(none)"
    mlink = str(audit_res.get("missing_link", "none"))
    notes = (
        "Self-verification notes (re-check all passages above carefully):\n"
        "- Provisional answer: %s\n"
        "- Verified steps so far: %s\n"
        "- Potential missing link to resolve from the passages: %s\n"
    ) % (str(ans_p1).strip() or "unknown", v_txt, mlink)

    body = (
        M2.INSTR_FINAL + "\n" + M2.FEWSHOT_FINAL + "\nNow the real task.\n"
        + ps + notes + "Question: " + str(question) + "\nOutput:"
    )
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


# ------------------------------ P3 채점·집계·판정 ------------------------------
def score_p3_record(
    q,
    ans_final,
    ans_strict,
    cites_final,
    pid2pool_final,
    pool_final,
    pool_p1,
    pool_p2,
    parsed_ok,
    pass1_prompt_tokens,
    audit_prompt_tokens,
    pass2_prompt_tokens,
    passage_tokens_final,
    triggered,
    adopted_pass2,
    cond_name,
    retrieval_seconds=0.0,
    audit_seconds=0.0,
    pass2_seconds=0.0,
    reader1_seconds=0.0,
    budget=2048,
):
    """1차/2차 분리 자원 추적 및 Pass-1 ∪ Pass-2 opened_pool_idxs 기반 공식 채점 레코드 생성."""
    p1_list = [int(x) for x in pool_p1]
    p2_list = [int(x) for x in (pool_p2 if pool_p2 is not None else [])]
    opened_pool = list(dict.fromkeys(p1_list + p2_list))

    sc_l = M2.score_one(q, ans_final, cites_final, pid2pool_final, pool_final, opened_pool_idxs=opened_pool)
    sc_s = M2.score_one(q, ans_strict, cites_final, pid2pool_final, pool_final, opened_pool_idxs=opened_pool)

    gold_set = set(q["chain_pool"])
    p2_eval_set = set(p2_list) if p2_list else set(p1_list)
    p2_awm_rec = len(gold_set & p2_eval_set) / max(1, len(gold_set))
    p2_awm_comp = 1.0 if gold_set <= p2_eval_set else 0.0

    toks_seq = [int(pass1_prompt_tokens)]
    if int(audit_prompt_tokens) > 0:
        toks_seq.append(int(audit_prompt_tokens))
    if int(pass2_prompt_tokens) > 0:
        toks_seq.append(int(pass2_prompt_tokens))

    peak_tok = max(toks_seq)
    cum_tok = sum(toks_seq)
    cum_flops = sum(t * t for t in toks_seq)
    tot_sec = float(retrieval_seconds) + float(reader1_seconds) + float(audit_seconds) + float(pass2_seconds)

    return {
        "qid": q["qid"],
        "hop": int(q["hop"]),
        "comp": q["comp"],
        "cond": str(cond_name),
        "budget": int(budget),
        "passage_tokens": int(passage_tokens_final),
        "answer_pred": ans_final,
        "answer_strict": ans_strict,
        "em_strict": float(sc_s["em"]),
        "f1_strict": float(sc_s["f1"]),
        "citations": list(cites_final),
        "json_ok": bool(parsed_ok),
        "gold": q["answer"],
        "triggered": bool(triggered),
        "adopted_pass2": bool(adopted_pass2),
        "opened_pool_idxs": opened_pool,
        "pass2_awm_rec": float(p2_awm_rec),
        "pass2_awm_complete": float(p2_awm_comp),
        "pass1_prompt_tokens": int(pass1_prompt_tokens),
        "audit_prompt_tokens": int(audit_prompt_tokens),
        "pass2_prompt_tokens": int(pass2_prompt_tokens),
        "active_prompt_tokens": int(peak_tok),
        "final_prompt_tokens": int(pass2_prompt_tokens if int(pass2_prompt_tokens) > 0 else pass1_prompt_tokens),
        "peak_active_prompt_tokens": int(peak_tok),
        "cumulative_active_prompt_tokens": int(cum_tok),
        "peak_theoretical_kv_mib": M2.kv_mib_from_tokens(peak_tok),
        "theoretical_kv_mib": M2.kv_mib_from_tokens(peak_tok),
        "attn_flops_proxy": int(cum_flops),
        "cumulative_attn_flops_proxy": int(cum_flops),
        "retrieval_seconds": float(retrieval_seconds),
        "reader_seconds": float(reader1_seconds + pass2_seconds),
        "audit_seconds": float(audit_seconds),
        "pass2_seconds": float(pass2_seconds),
        "total_seconds": float(tot_sec),
        **sc_l,
    }


def compute_preservation_rescue_matrix(recs_cond, recs_c0):
    """C0 대비 정답 보존률(EM=1 유지) · 오답 구제율(EM=0->1 전환) 행렬 계산."""
    m_c0 = {r["qid"]: r for r in recs_c0}
    m_c = {r["qid"]: r for r in recs_cond}
    qids = [r["qid"] for r in recs_c0]
    n_tot = len(qids)
    c0_em1 = [qid for qid in qids if float(m_c0[qid]["em"]) >= 1.0]
    c0_em0 = [qid for qid in qids if float(m_c0[qid]["em"]) < 1.0]

    n_preserved = sum(1 for qid in c0_em1 if float(m_c[qid]["em"]) >= 1.0)
    n_erased = len(c0_em1) - n_preserved
    n_rescued = sum(1 for qid in c0_em0 if float(m_c[qid]["em"]) >= 1.0)
    n_still_wrong = len(c0_em0) - n_rescued

    return {
        "n_total": int(n_tot),
        "n_c0_em1": len(c0_em1),
        "n_c0_em0": len(c0_em0),
        "n_preserved": int(n_preserved),
        "n_erased": int(n_erased),
        "n_rescued": int(n_rescued),
        "n_still_wrong": int(n_still_wrong),
        "preservation_rate": float(n_preserved / max(1, len(c0_em1))) * 100.0,
        "erasure_rate": float(n_erased / max(1, len(c0_em1))) * 100.0,
        "rescue_rate": float(n_rescued / max(1, len(c0_em0))) * 100.0,
        "net_em_delta_pp": float((n_rescued - n_erased) / max(1, n_tot)) * 100.0,
    }


def evaluate_p3_decision_flags(boot_p3_vs_c0_all, boot_p3_vs_c0_34h,
                               boot_p3_vs_c1_all, boot_p3_vs_c2_all):
    """SPEC §3 H3-3a / H3-3b / H3-3c 사전 판정 경계 플래그 산출."""
    return {
        "H3_3a_p3_vs_c0_all_superior": bool(boot_p3_vs_c0_all["superior"]),
        "H3_3a_p3_vs_c0_34h_superior": bool(boot_p3_vs_c0_34h["superior"]),
        "H3_3b_p3_vs_c1_all_superior": bool(boot_p3_vs_c1_all["superior"]),
        "H3_3c_p3_vs_c2_all_superior": bool(boot_p3_vs_c2_all["superior"]),
        "H3_3c_p3_vs_c2_all_non_inferior": bool(boot_p3_vs_c2_all["non_inferior"]),
        "note": "우세: diff>0 & CI_lo>0, 비열등: diff>=-0.5 & CI_lo>-2.0 (최종 연구 판단은 코디네이터/동료 몫).",
    }
