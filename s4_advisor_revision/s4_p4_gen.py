"""Sprint 4 (advisor_revision_s4) Zone G 일반화 작업기억 엔진: P3-Gen (-Note, R=2) & P4-Gen (+Note, R=4).

SPRINT4_ADVISOR_SPEC.ko.md §2.2, §2.3, §3.2 및 가드레일 G3, G4, G5, A1 준수:
- G3 물리 박리: 추론 경로 함수는 오직 InferenceInput(qid, question) 만 수신한다(오라클 키 접근 0건).
- G4 동적 마스크 & W-비례 예산:
    note_cap = round(0.12 * W), fresh_floor = max(round(0.40 * W_pas), 2 * p75_chunk_tok),
    keep_cap = max(0, W_pas - fresh_floor), actual_retained_ids = set(kept_passages) | set(verified_anchor_ids).
    모든 라운드·모든 백본에서 passage_tokens_r + actual_note_tok_r <= W 를 백본 자체 토크나이저로 단언한다.
- G5 단일 run_episode(bs=1) 경로: 정확도·지연·피크 활성 토큰/KV·총 연산 토큰·종료 라운드를 동시 계측한다.
- 비축소 앵커(Non-Shrinking Anchor), 2단계 출처 ID 재매핑, 단조 best_so_far, 구조화 수렴 조기 종료.
"""
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

import s4_backbone_adapter as BA
from s4_env import InferenceInput

AUDIT_MAX_CITED_TOKENS = 1200
AUDIT_MAX_NEW_TOKENS = 256

FEWSHOT_AUDIT_G = """Example 1 (closed chain)
Cited Passages:
[P0001] Lake Alder
Lake Alder is a freshwater lake in Norlandia named after explorer Mira Venn.
[P0002] Mira Venn
Mira Venn (born 1802) was a cartographer who charted the northern coast.
Question: In what year was the person after whom Lake Alder is named born?
Provisional Answer: 1802
Audit JSON: {"verified_steps": [{"source": "P0001", "fact": "Lake Alder was named after Mira Venn."}, {"source": "P0002", "fact": "Mira Venn was born in 1802."}], "verified_sources": ["P0001", "P0002"], "missing_link": "none", "missing_query": "", "chain_closed": true}

Example 2 (incomplete chain)
Cited Passages:
[P0001] Lake Alder
Lake Alder is a freshwater lake in Norlandia named after explorer Mira Venn.
Question: In what year was the person after whom Lake Alder is named born?
Provisional Answer: 1850
Audit JSON: {"verified_steps": [{"source": "P0001", "fact": "Lake Alder was named after Mira Venn."}], "verified_sources": ["P0001"], "missing_link": "Need the birth year of Mira Venn.", "missing_query": "Mira Venn born year", "chain_closed": false}
"""

INSTR_AUDIT_G = (
    "Audit whether the cited passages strictly prove every hop of the provisional answer to the question. "
    "Reply with exactly one JSON object: "
    '{"verified_steps": [{"source": "Pxxxx", "fact": "..."}], "verified_sources": ["Pxxxx", ...], '
    '"missing_link": "none" or "...", "missing_query": "..." (short entity/keyword query for the missing hop, empty if none), '
    '"chain_closed": true|false}.\n'
    "- Only include steps directly stated in the cited passages.\n"
    "- Set chain_closed=true ONLY if every reasoning hop from the question to the provisional answer is proven.\n"
)

M2_REDUCE_EXTRA_INSTR = (
    "- Substitute the Verified Intermediate Facts into the earlier hops of the original Question to resolve the Remaining Missing Link.\n"
    "- NEVER stop at an intermediate bridge entity; output the final entity asked by the original Question in \"answer\".\n"
    "- Include both retained verified premise passage IDs and newly used passage IDs in \"facts\" (at most 4) and \"citations\".\n"
)


def normalize_simple_answer(s: str) -> str:
    """SQuAD/MuSiQue 표준 정규화(추론 내부 수렴·동답 비교 전용)."""
    text = str(s or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_valid_answer(ans: str) -> bool:
    norm = normalize_simple_answer(ans)
    return bool(norm) and norm not in ("unknown", "none", "n a", "unanswerable")


def compute_w_proportional_budget(W: int, note_tok: int, p75_chunk_tok: int) -> Dict[str, int]:
    """Zone G W-비례 무차원 예산 계산 (§2.2).

    - note_cap = round(0.12 * W)
    - W_pas = W - note_tok
    - fresh_floor = min(W_pas, max(round(0.40 * W_pas), 2 * p75_chunk_tok))
    - keep_cap = max(0, W_pas - fresh_floor)
    - anchor_cap = min(keep_cap, round(0.44 * W))
    """
    W = int(W)
    note_cap = int(round(0.12 * W))
    note_used = min(int(note_tok), note_cap)
    w_pas = max(0, W - note_used)
    fresh_floor = min(w_pas, max(int(round(0.40 * w_pas)), 2 * int(p75_chunk_tok)))
    keep_cap = max(0, w_pas - fresh_floor)
    anchor_cap = min(keep_cap, int(round(0.44 * W)))
    return {
        "W": W,
        "note_cap": note_cap,
        "note_tok": note_used,
        "passage_budget": w_pas,
        "fresh_floor": fresh_floor,
        "keep_cap": keep_cap,
        "anchor_cap": anchor_cap,
    }


def _pack_by_cap(cand_idxs: Sequence[int], ntok_arr: Sequence[int], cap: int) -> Tuple[List[int], int]:
    out, seen, used = [], set(), 0
    for pi in cand_idxs:
        pi = int(pi)
        if pi in seen:
            continue
        nt = int(ntok_arr[pi])
        if used + nt > int(cap):
            continue
        seen.add(pi)
        out.append(pi)
        used += nt
    return out, used


def _dedup_ints(seq: Sequence[int]) -> List[int]:
    return list(dict.fromkeys(int(x) for x in seq))


# ------------------------------ Stage A: 인용 문단 한정 연쇄 정합성 감사 ------------------------------
def build_audit_cited_blocks(paras: Sequence[Dict], ntok_arr: Sequence[int],
                             candidate_pool_idxs: Sequence[int],
                             max_cited_tokens: int = AUDIT_MAX_CITED_TOKENS) -> Tuple[List[Tuple[str, str, str]], Dict[str, int], List[int]]:
    kept, _ = _pack_by_cap(candidate_pool_idxs, ntok_arr, max_cited_tokens)
    blocks, pid2pool = BA.blocks_from_pool(paras, kept)
    return blocks, pid2pool, kept


def parse_audit_output(prefill: str, gen_text: str, audit_pid2pool: Dict[str, int],
                       ans_provisional: str, cited_pool_idxs: Sequence[int],
                       question: str) -> Dict[str, Any]:
    raw = str(prefill) + BA.strip_code_fences(gen_text)
    obj = BA.extract_first_json_obj(raw)
    if isinstance(obj, dict):
        v_steps_raw = obj.get("verified_steps", [])
        if not isinstance(v_steps_raw, list):
            v_steps_raw = []
        v_steps = []
        for st in v_steps_raw:
            if not isinstance(st, dict):
                continue
            src = str(st.get("source", "")).strip()
            fact = str(st.get("fact", "")).strip()
            if src in audit_pid2pool and fact:
                v_steps.append({
                    "source": src,
                    "global_pi": int(audit_pid2pool[src]),
                    "fact": fact,
                })
        v_srcs_raw = obj.get("verified_sources", [])
        if not isinstance(v_srcs_raw, list):
            v_srcs_raw = []
        v_pool = _dedup_ints(
            [audit_pid2pool[s] for s in v_srcs_raw if isinstance(s, str) and s in audit_pid2pool]
            + [st["global_pi"] for st in v_steps]
        )
        missing_link = str(obj.get("missing_link", "")).strip()
        missing_query = str(obj.get("missing_query", "")).strip()
        chain_closed = bool(obj.get("chain_closed", False))

        # 일관성 가드
        ml_low = missing_link.lower().strip(".! ")
        ml_is_none = ml_low in ("", "none", "n/a", "no", "null", "nothing")
        if (not is_valid_answer(ans_provisional)) or (not v_pool) or (not ml_is_none):
            chain_closed = False
        if not missing_query and not chain_closed:
            missing_query = missing_link if not ml_is_none else str(question)
        return {
            "json_ok": True,
            "verified_steps": v_steps,
            "verified_pool_idxs": v_pool,
            "missing_link": "none" if ml_is_none else missing_link,
            "missing_query": missing_query,
            "chain_closed": bool(chain_closed),
        }

    # 안전 폴백 (JSON 파싱 실패 시)
    fb_pool = _dedup_ints(list(cited_pool_idxs)[:2])
    return {
        "json_ok": False,
        "verified_steps": [],
        "verified_pool_idxs": fb_pool,
        "missing_link": "audit parse fallback",
        "missing_query": str(question),
        "chain_closed": False,
    }


def _build_stage_a_audit_prompt(adapter: Any, inp: InferenceInput, paras: Sequence[Dict],
                                ntok_arr: Sequence[int], audit_pool_idxs: Sequence[int],
                                ans_provisional: str) -> Tuple[str, str, Dict[str, int], List[int]]:
    blocks, pid2pool, kept = build_audit_cited_blocks(paras, ntok_arr, audit_pool_idxs, AUDIT_MAX_CITED_TOKENS)
    ps = (
        "Cited Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks) + "\n"
        if blocks else "Cited Passages: (none)\n"
    )
    user_text = (
        INSTR_AUDIT_G + "\n" + FEWSHOT_AUDIT_G + "\nNow the real audit.\n"
        + ps + "Question: " + inp.question + "\nProvisional Answer: " + str(ans_provisional) + "\nAudit JSON:"
    )
    prefill = '{"verified_steps": ['
    prompt = adapter.format_prompt(user_text, assistant_prefill=prefill)
    return prompt, prefill, pid2pool, kept


def run_stage_a_audit_one(adapter: Any, inp: InferenceInput, paras: Sequence[Dict],
                          ntok_arr: Sequence[int], audit_pool_idxs: Sequence[int],
                          ans_provisional: str) -> Tuple[Dict[str, Any], BA.GenResult]:
    prompt, prefill, pid2pool, kept = _build_stage_a_audit_prompt(
        adapter, inp, paras, ntok_arr, audit_pool_idxs, ans_provisional
    )
    gen = adapter.generate_one(prompt, max_new_tokens=AUDIT_MAX_NEW_TOKENS)
    aud = parse_audit_output(prefill, gen.text, pid2pool, ans_provisional, kept, inp.question)
    aud["cited_pool_idxs"] = kept
    return aud, gen


# ------------------------------ M2 상태 환원 블록 & 2단계 출처 ID 재매핑 ------------------------------
def build_remapped_note_block(verified_steps: Sequence[Dict[str, Any]], missing_link: str,
                              pool_idxs: Sequence[int], adapter: Any,
                              note_cap: int) -> Tuple[str, int]:
    """2단계 출처 ID 재매핑(global_pi -> pool_r P000x 또는 (unretained)) 및 note_cap 엄수.

    미검증 Provisional answer 는 절대 포함하지 않는다(A1/#194 패치 3).
    """
    global_to_pid = {int(pi): ("P%04d" % (k + 1)) for k, pi in enumerate(pool_idxs)}
    ml_clean = str(missing_link or "").strip()
    if ml_clean.lower() in ("", "none", "n/a"):
        ml_clean = "Resolve the remaining reasoning hop to answer the original Question."

    # 최근 검증 단계 우선 보존, note_cap 초과 시 오래된 단계부터 FIFO 절단
    steps = list(verified_steps)
    while True:
        lines = ["Verified Intermediate Facts:"]
        if steps:
            for st in steps:
                gpi = st.get("global_pi")
                pid = global_to_pid.get(int(gpi), "(unretained)") if gpi is not None else "(unretained)"
                lines.append("- [%s] %s" % (pid, str(st.get("fact", "")).strip()))
        else:
            lines.append("- (none verified yet)")
        lines.append("Remaining Missing Link: " + ml_clean)
        block = "\n".join(lines) + "\n"
        ntok = int(adapter.count_tokens(block))
        if ntok <= int(note_cap):
            return block, ntok
        if steps:
            steps.pop(0)
        else:
            # missing_link 가 극단적으로 긴 경우 단어 단위 축약
            words = ml_clean.split()
            if len(words) <= 6:
                block = "Verified Intermediate Facts:\n- (none)\nRemaining Missing Link: resolve final hop.\n"
                return block, int(adapter.count_tokens(block))
            ml_clean = " ".join(words[: max(6, len(words) // 2)])


def update_non_shrinking_anchor(prev_anchor: Sequence[int], prev_steps: Sequence[Dict[str, Any]],
                                aud_r: Dict[str, Any], ntok_arr: Sequence[int],
                                anchor_cap: int) -> Tuple[List[int], List[Dict[str, Any]]]:
    """비축소 앵커 불변식: chain_closed 이거나 len(new_verified) >= len(prev_anchor) 일 때만 갱신."""
    new_v = _dedup_ints(aud_r.get("verified_pool_idxs", []))
    prev_a = _dedup_ints(prev_anchor)
    if aud_r.get("chain_closed", False) or len(new_v) >= len(prev_a):
        merged = _dedup_ints(prev_a + new_v) if new_v else prev_a
        packed, _ = _pack_by_cap(merged, ntok_arr, anchor_cap)
        # 검증 단계 병합 (global_pi + fact 중복 제거)
        seen_sf = set()
        merged_steps = []
        for st in list(prev_steps) + list(aud_r.get("verified_steps", [])):
            key = (st.get("global_pi"), str(st.get("fact", "")).strip().lower())
            if key not in seen_sf:
                seen_sf.add(key)
                merged_steps.append(dict(st))
        return packed, merged_steps
    return prev_a, list(prev_steps)


# ------------------------------ G4 동적 마스크 & 미열람 1M 하이브리드 재회수 ------------------------------
def build_dynamic_banned_mask(num_paras: int, mask_mode: str,
                              opened_all: Set[int], actual_retained_ids: Set[int],
                              cited_1: Set[int], opened_round_ge2: Set[int]) -> np.ndarray:
    """G4 동적 차폐 마스크: 리터럴 pool_1[:4] 블랙리스트 완전 폐기."""
    valid_new = np.ones(int(num_paras), dtype=bool)
    if mask_mode == "ban_all_opened":
        banned = set(opened_all)
    elif mask_mode == "ban_kept_and_rejected":
        banned = set(actual_retained_ids) | set(cited_1) | set(opened_round_ge2)
    else:
        raise ValueError("지원하지 않는 mask_mode: " + str(mask_mode))
    for pi in banned:
        if 0 <= int(pi) < int(num_paras):
            valid_new[int(pi)] = False
    return valid_new


def z_fuse_scores(s_dense: np.ndarray, s_bm25: Optional[np.ndarray],
                  valid_mask: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """valid_mask 내 z-score 결합: z(s_dense) + alpha * z(s_bm25)."""
    valid = np.asarray(valid_mask, dtype=bool)
    sd = np.asarray(s_dense, dtype=np.float64)
    if not valid.any():
        return np.full(len(sd), -1e9, dtype=np.float64)
    vd = sd[valid]
    std_d = float(vd.std())
    z_d = (sd - float(vd.mean())) / (std_d if std_d > 1e-6 else 1.0)
    comb = z_d
    if float(alpha) > 0.0 and s_bm25 is not None:
        sb = np.asarray(s_bm25, dtype=np.float64)
        vb = sb[valid]
        std_b = float(vb.std())
        if std_b > 1e-6:
            z_b = (sb - float(vb.mean())) / std_b
            comb = comb + float(alpha) * z_b
    return np.where(valid, comb, -1e9)


def re_retrieve_round(paras: Sequence[Dict], ntok_arr: Sequence[int],
                      retriever_fn: Callable[[Sequence[int], str, str, np.ndarray], Tuple[np.ndarray, np.ndarray]],
                      anchor_idxs: Sequence[int], fallback_keep_cands: Sequence[int],
                      missing_query: str, valid_new: np.ndarray,
                      passage_budget: int, keep_cap: int,
                      dense_mode: str = "anchor_only", alpha: float = 0.3) -> Tuple[List[int], int, List[int], float]:
    """단일 라운드 재회수: P_keep (<= keep_cap) 보존 + 잔여 예산(>= fresh_floor)을 valid_new 에서 채움.

    반환: (pool_r, passage_tokens_r, actual_kept_ids, reret_seconds).
    """
    t0 = time.time()
    s_dense, s_bm25 = retriever_fn(anchor_idxs, missing_query, dense_mode, valid_new)
    s_comb = z_fuse_scores(s_dense, s_bm25, valid_new, alpha=alpha)

    keep_cands = _dedup_ints(list(anchor_idxs) + list(fallback_keep_cands))
    selected, used = _pack_by_cap(keep_cands, ntok_arr, min(int(passage_budget), int(keep_cap)))
    actual_kept = list(selected)
    seen = set(selected)

    valid_cnt = int(np.asarray(valid_new, dtype=bool).sum())
    if used < int(passage_budget) and valid_cnt > 0:
        order = np.argsort(-s_comb, kind="mergesort")
        for pi in order:
            pi = int(pi)
            if not valid_new[pi] or s_comb[pi] <= -1e8:
                break
            if pi in seen:
                continue
            nt = int(ntok_arr[pi])
            if used + nt > int(passage_budget):
                continue
            seen.add(pi)
            selected.append(pi)
            used += nt
            if used >= int(passage_budget) - 32:
                break

    assert used <= int(passage_budget), "passage_budget 초과: %d > %d" % (used, passage_budget)
    return selected, int(used), actual_kept, float(time.time() - t0)


# ------------------------------ G5 단일 경로 유지형 라운드 동기 배치 실행기 (P3-Gen & P4-Gen) ------------------------------
def run_episodes_batched(
    inputs: Sequence[InferenceInput],
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    init_pools: Sequence[Sequence[int]],
    adapter: Any,
    retriever_fns: Sequence[Callable[[Sequence[int], str, str, np.ndarray], Tuple[np.ndarray, np.ndarray]]],
    *,
    mode: str = "p4_gen",
    W: int = 2048,
    R_max: Optional[int] = None,
    k_keep: int = 4,
    alpha_bm25: float = 0.3,
    p75_chunk_tok: Optional[int] = None,
    zone: str = "G",
    max_new_tokens: Optional[int] = None,
    mask_mode: str = "ban_kept_and_rejected",
    dense_mode: str = "anchor_only",
    batch_size: int = 8,
    max_tokens_batch: int = 20000,
    shared_r1_cache: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    return_r1_cache: bool = False,
) -> Any:
    """G5 단일 경로 라운드 동기 배치 실행기 (bs=1 단건과 수학적 완전 동치).

    매 라운드 r=1..R_max 에서 미종료(active) 문항만 모아 독해 1회·Stage-A 감사 1회씩
    adapter.generate_batch(..., batch_size=batch_size, max_tokens_batch=max_tokens_batch) 로
    일괄 처리한다. run_episode 는 본 함수의 batch_size=1 1건 래퍼다.
    """
    n = len(inputs)
    if n == 0:
        return ([], []) if return_r1_cache else []
    assert len(init_pools) == n and len(retriever_fns) == n, "inputs/init_pools/retriever_fns 길이 불일치"
    for inp in inputs:
        assert isinstance(inp, InferenceInput), "G3 위반: InferenceInput(qid, question) 만 허용"
    assert mode in ("p3_gen", "p4_gen"), "지원하지 않는 mode: " + str(mode)
    if shared_r1_cache is not None:
        assert len(shared_r1_cache) == n, "shared_r1_cache 길이 불일치"

    use_note = (mode == "p4_gen")
    max_rounds = int(R_max) if R_max is not None else (4 if use_note else 2)
    mnt = int(max_new_tokens or (BA.MAX_NEW_TOKENS_ZONE_G if zone.upper() == "G" else BA.MAX_NEW_TOKENS_ZONE_M))
    p75_tok = int(p75_chunk_tok) if p75_chunk_tok is not None else (int(np.percentile(ntok_arr, 75)) if len(ntok_arr) else 128)
    b0 = compute_w_proportional_budget(W, 0, p75_tok)
    t_ep0 = time.time()

    states: List[Dict[str, Any]] = []
    for i in range(n):
        pool_1 = [int(x) for x in init_pools[i]]
        pas_tok_1 = int(sum(int(ntok_arr[pi]) for pi in pool_1))
        assert pas_tok_1 <= int(W), "Round 1 pool_p1 예산 초과: %d > %d" % (pas_tok_1, W)
        blocks_1, pid2pool_1 = BA.blocks_from_pool(paras, pool_1)
        c_item = shared_r1_cache[i] if shared_r1_cache is not None else None
        sp1 = None
        sa1 = None
        if isinstance(c_item, dict):
            sp1 = c_item.get("shared_pass1_cache", c_item.get("pass1"))
            sa1 = c_item.get("shared_audit1_cache", c_item.get("audit1"))
        states.append({
            "inp": inputs[i],
            "ret_fn": retriever_fns[i],
            "pool_1": pool_1,
            "pas_tok_1": pas_tok_1,
            "blocks_1": blocks_1,
            "pid2pool_1": pid2pool_1,
            "sp1": sp1,
            "sa1": sa1,
            "peak_active_tokens": 0,
            "peak_kv_mib": 0.0,
            "total_compute_tokens": 0,
            "cum_attn_flops": 0,
            "total_reret_sec": 0.0,
            "llm_calls": 0,
        })

    def _rec_gen(st: Dict[str, Any], g: BA.GenResult) -> None:
        st["llm_calls"] += 1
        st["peak_active_tokens"] = max(st["peak_active_tokens"], int(g.prompt_tokens))
        st["peak_kv_mib"] = max(st["peak_kv_mib"], float(g.kv_mib_theoretical))
        st["total_compute_tokens"] += int(g.prompt_tokens) + int(g.generated_tokens)
        st["cum_attn_flops"] += int(g.prompt_tokens) ** 2

    # --- Round 1: Pass-1 독해 (공유 캐시 미보유 항목만 일괄 배치 생성) ---
    need_p1_idxs: List[int] = []
    p1_prompts: List[str] = []
    p1_prefills: List[str] = []
    for i, st in enumerate(states):
        if st["sp1"] is not None:
            st["parsed_1"] = dict(st["sp1"]["parsed"])
            st["g1"] = st["sp1"]["gen"]
            _rec_gen(st, st["g1"])
        else:
            u1, pf1 = BA.build_qa_user_content(st["inp"].question, st["blocks_1"], zone=zone)
            pr1 = adapter.format_prompt(u1, assistant_prefill=pf1)
            need_p1_idxs.append(i)
            p1_prompts.append(pr1)
            p1_prefills.append(pf1)

    if need_p1_idxs:
        g1_list = adapter.generate_batch(
            p1_prompts, max_new_tokens=mnt, batch_size=int(batch_size), max_tokens_batch=int(max_tokens_batch)
        )
        for i, pf1, g1 in zip(need_p1_idxs, p1_prefills, g1_list):
            st = states[i]
            st["g1"] = g1
            _rec_gen(st, g1)
            st["parsed_1"] = BA.parse_structured_output(pf1, g1.text)

    # --- Stage A Audit 1 (공유 캐시 미보유 항목만 일괄 배치 감사) ---
    need_a1_idxs: List[int] = []
    a1_prompts: List[str] = []
    a1_meta: List[Tuple[str, Dict[str, int], List[int]]] = []
    for i, st in enumerate(states):
        cites_1_pool = _dedup_ints([st["pid2pool_1"][c] for c in st["parsed_1"]["citations"] if c in st["pid2pool_1"]])
        st["cites_1_pool"] = cites_1_pool
        if st["sa1"] is not None:
            st["aud_1"] = dict(st["sa1"]["audit"])
            st["ga1"] = st["sa1"]["gen"]
            _rec_gen(st, st["ga1"])
        else:
            pr_a, pf_a, p2p_a, kept_a = _build_stage_a_audit_prompt(
                adapter, st["inp"], paras, ntok_arr, cites_1_pool, st["parsed_1"]["answer"]
            )
            need_a1_idxs.append(i)
            a1_prompts.append(pr_a)
            a1_meta.append((pf_a, p2p_a, kept_a))

    if need_a1_idxs:
        ga1_list = adapter.generate_batch(
            a1_prompts, max_new_tokens=AUDIT_MAX_NEW_TOKENS, batch_size=int(batch_size), max_tokens_batch=int(max_tokens_batch)
        )
        for i, (pf_a, p2p_a, kept_a), ga1 in zip(need_a1_idxs, a1_meta, ga1_list):
            st = states[i]
            st["ga1"] = ga1
            _rec_gen(st, ga1)
            aud_1 = parse_audit_output(pf_a, ga1.text, p2p_a, st["parsed_1"]["answer"], kept_a, st["inp"].question)
            aud_1["cited_pool_idxs"] = kept_a
            st["aud_1"] = aud_1

    # --- Round 1 종료 상태 및 단조 best_so_far 초기화 ---
    for st in states:
        p1 = st["parsed_1"]
        a1 = st["aud_1"]
        ans_1_valid = is_valid_answer(p1["answer"])
        st["best"] = {
            "round": 1,
            "answer": p1["answer"],
            "citations": list(p1["citations"]),
            "pid2pool": dict(st["pid2pool_1"]),
            "pool_idxs": list(st["pool_1"]),
            "passage_tokens": st["pas_tok_1"],
            "note_tokens": 0,
            "json_ok": bool(p1["json_ok"]),
            "status": p1["status"],
            "vlen": len(a1["verified_pool_idxs"]) if ans_1_valid else 0,
            "closed": bool(a1["chain_closed"] and ans_1_valid),
        }
        st["opened_all"] = set(st["pool_1"])
        st["opened_ge2"] = set()
        st["cited_1_set"] = set(st["cites_1_pool"])
        st["actual_retained_ids"] = set(st["pool_1"][: int(k_keep)]) | set(a1["verified_pool_idxs"])
        anc, _ = _pack_by_cap(a1["verified_pool_idxs"], ntok_arr, b0["anchor_cap"])
        st["anchor_idxs"] = anc
        st["verified_steps"] = list(a1["verified_steps"])
        st["cur_missing_link"] = a1["missing_link"]
        st["cur_missing_query"] = a1["missing_query"]
        st["prev_ans_norm"] = normalize_simple_answer(p1["answer"])
        st["prev_vset"] = set(a1["verified_pool_idxs"])
        st["stopped_round"] = 1
        st["stop_reason"] = "round1_closed" if st["best"]["closed"] else "max_rounds"
        st["r2_snapshot"] = None
        st["active"] = bool((not st["best"]["closed"]) and max_rounds >= 2)

    # --- Round 2 .. R_max: 활성 문항만 라운드 동기 배치 독해 & 감사 ---
    for r in range(2, max_rounds + 1):
        active_idxs = [i for i, st in enumerate(states) if st["active"]]
        if not active_idxs:
            break

        qa_prompts: List[str] = []
        round_ctx: List[Dict[str, Any]] = []
        for i in active_idxs:
            st = states[i]
            # 1) W-비례 예산 계산
            if use_note:
                note_cap = int(round(0.12 * W))
                _, pre_ntok = build_remapped_note_block(
                    st["verified_steps"], st["cur_missing_link"], st["anchor_idxs"], adapter, note_cap=note_cap
                )
                reserve_ntok = min(note_cap, pre_ntok + 4)
            else:
                reserve_ntok = 0

            bud = compute_w_proportional_budget(W, reserve_ntok, p75_tok)

            # 2) [Patch P-1] 실제 보존 슬롯 선계산 후 G4 동적 차폐 마스크 생성
            keep_cands_pre = _dedup_ints(list(st["anchor_idxs"]) + list(st["pool_1"][: int(k_keep)]))
            actual_kept_pre, _ = _pack_by_cap(keep_cands_pre, ntok_arr, min(bud["passage_budget"], bud["keep_cap"]))
            st["actual_retained_ids"] = set(actual_kept_pre) | set(st["anchor_idxs"])

            valid_new = build_dynamic_banned_mask(
                len(paras), mask_mode, st["opened_all"], st["actual_retained_ids"], st["cited_1_set"], st["opened_ge2"]
            )
            pool_r, pas_tok_r, actual_kept_r, dt_rr = re_retrieve_round(
                paras, ntok_arr, st["ret_fn"],
                anchor_idxs=st["anchor_idxs"],
                fallback_keep_cands=st["pool_1"][: int(k_keep)],
                missing_query=st["cur_missing_query"],
                valid_new=valid_new,
                passage_budget=bud["passage_budget"],
                keep_cap=bud["keep_cap"],
                dense_mode=dense_mode,
                alpha=alpha_bm25,
            )
            st["total_reret_sec"] += dt_rr
            st["opened_all"].update(pool_r)
            st["opened_ge2"].update(pool_r)

            # 3) +Note 시 2단계 출처 ID 재매핑 및 엄격한 등메모리 불변식 단언
            if use_note:
                note_budget_rem = min(bud["note_cap"], int(W) - int(pas_tok_r))
                note_block_r, actual_note_tok_r = build_remapped_note_block(
                    st["verified_steps"], st["cur_missing_link"], pool_r, adapter, note_cap=max(0, note_budget_rem)
                )
                extra_instr = M2_REDUCE_EXTRA_INSTR
            else:
                note_block_r, actual_note_tok_r = "", 0
                extra_instr = ""

            assert int(pas_tok_r) + int(actual_note_tok_r) <= int(W), (
                "G4 등메모리 불변식 위반(round=%d): pas(%d) + note(%d) > W(%d)"
                % (r, pas_tok_r, actual_note_tok_r, W)
            )

            # 4) Round r 독해 프롬프트 수집
            blocks_r, pid2pool_r = BA.blocks_from_pool(paras, pool_r)
            ur, pfr = BA.build_qa_user_content(
                st["inp"].question, blocks_r, zone=zone, note_block=note_block_r, extra_instr=extra_instr
            )
            pr_r = adapter.format_prompt(ur, assistant_prefill=pfr)
            qa_prompts.append(pr_r)
            round_ctx.append({
                "idx": i,
                "bud": bud,
                "pool_r": pool_r,
                "pas_tok_r": pas_tok_r,
                "actual_kept_r": actual_kept_r,
                "actual_note_tok_r": actual_note_tok_r,
                "pid2pool_r": pid2pool_r,
                "pfr": pfr,
            })

        # 4b) 활성 문항 일괄 독해 배치 호출
        gr_list = adapter.generate_batch(
            qa_prompts, max_new_tokens=mnt, batch_size=int(batch_size), max_tokens_batch=int(max_tokens_batch)
        )

        # 5) Stage A 감사 프롬프트 수집 및 일괄 배치 감사 호출
        aud_prompts: List[str] = []
        aud_meta: List[Tuple[str, Dict[str, int], List[int]]] = []
        for ctx, gr in zip(round_ctx, gr_list):
            st = states[ctx["idx"]]
            _rec_gen(st, gr)
            parsed_r = BA.parse_structured_output(ctx["pfr"], gr.text)
            ctx["parsed_r"] = parsed_r
            cites_r_pool = _dedup_ints([ctx["pid2pool_r"][c] for c in parsed_r["citations"] if c in ctx["pid2pool_r"]])
            aud_in_pool = _dedup_ints(list(st["anchor_idxs"]) + list(cites_r_pool))
            pr_a, pf_a, p2p_a, kept_a = _build_stage_a_audit_prompt(
                adapter, st["inp"], paras, ntok_arr, aud_in_pool, parsed_r["answer"]
            )
            aud_prompts.append(pr_a)
            aud_meta.append((pf_a, p2p_a, kept_a))

        gar_list = adapter.generate_batch(
            aud_prompts, max_new_tokens=AUDIT_MAX_NEW_TOKENS, batch_size=int(batch_size), max_tokens_batch=int(max_tokens_batch)
        )

        # 6~8) 앵커 갱신 · 단조 best_so_far · @R2 스냅샷 · 조기 종료 판정
        for ctx, (pf_a, p2p_a, kept_a), gar in zip(round_ctx, aud_meta, gar_list):
            st = states[ctx["idx"]]
            parsed_r = ctx["parsed_r"]
            _rec_gen(st, gar)
            aud_r = parse_audit_output(pf_a, gar.text, p2p_a, parsed_r["answer"], kept_a, st["inp"].question)
            aud_r["cited_pool_idxs"] = kept_a

            st["anchor_idxs"], st["verified_steps"] = update_non_shrinking_anchor(
                st["anchor_idxs"], st["verified_steps"], aud_r, ntok_arr, ctx["bud"]["anchor_cap"]
            )
            st["actual_retained_ids"] = set(ctx["actual_kept_r"]) | set(st["anchor_idxs"])
            st["cur_missing_link"] = aud_r["missing_link"]
            st["cur_missing_query"] = aud_r["missing_query"]

            best = st["best"]
            ans_r_valid = is_valid_answer(parsed_r["answer"])
            ans_r_norm = normalize_simple_answer(parsed_r["answer"])
            best_norm = normalize_simple_answer(best["answer"])
            new_vlen = len(aud_r["verified_pool_idxs"])

            if ans_r_valid:
                if not is_valid_answer(best["answer"]):
                    best.update({
                        "round": r, "answer": parsed_r["answer"], "citations": list(parsed_r["citations"]),
                        "pid2pool": dict(ctx["pid2pool_r"]), "pool_idxs": list(ctx["pool_r"]),
                        "passage_tokens": ctx["pas_tok_r"], "note_tokens": ctx["actual_note_tok_r"],
                        "json_ok": bool(parsed_r["json_ok"]), "status": parsed_r["status"],
                        "vlen": new_vlen, "closed": bool(aud_r["chain_closed"]),
                    })
                elif ans_r_norm == best_norm:
                    if aud_r["chain_closed"]:
                        best["closed"] = True
                    if new_vlen > best["vlen"]:
                        best["vlen"] = new_vlen
                elif aud_r["chain_closed"] or new_vlen > best["vlen"]:
                    best.update({
                        "round": r, "answer": parsed_r["answer"], "citations": list(parsed_r["citations"]),
                        "pid2pool": dict(ctx["pid2pool_r"]), "pool_idxs": list(ctx["pool_r"]),
                        "passage_tokens": ctx["pas_tok_r"], "note_tokens": ctx["actual_note_tok_r"],
                        "json_ok": bool(parsed_r["json_ok"]), "status": parsed_r["status"],
                        "vlen": new_vlen, "closed": bool(aud_r["chain_closed"]),
                    })

            st["stopped_round"] = r
            if r == 2:
                st["r2_snapshot"] = {
                    "answer_pred": best["answer"],
                    "citations": list(best["citations"]),
                    "pid2pool": dict(best["pid2pool"]),
                    "pool_idxs": list(best["pool_idxs"]),
                    "opened_pool_idxs": sorted(st["opened_all"]),
                    "adopted_round": best["round"],
                    "closed": best["closed"],
                    "peak_active_prompt_tokens": st["peak_active_tokens"],
                    "peak_theoretical_kv_mib": st["peak_kv_mib"],
                    "total_compute_tokens": st["total_compute_tokens"],
                }

            cur_vset = set(aud_r["verified_pool_idxs"])
            fixed_point = bool(cur_vset and cur_vset == st["prev_vset"] and ans_r_norm == st["prev_ans_norm"])
            if best["closed"] or (parsed_r["status"] == "SUFFICIENT" and aud_r["chain_closed"]):
                st["stop_reason"] = "chain_closed"
                st["active"] = False
            elif fixed_point:
                st["stop_reason"] = "citation_fixed_point"
                st["active"] = False
            else:
                st["prev_ans_norm"] = ans_r_norm
                st["prev_vset"] = cur_vset

    dt_per_item = float(time.time() - t_ep0) / max(1, n)
    results: List[Dict[str, Any]] = []
    r1_caches: List[Dict[str, Any]] = []
    for st in states:
        best = st["best"]
        r2_snap = st["r2_snapshot"]
        if r2_snap is None:
            r2_snap = {
                "answer_pred": best["answer"],
                "citations": list(best["citations"]),
                "pid2pool": dict(best["pid2pool"]),
                "pool_idxs": list(best["pool_idxs"]),
                "opened_pool_idxs": sorted(st["opened_all"]),
                "adopted_round": best["round"],
                "closed": best["closed"],
                "peak_active_prompt_tokens": st["peak_active_tokens"],
                "peak_theoretical_kv_mib": st["peak_kv_mib"],
                "total_compute_tokens": st["total_compute_tokens"],
            }
        sp1_out = {"parsed": st["parsed_1"], "gen": st["g1"]}
        sa1_out = {"audit": st["aud_1"], "gen": st["ga1"]}
        results.append({
            "qid": st["inp"].qid,
            "mode": mode,
            "zone": zone,
            "answer_pred": best["answer"],
            "citations": list(best["citations"]),
            "pid2pool": dict(best["pid2pool"]),
            "pool_idxs": list(best["pool_idxs"]),
            "opened_pool_idxs": sorted(st["opened_all"]),
            "passage_tokens": int(best["passage_tokens"]),
            "note_tokens": int(best["note_tokens"]),
            "json_ok": bool(best["json_ok"]),
            "status": best["status"],
            "adopted_round": int(best["round"]),
            "stopped_round": int(st["stopped_round"]),
            "stop_reason": st["stop_reason"],
            "llm_calls": int(st["llm_calls"]),
            "peak_active_prompt_tokens": int(st["peak_active_tokens"]),
            "peak_theoretical_kv_mib": float(st["peak_kv_mib"]),
            "total_compute_tokens": int(st["total_compute_tokens"]),
            "cumulative_attn_flops_proxy": int(st["cum_attn_flops"]),
            "reret_seconds": float(st["total_reret_sec"]),
            "total_seconds": float(dt_per_item),
            "r2_snapshot": r2_snap,
            "shared_pass1_cache": sp1_out,
            "shared_audit1_cache": sa1_out,
        })
        r1_caches.append({"shared_pass1_cache": sp1_out, "shared_audit1_cache": sa1_out})

    if return_r1_cache:
        return results, r1_caches
    return results


# ------------------------------ G5 단일 run_episode(bs=1) 경로 (P3-Gen & P4-Gen) ------------------------------
def run_episode(
    inp: InferenceInput,
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    pool_p1: Sequence[int],
    adapter: Any,
    retriever_fn: Callable[[Sequence[int], str, str, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    mode: str = "p4_gen",
    W: int = 2048,
    R_max: Optional[int] = None,
    k_keep: int = 4,
    mask_mode: str = "ban_kept_and_rejected",
    dense_mode: str = "anchor_only",
    alpha: float = 0.3,
    zone: str = "G",
    max_new_tokens: Optional[int] = None,
    shared_pass1: Optional[Dict[str, Any]] = None,
    shared_audit1: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """G5 단일 경로 실행기: run_episodes_batched(..., batch_size=1)[0] 얇은 래퍼."""
    r1_cache = None
    if shared_pass1 is not None or shared_audit1 is not None:
        r1_cache = [{"shared_pass1_cache": shared_pass1, "shared_audit1_cache": shared_audit1}]
    return run_episodes_batched(
        [inp], paras, ntok_arr, [pool_p1], adapter, [retriever_fn],
        mode=mode, W=W, R_max=R_max, k_keep=k_keep, alpha_bm25=alpha,
        zone=zone, max_new_tokens=max_new_tokens, mask_mode=mask_mode,
        dense_mode=dense_mode, batch_size=1,
        shared_r1_cache=r1_cache, return_r1_cache=False,
    )[0]
