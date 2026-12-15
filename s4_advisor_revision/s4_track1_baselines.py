"""Sprint 4 (advisor_revision_s4) Track 1 — 대표 기존 알고리즘 7런 정면 비교 모듈.

SPRINT4_ADVISOR_SPEC.ko.md §1.1, §1.2 및 안전핀 A3, G3, G5 준수:
- 7개 비교 실행군:
  1) RECOMP-Extractive (2K, Top-30 문장 압축)
  2) CRAG-Selective (2-Round, 2K, Top-30 소배치 <=2048 판정 + 재작성 재회수)
  3) FLARE-Direct (R=4, 2K, output_scores 토큰 확률 < theta 마스킹 재검색)
  4) Iter-RetGen-2K (R=4, Regime A: Score-Ranked W<=2048)
  5) Iter-RetGen-Native (R=4, Regime B: 원 논문 무제한 누적)
  6) IRCoT-2K (R=4, Regime A: Score-Ranked W<=2048)
  7) IRCoT-Native (R=4, Regime B: 원 논문 무제한 누적)
- 전 알고리즘 동일 Pass-1 wm2k 시드, 신규 문단 중복 차단, 비오염 합성 예시(Lake Alder/Mira Venn),
  대칭 관대 파서, G3 InferenceInput(qid, question) 물리 박리, 4대 자원 지표 동시 기록.
"""
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

import s4_backbone_adapter as BA
from s4_p4_gen import InferenceInput, normalize_simple_answer

TRACK1_ALGORITHMS = (
    "recomp_extractive_2k",
    "crag_selective_2k",
    "flare_direct_2k",
    "iter_retgen_2k",
    "iter_retgen_native",
    "ircot_2k",
    "ircot_native",
)

FEWSHOT_COT_SYNTH = """Example 1 (incomplete step 1 -> gather next hop before answering)
Passages:
[P0001] Lake Alder
Lake Alder is a freshwater lake in Norlandia named after explorer Mira Venn.
Question: In what year was the person after whom Lake Alder is named born?
Reasoning step 1: Lake Alder was named after explorer Mira Venn, so I next need to find when Mira Venn was born.

Example 2 (complete chain -> conclude)
Passages:
[P0001] Lake Alder
Lake Alder is a freshwater lake in Norlandia named after explorer Mira Venn.
[P0002] Mira Venn
Mira Venn (born 1802) was a cartographer who charted the northern coast.
Question: In what year was the person after whom Lake Alder is named born?
Reasoning step 1: Lake Alder was named after explorer Mira Venn.
Reasoning step 2: Mira Venn was born in 1802. So the answer is: 1802.
"""

MULTI_HOP_COT_GUARD = (
    "Do NOT write 'So the answer is:' on Step 1 unless every reasoning hop of the Question is directly proven in the current passages.\n"
)


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def score_ranked_pack(cand_scores: Dict[int, float], ntok_arr: Sequence[int],
                      budget: int) -> Tuple[List[int], int]:
    """Regime A (W<=2048): 누적 풀 내 최대 검색 점수 내림차순 상위 패킹(Score-Ranked Budget Packing)."""
    order = sorted(cand_scores.keys(), key=lambda pi: (-float(cand_scores[pi]), int(pi)))
    selected, used = [], 0
    for pi in order:
        nt = int(ntok_arr[int(pi)])
        if used + nt > int(budget):
            continue
        selected.append(int(pi))
        used += nt
    return selected, int(used)


def select_topk_unseen(scores: np.ndarray, seen: Set[int], k: int) -> List[Tuple[int, float]]:
    """이미 수집된 pool_idx 를 제외하고 상위 k개 (pool_idx, score) 반환."""
    arr = np.asarray(scores, dtype=np.float64).copy()
    for pi in seen:
        if 0 <= int(pi) < len(arr):
            arr[int(pi)] = -1e18
    valid_cnt = int((arr > -1e17).sum())
    k_eff = min(int(k), valid_cnt)
    if k_eff <= 0:
        return []
    idx = np.argpartition(-arr, k_eff - 1)[:k_eff]
    idx = idx[np.lexsort((idx, -arr[idx]))]
    return [(int(i), float(arr[i])) for i in idx if arr[i] > -1e17]


class _Telemetry:
    """4대 자원·텔레메트리 통합 계측기."""

    def __init__(self):
        self.t0 = time.time()
        self.peak_active_tokens = 0
        self.peak_kv_mib = 0.0
        self.total_compute_tokens = 0
        self.cum_attn_flops = 0
        self.llm_calls = 0
        self.ret_seconds = 0.0

    def add_gen(self, g: BA.GenResult) -> None:
        self.llm_calls += 1
        self.peak_active_tokens = max(self.peak_active_tokens, int(g.prompt_tokens))
        self.peak_kv_mib = max(self.peak_kv_mib, float(g.kv_mib_theoretical))
        self.total_compute_tokens += int(g.prompt_tokens) + int(g.generated_tokens)
        self.cum_attn_flops += int(g.prompt_tokens) ** 2

    def finish(self, inp: InferenceInput, algo: str, regime: str, parsed: Dict[str, Any],
               pid2pool: Dict[str, int], final_pool: Sequence[int], opened_pool: Set[int],
               rounds_used: int, pas_toks: int, state_toks: int,
               total_seconds_override: Optional[float] = None) -> Dict[str, Any]:
        return {
            "qid": inp.qid,
            "algo": algo,
            "regime": regime,
            "answer_pred": parsed["answer"],
            "answer_strict": parsed.get("answer_strict", parsed["answer"]),
            "citations": list(parsed["citations"]),
            "pid2pool": dict(pid2pool),
            "pool_idxs": [int(x) for x in final_pool],
            "opened_pool_idxs": sorted(int(x) for x in opened_pool),
            "passage_tokens": int(pas_toks),
            "state_tokens": int(state_toks),
            "json_ok": bool(parsed["json_ok"]),
            "parse_ok": bool(parsed.get("parse_ok", parsed["json_ok"])),
            "rounds_used": int(rounds_used),
            "llm_calls": int(self.llm_calls),
            "peak_active_prompt_tokens": int(self.peak_active_tokens),
            "peak_theoretical_kv_mib": float(self.peak_kv_mib),
            "total_compute_tokens": int(self.total_compute_tokens),
            "cumulative_attn_flops_proxy": int(self.cum_attn_flops),
            "retrieval_seconds": float(self.ret_seconds),
            "total_seconds": float(total_seconds_override if total_seconds_override is not None else (time.time() - self.t0)),
        }


def _resolve_fn_list(fn_or_fns: Any, n: int) -> List[Any]:
    if callable(fn_or_fns):
        return [fn_or_fns] * int(n)
    fns = list(fn_or_fns)
    assert len(fns) == int(n), "callable 리스트 길이 불일치: %d vs %d" % (len(fns), int(n))
    return fns


def _final_qa_call(adapter: Any, inp: InferenceInput, blocks: Sequence[Tuple[str, str, str]],
                   zone: str, max_new_tokens: int, tel: _Telemetry,
                   note_block: str = "") -> Dict[str, Any]:
    u, pf = BA.build_qa_user_content(inp.question, blocks, zone=zone, note_block=note_block)
    pr = adapter.format_prompt(u, assistant_prefill=pf)
    g = adapter.generate_one(pr, max_new_tokens=max_new_tokens)
    tel.add_gen(g)
    return BA.parse_structured_output(pf, g.text)


# ------------------------------ 1. RECOMP-Extractive (2K, Top-30 Steelman, 배치/단건 통합) ------------------------------
def run_recomp_extractive_batch(
    inputs: Sequence[InferenceInput],
    paras: Sequence[Dict],
    top30_pools: Sequence[Sequence[int]],
    adapter: Any,
    sentence_scorer_fns: Any,
    *,
    W: int = 2048,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
    batch_size: int = 8,
    max_tokens_batch: int = 20000,
) -> List[Dict[str, Any]]:
    """Xu et al. (ICLR 2024) 추출 압축 배치 실행기 (bs=1 단건과 완전 동치)."""
    n = len(inputs)
    if n == 0:
        return []
    assert len(top30_pools) == n
    scorer_fns = _resolve_fn_list(sentence_scorer_fns, n)
    t_b0 = time.time()

    qa_prompts: List[str] = []
    meta: List[Dict[str, Any]] = []
    for i in range(n):
        inp = inputs[i]
        assert isinstance(inp, InferenceInput)
        top30_pool = list(dict.fromkeys(int(x) for x in top30_pools[i]))
        rank_by_pi = {pi: r_idx for r_idx, pi in enumerate(top30_pool)}
        tel = _Telemetry()
        t_r = time.time()
        cand_sents: List[Tuple[int, int, str, str]] = []
        for pi in top30_pool:
            p = paras[int(pi)]
            title = str(p["title"])
            for si, sent in enumerate(split_sentences(str(p["text"]))):
                cand_sents.append((int(pi), si, title, sent))

        if cand_sents:
            texts = ["%s. %s" % (t, s) for _, _, t, s in cand_sents]
            scores = np.asarray(scorer_fns[i](inp.question, texts), dtype=np.float64)
            sc_std = float(scores.std())
            cos_z = (scores - float(scores.mean())) / (sc_std if sc_std > 1e-6 else 1.0)
            denom = max(1.0, float(len(top30_pool)))
            prior = np.array([0.50 * (1.0 - float(rank_by_pi[pi]) / denom) for pi, _, _, _ in cand_sents], dtype=np.float64)
            comb_scores = cos_z + prior
            order = np.argsort(-comb_scores, kind="mergesort")
        else:
            comb_scores = np.zeros(0, dtype=np.float64)
            order = []
        tel.ret_seconds += time.time() - t_r

        by_pi: Dict[int, List[Tuple[int, str]]] = {}
        used = 0
        seen_sent = set()

        def _try_add_sent(pi_v: int, si_v: int, title_v: str, sent_v: str) -> bool:
            nonlocal used
            key = (pi_v, sent_v.lower())
            if key in seen_sent:
                return False
            hdr_extra = adapter.count_tokens("[P0001] %s\n" % title_v) if pi_v not in by_pi else 0
            st_tok = adapter.count_tokens(sent_v + " ")
            if used + hdr_extra + st_tok > int(W):
                return False
            seen_sent.add(key)
            by_pi.setdefault(pi_v, []).append((si_v, sent_v))
            used += hdr_extra + st_tok
            return True

        # 1단계: 상위 6개 MDR 문단 각각의 최고 점수 2문장 우선 시드 (다중홉 브리지 고리 보존)
        sent_idxs_by_pi: Dict[int, List[int]] = {}
        for c_idx, (pi_v, _, _, _) in enumerate(cand_sents):
            sent_idxs_by_pi.setdefault(pi_v, []).append(c_idx)
        for pi_seed in top30_pool[:6]:
            c_list = sent_idxs_by_pi.get(pi_seed, [])
            c_list_sorted = sorted(c_list, key=lambda idx_v: (-float(comb_scores[idx_v]), cand_sents[idx_v][1]))
            added = 0
            for c_idx in c_list_sorted:
                pi_v, si_v, title_v, sent_v = cand_sents[c_idx]
                if _try_add_sent(pi_v, si_v, title_v, sent_v):
                    added += 1
                    if added >= 2:
                        break

        # 2단계: 잔여 W <= 2,048 예산을 결합 점수 순으로 충진
        for idx in order:
            if used >= int(W) - 16:
                break
            pi_v, si_v, title_v, sent_v = cand_sents[int(idx)]
            _try_add_sent(pi_v, si_v, title_v, sent_v)

        final_pool = [pi for pi in top30_pool if pi in by_pi]
        blocks, pid2pool = [], {}
        for k, pi in enumerate(final_pool):
            pid = "P%04d" % (k + 1)
            sents_sorted = [s for _, s in sorted(by_pi[pi], key=lambda x: x[0])]
            blocks.append((pid, str(paras[pi]["title"]), " ".join(sents_sorted)))
            pid2pool[pid] = int(pi)

        assert used <= int(W), "RECOMP-2K 예산 초과: %d > %d" % (used, W)
        u, pf = BA.build_qa_user_content(inp.question, blocks, zone=zone)
        qa_prompts.append(adapter.format_prompt(u, assistant_prefill=pf))
        meta.append({
            "inp": inp, "tel": tel, "pf": pf, "pid2pool": pid2pool,
            "final_pool": final_pool, "opened": set(int(x) for x in top30_pool), "used": used,
        })

    gens = adapter.generate_batch(
        qa_prompts, max_new_tokens=int(max_new_tokens), batch_size=int(batch_size), max_tokens_batch=int(max_tokens_batch)
    )
    dt_avg = float(time.time() - t_b0) / max(1, n)
    out: List[Dict[str, Any]] = []
    for m, g in zip(meta, gens):
        m["tel"].add_gen(g)
        parsed = BA.parse_structured_output(m["pf"], g.text)
        out.append(m["tel"].finish(
            m["inp"], "recomp_extractive_2k", "regime_a_2k", parsed, m["pid2pool"],
            m["final_pool"], m["opened"], rounds_used=1, pas_toks=m["used"], state_toks=0,
            total_seconds_override=(dt_avg if n > 1 else None),
        ))
    return out


def run_recomp_extractive_2k(
    inp: InferenceInput,
    paras: Sequence[Dict],
    top30_pool: Sequence[int],
    adapter: Any,
    sentence_scorer_fn: Callable[[str, Sequence[str]], np.ndarray],
    W: int = 2048,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
) -> Dict[str, Any]:
    """Xu et al. (ICLR 2024) 추출 압축 단건 래퍼 (bs=1)."""
    return run_recomp_extractive_batch(
        [inp], paras, [top30_pool], adapter, [sentence_scorer_fn],
        W=W, zone=zone, max_new_tokens=max_new_tokens, batch_size=1,
    )[0]


def _parse_crag_id_lists(prefill: str, gen_text: str, b_pid2pool: Dict[str, int]) -> Tuple[List[int], List[int]]:
    """ID 기반 경량 CRAG 판정 JSON({"correct":[...], "ambiguous":[...]}) + 정규식 리스트 폴백 파서."""
    raw = str(prefill) + BA.strip_code_fences(gen_text)
    corr_pids: List[str] = []
    amb_pids: List[str] = []
    obj = BA.extract_first_json_obj(raw)
    if isinstance(obj, dict):
        if isinstance(obj.get("correct"), list):
            corr_pids = [str(x).strip() for x in obj["correct"] if isinstance(x, str)]
        if isinstance(obj.get("ambiguous"), list):
            amb_pids = [str(x).strip() for x in obj["ambiguous"] if isinstance(x, str)]
    else:
        m_c = re.search(r'"correct"\s*:\s*\[([^\]]*)', raw, flags=re.IGNORECASE | re.DOTALL)
        if m_c:
            corr_pids = re.findall(r"P\d{4}", m_c.group(1))
        m_a = re.search(r'"ambiguous"\s*:\s*\[([^\]]*)', raw, flags=re.IGNORECASE | re.DOTALL)
        if m_a:
            amb_pids = re.findall(r"P\d{4}", m_a.group(1))

    corr_gpis: List[int] = []
    seen_c: Set[int] = set()
    for pid in corr_pids:
        if pid in b_pid2pool and b_pid2pool[pid] not in seen_c:
            seen_c.add(b_pid2pool[pid])
            corr_gpis.append(int(b_pid2pool[pid]))
    amb_gpis: List[int] = []
    seen_a: Set[int] = set(seen_c)
    for pid in amb_pids:
        if pid in b_pid2pool and b_pid2pool[pid] not in seen_a:
            seen_a.add(b_pid2pool[pid])
            amb_gpis.append(int(b_pid2pool[pid]))
    return corr_gpis, amb_gpis


# ------------------------------ 2. CRAG-Selective (2-Round, 2K, A3 Steelman, 배치/단건 통합) ------------------------------
def run_crag_selective_batch(
    inputs: Sequence[InferenceInput],
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    top30_pools: Sequence[Sequence[int]],
    adapter: Any,
    text_retriever_fns: Any,
    *,
    W: int = 2048,
    min_correct: int = 2,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
    batch_size: int = 8,
    max_tokens_batch: int = 20000,
) -> List[Dict[str, Any]]:
    """Yan et al. (2024) CRAG-Selective 단계 동기 배치 실행기 (무절단 ID 경량 판정 & 브리지 보존형 조립)."""
    n = len(inputs)
    if n == 0:
        return []
    assert len(top30_pools) == n
    ret_fns = _resolve_fn_list(text_retriever_fns, n)
    t_b0 = time.time()
    # 소배치 상한: 최대 5문단 & <= 900토큰/호출 (W < 900 테스트 환경에서도 안전)
    batch_cap = min(900, max(256, int(W) - 128))
    max_paras_per_call = 5

    states: List[Dict[str, Any]] = []
    eval_prompts: List[str] = []
    eval_meta: List[Tuple[int, Dict[str, int], str]] = []

    # 1) 모든 문항의 Top-30 소배치(최대 5문단, <=900t/호출) ID 기반 경량 분류 프롬프트 수집
    for i in range(n):
        inp = inputs[i]
        assert isinstance(inp, InferenceInput)
        top30_pool = list(dict.fromkeys(int(x) for x in top30_pools[i]))
        tel = _Telemetry()
        opened: Set[int] = set(top30_pool)
        batches: List[List[int]] = []
        cur_b: List[int] = []
        cur_t = 0
        for pi in top30_pool:
            nt = int(ntok_arr[pi])
            if cur_b and (len(cur_b) >= max_paras_per_call or cur_t + nt > batch_cap):
                batches.append(cur_b)
                cur_b, cur_t = [], 0
            if nt <= batch_cap or not cur_b:
                if nt <= int(W):
                    cur_b.append(pi)
                    cur_t += nt
        if cur_b:
            batches.append(cur_b)

        for b_idxs in batches:
            b_blocks, b_pid2pool = BA.blocks_from_pool(paras, b_idxs)
            ps = "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in b_blocks)
            u_eval = (
                "Classify each passage for answering the Question.\n"
                'Classify a passage as "correct" if it directly answers the Question OR provides a multi-hop bridge clue linking entities in the Question; '
                'classify as "ambiguous" if it provides partial or helpful bridge clues; exclude ONLY completely unrelated passages.\n'
                'Reply with one compact JSON object listing only passage IDs: {"correct": ["Pxxxx", ...], "ambiguous": ["Pxxxx", ...]}.\n'
                "Passages:\n" + ps + "\nQuestion: " + inp.question + "\nJSON:"
            )
            pf_eval = '{"correct": ['
            eval_prompts.append(adapter.format_prompt(u_eval, assistant_prefill=pf_eval))
            eval_meta.append((i, b_pid2pool, pf_eval))

        states.append({
            "inp": inp,
            "tel": tel,
            "top30_pool": top30_pool,
            "opened": opened,
            "correct_ids": [],
            "ambig_ids": [],
            "rounds_used": 1,
            "new_pool": [],
        })

    if eval_prompts:
        eval_gens = adapter.generate_batch(
            eval_prompts, max_new_tokens=128, batch_size=int(batch_size), max_tokens_batch=int(max_tokens_batch)
        )
        for (i, b_pid2pool, pf_eval), g_eval in zip(eval_meta, eval_gens):
            st = states[i]
            st["tel"].add_gen(g_eval)
            c_gpis, a_gpis = _parse_crag_id_lists(pf_eval, g_eval.text, b_pid2pool)
            seen_c = set(st["correct_ids"])
            for gpi in c_gpis:
                if gpi not in seen_c:
                    seen_c.add(gpi)
                    st["correct_ids"].append(gpi)
            seen_a = set(st["ambig_ids"]) | seen_c
            for gpi in a_gpis:
                if gpi not in seen_a:
                    seen_a.add(gpi)
                    st["ambig_ids"].append(gpi)

    # 2) CORRECT 부족 시 질의 재작성 + k=8 masked 1M 재회수 (Round 2)
    rw_idxs: List[int] = []
    rw_prompts: List[str] = []
    rw_prefills: List[str] = []
    for i, st in enumerate(states):
        if len(st["correct_ids"]) < int(min_correct):
            st["rounds_used"] = 2
            clue_ids = (st["correct_ids"] + st["ambig_ids"])[:4]
            clues = []
            for gpi in clue_ids:
                sents = split_sentences(str(paras[gpi]["text"]))
                head_s = sents[0] if sents else str(paras[gpi]["text"])[:160]
                clues.append("%s: %s" % (str(paras[gpi]["title"]), head_s))
            known = "; ".join(clues)
            u_rw = (
                "Rewrite a concise search query (at most 15 words) to find the missing factual passage needed to answer the Question. "
                'Reply with one JSON object: {"query": "..."}.\n'
                + ("Partial clues: " + known + "\n" if known else "")
                + "Question: " + st["inp"].question + "\nJSON:"
            )
            pf_rw = '{"query": "'
            rw_idxs.append(i)
            rw_prompts.append(adapter.format_prompt(u_rw, assistant_prefill=pf_rw))
            rw_prefills.append(pf_rw)

    if rw_idxs:
        rw_gens = adapter.generate_batch(
            rw_prompts, max_new_tokens=64, batch_size=int(batch_size), max_tokens_batch=int(max_tokens_batch)
        )
        for i, pf_rw, g_rw in zip(rw_idxs, rw_prefills, rw_gens):
            st = states[i]
            st["tel"].add_gen(g_rw)
            obj_rw = BA.extract_first_json_obj(pf_rw + BA.strip_code_fences(g_rw.text))
            rw_q = str(obj_rw.get("query", "")).strip() if isinstance(obj_rw, dict) else ""
            if not rw_q:
                rw_q = st["inp"].question
            t_r = time.time()
            valid = np.ones(len(paras), dtype=bool)
            for pi in st["opened"]:
                if 0 <= pi < len(paras):
                    valid[pi] = False
            sc = ret_fns[i](rw_q, valid)
            top_new = select_topk_unseen(sc, st["opened"], k=8)
            st["tel"].ret_seconds += time.time() - t_r
            st["new_pool"] = [pi for pi, _ in top_new]
            st["opened"].update(st["new_pool"])

    # 3) 브리지 보존형 W <= 2,048 최종 창 조립:
    #    CORRECT 원문 -> top30_pool[:10] 내 AMBIGUOUS 상위 4개 -> new_pool -> 나머지 AMBIGUOUS -> (used < 600 시 top30 보충)
    qa_prompts: List[str] = []
    qa_meta: List[Tuple[str, Dict[str, int], List[int], int]] = []
    floor_fill_tok = min(600, max(128, int(W) // 2))
    for st in states:
        blocks: List[Tuple[str, str, str]] = []
        pid2pool: Dict[str, int] = {}
        final_pool: List[int] = []
        seen_f: Set[int] = set()
        used = 0

        def _body_for_correct(gpi: int) -> str:
            txt = str(paras[gpi]["text"])
            # 초장문(단일 문단이 W의 45% 초과)일 때만 상위 80% 문장 보존, 일반 문단은 원문 전체 보존
            if int(ntok_arr[gpi]) > int(0.45 * int(W)):
                sents = split_sentences(txt)
                if len(sents) >= 3:
                    keep_n = max(2, int(round(0.80 * len(sents))))
                    return " ".join(sents[:keep_n])
            return txt

        def _try_add(gpi: int, body_txt: str):
            nonlocal used
            if gpi in seen_f:
                return
            title = str(paras[gpi]["title"])
            nt = adapter.count_tokens("[P0001] %s\n%s\n" % (title, body_txt))
            if used + nt > int(W):
                return
            pid = "P%04d" % (len(blocks) + 1)
            blocks.append((pid, title, body_txt))
            pid2pool[pid] = int(gpi)
            final_pool.append(int(gpi))
            seen_f.add(int(gpi))
            used += nt

        top10_set = set(st["top30_pool"][:10])
        top10_ambig = [gpi for gpi in st["ambig_ids"] if gpi in top10_set][:4]
        top10_ambig_set = set(top10_ambig)
        rest_ambig = [gpi for gpi in st["ambig_ids"] if gpi not in top10_ambig_set]

        for gpi in st["correct_ids"]:
            _try_add(gpi, _body_for_correct(gpi))
        for gpi in top10_ambig:
            _try_add(gpi, str(paras[gpi]["text"]))
        for gpi in st["new_pool"]:
            _try_add(gpi, str(paras[gpi]["text"]))
        for gpi in rest_ambig:
            _try_add(gpi, str(paras[gpi]["text"]))
        if used < floor_fill_tok or not blocks:
            for gpi in st["top30_pool"]:
                _try_add(int(gpi), str(paras[int(gpi)]["text"]))

        assert used <= int(W), "CRAG-2K 예산 초과: %d > %d" % (used, W)
        u, pf = BA.build_qa_user_content(st["inp"].question, blocks, zone=zone)
        qa_prompts.append(adapter.format_prompt(u, assistant_prefill=pf))
        qa_meta.append((pf, pid2pool, final_pool, used))

    qa_gens = adapter.generate_batch(
        qa_prompts, max_new_tokens=int(max_new_tokens), batch_size=int(batch_size), max_tokens_batch=int(max_tokens_batch)
    )
    dt_avg = float(time.time() - t_b0) / max(1, n)
    out: List[Dict[str, Any]] = []
    for st, (pf, pid2pool, final_pool, used), g in zip(states, qa_meta, qa_gens):
        st["tel"].add_gen(g)
        parsed = BA.parse_structured_output(pf, g.text)
        out.append(st["tel"].finish(
            st["inp"], "crag_selective_2k", "regime_a_2k", parsed, pid2pool,
            final_pool, st["opened"], rounds_used=st["rounds_used"], pas_toks=used, state_toks=0,
            total_seconds_override=(dt_avg if n > 1 else None),
        ))
    return out


def run_crag_selective_2k(
    inp: InferenceInput,
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    top30_pool: Sequence[int],
    adapter: Any,
    text_retriever_fn: Callable[[str, np.ndarray], np.ndarray],
    W: int = 2048,
    min_correct: int = 2,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
) -> Dict[str, Any]:
    """Yan et al. (2024) CRAG-Selective 단건 래퍼 (bs=1)."""
    return run_crag_selective_batch(
        [inp], paras, ntok_arr, [top30_pool], adapter, [text_retriever_fn],
        W=W, min_correct=min_correct, zone=zone, max_new_tokens=max_new_tokens, batch_size=1,
    )[0]


# ------------------------------ 3. FLARE-Direct (R=4, 2K, 토큰 확률 < theta) ------------------------------
def mask_low_confidence_tokens(token_strings: Sequence[str], token_probs: Sequence[float],
                               theta: float) -> Tuple[bool, str]:
    """토큰 확률 < theta 스팬을 마스킹(제거)해 능동 재검색 질의 생성."""
    low = [float(p) < float(theta) for p in token_probs]
    if not any(low):
        return False, ""
    kept = [s for s, is_low in zip(token_strings, low) if not is_low]
    query = re.sub(r"\s+", " ", "".join(kept)).strip()
    return True, query


def run_flare_direct_2k(
    inp: InferenceInput,
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    pool_p1: Sequence[int],
    adapter: Any,
    text_retriever_fn: Callable[[str, np.ndarray], np.ndarray],
    W: int = 2048,
    R_max: int = 4,
    theta: float = 0.4,
    k_step: int = 3,
    min_rounds: int = 1,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
) -> Dict[str, Any]:
    """Jiang et al. (EMNLP 2023) FLARE-Direct: 임시 문장 생성 -> prob < theta 저신뢰 마스킹 재검색 -> Score-Ranked W<=2K 재생성."""
    assert isinstance(inp, InferenceInput)
    tel = _Telemetry()
    cand_scores: Dict[int, float] = {int(pi): float(len(pool_p1) - idx) for idx, pi in enumerate(pool_p1)}
    opened: Set[int] = set(int(pi) for pi in pool_p1)
    accepted_sents: List[str] = []
    rounds_used = 1
    retrievals_done = 0

    for r in range(1, int(R_max) + 1):
        rounds_used = r
        prefix_txt = " ".join(accepted_sents).strip()
        state_tok = adapter.count_tokens("Reasoning so far: " + prefix_txt + "\n") if prefix_txt else 0
        pas_bud = max(256, int(W) - state_tok)
        pool_r, pas_tok_r = score_ranked_pack(cand_scores, ntok_arr, pas_bud)
        assert pas_tok_r + state_tok <= int(W)
        blocks_r, _ = BA.blocks_from_pool(paras, pool_r)
        ps = "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks_r)
        u_step = (
            "Write ONE next short reasoning sentence toward answering the Question. "
            'If ready to answer, end with "So the answer is: <short answer>."\n'
            + MULTI_HOP_COT_GUARD
            + FEWSHOT_COT_SYNTH + "\nPassages:\n" + ps + "\nQuestion: " + inp.question + "\n"
            + ("Reasoning so far: " + prefix_txt + "\n" if prefix_txt else "")
            + "Next sentence:"
        )
        pr_step = adapter.format_prompt(u_step)
        g_step = adapter.generate_one(pr_step, max_new_tokens=64, return_token_probs=True)
        tel.add_gen(g_step)

        sent = g_step.text.strip().splitlines()[0].strip() if g_step.text.strip() else ""
        has_low = False
        masked_q = ""
        if g_step.token_probs and g_step.token_strings:
            has_low, masked_q = mask_low_confidence_tokens(g_step.token_strings, g_step.token_probs, theta=theta)

        if has_low and r < int(R_max):
            # [Patch P-3a] 원 질문 엔티티 문맥을 항상 결합 (Jiang et al., 2023)
            q_ret = (inp.question + " " + masked_q).strip() if masked_q else (inp.question + " " + sent).strip()
            t_r = time.time()
            valid = np.ones(len(paras), dtype=bool)
            for pi in opened:
                if 0 <= pi < len(paras):
                    valid[pi] = False
            sc = text_retriever_fn(q_ret, valid)
            top_new = select_topk_unseen(sc, opened, k=k_step)
            tel.ret_seconds += time.time() - t_r
            if top_new:
                retrievals_done += 1
                base_bonus = max(cand_scores.values()) + 1.0 if cand_scores else 1.0
                for rank_i, (pi, val) in enumerate(top_new):
                    opened.add(pi)
                    cand_scores[pi] = max(cand_scores.get(pi, -1e9), base_bonus - 0.01 * rank_i + float(val) * 1e-3)
                # 재회수 후 새 문맥으로 동일 스텝 재생성
                pool_r2, pas_tok_r2 = score_ranked_pack(cand_scores, ntok_arr, pas_bud)
                assert pas_tok_r2 + state_tok <= int(W)
                blocks_r2, _ = BA.blocks_from_pool(paras, pool_r2)
                ps2 = "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks_r2)
                u_step2 = (
                    "Write ONE next short reasoning sentence toward answering the Question. "
                    'If ready to answer, end with "So the answer is: <short answer>."\n'
                    + MULTI_HOP_COT_GUARD
                    + FEWSHOT_COT_SYNTH + "\nPassages:\n" + ps2 + "\nQuestion: " + inp.question + "\n"
                    + ("Reasoning so far: " + prefix_txt + "\n" if prefix_txt else "")
                    + "Next sentence:"
                )
                g_step2 = adapter.generate_one(adapter.format_prompt(u_step2), max_new_tokens=64)
                tel.add_gen(g_step2)
                sent = g_step2.text.strip().splitlines()[0].strip() if g_step2.text.strip() else sent

        if sent:
            accepted_sents.append(sent)
        if r >= int(min_rounds) and re.search(r"(?i)so\s+the\s+answer\s+is\s*:", sent):
            break

    # 대칭 최종 단답 추출 (W <= 2,048 엄수)
    cot_note = ("Reasoning notes: " + " ".join(accepted_sents).strip() + "\n") if accepted_sents else ""
    note_tok = adapter.count_tokens(cot_note) if cot_note else 0
    if note_tok > 256:
        words = " ".join(accepted_sents).split()
        cot_note = "Reasoning notes: " + " ".join(words[-140:]) + "\n"
        note_tok = adapter.count_tokens(cot_note)
    final_pool, pas_tok = score_ranked_pack(cand_scores, ntok_arr, max(256, int(W) - note_tok))
    assert pas_tok + note_tok <= int(W)
    blocks_f, pid2pool_f = BA.blocks_from_pool(paras, final_pool)
    parsed = _final_qa_call(adapter, inp, blocks_f, zone=zone, max_new_tokens=max_new_tokens, tel=tel, note_block=cot_note)
    rounds_used = max(int(rounds_used), 1 + int(retrievals_done))
    return tel.finish(
        inp, "flare_direct_2k", "regime_a_2k", parsed, pid2pool_f,
        final_pool, opened, rounds_used=rounds_used, pas_toks=pas_tok, state_toks=note_tok,
    )


# ------------------------------ 4 & 5. Iter-RetGen (2K Regime A & Native Regime B, 배치/단건 통합) ------------------------------
def run_iter_retgen_batch(
    inputs: Sequence[InferenceInput],
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    init_pools: Sequence[Sequence[int]],
    adapter: Any,
    text_retriever_fns: Any,
    *,
    regime: str = "2k",
    W: int = 2048,
    R_max: int = 4,
    k_step: int = 3,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
    batch_size: Optional[int] = None,
    max_tokens_batch: int = 20000,
) -> List[Dict[str, Any]]:
    """Shao et al. (EMNLP Findings 2023) Iter-RetGen 라운드 동기 배치 실행기 (bs=1 단건과 완전 동치)."""
    n = len(inputs)
    if n == 0:
        return []
    assert len(init_pools) == n and regime in ("2k", "native")
    ret_fns = _resolve_fn_list(text_retriever_fns, n)
    bs = int(batch_size) if batch_size is not None else (8 if regime == "2k" else 4)
    t_b0 = time.time()

    states: List[Dict[str, Any]] = []
    for i in range(n):
        inp = inputs[i]
        assert isinstance(inp, InferenceInput)
        pool_p1 = [int(pi) for pi in init_pools[i]]
        states.append({
            "inp": inp,
            "tel": _Telemetry(),
            "cand_scores": {int(pi): float(len(pool_p1) - idx) for idx, pi in enumerate(pool_p1)},
            "native_pool": list(pool_p1),
            "opened": set(pool_p1),
            "last_parsed": None,
            "last_pid2pool": {},
            "last_pool": list(pool_p1),
            "last_pas_tok": 0,
            "rounds_used": 1,
            "active": True,
        })

    for r in range(1, int(R_max) + 1):
        active_idxs = [i for i, st in enumerate(states) if st["active"]]
        if not active_idxs:
            break
        prompts: List[str] = []
        r_meta: List[Tuple[int, str, Dict[str, int], List[int], int]] = []
        for i in active_idxs:
            st = states[i]
            st["rounds_used"] = r
            if regime == "2k":
                pool_r, pas_tok_r = score_ranked_pack(st["cand_scores"], ntok_arr, int(W))
                assert pas_tok_r <= int(W)
            else:
                pool_r = list(st["native_pool"])
                pas_tok_r = int(sum(int(ntok_arr[pi]) for pi in pool_r))
            blocks_r, pid2pool_r = BA.blocks_from_pool(paras, pool_r)
            u, pf = BA.build_qa_user_content(st["inp"].question, blocks_r, zone=zone)
            prompts.append(adapter.format_prompt(u, assistant_prefill=pf))
            r_meta.append((i, pf, pid2pool_r, pool_r, pas_tok_r))

        gens = adapter.generate_batch(
            prompts, max_new_tokens=int(max_new_tokens), batch_size=bs, max_tokens_batch=int(max_tokens_batch)
        )
        for (i, pf, pid2pool_r, pool_r, pas_tok_r), g in zip(r_meta, gens):
            st = states[i]
            st["tel"].add_gen(g)
            parsed_r = BA.parse_structured_output(pf, g.text)
            prev_ans_norm = normalize_simple_answer(st["last_parsed"]["answer"]) if st["last_parsed"] else ""
            cur_ans_norm = normalize_simple_answer(parsed_r["answer"])
            st["last_parsed"] = parsed_r
            st["last_pid2pool"] = pid2pool_r
            st["last_pool"] = pool_r
            st["last_pas_tok"] = pas_tok_r

            if r >= int(R_max):
                st["active"] = False
                continue

            facts_str = " ".join(str(f.get("fact", "")) for f in parsed_r.get("facts", []) if isinstance(f, dict))
            q_next = (st["inp"].question + " " + facts_str + " " + parsed_r["answer"]).strip()

            t_r = time.time()
            valid = np.ones(len(paras), dtype=bool)
            for pi in st["opened"]:
                if 0 <= pi < len(paras):
                    valid[pi] = False
            sc = ret_fns[i](q_next, valid)
            top_new = select_topk_unseen(sc, st["opened"], k=k_step)
            st["tel"].ret_seconds += time.time() - t_r
            if not top_new:
                st["active"] = False
                continue
            base_bonus = max(st["cand_scores"].values()) + 1.0 if st["cand_scores"] else 1.0
            for rank_i, (pi, val) in enumerate(top_new):
                st["opened"].add(pi)
                st["native_pool"].append(pi)
                st["cand_scores"][pi] = max(st["cand_scores"].get(pi, -1e9), base_bonus - 0.01 * rank_i + float(val) * 1e-3)
            # [Patch P-3b] Zone M 에서는 합성 status="SUFFICIENT" 조기 종료를 끄고 고정 R_max 수행
            if zone.upper() == "G" and r >= 2 and cur_ans_norm and cur_ans_norm == prev_ans_norm and parsed_r.get("status") == "SUFFICIENT":
                st["active"] = False

    algo_name = "iter_retgen_2k" if regime == "2k" else "iter_retgen_native"
    reg_label = "regime_a_2k" if regime == "2k" else "regime_b_native"
    dt_avg = float(time.time() - t_b0) / max(1, n)
    return [
        st["tel"].finish(
            st["inp"], algo_name, reg_label, st["last_parsed"], st["last_pid2pool"],
            st["last_pool"], st["opened"], rounds_used=st["rounds_used"], pas_toks=st["last_pas_tok"], state_toks=0,
            total_seconds_override=(dt_avg if n > 1 else None),
        )
        for st in states
    ]


def run_iter_retgen(
    inp: InferenceInput,
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    pool_p1: Sequence[int],
    adapter: Any,
    text_retriever_fn: Callable[[str, np.ndarray], np.ndarray],
    regime: str = "2k",
    W: int = 2048,
    R_max: int = 4,
    k_step: int = 3,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
) -> Dict[str, Any]:
    """Shao et al. (EMNLP Findings 2023) Iter-RetGen 단건 래퍼 (bs=1)."""
    return run_iter_retgen_batch(
        [inp], paras, ntok_arr, [pool_p1], adapter, [text_retriever_fn],
        regime=regime, W=W, R_max=R_max, k_step=k_step, zone=zone,
        max_new_tokens=max_new_tokens, batch_size=1,
    )[0]


# ------------------------------ 6 & 7. IRCoT (2K Regime A & Native Regime B, 배치/단건 통합) ------------------------------
def run_ircot_batch(
    inputs: Sequence[InferenceInput],
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    init_pools: Sequence[Sequence[int]],
    adapter: Any,
    text_retriever_fns: Any,
    *,
    regime: str = "2k",
    W: int = 2048,
    R_max: int = 4,
    k_step: int = 3,
    min_rounds: int = 1,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
    batch_size: Optional[int] = None,
    max_tokens_batch: int = 20000,
) -> List[Dict[str, Any]]:
    """Trivedi et al. (ACL 2023) IRCoT 라운드 동기 배치 실행기 (bs=1 단건과 완전 동치)."""
    n = len(inputs)
    if n == 0:
        return []
    assert len(init_pools) == n and regime in ("2k", "native")
    ret_fns = _resolve_fn_list(text_retriever_fns, n)
    bs = int(batch_size) if batch_size is not None else (8 if regime == "2k" else 4)
    t_b0 = time.time()

    states: List[Dict[str, Any]] = []
    for i in range(n):
        inp = inputs[i]
        assert isinstance(inp, InferenceInput)
        pool_p1 = [int(pi) for pi in init_pools[i]]
        states.append({
            "inp": inp,
            "tel": _Telemetry(),
            "cand_scores": {int(pi): float(len(pool_p1) - idx) for idx, pi in enumerate(pool_p1)},
            "native_pool": list(pool_p1),
            "opened": set(pool_p1),
            "cot_steps": [],
            "rounds_used": 1,
            "active": True,
        })

    for r in range(1, int(R_max) + 1):
        active_idxs = [i for i, st in enumerate(states) if st["active"]]
        if not active_idxs:
            break
        cot_prompts: List[str] = []
        for i in active_idxs:
            st = states[i]
            st["rounds_used"] = r
            cot_txt = "\n".join("Reasoning step %d: %s" % (idx + 1, s) for idx, s in enumerate(st["cot_steps"]))
            state_tok = adapter.count_tokens(cot_txt + "\n") if cot_txt else 0
            if regime == "2k":
                pool_r, pas_tok_r = score_ranked_pack(st["cand_scores"], ntok_arr, max(256, int(W) - state_tok))
                assert pas_tok_r + state_tok <= int(W)
            else:
                pool_r = list(st["native_pool"])
            blocks_r, _ = BA.blocks_from_pool(paras, pool_r)
            ps = "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks_r)
            u_cot = (
                "Generate ONE concise next reasoning sentence using the passages. "
                'When enough evidence is gathered, conclude with "So the answer is: <short answer>."\n'
                + MULTI_HOP_COT_GUARD
                + FEWSHOT_COT_SYNTH + "\nPassages:\n" + ps + "\nQuestion: " + st["inp"].question + "\n"
                + (cot_txt + "\n" if cot_txt else "")
                + "Reasoning step %d:" % r
            )
            cot_prompts.append(adapter.format_prompt(u_cot))

        cot_gens = adapter.generate_batch(
            cot_prompts, max_new_tokens=64, batch_size=bs, max_tokens_batch=int(max_tokens_batch)
        )
        for i, g_cot in zip(active_idxs, cot_gens):
            st = states[i]
            st["tel"].add_gen(g_cot)
            step_line = g_cot.text.strip().splitlines()[0].strip() if g_cot.text.strip() else ""
            if step_line:
                st["cot_steps"].append(step_line)
            if (r >= int(min_rounds) and re.search(r"(?i)so\s+the\s+answer\s+is\s*:", step_line)) or r >= int(R_max):
                st["active"] = False
                continue

            t_r = time.time()
            valid = np.ones(len(paras), dtype=bool)
            for pi in st["opened"]:
                if 0 <= pi < len(paras):
                    valid[pi] = False
            sc = ret_fns[i](step_line or st["inp"].question, valid)
            top_new = select_topk_unseen(sc, st["opened"], k=k_step)
            st["tel"].ret_seconds += time.time() - t_r
            if not top_new:
                st["active"] = False
                continue
            base_bonus = max(st["cand_scores"].values()) + 1.0 if st["cand_scores"] else 1.0
            for rank_i, (pi, val) in enumerate(top_new):
                st["opened"].add(pi)
                st["native_pool"].append(pi)
                st["cand_scores"][pi] = max(st["cand_scores"].get(pi, -1e9), base_bonus - 0.01 * rank_i + float(val) * 1e-3)

    # 최종 대칭 단답 추출 일괄 배치
    qa_prompts: List[str] = []
    qa_meta: List[Tuple[str, Dict[str, int], List[int], int, int]] = []
    for st in states:
        cot_steps = st["cot_steps"]
        cot_note = ("Reasoning trace: " + " ".join(cot_steps).strip() + "\n") if cot_steps else ""
        note_tok = adapter.count_tokens(cot_note) if cot_note else 0
        if regime == "2k":
            if note_tok > 256:
                cot_note = "Reasoning trace: " + " ".join(" ".join(cot_steps).split()[-140:]) + "\n"
                note_tok = adapter.count_tokens(cot_note)
            final_pool, pas_tok = score_ranked_pack(st["cand_scores"], ntok_arr, max(256, int(W) - note_tok))
            assert pas_tok + note_tok <= int(W)
        else:
            final_pool = list(st["native_pool"])
            pas_tok = int(sum(int(ntok_arr[pi]) for pi in final_pool))
        blocks_f, pid2pool_f = BA.blocks_from_pool(paras, final_pool)
        u, pf = BA.build_qa_user_content(st["inp"].question, blocks_f, zone=zone, note_block=cot_note)
        qa_prompts.append(adapter.format_prompt(u, assistant_prefill=pf))
        qa_meta.append((pf, pid2pool_f, final_pool, pas_tok, note_tok))

    qa_gens = adapter.generate_batch(
        qa_prompts, max_new_tokens=int(max_new_tokens), batch_size=bs, max_tokens_batch=int(max_tokens_batch)
    )
    algo_name = "ircot_2k" if regime == "2k" else "ircot_native"
    reg_label = "regime_a_2k" if regime == "2k" else "regime_b_native"
    dt_avg = float(time.time() - t_b0) / max(1, n)
    out: List[Dict[str, Any]] = []
    for st, (pf, pid2pool_f, final_pool, pas_tok, note_tok), g in zip(states, qa_meta, qa_gens):
        st["tel"].add_gen(g)
        parsed = BA.parse_structured_output(pf, g.text)
        out.append(st["tel"].finish(
            st["inp"], algo_name, reg_label, parsed, pid2pool_f,
            final_pool, st["opened"], rounds_used=st["rounds_used"], pas_toks=pas_tok, state_toks=note_tok,
            total_seconds_override=(dt_avg if n > 1 else None),
        ))
    return out


def run_ircot(
    inp: InferenceInput,
    paras: Sequence[Dict],
    ntok_arr: Sequence[int],
    pool_p1: Sequence[int],
    adapter: Any,
    text_retriever_fn: Callable[[str, np.ndarray], np.ndarray],
    regime: str = "2k",
    W: int = 2048,
    R_max: int = 4,
    k_step: int = 3,
    min_rounds: int = 1,
    zone: str = "M",
    max_new_tokens: int = BA.MAX_NEW_TOKENS_ZONE_M,
) -> Dict[str, Any]:
    """Trivedi et al. (ACL 2023) IRCoT 단건 래퍼 (bs=1)."""
    return run_ircot_batch(
        [inp], paras, ntok_arr, [pool_p1], adapter, [text_retriever_fn],
        regime=regime, W=W, R_max=R_max, k_step=k_step, min_rounds=min_rounds,
        zone=zone, max_new_tokens=max_new_tokens, batch_size=1,
    )[0]


# ------------------------------ tune_dev 하이퍼파라미터 잠금 유틸 ------------------------------
MULTI_ROUND_ALGOS = frozenset({
    "flare_direct_2k", "iter_retgen_2k", "iter_retgen_native", "ircot_2k", "ircot_native",
})


def lock_track1_hyperparams(grid_results: Dict[str, List[Dict[str, Any]]],
                            min_parse_ok: float = 0.98,
                            min_avg_rounds: float = 1.5,
                            min_avg_rounds_flare: float = 1.25) -> Dict[str, Any]:
    """[Patch P-3c/#328] tune_dev 결과에서 parse_ok >= 98% 및 다중라운드 발화 게이트 잠금(FLARE>=1.25, Iter/IRCoT>=1.50)."""
    locked = {}
    all_passed = True
    for algo, entries in grid_results.items():
        require_multi = algo in MULTI_ROUND_ALGOS
        req_rds = float(min_avg_rounds_flare) if algo == "flare_direct_2k" else float(min_avg_rounds)
        passing = [
            e for e in entries
            if float(e.get("parse_ok_rate", 0.0)) >= float(min_parse_ok)
            and ((not require_multi) or ("avg_rounds" not in e) or float(e["avg_rounds"]) >= req_rds)
        ]
        if not passing:
            all_passed = False
            best = max(entries, key=lambda e: (float(e.get("parse_ok_rate", 0.0)), float(e.get("ans_f1", 0.0))))
            locked[algo] = {"selected": best, "gate_passed": False}
        else:
            best = max(passing, key=lambda e: (float(e.get("ans_f1", 0.0)), float(e.get("ans_em", 0.0))))
            locked[algo] = {"selected": best, "gate_passed": True}
    return {
        "go": bool(all_passed),
        "min_parse_ok_gate": float(min_parse_ok),
        "min_avg_rounds_gate": float(min_avg_rounds),
        "min_avg_rounds_flare_gate": float(min_avg_rounds_flare),
        "algorithms": locked,
    }
