"""Sprint 3 Phase 2 QA 프롬프트·Lenient-A 파서·공식 채점·군집 부트스트랩·판정 경계·회수 지표 통합 모듈.

SPRINT3_P2_SPEC.ko.md v1.1 §1.2, §4, §5 및 argon-peer #125 패치 4 반영.
독립 구현: S2/S3P1 모듈의 env_setup 이름 충돌을 피하기 위해 순수 공식 메트릭(metrics.answer, metrics.support)만
직접 임포트하고 S2/P1a 규약과 100% 동일한 스키마·산출식을 제공한다.
"""
import json
import os
import re
import time

import numpy as np

import env_setup as E
import s3p2_data as D
from metrics.answer import AnswerMetric, normalize_answer
from metrics.support import SupportMetric

KV_MIB_PER_1K_TOKENS = E.KV_MIB_PER_1K_TOKENS  # 144.0 MiB / 1K tokens (Qwen3-4B BF16 GQA)
MAX_FINAL_NEW_TOKENS = 256

FEWSHOT_FINAL = """Example 1 (format only)
Passages:
[P0001] Lake Alder
Lake Alder is a freshwater lake in the north of the fictional country of Norlandia. It was named after the explorer Mira Venn.
[P0002] Mira Venn
Mira Venn (born 1802) was a cartographer who charted the northern coast of Norlandia.
Question: In what year was the person after whom Lake Alder is named born?
Output: {"facts": [{"source": "P0001", "fact": "Lake Alder was named after Mira Venn."}, {"source": "P0002", "fact": "Mira Venn was born in 1802."}], "answer": "1802", "citations": ["P0001", "P0002"]}

Example 2 (format only)
Passages:
[P0001] Harbor Bell
The Harbor Bell is a ship built in the city of Tarsa.
Question: In which city was the Harbor Bell built?
Output: {"facts": [{"source": "P0001", "fact": "The Harbor Bell was built in Tarsa."}], "answer": "Tarsa", "citations": ["P0001"]}
"""

INSTR_FINAL = (
    "Answer the question using the passages. Reply with exactly one JSON object and nothing else, in the form "
    '{"facts": [{"source": "Pxxxx", "fact": "..."}], "answer": "...", "citations": ["Pxxxx", ...]}.\n'
    '- "facts": at most 4 items, each one short sentence (at most 18 words) condensed from a single passage.\n'
    '- "answer": the shortest correct answer: a bare entity name, person name, date, number or short noun '
    "phrase. Never a full sentence. Always give your best answer; never leave it empty or say unknown.\n"
    '- "citations": ids of the passages you used.\n'
)


def kv_mib_from_tokens(tokens):
    return float(tokens) / 1024.0 * KV_MIB_PER_1K_TOKENS


def blocks_from_pool(paras, pool_idxs):
    blocks = []
    pid2pool = {}
    for k, pi in enumerate(pool_idxs):
        pid = "P%04d" % (k + 1)
        p = paras[int(pi)]
        blocks.append((pid, p["title"], p["text"]))
        pid2pool[pid] = int(pi)
    return blocks, pid2pool


def build_final_prompt(question, blocks):
    """P1a/S2 와 100% 동일한 최종 독해 프롬프트. blocks: [(pid, title, text)]. 반환 (prompt, prefill)."""
    if blocks:
        ps = "Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks) + "\n"
        prefill = '{"facts": ['
    else:
        ps = "Passages: (none; answer from your own knowledge)\n"
        prefill = '{"facts": [], "answer": "'
    body = INSTR_FINAL + "\n" + FEWSHOT_FINAL + "\nNow the real task.\n" + ps + "Question: " + question + "\nOutput:"
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


def _first_json_obj(s):
    i = s.find("{")
    if i < 0:
        return None
    depth, in_str, esc = 0, False, False
    for j in range(i, len(s)):
        ch = s[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[i:j + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def parse_final_output(prefill, gen):
    """S2 호환 엄격 JSON + 기본 정규식 파서. 반환 (answer, citations, facts, json_ok)."""
    s = prefill + gen
    obj = _first_json_obj(s)
    if isinstance(obj, dict):
        ans = str(obj.get("answer", "")).strip()
        cites = [c for c in obj.get("citations", []) if isinstance(c, str)]
        facts = obj.get("facts", [])
        if not isinstance(facts, list):
            facts = []
        return ans, cites, facts, True
    m = re.search(r'"answer"\s*:\s*"([^"\n]*)', s)
    ans = m.group(1).strip() if m else ""
    cites = re.findall(r"P\d{4}", s[s.find('"citations"'):]) if '"citations"' in s else []
    return ans, cites, [], False


def extract_lenient_a(prefill, gen_text):
    """FORMAT_AUDIT Lenient-A 균일 관대 답 추출기 (정답 비참조). 반환 (answer, json_ok)."""
    s = prefill + gen_text
    obj = _first_json_obj(s)
    if isinstance(obj, dict) and "answer" in obj:
        return str(obj.get("answer", "")).strip(), True
    m = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\\n])*)', s)
    if m:
        raw = m.group(1)
        while raw.endswith("\\") and not raw.endswith("\\\\"):
            raw = raw[:-1]
        try:
            ans = json.loads('"' + raw + '"')
        except Exception:
            ans = raw.replace('\\"', '"').replace("\\\\", "\\")
        return ans.strip(), False
    m = re.search(r'"answer"\s*:\s*\'([^\'\n]*)', s)
    if m:
        return m.group(1).strip(), False
    m = re.search(r'"answer"\s*:\s*([^,\}\]\n"\']+)', s)
    if m:
        return m.group(1).strip(), False
    m = re.search(r"(?i)\banswer\s*:\s*([^\n]+)", s)
    if m:
        return m.group(1).strip().strip('"').strip("'"), False
    return "", False


# ------------------------------ 공식 QA 채점 및 집계 ------------------------------
def score_one(q, ans, cites, pid2pool, final_pool_idxs, opened_pool_idxs=None):
    """단일 문항의 공식 Answer/Support/Joint 지표 및 AWM 정밀도·재현율·완결성 계산."""
    gold = [q["answer"]] + list(q.get("aliases", []))
    am = AnswerMetric()
    am(ans, gold)
    em, f1 = am.get_metric()

    pred_pool = []
    for k, c in enumerate(cites):
        pred_pool.append(pid2pool.get(c, -1 - k))
    sm = SupportMetric()
    sm(pred_pool, q["chain_pool"])
    sem, sf1 = sm.get_metric()
    sp = sm._total_precision
    sr = sm._total_recall
    joint_em = 1.0 if (em >= 1.0 and sem >= 1.0) else 0.0

    gold_set = set(q["chain_pool"])
    final_set = set(final_pool_idxs)
    opened_set = final_set if opened_pool_idxs is None else set(opened_pool_idxs)

    awm_hit = len(gold_set & final_set)
    awm_rec = awm_hit / max(1, len(gold_set))
    awm_prec = (awm_hit / len(final_set)) if final_set else 0.0
    awm_comp = 1.0 if gold_set <= final_set else 0.0

    op_hit = len(gold_set & opened_set)
    op_rec = op_hit / max(1, len(gold_set))
    op_comp = 1.0 if gold_set <= opened_set else 0.0

    return {
        "em": float(em),
        "f1": float(f1),
        "sup_em": float(sem),
        "sup_f1": float(sf1),
        "sup_prec": float(sp),
        "sup_rec": float(sr),
        "joint_em": float(joint_em),
        "active_wm_sup_rec": float(awm_rec),
        "active_wm_sup_prec": float(awm_prec),
        "active_wm_complete": float(awm_comp),
        "opened_sup_rec": float(op_rec),
        "opened_complete": float(op_comp),
    }


def score_qa_record(q, ans_lenient, ans_strict, cites, pid2pool, pool_idxs, parsed, ptok,
                    reader_sec, budget, passage_tokens, ret_sec, cond_name, extract_sec=0.0):
    sc_l = score_one(q, ans_lenient, cites, pid2pool, pool_idxs, opened_pool_idxs=pool_idxs)
    sc_s = score_one(q, ans_strict, cites, pid2pool, pool_idxs, opened_pool_idxs=pool_idxs)
    return {
        "qid": q["qid"],
        "hop": int(q["hop"]),
        "comp": q["comp"],
        "cond": str(cond_name),
        "budget": int(budget),
        "passage_tokens": int(passage_tokens),
        "answer_pred": ans_lenient,
        "answer_strict": ans_strict,
        "em_strict": float(sc_s["em"]),
        "f1_strict": float(sc_s["f1"]),
        "citations": list(cites),
        "json_ok": bool(parsed),
        "gold": q["answer"],
        "active_prompt_tokens": int(ptok),
        "final_prompt_tokens": int(ptok),
        "attn_flops_proxy": int(ptok) ** 2,
        "theoretical_kv_mib": kv_mib_from_tokens(ptok),
        "retrieval_seconds": float(ret_sec),
        "extract_seconds": float(extract_sec),
        "reader_seconds": float(reader_sec),
        "total_seconds": float(ret_sec + reader_sec),
        **sc_l,
    }


def _agg_slice(rs):
    if not rs:
        return None
    out = {
        "n": len(rs),
        "ans_em": float(np.mean([r["em"] for r in rs])) * 100.0,
        "ans_f1": float(np.mean([r["f1"] for r in rs])) * 100.0,
        "sup_em": float(np.mean([r["sup_em"] for r in rs])) * 100.0,
        "sup_f1": float(np.mean([r["sup_f1"] for r in rs])) * 100.0,
        "sup_prec": float(np.mean([r["sup_prec"] for r in rs])) * 100.0,
        "sup_rec": float(np.mean([r["sup_rec"] for r in rs])) * 100.0,
        "joint_em": float(np.mean([r["joint_em"] for r in rs])) * 100.0,
        "active_wm_sup_rec": float(np.mean([r["active_wm_sup_rec"] for r in rs])) * 100.0,
        "active_wm_sup_prec": float(np.mean([r["active_wm_sup_prec"] for r in rs])) * 100.0,
        "active_wm_complete": float(np.mean([r["active_wm_complete"] for r in rs])) * 100.0,
        "opened_sup_rec": float(np.mean([r["opened_sup_rec"] for r in rs])) * 100.0,
        "opened_complete": float(np.mean([r["opened_complete"] for r in rs])) * 100.0,
        "json_ok": float(np.mean([r["json_ok"] for r in rs])) * 100.0,
    }
    if "active_prompt_tokens" in rs[0]:
        toks = [r["active_prompt_tokens"] for r in rs]
        mean_t = float(np.mean(toks))
        max_t = int(np.max(toks))
        out["mean_active_prompt_tokens"] = mean_t
        out["max_active_prompt_tokens"] = max_t
        out["mean_active_kv_mib"] = kv_mib_from_tokens(mean_t)
        out["max_active_kv_mib"] = kv_mib_from_tokens(max_t)
    for k_src, k_dst, sc in (
        ("attn_flops_proxy", "mean_attn_flops_proxy", 1.0),
        ("theoretical_kv_mib", "mean_theoretical_kv_mib", 1.0),
        ("passage_tokens", "mean_passage_tokens", 1.0),
        ("f1_strict", "ans_f1_strict", 100.0),
        ("em_strict", "ans_em_strict", 100.0),
    ):
        vals = [float(r[k_src]) for r in rs if k_src in r]
        if vals:
            out[k_dst] = float(np.mean(vals)) * sc
    if "total_seconds" in rs[0]:
        ts = [float(r["total_seconds"]) for r in rs]
        out["mean_total_seconds"] = float(np.mean(ts))
        out["median_total_seconds"] = float(np.median(ts))
        out["p95_total_seconds"] = float(np.percentile(ts, 95))
        out["mean_retrieval_seconds"] = float(np.mean([float(r.get("retrieval_seconds", 0.0)) for r in rs]))
        out["mean_extract_seconds"] = float(np.mean([float(r.get("extract_seconds", 0.0)) for r in rs]))
        out["mean_reader_seconds"] = float(np.mean([float(r.get("reader_seconds", 0.0)) for r in rs]))
    return out


def score_and_aggregate(recs, mem_map=None, peak_alloc_mib=None, peak_res_mib=None, extra=None):
    """전체, 비암기, 홉별(2/3/4/3+4) 및 AWM-Comp 층화 집계 (S2/P1 100% 호환)."""
    out = {"overall": _agg_slice(recs), "by_hop": {}}
    for h in (2, 3, 4):
        sub = [r for r in recs if r["hop"] == h]
        if sub:
            out["by_hop"][str(h)] = _agg_slice(sub)
    sub34 = [r for r in recs if r["hop"] in (3, 4)]
    if sub34:
        out["by_hop"]["3+4"] = _agg_slice(sub34)
    if mem_map:
        nm = [r for r in recs if mem_map.get(r["qid"], 0.0) < 1.0]
        if nm:
            out["non_memorized"] = _agg_slice(nm)
            nm34 = [r for r in nm if r["hop"] in (3, 4)]
            if nm34:
                out["non_memorized_3+4"] = _agg_slice(nm34)
    out["by_awm_comp"] = stratify_by_awm_comp(recs, mem_map=mem_map)
    if peak_alloc_mib is not None:
        out["peak_allocated_mib"] = float(peak_alloc_mib)
    if peak_res_mib is not None:
        out["peak_reserved_mib"] = float(peak_res_mib)
    if extra:
        out.update(extra)
    return out


aggregate_records = score_and_aggregate


def stratify_by_awm_comp(recs, mem_map=None):
    """AWM-Comp in {0, 1} 층화 F1/EM 분석 (SPEC §4.3)."""
    out = {}
    for label, cond in (("awm_comp_1", lambda r: r.get("active_wm_complete", 0.0) >= 1.0),
                        ("awm_comp_0", lambda r: r.get("active_wm_complete", 0.0) < 1.0)):
        sub = [r for r in recs if cond(r)]
        if not sub:
            out[label] = {"n": 0}
            continue
        entry = {
            "n": len(sub),
            "frac": float(len(sub) / max(1, len(recs))) * 100.0,
            "ans_f1": float(np.mean([r["f1"] for r in sub])) * 100.0,
            "ans_em": float(np.mean([r["em"] for r in sub])) * 100.0,
            "sup_rec": float(np.mean([r["sup_rec"] for r in sub])) * 100.0,
            "by_hop": {},
        }
        for h in (2, 3, 4):
            sh = [r for r in sub if r["hop"] == h]
            if sh:
                entry["by_hop"][str(h)] = {
                    "n": len(sh),
                    "ans_f1": float(np.mean([r["f1"] for r in sh])) * 100.0,
                    "ans_em": float(np.mean([r["em"] for r in sh])) * 100.0,
                }
        if mem_map:
            nm = [r for r in sub if mem_map.get(r["qid"], 0.0) < 1.0]
            if nm:
                entry["non_memorized"] = {
                    "n": len(nm),
                    "ans_f1": float(np.mean([r["f1"] for r in nm])) * 100.0,
                    "ans_em": float(np.mean([r["em"] for r in nm])) * 100.0,
                }
        out[label] = entry
    return out


def load_s2_non_memorized_map():
    """S2 closed_book_none.jsonl 에서 비암기 판정용 {qid: em} 맵 로드 (읽기 전용)."""
    p = E.S2_WORK + "/final/raw/closed_book_none.jsonl"
    if not os.path.exists(p):
        return None
    return {r["qid"]: float(r["em"]) for r in E.load_jsonl(p)}


def load_p1a_w2048_ref():
    """S3 P1a W=2048 n=600 기준선 원응답 로드 (읽기 전용)."""
    p = E.S3P1_WORK + "/raw/p1a_w2048_n600.jsonl"
    if not os.path.exists(p):
        return None
    return E.load_jsonl(p)


# ------------------------------ 군집 부트스트랩 & 사전 판정 경계 (패치 4) ------------------------------
def cluster_bootstrap_diff(a, b, comps, n_boot=10000, seed=E.SEED):
    """쌍 차이(a - b)의 연결성분 단위 군집 부트스트랩 (10,000회) + SPEC §1.2/패치 4 경계 플래그."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    comps = np.asarray(comps)
    uniq, inv = np.unique(comps, return_inverse=True)
    G = len(uniq)
    sa = np.bincount(inv, weights=a, minlength=G)
    sb = np.bincount(inv, weights=b, minlength=G)
    cnt = np.bincount(inv, minlength=G).astype(np.float64)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, G, size=(n_boot, G))
    d = (sa[idx] - sb[idx]).sum(1) / cnt[idx].sum(1) * 100.0
    pt = float((a - b).mean() * 100.0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    lo, hi = float(lo), float(hi)
    p_one_sided = float((d <= 0.0).mean())
    return {
        "diff_pp": pt,
        "mean_a": float(a.mean() * 100.0),
        "mean_b": float(b.mean() * 100.0),
        "ci95": [lo, hi],
        "n": int(len(a)),
        "clusters": int(G),
        "wins": int((a > b + 1e-9).sum()),
        "losses": int((b > a + 1e-9).sum()),
        "ties": int((np.abs(a - b) <= 1e-9).sum()),
        "ci_lower_gt_0": bool(lo > 0.0),
        "ci_upper_lt_0": bool(hi < 0.0),
        "p_boot_one_sided": p_one_sided,
        # SPEC §1.2 + argon-peer #125 패치 4 사전 고정 판정 경계
        "superior": bool(pt > 0.0 and lo > 0.0),
        "superior_ge_5pp": bool(pt >= 5.0 and lo > 0.0),
        "non_inferior": bool(pt >= -0.5 and lo > -2.0),
        "inferior": bool(hi < 0.0),
    }


def cluster_bootstrap_rate(a, comps, n_boot=10000, seed=E.SEED):
    a = np.asarray(a, dtype=np.float64)
    uniq, inv = np.unique(np.asarray(comps), return_inverse=True)
    G = len(uniq)
    sa = np.bincount(inv, weights=a, minlength=G)
    cnt = np.bincount(inv, minlength=G).astype(np.float64)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, G, size=(n_boot, G))
    d = sa[idx].sum(1) / cnt[idx].sum(1) * 100.0
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"rate": float(a.mean() * 100.0), "ci95": [float(lo), float(hi)], "n": int(len(a)), "clusters": int(G)}


def bootstrap_vs(recs_a, recs_b, qlist, metric="f1", n_boot=10000):
    ma = {r["qid"]: r for r in recs_a}
    mb = {r["qid"]: r for r in recs_b}
    a = [float(ma[q["qid"]][metric]) for q in qlist]
    b = [float(mb[q["qid"]][metric]) for q in qlist]
    comps = [q["comp"] for q in qlist]
    out = cluster_bootstrap_diff(a, b, comps, n_boot=n_boot)
    out["metric"] = metric
    return out


def holm_bonferroni(p_values, alpha=0.05):
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, max(prev, p_values[i] * (m - rank)))
        adj[i] = val
        prev = val
    return [{"idx": i, "p_raw": float(p_values[i]), "p_adj": float(adj[i]), "rejected": bool(adj[i] < alpha)}
            for i in range(m)]


def evaluate_p2_decision_flags(diff_rbs_vs_tb_ret, diff_rbs_vs_tb_qa,
                               diff_rbs_vs_mdr_ret, diff_rbs_vs_mdr_qa,
                               diff_rbs_vs_p1a_qa):
    """SPEC §1.2 및 패치 4 사전 고정 경계 충족 플래그 산출 (최종 연구 판단은 코디네이터·동료 몫)."""
    return {
        "H3_1_rbs_vs_tb_ret_superior": bool(diff_rbs_vs_tb_ret["superior"]),
        "H3_1_rbs_vs_tb_ret_non_inferior": bool(diff_rbs_vs_tb_ret["non_inferior"]),
        "H3_1_rbs_vs_tb_qa_superior": bool(diff_rbs_vs_tb_qa["superior"]),
        "H3_1_rbs_vs_tb_qa_non_inferior": bool(diff_rbs_vs_tb_qa["non_inferior"]),
        "H3_2a_rbs_vs_mdr_ret_ge_5pp_ci_gt_0": bool(diff_rbs_vs_mdr_ret["superior_ge_5pp"]),
        "H3_2b_rbs_vs_p1a_w2048_qa_superior": bool(diff_rbs_vs_p1a_qa["superior"]),
        "H3_2b_rbs_vs_mdr_qa_non_inferior": bool(diff_rbs_vs_mdr_qa["non_inferior"]),
        "H3_2_both_ret_and_qa_inferior_to_mdr": bool(
            diff_rbs_vs_mdr_ret["inferior"] and diff_rbs_vs_mdr_qa["inferior"]
        ),
        "note": "사전 등록 수치 경계(우세 diff>0 & CI_lo>0, 비열등 diff>=-0.5 & CI_lo>-2.0, 기각 CI_hi<0) 플래그만 기록.",
    }


# ------------------------------ 회수 평가 (TF R@K, 오라클-H, 고정-K4 WM) ------------------------------
def _tf_aux_np(ctx):
    if getattr(ctx, "_tf_aux_np", None) is None:
        ev = np.zeros((ctx.T, ctx.N), dtype=bool)
        pos = np.zeros(ctx.T, dtype=np.int64)
        qi_arr = np.zeros(ctx.T, dtype=np.int64)
        k_arr = np.zeros(ctx.T, dtype=np.int64)
        rem = np.zeros((ctx.T, 3), dtype=np.int64)
        remv = np.zeros((ctx.T, 3), dtype=bool)
        for t, (qi, k) in enumerate(ctx.trs):
            cp = ctx.qs[qi]["chain_pool"]
            qi_arr[t] = qi
            k_arr[t] = k
            pos[t] = cp[k - 1]
            if k > 1:
                ev[t, cp[:k - 1]] = True
            for j in range(1, 4):
                if k - 1 + j < len(cp):
                    rem[t, j - 1] = cp[k - 1 + j]
                    remv[t, j - 1] = True
        ctx._tf_aux_np = (ev, pos, qi_arr, k_arr, rem, remv)
    return ctx._tf_aux_np


def tf_ranks(ctx, S_mat, scale="1m"):
    """S_mat: [T, N] numpy 또는 torch 텐서. 반환 (rank_strict[T], rank_any[T]) numpy."""
    import torch
    ev_np, pos_np, qi_np, _k_np, rem_np, remv_np = _tf_aux_np(ctx)
    if isinstance(S_mat, torch.Tensor):
        dev = S_mat.device
        S = S_mat.detach().clone().float()
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        S = torch.as_tensor(np.asarray(S_mat, dtype=np.float32), device=dev)
    cm = torch.as_tensor(ctx.cand[scale][qi_np] & (~ev_np), device=dev)
    S = S.masked_fill(~cm, -1e9)
    ar = torch.arange(ctx.T, device=dev)
    pos_t = torch.as_tensor(pos_np, dtype=torch.long, device=dev)
    rem_t = torch.as_tensor(rem_np, dtype=torch.long, device=dev)
    remv_t = torch.as_tensor(remv_np, dtype=torch.bool, device=dev)

    def rank_of(idx):
        tgt = S[ar, idx]
        r = (S > tgt.unsqueeze(1)).sum(1) + 1
        return torch.where(tgt <= -1e8, torch.full_like(r, ctx.N + 1), r)

    rs = rank_of(pos_t)
    ra = rs.clone()
    for j in range(3):
        r = rank_of(rem_t[:, j])
        ra = torch.where(remv_t[:, j], torch.minimum(ra, r), ra)
    return rs.cpu().numpy(), ra.cpu().numpy()


def _r_at(ranks, ks=(2, 5, 10)):
    return {"R@%d" % k: float((ranks <= k).mean()) * 100.0 for k in ks}


def eval_tf_metrics(ctx, S_mat, scale="1m", S_q0=None):
    """교사강제 홉별(k1..k4) + 전체 R@2/5/10 (strict, any) 및 선택적 q1_vs_q0_hop2."""
    rs, ra = tf_ranks(ctx, S_mat, scale=scale)
    out = {"all": {"strict": _r_at(rs), "any": _r_at(ra), "n": int(len(rs))}}
    ks = np.asarray([k for _, k in ctx.trs])
    for k in (1, 2, 3, 4):
        m = ks == k
        if m.sum():
            out["k%d" % k] = {"strict": _r_at(rs[m]), "any": _r_at(ra[m]), "n": int(m.sum())}
    if S_q0 is not None:
        rs0, _ = tf_ranks(ctx, S_q0, scale=scale)
        m2 = ks == 2
        if m2.sum():
            r1 = float((rs[m2] <= 5).mean()) * 100.0
            r0 = float((rs0[m2] <= 5).mean()) * 100.0
            out["q1_vs_q0_hop2"] = {
                "R@5_q1_state": r1, "R@5_q0_state": r0, "delta_pp": r1 - r0, "n": int(m2.sum()),
            }
    return out


def beam_search_fixed_k4(ctx, scorer, scale, B=4, K_hops=4, qsel=None):
    """오라클 홉 수 H 를 읽지 않고 고정 깊이 K_hops=4 로 빔 전개 (s2_retrieval.beam_search_fixed_k4 동일)."""
    import torch
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    beams = {qi: [((), 0.0)] for qi in qsel}
    cm_all = ctx.cand[scale]
    dev = scorer.Demb.device if hasattr(scorer, "Demb") and scorer.Demb is not None else "cpu"
    cm_t = torch.as_tensor(cm_all, device=dev)
    for _step in range(K_hops):
        act = [(qi, path, lp) for qi in qsel for path, lp in beams[qi]]
        if not act:
            break
        new = {qi: [] for qi in qsel}
        for c0 in range(0, len(act), 512):
            part = act[c0:c0 + 512]
            L = scorer.logits([(qi, path) for qi, path, _ in part]).float()
            qidx = torch.tensor([qi for qi, _, _ in part], device=L.device, dtype=torch.long)
            cm = cm_t[qidx].clone()
            for r, (_qi, path, _lp) in enumerate(part):
                if path:
                    cm[r, torch.as_tensor(path, dtype=torch.long, device=L.device)] = False
            L = L.masked_fill(~cm, -1e9)
            logp = torch.log_softmax(L, dim=1)
            tv, ti = torch.topk(logp, min(B, L.shape[1]), dim=1)
            tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
            cmn_any = cm.any(1).cpu().numpy()
            for r, (qi, path, lp) in enumerate(part):
                if not cmn_any[r]:
                    continue
                for v, ix in zip(tv[r], ti[r]):
                    if v <= -1e8:
                        continue
                    new[qi].append((path + (int(ix),), lp + float(v)))
        for qi, lst in new.items():
            lst.sort(key=lambda x: (-x[1], x[0]))
            beams[qi] = lst[:B]
    return {qi: beams[qi] for qi in qsel}


def beam_search_oracle_h(ctx, scorer, scale, B=4, qsel=None):
    """S1 호환 보조 지표 전용: 정답 홉 수 q['hop']까지 빔 전개."""
    import torch
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    beams = {qi: [((), 0.0)] for qi in qsel}
    max_h = max(ctx.qs[qi]["hop"] for qi in qsel) if qsel else 0
    cm_all = ctx.cand[scale]
    dev = scorer.Demb.device if hasattr(scorer, "Demb") and scorer.Demb is not None else "cpu"
    cm_t = torch.as_tensor(cm_all, device=dev)
    for step in range(max_h):
        act = [(qi, path, lp) for qi in qsel if ctx.qs[qi]["hop"] > step for path, lp in beams[qi]]
        if not act:
            break
        new = {qi: [] for qi in qsel if ctx.qs[qi]["hop"] > step}
        for c0 in range(0, len(act), 512):
            part = act[c0:c0 + 512]
            L = scorer.logits([(qi, path) for qi, path, _ in part]).float()
            qidx = torch.tensor([qi for qi, _, _ in part], device=L.device, dtype=torch.long)
            cm = cm_t[qidx].clone()
            for r, (_qi, path, _lp) in enumerate(part):
                if path:
                    cm[r, torch.as_tensor(path, dtype=torch.long, device=L.device)] = False
            L = L.masked_fill(~cm, -1e9)
            logp = torch.log_softmax(L, dim=1)
            tv, ti = torch.topk(logp, min(B, L.shape[1]), dim=1)
            tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
            cmn_any = cm.any(1).cpu().numpy()
            for r, (qi, path, lp) in enumerate(part):
                if not cmn_any[r]:
                    continue
                for v, ix in zip(tv[r], ti[r]):
                    if v <= -1e8:
                        continue
                    new[qi].append((path + (int(ix),), lp + float(v)))
        for qi, lst in new.items():
            lst.sort(key=lambda x: (-x[1], x[0]))
            beams[qi] = lst[:B]
    return {qi: beams[qi] for qi in qsel}


def fill_memory_oracle_h(ctx, qi, chains, budget):
    mem, seen, used = [], set(), 0
    for path, _lp in chains:
        for p in path:
            if p in seen:
                continue
            nt = int(ctx.ntok[p])
            if used + nt > budget:
                return mem
            seen.add(p)
            mem.append(int(p))
            used += nt
    return mem


def _summarize_comp_rec(ctx, qsel, comp_map, rec_map, extra=None):
    def sl(hops=None):
        sel = [qi for qi in qsel if hops is None or ctx.qs[qi]["hop"] in hops]
        if not sel:
            return None
        return {
            "n": len(sel),
            "awm_comp": float(np.mean([comp_map[qi] for qi in sel])) * 100.0,
            "awm_rec": float(np.mean([rec_map[qi] for qi in sel])) * 100.0,
        }
    out = {
        "all": sl(),
        "2hop": sl((2,)),
        "3hop": sl((3,)),
        "4hop": sl((4,)),
        "3+4hop": sl((3, 4)),
    }
    if extra:
        out.update(extra)
    return out


def eval_oracle_h_chains(ctx, scorer, scale="1m", B=4, qsel=None):
    """S1 호환 오라클-H 빔 체인 완결률 (1K=1024, 2K=2048)."""
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    t0 = time.time()
    chains = beam_search_oracle_h(ctx, scorer, scale, B=B, qsel=qsel)
    sec = time.time() - t0
    out = {"seconds": sec, "budgets": {}, "per_question": {}}
    for bn, bud in (("1K", 1024), ("2K", 2048)):
        comp_map, rec_map = {}, {}
        for qi in qsel:
            mem = set(fill_memory_oracle_h(ctx, qi, chains[qi], bud))
            cp = set(ctx.qs[qi]["chain_pool"])
            comp_map[qi] = float(cp <= mem)
            rec_map[qi] = len(cp & mem) / max(1, len(cp))
        out["budgets"][bn] = _summarize_comp_rec(ctx, qsel, comp_map, rec_map)
        out["per_question"][bn] = {
            ctx.qs[qi]["qid"]: {"awm_comp": comp_map[qi], "awm_rec": rec_map[qi]} for qi in qsel
        }
    return out


def eval_fixed_k4_wm(ctx, chains_by_q, q0_sim_by_qi, scale="1m", budgets=(2048, 4096), qsel=None):
    """오라클 H 미사용 고정 깊이-4 빔 + pack_unified_wm(W) 평가 (SPEC §4.2, §4.3 주 회수 지표)."""
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    out = {"scale": scale, "budgets": {}, "per_question": {}, "packed_pools": {}}
    for W in budgets:
        comp_map, rec_map, tok_map, pool_map = {}, {}, {}, {}
        for qi in qsel:
            sel, used = D.pack_unified_wm(ctx, qi, chains_by_q[qi], q0_sim_by_qi[qi], W, scale=scale)
            cp = set(ctx.qs[qi]["chain_pool"])
            s = set(sel)
            comp_map[qi] = float(cp <= s)
            rec_map[qi] = len(cp & s) / max(1, len(cp))
            tok_map[qi] = used
            pool_map[qi] = (sel, used)
        key = "W%d" % int(W)
        out["budgets"][key] = _summarize_comp_rec(
            ctx, qsel, comp_map, rec_map,
            extra={"mean_passage_tokens": float(np.mean([tok_map[qi] for qi in qsel]))},
        )
        out["per_question"][key] = {
            ctx.qs[qi]["qid"]: {"awm_comp": comp_map[qi], "awm_rec": rec_map[qi], "passage_tokens": tok_map[qi]}
            for qi in qsel
        }
        out["packed_pools"][key] = pool_map
    return out


def eval_retrieval_metrics(ctx, scorer, scales=("32k", "256k", "1m"), S_tf=None, S_q0=None,
                           run_oracle_h=True, budgets=(2048, 4096), qsel=None, B=4, K_hops=4):
    """통합 회수 평가: 교사강제(선택), S1 오라클-H(선택), 고정-K4 pack_unified_wm(W=2048/4096)."""
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    res = {"scales": {}}
    q0_mat = scorer.q0_cosine(qsel)
    q0_by_qi = {int(qi): np.asarray(q0_mat[r], dtype=np.float32) for r, qi in enumerate(qsel)}
    for sc in scales:
        t0 = time.time()
        chains_k4 = beam_search_fixed_k4(ctx, scorer, sc, B=B, K_hops=K_hops, qsel=qsel)
        k4_sec = time.time() - t0
        sc_res = {
            "fixed_k4_seconds": k4_sec,
            "fixed_k4_wm": eval_fixed_k4_wm(ctx, chains_k4, q0_by_qi, scale=sc, budgets=budgets, qsel=qsel),
            "chains_k4": chains_k4,
        }
        if S_tf is not None:
            sc_res["tf"] = eval_tf_metrics(ctx, S_tf, scale=sc, S_q0=S_q0 if sc == "1m" else None)
        if run_oracle_h:
            sc_res["oracle_h"] = eval_oracle_h_chains(ctx, scorer, scale=sc, B=B, qsel=qsel)
        res["scales"][sc] = sc_res
    res["q0_by_qi"] = q0_by_qi
    return res
