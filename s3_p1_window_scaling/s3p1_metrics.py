"""Sprint 3 P1 지표: Lenient-A 답 추출기, P1b K=4 체인 투표·불일치·독립성 집계, 집계/부트스트랩 래퍼.

SPRINT3_P1_SPEC.ko.md v1.1 §2.1/§2.3 및 FORMAT_AUDIT.ko.md(Lenient-A) 규약. 채점은 공식 AnswerMetric(정규화 EM/F1)을 쓴다.
"""
import json
import math
import os
import re
import sys

S3P1_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
S2_CODE_DIR = os.path.abspath(S3P1_CODE_DIR + "/../working_memory_s2").replace("\\", "/")
for _p in (S3P1_CODE_DIR, S2_CODE_DIR):
    if _p not in sys.path:
        sys.path.append(_p)
if sys.path[0] != S3P1_CODE_DIR:
    sys.path.insert(0, S3P1_CODE_DIR)

import numpy as np

import env_setup as E
import s2_metrics as M2
from metrics.answer import AnswerMetric, normalize_answer

INVALID_ANSWERS = {"", "unknown"}


# ------------------------------ Lenient-A 답 추출기 ------------------------------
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


def extract_lenient_a(prefill, gen_text):
    """정답을 참조하지 않는 균일 관대 추출기(FORMAT_AUDIT Lenient-A).

    1) 완전한 JSON 이면 그 answer. 2) 아니면 `"answer": "..."` 를 이스케이프(\\")·미닫힘까지 허용해 복구.
    3) 작은따옴표/비인용 `"answer": ...`, 4) 평문 `Answer: ...`. 반환 (answer, json_ok).
    """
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


# ------------------------------ 채점 보조 ------------------------------
def _answer_em_f1(q, ans):
    gold = [q["answer"]] + list(q.get("aliases", []))
    am = AnswerMetric()
    am(ans, gold)
    em, f1 = am.get_metric()
    return float(em), float(f1)


def _is_valid(ans):
    return normalize_answer(str(ans)) not in INVALID_ANSWERS and str(ans).strip().lower() != "unknown"


def aggregate_p1b_chains(q, chain_results):
    """문항 q 의 K 체인 독립 판독 결과를 3종으로 집계하고 불일치·합의 진단을 낸다.

    chain_results 원소: dict(chain_rank, beam_logprob, answer_pred, confidence(없으면 50), citations)
    - p1b_top1_chain   : 빔 1위(chain_rank 최소) 체인의 답변(무효 답이어도 그대로)
    - p1b_vote_majority: (주 지표) 유효 답(정규화) 최다 득표. 동률이면 해당 후보 중 최고 beam_logprob 우선,
                         그래도 같으면 chain_rank 작은 쪽. 모두 무효면 "unknown".
    - p1b_vote_weighted: 유효 답별 Σ exp(lp - max_lp) * conf/100 최대 (conf 누락 시 0.5)
    - disagreement     : 유효 답의 서로 다른 정규화 형태가 2개 이상
    - is_convergent    : 최다 득표가 K 체인 중 3표 이상
    """
    cs = sorted(chain_results, key=lambda r: int(r["chain_rank"]))
    K = len(cs)
    groups = {}
    for r in cs:
        a = str(r.get("answer_pred", "")).strip()
        if not _is_valid(a):
            continue
        key = normalize_answer(a)
        g = groups.setdefault(key, {"count": 0, "best_lp": -math.inf, "best_rank": 10 ** 9, "raw": a, "cites": [],
                                    "w": 0.0})
        g["count"] += 1
        lp = float(r.get("beam_logprob", 0.0))
        rk = int(r["chain_rank"])
        if (lp, -rk) > (g["best_lp"], -g["best_rank"]):
            g["best_lp"], g["best_rank"], g["raw"] = lp, rk, a
            g["cites"] = list(r.get("citations", []))
    max_lp = max([float(r.get("beam_logprob", 0.0)) for r in cs]) if cs else 0.0
    for r in cs:
        a = str(r.get("answer_pred", "")).strip()
        if not _is_valid(a):
            continue
        conf = r.get("confidence", None)
        conf = 0.5 if conf is None else float(conf) / 100.0
        groups[normalize_answer(a)]["w"] += math.exp(float(r.get("beam_logprob", 0.0)) - max_lp) * conf

    def pick(score_fn):
        if not groups:
            return {"answer": "unknown", "citations": [], "chain_rank": None}
        best = max(groups.values(), key=lambda g: (score_fn(g), g["best_lp"], -g["best_rank"]))
        return {"answer": best["raw"], "citations": best["cites"], "chain_rank": best["best_rank"]}

    top1 = cs[0] if cs else {"answer_pred": "unknown", "citations": [], "chain_rank": None}
    out = {
        "p1b_top1_chain": {"answer": str(top1.get("answer_pred", "")).strip(), "citations": list(top1.get("citations", [])),
                           "chain_rank": top1.get("chain_rank")},
        "p1b_vote_majority": pick(lambda g: g["count"]),
        "p1b_vote_weighted": pick(lambda g: g["w"]),
    }
    for k in ("p1b_top1_chain", "p1b_vote_majority", "p1b_vote_weighted"):
        out[k]["em"], out[k]["f1"] = _answer_em_f1(q, out[k]["answer"])
    top_count = max([g["count"] for g in groups.values()], default=0)
    out["n_chains"] = K
    out["n_valid"] = int(sum(g["count"] for g in groups.values()))
    out["distinct_valid"] = len(groups)
    out["top_vote_count"] = int(top_count)
    out["disagreement"] = bool(len(groups) >= 2)
    out["is_convergent"] = bool(top_count >= 3)
    return out


# ------------------------------ 집계·부트스트랩 ------------------------------
def score_and_aggregate(recs, mem_map=None, peak_alloc_mib=None, peak_res_mib=None, extra=None):
    """S2 aggregate_records 위에 P1 추가 지표(어텐션 연산 프록시, 이론 KV, 문단 토큰, 엄격 추출 F1)를 더한다."""
    summ = M2.aggregate_records(recs, mem_map=mem_map, peak_alloc_mib=peak_alloc_mib, peak_res_mib=peak_res_mib,
                                extra=extra)

    def add(slice_recs, tgt):
        if not slice_recs or tgt is None:
            return
        for k_src, k_dst, scale in (("attn_flops_proxy", "mean_attn_flops_proxy", 1.0),
                                    ("theoretical_kv_mib", "mean_theoretical_kv_mib", 1.0),
                                    ("passage_tokens", "mean_passage_tokens", 1.0),
                                    ("f1_strict", "ans_f1_strict", 100.0),
                                    ("em_strict", "ans_em_strict", 100.0)):
            vals = [float(r[k_src]) for r in slice_recs if k_src in r]
            if vals:
                tgt[k_dst] = float(np.mean(vals)) * scale
        if all("total_seconds" in r for r in slice_recs):
            tgt["median_total_seconds"] = float(np.median([r["total_seconds"] for r in slice_recs]))
            tgt["p95_total_seconds"] = float(np.percentile([r["total_seconds"] for r in slice_recs], 95))

    add(recs, summ.get("overall"))
    for h in (2, 3, 4):
        add([r for r in recs if r["hop"] == h], summ.get("by_hop", {}).get(str(h)))
    add([r for r in recs if r["hop"] in (3, 4)], summ.get("by_hop", {}).get("3+4"))
    if mem_map:
        add([r for r in recs if mem_map.get(r["qid"], 0.0) < 1.0], summ.get("non_memorized"))
    return summ


def bootstrap_vs(recs_a, recs_b, qlist, metric="f1", n_boot=10000):
    """qid 로 짝지은 두 기록 집합의 metric 차(a-b)를 연결성분(q['comp']) 군집 부트스트랩으로 평가."""
    ma = {r["qid"]: r for r in recs_a}
    mb = {r["qid"]: r for r in recs_b}
    a = [float(ma[q["qid"]][metric]) for q in qlist]
    b = [float(mb[q["qid"]][metric]) for q in qlist]
    comps = [q["comp"] for q in qlist]
    out = M2.cluster_bootstrap_diff(a, b, comps, n_boot=n_boot)
    out["metric"] = metric
    return out


# ------------------------------ W*·역U자 정의 보조(runner 와 동일 규약) ------------------------------
def compute_w_star(curve_f1, tol_pp=1.0):
    """W* = 곡선 최대 F1 에서 tol_pp(%p) 이내로 처음 들어오는 가장 작은 W (기술 통계)."""
    w_peak = max(curve_f1, key=lambda w: curve_f1[w])
    peak = curve_f1[w_peak]
    w_star = min(w for w, f1 in curve_f1.items() if f1 >= peak - tol_pp)
    return int(w_star), int(w_peak)


def inverse_u_decision(diff_result):
    """F1(32K) - F1(W_peak) 군집 CI 상한 < 0 이면 역U자 확정 (diff_result: bootstrap_vs 결과)."""
    return bool(diff_result["ci95"][1] < 0.0)
