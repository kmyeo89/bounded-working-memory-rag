"""Sprint 2 공식 지표(AnswerMetric, SupportMetric, Joint EM), 활성 KV 분리 계측, 군집 부트스트랩 & 가설 검정."""
import numpy as np

import env_setup as E
from metrics.answer import AnswerMetric
from metrics.support import SupportMetric

KV_MIB_PER_1K_TOKENS = 144.0  # Qwen3-4B BF16 GQA KV 캐시 (S1/S2 실측 규약)
THEORETICAL_256K_KV_GIB = 256.0 * KV_MIB_PER_1K_TOKENS / 1024.0  # 36.0 GiB (> 32GB RTX 5090 OOM)


def kv_mib_from_tokens(tokens):
    return float(tokens) / 1024.0 * KV_MIB_PER_1K_TOKENS


def score_one(q, ans, cites, pid2pool, final_pool_idxs, opened_pool_idxs=None):
    """단일 문항의 공식 Answer/Support/Joint 지표 및 도달 작업기억 정밀도/재현율 계산."""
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
    if "final_prompt_tokens" in rs[0]:
        ftoks = [r["final_prompt_tokens"] for r in rs]
        out["mean_final_prompt_tokens"] = float(np.mean(ftoks))
        out["max_final_prompt_tokens"] = int(np.max(ftoks))
    if "max_step_prompt_tokens" in rs[0]:
        stoks = [r["max_step_prompt_tokens"] for r in rs]
        out["mean_step_prompt_tokens"] = float(np.mean(stoks))
        out["max_step_prompt_tokens"] = int(np.max(stoks))
    if "total_seconds" in rs[0]:
        out["mean_total_seconds"] = float(np.mean([r["total_seconds"] for r in rs]))
        out["mean_retrieval_seconds"] = float(np.mean([r.get("retrieval_seconds", 0.0) for r in rs]))
        out["mean_intermediate_seconds"] = float(np.mean([r.get("intermediate_seconds", 0.0) for r in rs]))
        out["mean_reader_seconds"] = float(np.mean([r.get("reader_seconds", 0.0) for r in rs]))
    if any("interm_calls" in r for r in rs):
        ic = sum(r.get("interm_calls", 0) for r in rs)
        okc = sum(r.get("interm_json_ok", 0) for r in rs)
        out["interm_calls"] = int(ic)
        out["interm_json_ok_rate"] = (okc / ic * 100.0) if ic > 0 else 100.0
        out["evicted_by_cap_total"] = int(sum(r.get("evicted_by_cap", 0) for r in rs))
        out["reopen_hash_ok_rate"] = float(np.mean([r.get("reopen_hash_ok", True) for r in rs])) * 100.0
        out["reopen_fallback_rate"] = float(np.mean([r.get("reopen_fallback", False) for r in rs])) * 100.0
    if any("filtered_nonempty" in r for r in rs):
        ne = [r for r in rs if r.get("filtered_nonempty")]
        out["filtered_nonempty_n"] = len(ne)
        if ne:
            out["filtered_nonempty_f1"] = float(np.mean([r["f1"] for r in ne])) * 100.0
            out["filtered_nonempty_em"] = float(np.mean([r["em"] for r in ne])) * 100.0
    return out


def aggregate_records(recs, mem_map=None, peak_alloc_mib=None, peak_res_mib=None, extra=None):
    """전체, 비암기, 홉별(2/3/4/3+4) 집계 및 분리된 메모리·시간 통계 반환."""
    out = {
        "overall": _agg_slice(recs),
        "by_hop": {},
    }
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
    if peak_alloc_mib is not None:
        out["peak_allocated_mib"] = float(peak_alloc_mib)
    if peak_res_mib is not None:
        out["peak_reserved_mib"] = float(peak_res_mib)
    if extra:
        out.update(extra)
    return out


def cluster_bootstrap_diff(a, b, comps, n_boot=10000, seed=E.SEED):
    """쌍 차이(a - b)의 연결성분 단위 군집 부트스트랩 (10,000회)."""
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
    num = (sa[idx] - sb[idx]).sum(1)
    den = cnt[idx].sum(1)
    d = num / den * 100.0
    pt = float((a - b).mean() * 100.0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p_one_sided = float((d <= 0.0).mean())
    return {
        "diff_pp": pt,
        "mean_a": float(a.mean() * 100.0),
        "mean_b": float(b.mean() * 100.0),
        "ci95": [float(lo), float(hi)],
        "n": int(len(a)),
        "clusters": int(G),
        "wins": int((a > b + 1e-9).sum()),
        "losses": int((b > a + 1e-9).sum()),
        "ties": int(((np.abs(a - b)) <= 1e-9).sum()),
        "ci_lower_gt_0": bool(lo > 0.0),
        "p_boot_one_sided": p_one_sided,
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


def holm_bonferroni(p_values, alpha=0.05):
    """Holm-Bonferroni 순차 다중성 보정. 반환 [(orig_idx, p_raw, p_adj, rejected)]."""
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


def paired_diff_from_maps(rec_map_a, rec_map_b, qlist, metric="f1", n_boot=10000):
    """두 조건의 qid->record 딕셔너리에서 qlist 순서로 쌍 비교 부트스트랩 계산."""
    a = [rec_map_a[q["qid"]][metric] for q in qlist]
    b = [rec_map_b[q["qid"]][metric] for q in qlist]
    comps = [q["comp"] for q in qlist]
    return cluster_bootstrap_diff(a, b, comps, n_boot=n_boot)
