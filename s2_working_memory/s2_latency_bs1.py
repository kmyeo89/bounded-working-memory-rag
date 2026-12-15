"""Sprint 2 N_30 bs=1 순수 지연시간·할당 VRAM 공정 실측 스크립트 (기존 FINAL_RESULT/final/raw 미수정).

대상: holdout_eval N_120 중 첫 층화 30문항 (2홉 10 / 3홉 10 / 4홉 10).
조건(모두 max_bs=1):
  - full_32k_nested|32k
  - rag_32k_mdr|1m
  - wm_2k_batch|1m
  - wm_select_reread|1m
  - wm_iter_evict|1m
  - wm_active_route|1m

실행:
  python s2_latency_bs1.py --cpu-check   # holdout/GPU 미접근 구문·통계 로직 점검
  python s2_latency_bs1.py               # GPU 본 실행 -> ${SLPM_ARCHIVE_ROOT:-./data}/working_memory_s2/LATENCY_BS1_N30.json
"""
import argparse
import gc
import os
import time

import numpy as np
import torch

import env_setup as E
import s2_data as D
import s2_metrics as M
import s2_reader as P
import s2_retrieval as R


def _dist_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def summarize_latency_condition(recs, summ):
    ov = summ["overall"]
    out = {
        "n": int(ov["n"]),
        "total_seconds": _dist_stats([r["total_seconds"] for r in recs]),
        "retrieval_seconds": _dist_stats([r.get("retrieval_seconds", 0.0) for r in recs]),
        "intermediate_seconds": _dist_stats([r.get("intermediate_seconds", 0.0) for r in recs]),
        "reader_seconds": _dist_stats([r.get("reader_seconds", 0.0) for r in recs]),
        "wall_seconds": float(summ.get("wall_seconds", 0.0)),
        "peak_allocated_mib": float(summ.get("peak_allocated_mib", 0.0)),
        "peak_reserved_mib": float(summ.get("peak_reserved_mib", 0.0)),
        "mean_active_prompt_tokens": float(ov.get("mean_active_prompt_tokens", 0.0)),
        "max_active_prompt_tokens": int(ov.get("max_active_prompt_tokens", 0)),
        "mean_active_kv_mib": float(ov.get("mean_active_kv_mib", 0.0)),
        "max_active_kv_mib": float(ov.get("max_active_kv_mib", 0.0)),
        "mean_final_prompt_tokens": float(ov.get("mean_final_prompt_tokens", 0.0)),
        "max_final_prompt_tokens": int(ov.get("max_final_prompt_tokens", 0)),
        "ans_f1": float(ov["ans_f1"]),
        "ans_em": float(ov["ans_em"]),
        "sup_rec": float(ov["sup_rec"]),
        "active_wm_sup_rec": float(ov["active_wm_sup_rec"]),
        "json_ok": float(ov["json_ok"]),
    }
    if "mean_step_prompt_tokens" in ov:
        out["mean_step_prompt_tokens"] = float(ov["mean_step_prompt_tokens"])
        out["max_step_prompt_tokens"] = int(ov["max_step_prompt_tokens"])
    return out


def select_first_n30_from_n120(qs):
    """N_120 (2홉 30 / 3홉 50 / 4홉 40) 중 각 홉 첫 10문항(총 30문항)을 결정적 해시 순으로 선택."""
    n120_idx = D.stratified_indices(qs, {2: 30, 3: 50, 4: 40}, salt="s2_32k_sub")
    n120_qs = [qs[i] for i in n120_idx]
    local_30 = D.stratified_indices(n120_qs, {2: 10, 3: 10, 4: 10}, salt="s2_32k_sub")
    n30_idx = [n120_idx[j] for j in local_30]
    return n30_idx, [qs[i]["qid"] for i in n30_idx]


def reset_before_condition():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def run_cpu_check():
    """holdout_eval/GPU 미접근 상태로 locked_config 적재, 층화 30문항 선택, 통계 집계를 점검."""
    lock_path = E.TUNE_DIR + "/locked_config.json"
    assert os.path.exists(lock_path), f"locked_config.json 없음: {lock_path}"
    lock = E.jload(lock_path)
    assert lock.get("gate_ok") is True, "gate_ok != True"

    qs, _paras, _sub = D.load_ds("probe", allow_holdout=False)
    n30_idx, qids = select_first_n30_from_n120(qs)
    assert len(n30_idx) == 30 and len(qids) == 30
    hops = [qs[i]["hop"] for i in n30_idx]
    assert (hops.count(2), hops.count(3), hops.count(4)) == (10, 10, 10)

    mock_recs = [
        {
            "em": 1.0 if i % 2 == 0 else 0.0,
            "f1": 0.5,
            "sup_em": 0.0, "sup_f1": 0.5, "sup_prec": 0.5, "sup_rec": 0.5, "joint_em": 0.0,
            "active_wm_sup_rec": 0.5, "active_wm_sup_prec": 0.5, "active_wm_complete": 0.0,
            "opened_sup_rec": 0.5, "opened_complete": 0.0, "json_ok": True,
            "active_prompt_tokens": 700 + i, "final_prompt_tokens": 700 + i,
            "max_step_prompt_tokens": 650 + i,
            "retrieval_seconds": 0.01, "intermediate_seconds": 0.5, "reader_seconds": 0.8,
            "total_seconds": 1.31 + 0.01 * i, "hop": 2,
        }
        for i in range(30)
    ]
    summ = M.aggregate_records(mock_recs, peak_alloc_mib=9500.0, peak_res_mib=10500.0, extra={"wall_seconds": 40.0})
    out = summarize_latency_condition(mock_recs, summ)
    assert out["n"] == 30 and abs(out["total_seconds"]["median"] - 1.455) < 1e-6
    print("CPU_CHECK PASS :: lock=%s probe_n30=%d mock_p95=%.3fs" % (
        {"rag": lock["rag_32k_mdr_order"], "ar": lock["wm_active_route"]},
        len(n30_idx), out["total_seconds"]["p95"]
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-check", action="store_true")
    ap.add_argument("--out", default=E.WORK_D + "/LATENCY_BS1_N30.json")
    args = ap.parse_args()
    if args.cpu_check:
        run_cpu_check()
        return

    lock_path = E.TUNE_DIR + "/locked_config.json"
    if not os.path.exists(lock_path):
        raise SystemExit("locked_config.json 없음: " + lock_path)
    lock = E.jload(lock_path)
    rag_order = lock["rag_32k_mdr_order"]
    ar_cfg = lock["wm_active_route"]

    t_all = time.time()
    qs, paras, sub = D.load_ds("hold", allow_holdout=True)
    ctx = D.S2Ctx("hold", qs, paras, sub)
    n30_idx, qids = select_first_n30_from_n120(qs)

    ml, ml_cfg = R.MiniLM.from_s1_checkpoint()
    t_enc0 = time.time()
    Demb = ml.doc_matrix(ctx.paras)
    corpus_enc_sec = time.time() - t_enc0
    scorer = R.MiniScorer(ml, Demb, ml_cfg["tau"], ctx)
    reader = P.QwenReader()

    results = {}
    try:
        # 1. full_32k_nested|32k (max_bs=1)
        reset_before_condition()
        recs, summ = P.run_single_call_condition(
            reader, ctx, "full_32k_nested", "32k", n30_idx, max_bs=1
        )
        results["full_32k_nested|32k"] = summarize_latency_condition(recs, summ)
        E.log("bs1 full_32k_nested|32k mean=%.3fs p95=%.3fs alloc=%.1fMiB" % (
            results["full_32k_nested|32k"]["total_seconds"]["mean"],
            results["full_32k_nested|32k"]["total_seconds"]["p95"],
            results["full_32k_nested|32k"]["peak_allocated_mib"]), "s2_bs1")

        # Precompute MDR 2K (1M)
        q0_30 = scorer.q0_cosine(n30_idx)
        pre_1m = P.precompute_mdr_2k(ctx, scorer, "1m", n30_idx, q0_sim=q0_30)

        # 2. rag_32k_mdr|1m (max_bs=1)
        reset_before_condition()
        recs, summ = P.run_single_call_condition(
            reader, ctx, "rag_32k_mdr", "1m", n30_idx,
            chains_by_q=pre_1m["chains"], q0_sim=q0_30, rag_order=rag_order,
            ret_sec_per_q=pre_1m["ret_sec_per_q"], max_bs=1
        )
        results["rag_32k_mdr|1m"] = summarize_latency_condition(recs, summ)
        E.log("bs1 rag_32k_mdr|1m mean=%.3fs p95=%.3fs alloc=%.1fMiB" % (
            results["rag_32k_mdr|1m"]["total_seconds"]["mean"],
            results["rag_32k_mdr|1m"]["total_seconds"]["p95"],
            results["rag_32k_mdr|1m"]["peak_allocated_mib"]), "s2_bs1")

        # 3. wm_2k_batch|1m (max_bs=1)
        reset_before_condition()
        recs, summ = P.run_single_call_condition(
            reader, ctx, "wm_2k_batch", "1m", n30_idx,
            mem_by_q=pre_1m["mem_by_q"], ret_sec_per_q=pre_1m["ret_sec_per_q"], max_bs=1
        )
        results["wm_2k_batch|1m"] = summarize_latency_condition(recs, summ)
        E.log("bs1 wm_2k_batch|1m mean=%.3fs p95=%.3fs alloc=%.1fMiB" % (
            results["wm_2k_batch|1m"]["total_seconds"]["mean"],
            results["wm_2k_batch|1m"]["total_seconds"]["p95"],
            results["wm_2k_batch|1m"]["peak_allocated_mib"]), "s2_bs1")

        # 4. wm_select_reread|1m (max_bs=1)
        reset_before_condition()
        recs, summ = P.run_select_reread(
            reader, ctx, "1m", n30_idx, mem_by_q=pre_1m["mem_by_q"],
            ret_sec_per_q=pre_1m["ret_sec_per_q"], max_bs=1
        )
        results["wm_select_reread|1m"] = summarize_latency_condition(recs, summ)
        E.log("bs1 wm_select_reread|1m mean=%.3fs p95=%.3fs alloc=%.1fMiB" % (
            results["wm_select_reread|1m"]["total_seconds"]["mean"],
            results["wm_select_reread|1m"]["total_seconds"]["p95"],
            results["wm_select_reread|1m"]["peak_allocated_mib"]), "s2_bs1")

        # 5. wm_iter_evict|1m (max_bs=1)
        reset_before_condition()
        recs, summ = P.run_iter_evict(
            reader, ctx, "1m", n30_idx, mem_by_q=pre_1m["mem_by_q"],
            ret_sec_per_q=pre_1m["ret_sec_per_q"], max_bs=1
        )
        results["wm_iter_evict|1m"] = summarize_latency_condition(recs, summ)
        E.log("bs1 wm_iter_evict|1m mean=%.3fs p95=%.3fs alloc=%.1fMiB" % (
            results["wm_iter_evict|1m"]["total_seconds"]["mean"],
            results["wm_iter_evict|1m"]["total_seconds"]["p95"],
            results["wm_iter_evict|1m"]["peak_allocated_mib"]), "s2_bs1")

        # 6. wm_active_route|1m (max_bs=1)
        reset_before_condition()
        recs, summ = P.run_active_route(
            reader, ctx, ml, Demb, scorer, "1m", n30_idx,
            query_mode=ar_cfg["query_mode"], alpha=ar_cfg["alpha"], max_bs=1
        )
        results["wm_active_route|1m"] = summarize_latency_condition(recs, summ)
        E.log("bs1 wm_active_route|1m mean=%.3fs p95=%.3fs alloc=%.1fMiB" % (
            results["wm_active_route|1m"]["total_seconds"]["mean"],
            results["wm_active_route|1m"]["total_seconds"]["p95"],
            results["wm_active_route|1m"]["peak_allocated_mib"]), "s2_bs1")

        payload = {
            "ds": "holdout_eval_n30_from_n120",
            "max_bs": 1,
            "max_new_tokens_final": 192,
            "n_questions": len(n30_idx),
            "by_hop": {"2": 10, "3": 10, "4": 10},
            "qids": qids,
            "locked_config": {"rag_32k_mdr_order": rag_order, "wm_active_route": ar_cfg},
            "corpus_encode_seconds_1m": corpus_enc_sec,
            "kv_mib_per_1k_tokens": M.KV_MIB_PER_1K_TOKENS,
            "conditions": results,
            "total_wall_seconds": time.time() - t_all,
        }
        E.jdump(payload, args.out)
        E.log("LATENCY_BS1_N30 저장 완료: %s (%.1fs)" % (args.out, time.time() - t_all), "s2_bs1")
    finally:
        reader.close()
        ml.close()
    print("OK; GPU 프로세스:", E.gpu_compute_procs())


if __name__ == "__main__":
    main()
