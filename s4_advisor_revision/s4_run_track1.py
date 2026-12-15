"""Sprint 4 Track 1 실행 드라이버: MuSiQue 1M (Zone M, Qwen3-4B) 대표 기존 알고리즘 7런 비교.

SPRINT4_ADVISOR_SPEC.ko.md §1 준수:
- 기봉인 S3-P3/P4 와 100% 동일한 1M 아카이브(8,508 문단), 16K-MiniLM + BM25, Pass-1 wm2k 시드,
  기존 pool p["ntok"] 배열, Qwen3-4B-Instruct-2507 (BF16, greedy, MAX_NEW_TOKENS=256) 공유.
- 7개 비교군: RECOMP-2K, CRAG-2K, FLARE-Direct-2K, Iter-RetGen (2K & Native), IRCoT (2K & Native).
- G3 물리 박리: 추론 경로에는 E.to_inference_input(row) 만 전달 (오라클 키 AST 접근 0건).

CLI:
  python s4_run_track1.py --dry_run
  python s4_run_track1.py --smoke
  python s4_run_track1.py --stage {tune,final,latency,all} [--resume]
"""
import argparse
import gc
import hashlib
import os
import time
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

import s4_env as E
import s4_backbone_adapter as BA
import s4_eval_scoring as EV
import s4_stats_cr1 as ST
import s4_track1_baselines as T1

LOCKED_T1_PATH = E.TUNE_DIR + "/locked_track1_cfg.json"
SUMMARY_T1_PATH = E.FINAL_DIR + "/s4_track1_summary.json"
LATENCY_T1_PATH = E.FINAL_DIR + "/s4_track1_latency_n30.json"
CHUNK_SIZE = 32


def _stratified_n30_indices(qs: Sequence[Dict]) -> List[int]:
    """기존 S2/S3-P3/P4 와 동일한 결정적 해시(s2_32k_sub)로 홉당 10문항씩 N_30 선정."""
    chosen = set()
    for h in (2, 3, 4):
        cands = [i for i, q in enumerate(qs) if int(q.get("hop", 2)) == h]
        cands.sort(key=lambda i: hashlib.sha256((str(qs[i]["qid"]) + "s2_32k_sub").encode("utf8")).hexdigest())
        chosen.update(cands[:10])
    return [i for i in range(len(qs)) if i in chosen]


def _load_sealed_wm2k(ds: str, n_qs: int) -> Dict[int, List[int]]:
    rp = E.resolve_archive_path(
        (E.P3_WORK + "/raw/ret_probe_c0.json") if ds == "probe" else (E.P3_WORK + "/raw/ret_hold_p3_minilm.json"),
        must_exist=True,
    )
    d = E.jload(rp)
    wm2k = {int(k): [int(x) for x in v[0]] for k, v in d["wm2k"].items()}
    assert len(wm2k) == n_qs, "봉인 wm2k 문항 수 불일치: %d vs %d" % (len(wm2k), n_qs)
    return wm2k


def _load_minilm_16k_retriever(paras: Sequence[Dict], device: str = "cuda") -> EV.DenseMiniLMRetriever:
    locked_p2 = E.jload(E.resolve_archive_path(E.P2_WORK + "/tune/locked_p2_config.json", must_exist=True))
    ckpt_p = E.resolve_archive_path(str(locked_p2["minilm_16k"]["ckpt"]), must_exist=True)
    return EV.DenseMiniLMRetriever(E.MINILM_DIR, paras, ckpt_path=ckpt_p, device=device, local_files_only=True)


def _run_one_algo_on_item(algo: str, inp: E.InferenceInput, paras: Sequence[Dict],
                          ntok_arr: Sequence[int], pool_p1: Sequence[int], top30: Sequence[int],
                          adapter: Any, retriever: Any, cfg: Dict[str, Any]) -> Dict[str, Any]:
    txt_ret = lambda q, mask: retriever.score_text_hybrid(q, mask, alpha_bm25=0.3)
    sent_sc = lambda q, sents: retriever.sentence_cosine_scores(q, sents)
    theta = float(cfg.get("theta", 0.4))
    k_step = int(cfg.get("k_step", 3))
    r_iter = int(cfg.get("iter_max_rounds", 3))
    min_rds = int(cfg.get("min_rounds", 1))
    mnt = BA.MAX_NEW_TOKENS_ZONE_M

    if algo == "recomp_extractive_2k":
        return T1.run_recomp_extractive_2k(inp, paras, top30, adapter, sent_sc, W=2048, zone="M", max_new_tokens=mnt)
    if algo == "crag_selective_2k":
        return T1.run_crag_selective_2k(inp, paras, ntok_arr, top30, adapter, txt_ret, W=2048, min_correct=2, zone="M", max_new_tokens=mnt)
    if algo == "flare_direct_2k":
        return T1.run_flare_direct_2k(inp, paras, ntok_arr, pool_p1, adapter, txt_ret, W=2048, R_max=4, theta=theta, k_step=k_step, min_rounds=min_rds, zone="M", max_new_tokens=mnt)
    if algo == "iter_retgen_2k":
        return T1.run_iter_retgen(inp, paras, ntok_arr, pool_p1, adapter, txt_ret, regime="2k", W=2048, R_max=r_iter, k_step=k_step, zone="M", max_new_tokens=mnt)
    if algo == "iter_retgen_native":
        return T1.run_iter_retgen(inp, paras, ntok_arr, pool_p1, adapter, txt_ret, regime="native", W=2048, R_max=r_iter, k_step=k_step, zone="M", max_new_tokens=mnt)
    if algo == "ircot_2k":
        return T1.run_ircot(inp, paras, ntok_arr, pool_p1, adapter, txt_ret, regime="2k", W=2048, R_max=4, k_step=k_step, min_rounds=min_rds, zone="M", max_new_tokens=mnt)
    if algo == "ircot_native":
        return T1.run_ircot(inp, paras, ntok_arr, pool_p1, adapter, txt_ret, regime="native", W=2048, R_max=4, k_step=k_step, min_rounds=min_rds, zone="M", max_new_tokens=mnt)
    raise ValueError("알 수 없는 Track 1 알고리즘: " + str(algo))


def _run_algo_chunk_batched(algo: str, inputs: Sequence[E.InferenceInput], paras: Sequence[Dict],
                            ntok_arr: Sequence[int], init_pools: Sequence[Sequence[int]],
                            top30_pools: Sequence[Sequence[int]], adapter: Any, retriever: Any,
                            cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """정확도 평가용 청크 단위 배치 실행기 (2K: bs=8, Native: bs=4, FLARE: bs=1)."""
    txt_ret = lambda q, mask: retriever.score_text_hybrid(q, mask, alpha_bm25=0.3)
    sent_sc = lambda q, sents: retriever.sentence_cosine_scores(q, sents)
    theta = float(cfg.get("theta", 0.4))
    k_step = int(cfg.get("k_step", 3))
    r_iter = int(cfg.get("iter_max_rounds", 3))
    min_rds = int(cfg.get("min_rounds", 1))
    mnt = BA.MAX_NEW_TOKENS_ZONE_M

    if algo == "recomp_extractive_2k":
        return T1.run_recomp_extractive_batch(
            inputs, paras, top30_pools, adapter, sent_sc,
            W=2048, zone="M", max_new_tokens=mnt, batch_size=8, max_tokens_batch=20000,
        )
    if algo == "crag_selective_2k":
        return T1.run_crag_selective_batch(
            inputs, paras, ntok_arr, top30_pools, adapter, txt_ret,
            W=2048, min_correct=2, zone="M", max_new_tokens=mnt, batch_size=8, max_tokens_batch=20000,
        )
    if algo == "flare_direct_2k":
        return [
            T1.run_flare_direct_2k(
                inp, paras, ntok_arr, p1, adapter, txt_ret,
                W=2048, R_max=4, theta=theta, k_step=k_step, min_rounds=min_rds, zone="M", max_new_tokens=mnt,
            )
            for inp, p1 in zip(inputs, init_pools)
        ]
    if algo == "iter_retgen_2k":
        return T1.run_iter_retgen_batch(
            inputs, paras, ntok_arr, init_pools, adapter, txt_ret,
            regime="2k", W=2048, R_max=r_iter, k_step=k_step, zone="M", max_new_tokens=mnt,
            batch_size=8, max_tokens_batch=20000,
        )
    if algo == "iter_retgen_native":
        return T1.run_iter_retgen_batch(
            inputs, paras, ntok_arr, init_pools, adapter, txt_ret,
            regime="native", W=2048, R_max=r_iter, k_step=k_step, zone="M", max_new_tokens=mnt,
            batch_size=4, max_tokens_batch=20000,
        )
    if algo == "ircot_2k":
        return T1.run_ircot_batch(
            inputs, paras, ntok_arr, init_pools, adapter, txt_ret,
            regime="2k", W=2048, R_max=4, k_step=k_step, min_rounds=min_rds, zone="M", max_new_tokens=mnt,
            batch_size=8, max_tokens_batch=20000,
        )
    if algo == "ircot_native":
        return T1.run_ircot_batch(
            inputs, paras, ntok_arr, init_pools, adapter, txt_ret,
            regime="native", W=2048, R_max=4, k_step=k_step, min_rounds=min_rds, zone="M", max_new_tokens=mnt,
            batch_size=4, max_tokens_batch=20000,
        )
    raise ValueError("알 수 없는 Track 1 알고리즘: " + str(algo))


def _execute_algo_chunked(algo: str, qs: Sequence[Dict], paras: Sequence[Dict],
                          ntok_arr: Sequence[int], wm2k: Dict[int, List[int]],
                          top30_map: Dict[int, List[int]], adapter: Any, retriever: Any,
                          cfg: Dict[str, Any], out_jsonl: str, resume: bool = True) -> List[Dict[str, Any]]:
    expected_qids = [str(q["qid"]) for q in qs]
    if not resume and os.path.exists(out_jsonl):
        os.remove(out_jsonl)
    ckpt = EV.ChunkCheckpointer(out_jsonl, expected_qids, chunk_size=CHUNK_SIZE)
    pending = ckpt.pending_indices()
    if pending:
        E.log(f"[Track1 {algo}] 시작: 남은 {len(pending)}/{len(qs)} 문항 (chunk={CHUNK_SIZE})", "track1")
        for s0 in range(0, len(pending), CHUNK_SIZE):
            batch_idxs = pending[s0 : s0 + CHUNK_SIZE]
            inps = [E.to_inference_input(qs[qi]) for qi in batch_idxs]
            init_pools = [wm2k[qi] for qi in batch_idxs]
            top30_pools = [top30_map[qi] for qi in batch_idxs]
            preds = _run_algo_chunk_batched(
                algo, inps, paras, ntok_arr, init_pools, top30_pools, adapter, retriever, cfg
            )
            chunk_recs = [EV.score_prediction_row(pred, qs[qi]) for pred, qi in zip(preds, batch_idxs)]
            ckpt.save_chunk(chunk_recs)
            E.log(f"[Track1 {algo}] 진행 {len(ckpt.done)}/{len(qs)}", "track1")
    return ckpt.ordered_records()


def run_tune(adapter: Any, retriever: Any, qs_probe: Sequence[Dict], paras_probe: Sequence[Dict],
             wm2k_probe: Dict[int, List[int]], max_tune_n: int = 120) -> Dict[str, Any]:
    ntok_arr = [int(p["ntok"]) for p in paras_probe]
    sub_qs = list(qs_probe[: int(max_tune_n)])
    sealed_probe = EV.load_sealed_mdr_ranked_pools("probe")
    top30_map = {
        qi: list(dict.fromkeys(
            list(wm2k_probe[qi]) + list(sealed_probe[qi]) + retriever.topk_initial_pool(sub_qs[qi]["question"], k=30)
        ))[:30]
        for qi in range(len(sub_qs))
    }

    grid_specs = {
        "recomp_extractive_2k": [{}],
        "crag_selective_2k": [{}],
        "flare_direct_2k": [{"theta": th, "k_step": 3, "min_rounds": 1} for th in (0.2, 0.4, 0.6)],
        "iter_retgen_2k": [{"iter_max_rounds": rm, "k_step": 3} for rm in (2, 3, 4)],
        "iter_retgen_native": [{"iter_max_rounds": rm, "k_step": 3} for rm in (2, 3, 4)],
        "ircot_2k": [{"k_step": ks, "min_rounds": 1} for ks in (2, 3, 4)],
        "ircot_native": [{"k_step": ks, "min_rounds": 1} for ks in (2, 3, 4)],
    }

    grid_results: Dict[str, List[Dict[str, Any]]] = {}
    for algo, cfgs in grid_specs.items():
        entries = []
        for ci, cfg in enumerate(cfgs):
            out_p = f"{E.TUNE_DIR}/track1_tune_{algo}_c{ci}.jsonl"
            recs = _execute_algo_chunked(
                algo, sub_qs, paras_probe, ntok_arr, wm2k_probe, top30_map, adapter, retriever, cfg, out_p, resume=True
            )
            agg = EV.aggregate_scored_records(recs)["overall"]
            entries.append({
                **cfg,
                "ans_f1": agg["ans_f1"],
                "ans_em": agg["ans_em"],
                "parse_ok_rate": agg["parse_ok"] / 100.0,
                "json_ok_rate": agg["json_ok"] / 100.0,
                "avg_rounds": agg["avg_rounds"],
            })
        grid_results[algo] = entries

    locked = T1.lock_track1_hyperparams(grid_results, min_parse_ok=0.98, min_avg_rounds=1.5)
    locked["tune_n"] = len(sub_qs)
    locked["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    E.jdump(locked, LOCKED_T1_PATH)
    E.log(f"[Track1 tune 완료] go={locked['go']} -> {LOCKED_T1_PATH}", "track1")
    return locked


def run_final(adapter: Any, retriever: Any, qs_hold: Sequence[Dict], paras_hold: Sequence[Dict],
              wm2k_hold: Dict[int, List[int]], locked: Dict[str, Any], resume: bool = True) -> Dict[str, Any]:
    ntok_arr = [int(p["ntok"]) for p in paras_hold]
    sealed_hold = EV.load_sealed_mdr_ranked_pools("hold")
    top30_map = {
        qi: list(dict.fromkeys(list(wm2k_hold[qi]) + list(sealed_hold[qi])))[:30]
        for qi in range(len(qs_hold))
    }
    mem_map = EV.load_s2_closed_book_mem_map()

    all_recs: Dict[str, List[Dict[str, Any]]] = {}
    agg_by_algo: Dict[str, Dict[str, Any]] = {}
    for algo in T1.TRACK1_ALGORITHMS:
        cfg = locked["algorithms"][algo]["selected"]
        out_p = f"{E.RAW_DIR}/track1_{algo}_n600.jsonl"
        recs = _execute_algo_chunked(
            algo, qs_hold, paras_hold, ntok_arr, wm2k_hold, top30_map, adapter, retriever, cfg, out_p, resume=resume
        )
        all_recs[algo] = recs
        agg_by_algo[algo] = EV.aggregate_scored_records(recs, mem_map=mem_map)

    # 기봉인 P4 (E: 읽기 전용) 대비 CR1 t(G-1) + Wilcoxon + Holm-Bonferroni + both_awm1 산출
    p4_path = E.resolve_archive_path(E.S3P4_WORK + "/raw/qa_p4_r4_m2_n600.jsonl", must_exist=False)
    p4_vs_t1 = {}
    holm_p4 = {}
    both_awm1 = {}
    if os.path.exists(p4_path):
        p4_recs = E.load_jsonl(p4_path)
        p4_by_qid = {str(r["qid"]): r for r in p4_recs}
        comps = [str(q["comp"]) for q in qs_hold]
        qids = [str(q["qid"]) for q in qs_hold]
        for algo in T1.TRACK1_ALGORITHMS:
            a_f1 = [float(p4_by_qid[q]["f1"]) for q in qids]
            b_by_qid = {str(r["qid"]): r for r in all_recs[algo]}
            b_f1 = [float(b_by_qid[q]["f1"]) for q in qids]
            p4_vs_t1[algo] = ST.paired_significance_report(a_f1, b_f1, comps, include_bootstrap_if_valid=True)
            both_awm1[algo] = ST.matched_both_awm1_report(p4_recs, all_recs[algo])
        holm_p4 = ST.holm_family_compare(p4_vs_t1, p_key="cr1_t", alpha=0.05)

    summary = {
        "track": "Track 1 (MuSiQue 1M, Zone M, Qwen3-4B, n=600)",
        "seed": E.SEED,
        "locked_cfg_path": LOCKED_T1_PATH,
        "algorithms": agg_by_algo,
        "p4_vs_track1_cr1": p4_vs_t1,
        "holm_fwer_p4_vs_track1": holm_p4,
        "both_awm1_p4_vs_track1": both_awm1,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    E.jdump(summary, SUMMARY_T1_PATH)
    E.log(f"[Track1 final 완료] -> {SUMMARY_T1_PATH}", "track1")
    return summary


def run_latency_n30(adapter: Any, retriever: Any, qs_hold: Sequence[Dict], paras_hold: Sequence[Dict],
                    wm2k_hold: Dict[int, List[int]], locked: Dict[str, Any]) -> Dict[str, Any]:
    n30_idx = _stratified_n30_indices(qs_hold)
    ntok_arr = [int(p["ntok"]) for p in paras_hold]
    sealed_hold = EV.load_sealed_mdr_ranked_pools("hold")
    out = {"n": len(n30_idx), "bs": 1, "algorithms": {}}
    for algo in T1.TRACK1_ALGORITHMS:
        cfg = locked["algorithms"][algo]["selected"]
        lat_recs = []
        for qi in n30_idx:
            inp = E.to_inference_input(qs_hold[qi])
            top30 = list(dict.fromkeys(list(wm2k_hold[qi]) + list(sealed_hold[qi])))[:30]
            pred = _run_one_algo_on_item(algo, inp, paras_hold, ntok_arr, wm2k_hold[qi], top30, adapter, retriever, cfg)
            lat_recs.append(EV.score_prediction_row(pred, qs_hold[qi]))
        out["algorithms"][algo] = EV.aggregate_scored_records(lat_recs)["overall"]
    E.jdump(out, LATENCY_T1_PATH)
    E.log(f"[Track1 latency N_30 완료] -> {LATENCY_T1_PATH}", "track1")
    return out


def run_dry_run_cpu() -> None:
    """GPU 0초 CPU 전용 드라이런: 경로·봉인 wm2k·7알고리즘 모의 실행 검증."""
    qs_p, paras_p = EV.load_musique_split("probe")
    wm2k_p = _load_sealed_wm2k("probe", len(qs_p))
    sealed_p = EV.load_sealed_mdr_ranked_pools("probe")
    ntok_arr = [int(p["ntok"]) for p in paras_p]

    def _mock_resp(prompt: str, max_new: int, ret_probs: bool):
        if "Classify each passage" in prompt:
            return BA.GenResult('"P0001"], "ambiguous": ["P0002"]}', 300, 12, 0.001, False, 42.0)
        if "Rewrite a concise search query" in prompt:
            return BA.GenResult('missing entity"}', 120, 6, 0.001, False, 16.0)
        if "Next sentence:" in prompt or "Reasoning step" in prompt:
            if ret_probs:
                return BA.GenResult("step one.", 350, 2, 0.001, False, 49.0, [1, 2], [0.9, 0.1], ["step", " one."])
            return BA.GenResult("step two. So the answer is: dry_ans.", 350, 8, 0.001, False, 49.0)
        return BA.GenResult('{"source":"P0001","fact":"f"}], "answer":"dry_ans", "citations":["P0001"]}', 400, 20, 0.001, False, 56.0)

    class _MockRet:
        def score_text_hybrid(self, q, mask, alpha_bm25=0.3):
            return np.where(mask, np.linspace(0.1, 1.0, len(paras_p)), -1e9)
        def sentence_cosine_scores(self, q, sents):
            return np.linspace(1.0, 0.1, len(sents))
        def topk_initial_pool(self, q, k=30):
            return list(range(min(k, len(paras_p))))

    ad = BA.MockBackboneAdapter(_mock_resp)
    ret = _MockRet()
    inps_4 = [E.to_inference_input(qs_p[i]) for i in range(4)]
    pools_4 = [wm2k_p[i] for i in range(4)]
    top30_4 = [
        list(dict.fromkeys(list(wm2k_p[i]) + list(sealed_p[i]) + ret.topk_initial_pool(inps_4[i].question, k=30)))[:30]
        for i in range(4)
    ]
    for algo in T1.TRACK1_ALGORITHMS:
        preds = _run_algo_chunk_batched(algo, inps_4, paras_p, ntok_arr, pools_4, top30_4, ad, ret, {})
        assert len(preds) == 4
        for pred, qrow in zip(preds, qs_p[:4]):
            sc = EV.score_prediction_row(pred, qrow)
            assert sc["parse_ok"] and sc["qid"] == str(qrow["qid"])
    print("TRACK1_DRY_RUN_OK (7/7 algorithms batched, 0 GPU)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", choices=("tune", "final", "latency", "all"), default="all")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run_cpu()
        return

    assert "+cu" in torch.__version__, f"CUDA PyTorch 필요: {torch.__version__}"
    E.set_offline(True)

    if args.smoke:
        qs_p, paras_p = EV.load_musique_split("probe")
        wm2k_p = _load_sealed_wm2k("probe", len(qs_p))
        ntok_arr = [int(p["ntok"]) for p in paras_p]
        ret = _load_minilm_16k_retriever(paras_p, device="cuda")
        ad = BA.BackboneAdapter("qwen3_4b", device="cuda", load_model=True)
        try:
            n_bat = min(8, len(qs_p))
            sealed_p = EV.load_sealed_mdr_ranked_pools("probe")
            inps_8 = [E.to_inference_input(qs_p[i]) for i in range(n_bat)]
            pools_8 = [wm2k_p[i] for i in range(n_bat)]
            top30_8 = [
                list(dict.fromkeys(list(wm2k_p[i]) + list(sealed_p[i]) + ret.topk_initial_pool(inps_8[i].question, k=30)))[:30]
                for i in range(n_bat)
            ]
            for algo in T1.TRACK1_ALGORITHMS:
                n_use = 2 if algo == "flare_direct_2k" else n_bat
                preds = _run_algo_chunk_batched(
                    algo, inps_8[:n_use], paras_p, ntok_arr, pools_8[:n_use], top30_8[:n_use], ad, ret, {}
                )
                scored = [EV.score_prediction_row(pr, qs_p[i]) for i, pr in enumerate(preds)]
                parse_ok_rate = float(np.mean([bool(s["parse_ok"]) for s in scored]))
                w_viol = (
                    int(sum(1 for s in scored if int(s["passage_tokens"]) + int(s.get("state_tokens", 0)) > 2048))
                    if algo.endswith("_2k") else 0
                )
                avg_rds = float(np.mean([int(s["rounds_used"]) for s in scored]))
                max_tok = int(max(int(s["peak_active_prompt_tokens"]) for s in scored))
                E.log(
                    f"[Track1 smoke] {algo} (n={n_use}): parse_ok={parse_ok_rate:.3f} w_viol={w_viol} avg_rds={avg_rds:.2f} max_tok={max_tok}",
                    "track1",
                )
                if parse_ok_rate < 0.95 or w_viol > 0:
                    raise RuntimeError(
                        f"Track1 smoke gate failed ({algo}): parse_ok={parse_ok_rate:.3f}, w_viol={w_viol}"
                    )
        finally:
            ad.close()
            ret.close()
            gc.collect()
            torch.cuda.empty_cache()
        E.log(f"TRACK1_SMOKE_OK (after_smi={E.gpu_memory_used_mib()} MiB)", "track1")
        return

    ad = BA.BackboneAdapter("qwen3_4b", device="cuda", load_model=True)
    try:
        if args.stage in ("tune", "all"):
            qs_p, paras_p = EV.load_musique_split("probe")
            wm2k_p = _load_sealed_wm2k("probe", len(qs_p))
            ret_p = _load_minilm_16k_retriever(paras_p, device="cuda")
            try:
                locked = run_tune(ad, ret_p, qs_p, paras_p, wm2k_p)
            finally:
                ret_p.close()
        else:
            locked = E.jload(LOCKED_T1_PATH)

        if args.stage in ("final", "latency", "all"):
            if not locked.get("go", False):
                raise RuntimeError("Track 1 tune gate failed (go=False)")
            qs_h, paras_h = EV.load_musique_split("hold")
            wm2k_h = _load_sealed_wm2k("hold", len(qs_h))
            ret_h = _load_minilm_16k_retriever(paras_h, device="cuda")
            try:
                if args.stage in ("final", "all"):
                    run_final(ad, ret_h, qs_h, paras_h, wm2k_h, locked, resume=args.resume)
                if args.stage in ("latency", "all"):
                    run_latency_n30(ad, ret_h, qs_h, paras_h, wm2k_h, locked)
            finally:
                ret_h.close()
    finally:
        ad.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    E.log(f"[Track1 종료] after_smi={E.gpu_memory_used_mib()} MiB", "track1")


if __name__ == "__main__":
    main()
