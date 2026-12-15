"""Sprint 3 Phase 4 — 실험 1 (C3_W32000): 16K-MiniLM 1M 32K-RAG n=600 확증 실행기.

SPRINT3_P4_SPEC.ko.md §1.1, §2.6 규약 준수:
- 기존 S1/S2/S3P1/S3P2/S3P3 및 paper_working_memory_20261208/ 는 읽기 전용으로만 참조한다.
- 출력 경로: ${SLPM_ARCHIVE_ROOT:-./data}/stepwise_reduce_s3_p4/ (raw/, final/, logs/).
- Windows WDDM 안전 규약: PYTORCH_CUDA_ALLOC_CONF 제거·단언, max_bs=1, logits_to_keep=1,
  use_gqa_in_sdpa=False, max_new_tokens=256, 20청크 x 30문항 증분 저장 + 매 청크 VRAM 정리.
- P2 잠금 MiniLM-MDR-16K 로 1M wm32k 풀을 생성하면서 동일 chains/q0 의 wm2k 가
  P2(ret_hold_minilm_16k.json) · P3(ret_hold_p3_minilm.json) 와 600/600 비트 완전 일치함을 단언한다.

CLI:
  python s3p4_c3_32k_n600.py --cpu-check   (GPU 미사용: 패킹/청크/재개/참조/통계 파이프라인 단위 검증)
  python s3p4_c3_32k_n600.py --smoke       (probe_dev 첫 2문항 W=32000, allow_holdout=False, VRAM < 18 GiB)
  python s3p4_c3_32k_n600.py --run         (holdout_eval n=600 본 실행 + N_30 지연 + 53성분 부트스트랩 집계)
  python s3p4_c3_32k_n600.py --reagg-only  (기존 qa_c3_w32000_n600.jsonl 에서 GPU 없이 집계/P4 대조만 재산출)
"""
import argparse
import gc
import json
import os
import sys
import tempfile
import time

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
assert "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), \
    "PYTORCH_CUDA_ALLOC_CONF 에 expandable_segments 가 남아 있음"

P4_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if P4_CODE_DIR in sys.path:
    sys.path.remove(P4_CODE_DIR)
sys.path.insert(0, P4_CODE_DIR)

import numpy as np
import torch

import env_setup as E
import s3p2_data as D2
import s3p2_lora_qwen as Q2
import s3p2_qa_metrics as M2
import s3p3_retrieval as R3

# s3p3_retrieval 임포트 후에도 P4_CODE_DIR 를 최우선 유지
if P4_CODE_DIR in sys.path:
    sys.path.remove(P4_CODE_DIR)
sys.path.insert(0, P4_CODE_DIR)

WM_BUDGET_2K = 2048
WM_BUDGET_32K = 32000
MAX_NEW_TOKENS = 256
CHUNK_SIZE = 30
COND_NAME = "C3_W32000"
SMOKE_VRAM_LIMIT_MIB = 18000.0


def _reset_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cleanup_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _read_vram():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        torch.cuda.max_memory_allocated() / (2 ** 20),
        torch.cuda.max_memory_reserved() / (2 ** 20),
    )


# ------------------------------ WDDM-안전 단일 bs=1 Qwen3-4B 판독기 ------------------------------
class BareQwenReader:
    """Qwen3-4B-Instruct-2507 BF16 (sdpa, use_gqa_in_sdpa=False, bs=1, do_sample=False, logits_to_keep=1)."""

    def __init__(self, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import transformers.integrations.sdpa_attention as _sa
        _sa.use_gqa_in_sdpa = lambda attention_mask, key: False
        self.tok = AutoTokenizer.from_pretrained(E.QWEN_DIR)
        self.tok.padding_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(
            E.QWEN_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        self.model.eval()
        self.device = device

    def close(self):
        if hasattr(self, "model"):
            del self.model
        _cleanup_vram()

    @torch.no_grad()
    def generate_one(self, prompt, max_new_tokens=MAX_NEW_TOKENS):
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        L = len(ids)
        ids_dev = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask_dev = torch.ones_like(ids_dev)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        g = self.model.generate(
            input_ids=ids_dev,
            attention_mask=mask_dev,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            logits_to_keep=1,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=[151645, 151643],
        )
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0
        out_txt = self.tok.decode(g[0, L:], skip_special_tokens=True)
        del g, ids_dev, mask_dev
        return out_txt, int(L), float(dt)


# ------------------------------ 증분 저장 / 이어달리기 유틸 ------------------------------
def load_resume_map(jsonl_path, valid_qids):
    """기존 JSONL 에서 유효 qid 레코드를 복원(중복 시 최신 행 우선)."""
    valid_set = set(valid_qids)
    done = {}
    if not jsonl_path or not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, encoding="utf8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            qid = r.get("qid")
            if qid in valid_set:
                done[qid] = r
    return done


def append_jsonl_chunk(records, jsonl_path):
    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    with open(jsonl_path, "a", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=E._json_default) + "\n")


# ------------------------------ P2 잠금 MiniLM-MDR-16K 1M 32K 회수 & 비트 일치 단언 ------------------------------
def verify_wm2k_bit_exact(wm2k_by_qi, expected_qids):
    """산출된 wm2k 가 P2(ret_hold_minilm_16k.json) 및 P3(ret_hold_p3_minilm.json) 와 600/600 비트 일치함을 단언."""
    ref_paths = {
        "p2": E.P2_WORK + "/raw/ret_hold_minilm_16k.json",
        "p3": E.P3_WORK + "/raw/ret_hold_p3_minilm.json",
    }
    report = {}
    for tag, rp in ref_paths.items():
        assert os.path.exists(rp), "필수 참조 회수 파일 누락: " + rp
        ref = E.jload(rp)
        if "qids" in ref:
            assert ref["qids"] == expected_qids, "%s qids 순서 불일치" % tag
        ref_wm2k = ref["wm2k"]
        assert len(ref_wm2k) == len(expected_qids), "%s wm2k 길이 불일치: %d" % (tag, len(ref_wm2k))
        diffs = 0
        for qi in range(len(expected_qids)):
            a_idxs, a_tok = wm2k_by_qi[qi]
            b_idxs, b_tok = ref_wm2k[str(qi)]
            if list(a_idxs) != list(b_idxs) or int(a_tok) != int(b_tok):
                diffs += 1
        assert diffs == 0, "%s wm2k 비트 불일치: %d/600건" % (tag, diffs)
        report[tag] = {"path": rp, "matched": len(expected_qids), "diffs": 0}
    return report


def compute_c3_minilm_1m_retrieval(ctx, qsel, cache_path=None, verify_holdout_refs=False):
    """P2 잠금 MiniLM-MDR-16K 로 1M wm2k & wm32k 풀 산출 후 GPU VRAM 즉시 해제."""
    qsel = [int(qi) for qi in qsel]
    expected_qids = [ctx.qs[qi]["qid"] for qi in qsel]

    if cache_path and os.path.exists(cache_path):
        d = E.jload(cache_path)
        if d.get("ds") == ctx.ds and d.get("qids") == expected_qids and "wm32k" in d and "wm2k" in d:
            wm2k = {int(k): ([int(x) for x in v[0]], int(v[1])) for k, v in d["wm2k"].items()}
            wm32k = {int(k): ([int(x) for x in v[0]], int(v[1])) for k, v in d["wm32k"].items()}
            bit_rep = verify_wm2k_bit_exact(wm2k, expected_qids) if verify_holdout_refs else None
            E.log("[C3 ret reuse] %s (n=%d, ret_sec/q=%.4fs)" % (cache_path, len(qsel), float(d["ret_sec_per_q"])), "c3")
            return {
                "wm2k": wm2k,
                "wm32k": wm32k,
                "ret_sec_per_q": float(d["ret_sec_per_q"]),
                "bit_exact_report": bit_rep,
                "from_cache": True,
            }

    _reset_vram()
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx.paras)
    try:
        scorer = Q2.MiniLM16KScorer(ml, Demb, tau, ctx)
        scorer.cache.clear()

        t0 = time.time()
        q0_mat = scorer.q0_cosine(qsel)
        q0_by_qi = {qi: np.asarray(q0_mat[r], dtype=np.float32) for r, qi in enumerate(qsel)}
        chains = M2.beam_search_fixed_k4(ctx, scorer, "1m", B=4, K_hops=4, qsel=qsel)
        ret_wall = time.time() - t0
        ret_sec_per_q = ret_wall / max(1, len(qsel))

        wm2k, wm32k = {}, {}
        for qi in qsel:
            wm2k[qi] = D2.pack_unified_wm(ctx, qi, chains[qi], q0_by_qi[qi], WM_BUDGET_2K, scale="1m")
            wm32k[qi] = D2.pack_unified_wm(ctx, qi, chains[qi], q0_by_qi[qi], WM_BUDGET_32K, scale="1m")
        alloc_ml, res_ml = _read_vram()
    finally:
        ml.close()
        del ml, Demb, scorer
        _cleanup_vram()

    bit_rep = verify_wm2k_bit_exact(wm2k, expected_qids) if verify_holdout_refs else None

    if cache_path:
        E.jdump({
            "ds": ctx.ds,
            "qids": expected_qids,
            "ret_sec_per_q": float(ret_sec_per_q),
            "ret_wall_seconds": float(ret_wall),
            "minilm_peak_allocated_mib": float(alloc_ml),
            "minilm_peak_reserved_mib": float(res_ml),
            "wm2k_bit_exact_verified": bool(bit_rep is not None),
            "wm2k_bit_exact_report": bit_rep,
            "wm2k": {str(qi): [wm2k[qi][0], int(wm2k[qi][1])] for qi in qsel},
            "wm32k": {str(qi): [wm32k[qi][0], int(wm32k[qi][1])] for qi in qsel},
        }, cache_path)
    E.log("[C3 ret done] n=%d wall=%.2fs ret_sec/q=%.4fs ml_alloc=%.1fMiB bit_exact=%s" % (
        len(qsel), ret_wall, ret_sec_per_q, alloc_ml, bool(bit_rep is not None)), "c3")
    return {
        "wm2k": wm2k,
        "wm32k": wm32k,
        "ret_sec_per_q": float(ret_sec_per_q),
        "bit_exact_report": bit_rep,
        "from_cache": False,
    }


# ------------------------------ 통계·부트스트랩·자원 대비 집계 ------------------------------
def _pair_slice_bootstraps(recs_a, recs_b, qlist, mem_map, n_boot=10000):
    """두 조건 (a - b) 의 전체/비암기/3+4홉/비암기3+4홉/홉별 및 f1/em/sup_rec/active_wm_complete 부트스트랩."""
    q_nm = [q for q in qlist if mem_map.get(q["qid"], 0.0) < 1.0]
    q_34 = [q for q in qlist if q["hop"] in (3, 4)]
    q_nm34 = [q for q in q_nm if q["hop"] in (3, 4)]

    def _metrics_bundle(sub_q):
        return {
            "f1": M2.bootstrap_vs(recs_a, recs_b, sub_q, metric="f1", n_boot=n_boot),
            "em": M2.bootstrap_vs(recs_a, recs_b, sub_q, metric="em", n_boot=n_boot),
            "sup_rec": M2.bootstrap_vs(recs_a, recs_b, sub_q, metric="sup_rec", n_boot=n_boot),
            "active_wm_complete": M2.bootstrap_vs(recs_a, recs_b, sub_q, metric="active_wm_complete", n_boot=n_boot),
        }

    out = {
        "overall": _metrics_bundle(qlist),
        "non_memorized": _metrics_bundle(q_nm) if q_nm else None,
        "hop_3_4": _metrics_bundle(q_34) if q_34 else None,
        "non_memorized_3_4": _metrics_bundle(q_nm34) if q_nm34 else None,
        "by_hop": {},
    }
    for h in (2, 3, 4):
        qh = [q for q in qlist if q["hop"] == h]
        if qh:
            out["by_hop"][str(h)] = _metrics_bundle(qh)
    return out


def _resource_stats(recs):
    peak_toks = [float(r.get("peak_active_prompt_tokens", r["active_prompt_tokens"])) for r in recs]
    peak_kv = [float(r.get("peak_theoretical_kv_mib", r["theoretical_kv_mib"])) for r in recs]
    cum_flops = [float(r.get("cumulative_attn_flops_proxy", r["attn_flops_proxy"])) for r in recs]
    return {
        "n": len(recs),
        "mean_peak_active_prompt_tokens": float(np.mean(peak_toks)),
        "max_peak_active_prompt_tokens": int(np.max(peak_toks)),
        "mean_peak_theoretical_kv_mib": float(np.mean(peak_kv)),
        "max_peak_theoretical_kv_mib": float(np.max(peak_kv)),
        "mean_cumulative_attn_flops_proxy": float(np.mean(cum_flops)),
    }


def _resource_ratio(recs_small, recs_large):
    rs = _resource_stats(recs_small)
    rl = _resource_stats(recs_large)
    kv_ratio = rs["mean_peak_theoretical_kv_mib"] / max(1e-9, rl["mean_peak_theoretical_kv_mib"])
    fl_ratio = rs["mean_cumulative_attn_flops_proxy"] / max(1e-9, rl["mean_cumulative_attn_flops_proxy"])
    return {
        "small": rs,
        "large": rl,
        "peak_kv_ratio": float(kv_ratio),
        "peak_kv_reduction_pct": float((1.0 - kv_ratio) * 100.0),
        "cumulative_flops_ratio": float(fl_ratio),
        "cumulative_flops_reduction_pct": float((1.0 - fl_ratio) * 100.0),
        "cumulative_flops_speedup_x": float(1.0 / max(1e-12, fl_ratio)),
    }


def _n30_latency_summary(c3_recs, n30_qids, peak_alloc=None, peak_res=None):
    by_qid = {r["qid"]: r for r in c3_recs}
    sub = [by_qid[qid] for qid in n30_qids]
    tot = [float(r["total_seconds"]) for r in sub]
    rdr = [float(r["reader_seconds"]) for r in sub]
    ret = [float(r["retrieval_seconds"]) for r in sub]
    ptok = [float(r["active_prompt_tokens"]) for r in sub]
    kv = [float(r["theoretical_kv_mib"]) for r in sub]
    fl = [float(r["attn_flops_proxy"]) for r in sub]
    return {
        "cond": COND_NAME,
        "n": len(sub),
        "bs": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "mean_total_seconds": float(np.mean(tot)),
        "median_total_seconds": float(np.median(tot)),
        "p95_total_seconds": float(np.percentile(tot, 95)),
        "mean_reader_seconds": float(np.mean(rdr)),
        "median_reader_seconds": float(np.median(rdr)),
        "p95_reader_seconds": float(np.percentile(rdr, 95)),
        "mean_retrieval_seconds": float(np.mean(ret)),
        "mean_active_prompt_tokens": float(np.mean(ptok)),
        "mean_theoretical_kv_mib": float(np.mean(kv)),
        "mean_attn_flops_proxy": float(np.mean(fl)),
        "peak_allocated_mib": float(peak_alloc) if peak_alloc is not None else None,
        "peak_reserved_mib": float(peak_res) if peak_res is not None else None,
    }


OPTIONAL_EXP_REF_SPECS = (
    ("P4_stepwise_w2048", ("qa_p4_r4_m2_n600.jsonl", "qa_p4_w2048_n600.jsonl")),
    ("P4a_r2_m2_w2048", ("qa_p4a_r2_m2_n600.jsonl",)),
    ("P4b_r4_nom2_w2048", ("qa_p4b_r4_nom2_n600.jsonl",)),
    ("C0_RBS1500", ("qa_exp3_c0_rbs1500_n600.jsonl",)),
    ("C0_RBS1500_HYB", ("qa_exp3_c0_hyb_n600.jsonl",)),
    ("P3_SINGLE4B", ("qa_exp3_p3_single4b_n600.jsonl",)),
    ("P4_SINGLE4B", ("qa_exp3_p4_single4b_n600.jsonl",)),
    ("P5a_pruned_w2048", ("qa_p5a_pruned_raw_n600.jsonl",)),
    ("P5_triadic_w2048", ("qa_p5_triadic_w2048_n600.jsonl",)),
)
EXP3_MODEL_KEYS = ("C0_RBS1500", "C0_RBS1500_HYB", "P3_SINGLE4B", "P4_SINGLE4B")


def _discover_optional_refs(raw_dir, expected_qids):
    """Exp 2 / Exp 3 원시 JSONL 이 존재하고 600문항 완결 시 자동 로드 (읽기 전용)."""
    exp_set = set(expected_qids)
    found_refs = {}
    found_sha = {}
    for key, fnames in OPTIONAL_EXP_REF_SPECS:
        for fn in fnames:
            cand = os.path.join(raw_dir, fn).replace("\\", "/")
            if not os.path.exists(cand):
                continue
            try:
                recs = E.load_jsonl(cand)
            except Exception:
                continue
            if len(recs) == len(expected_qids) and {r.get("qid") for r in recs} == exp_set:
                found_refs[key] = recs
                found_sha[key] = {"path": cand, "sha256": E.sha256_file(cand)}
                break
    return found_refs, found_sha


def _build_unified_comparison_table(c3_recs, c3_summ, refs, comparisons_n600, resource_ratios, mem_map):
    """C3_W32000 및 로드된 전 조건(S3-P2/P3/Exp2/Exp3) 통합 비교표 생성."""
    c3_res = _resource_stats(c3_recs)
    rows = [{
        "cond": COND_NAME,
        "n": 600,
        "ans_em": c3_summ["overall"]["ans_em"],
        "ans_f1": c3_summ["overall"]["ans_f1"],
        "non_memorized_f1": c3_summ["non_memorized"]["ans_f1"],
        "hop_3_4_f1": c3_summ["by_hop"]["3+4"]["ans_f1"],
        "sup_rec": c3_summ["overall"]["sup_rec"],
        "active_wm_complete": c3_summ["overall"]["active_wm_complete"],
        "mean_peak_theoretical_kv_mib": c3_res["mean_peak_theoretical_kv_mib"],
        "mean_cumulative_flops_M": c3_res["mean_cumulative_attn_flops_proxy"] / 1e6,
        "diff_f1_vs_c3_pp": 0.0,
        "ci95_f1_vs_c3": [0.0, 0.0],
        "peak_kv_ratio_vs_c3": 1.0,
    }]
    for k, rr in refs.items():
        agg = M2.score_and_aggregate(rr, mem_map=mem_map)
        comp = comparisons_n600[k + "_vs_C3_W32000"]["overall"]["f1"]
        rstat = resource_ratios[k + "_vs_C3_W32000"]
        rows.append({
            "cond": k,
            "n": len(rr),
            "ans_em": agg["overall"]["ans_em"],
            "ans_f1": agg["overall"]["ans_f1"],
            "non_memorized_f1": agg["non_memorized"]["ans_f1"],
            "hop_3_4_f1": agg["by_hop"]["3+4"]["ans_f1"],
            "sup_rec": agg["overall"]["sup_rec"],
            "active_wm_complete": agg["overall"]["active_wm_complete"],
            "mean_peak_theoretical_kv_mib": rstat["small"]["mean_peak_theoretical_kv_mib"],
            "mean_cumulative_flops_M": rstat["small"]["mean_cumulative_attn_flops_proxy"] / 1e6,
            "diff_f1_vs_c3_pp": comp["diff_pp"],
            "ci95_f1_vs_c3": comp["ci95"],
            "peak_kv_ratio_vs_c3": rstat["peak_kv_ratio"],
        })
    return rows


def aggregate_and_save_c3(ctx, c3_recs, ret_cache_path, qa_path,
                          peak_alloc_max=None, peak_res_max=None, wall_seconds=None, n_boot=10000):
    """C3_W32000 전체 집계 + N_30 지연 + 53성분 부트스트랩 + N_120 분리 대조 -> summary & done 봉인."""
    qs = list(ctx.qs)
    expected_qids = [q["qid"] for q in qs]
    assert len(c3_recs) == 600 and [r["qid"] for r in c3_recs] == expected_qids

    mem_map = M2.load_s2_non_memorized_map()
    assert mem_map is not None and len(mem_map) == 600, "S2 closed_book 비암기 맵 누락"

    c3_summ = M2.score_and_aggregate(
        c3_recs, mem_map=mem_map, peak_alloc_mib=peak_alloc_max, peak_res_mib=peak_res_max,
        extra={"cond": COND_NAME, "budget": WM_BUDGET_32K, "scale": "1m", "max_new_tokens": MAX_NEW_TOKENS},
    )

    n30_idx = ctx.stratified_n30()
    n30_qids = [qs[i]["qid"] for i in n30_idx]
    n30_lat = _n30_latency_summary(c3_recs, n30_qids, peak_alloc=peak_alloc_max, peak_res=peak_res_max)
    lat_path = E.FINAL_DIR + "/LATENCY_C3_BS1_N30.json"
    E.jdump(n30_lat, lat_path)

    # 봉인 참조 조건 로드 (읽기 전용)
    ref_specs = {
        "C0_W2048": E.P2_WORK + "/raw/qa_minilm_16k_w2048_n600.jsonl",
        "C1_SameWM": E.P3_WORK + "/raw/qa_c1_samewm_w2048_n600.jsonl",
        "C2_W4096": E.P3_WORK + "/raw/qa_c2_w4096_n600.jsonl",
        "P3_reret_w2048": E.P3_WORK + "/raw/qa_p3_reret_w2048_n600.jsonl",
    }
    refs = {}
    ref_sha = {}
    for k, rp in ref_specs.items():
        assert os.path.exists(rp), "참조 JSONL 누락: " + rp
        rr = E.load_jsonl(rp)
        assert len(rr) == 600 and {r["qid"] for r in rr} == set(expected_qids), "%s 600문항 불일치" % k
        refs[k] = rr
        ref_sha[k] = {"path": rp, "sha256": E.sha256_file(rp)}

    # Exp 2 (P4/P4a/P4b) 및 Exp 3 (C0_RBS1500 / C0_RBS1500_HYB / P3_SINGLE4B / P4_SINGLE4B) 자동 포함
    opt_refs, opt_sha = _discover_optional_refs(E.RAW_DIR, expected_qids)
    refs.update(opt_refs)
    ref_sha.update(opt_sha)
    p4_included = "P4_stepwise_w2048" in opt_refs
    exp3_included = [k for k in EXP3_MODEL_KEYS if k in opt_refs]

    # 53성분 10,000회 군집 부트스트랩 (각 기준선 및 Exp 2/3 모델 - C3_W32000)
    comparisons_n600 = {}
    for k, rr in refs.items():
        comparisons_n600[k + "_vs_C3_W32000"] = _pair_slice_bootstraps(rr, c3_recs, qs, mem_map, n_boot=n_boot)
    # 역U자(C3 - C0) 직관적 부호 병행
    comparisons_n600["C3_W32000_vs_C0_W2048"] = _pair_slice_bootstraps(c3_recs, refs["C0_W2048"], qs, mem_map, n_boot=n_boot)

    # N_120 부분집합 대조: 4.2K-MiniLM (P1a W=32000) vs 16K-MiniLM (C3_W32000) 및 P3/C0 대조
    n120_idx = ctx.stratified_n120()
    q120 = [qs[i] for i in n120_idx]
    q120_set = {q["qid"] for q in q120}
    c3_n120 = [r for r in c3_recs if r["qid"] in q120_set]
    p3_n120 = [r for r in refs["P3_reret_w2048"] if r["qid"] in q120_set]
    c0_n120 = [r for r in refs["C0_W2048"] if r["qid"] in q120_set]

    p1a_32k_path = E.S3P1_WORK + "/raw/p1a_w32000_n120.jsonl"
    assert os.path.exists(p1a_32k_path), "P1a W=32000 N_120 누락: " + p1a_32k_path
    p1a_32k_recs = E.load_jsonl(p1a_32k_path)
    assert len(p1a_32k_recs) == 120 and {r["qid"] for r in p1a_32k_recs} == q120_set
    ref_sha["P1a_W32000_n120"] = {"path": p1a_32k_path, "sha256": E.sha256_file(p1a_32k_path)}

    n120_decomp = {
        "c3_w32000_n120": M2.score_and_aggregate(c3_n120, mem_map=mem_map, extra={"cond": COND_NAME + "_n120"}),
        "p1a_w32000_n120": M2.score_and_aggregate(p1a_32k_recs, mem_map=mem_map, extra={"cond": "P1a_W32000_n120"}),
        "C3_W32000_vs_P1a_W32000_n120": _pair_slice_bootstraps(c3_n120, p1a_32k_recs, q120, mem_map, n_boot=n_boot),
        "P3_vs_C3_W32000_n120": _pair_slice_bootstraps(p3_n120, c3_n120, q120, mem_map, n_boot=n_boot),
        "C0_vs_C3_W32000_n120": _pair_slice_bootstraps(c0_n120, c3_n120, q120, mem_map, n_boot=n_boot),
    }

    # 자원 대비 비율 (로드된 모든 모델 vs C3_W32000)
    resource_ratios = {k + "_vs_C3_W32000": _resource_ratio(rr, c3_recs) for k, rr in refs.items()}
    # 기존 별칭 호환 키 유지
    resource_ratios["P3_vs_C3_W32000"] = resource_ratios["P3_reret_w2048_vs_C3_W32000"]
    resource_ratios["C0_vs_C3_W32000"] = resource_ratios["C0_W2048_vs_C3_W32000"]
    resource_ratios["C2_vs_C3_W32000"] = resource_ratios["C2_W4096_vs_C3_W32000"]
    if p4_included:
        resource_ratios["P4_vs_C3_W32000"] = resource_ratios["P4_stepwise_w2048_vs_C3_W32000"]

    unified_table = _build_unified_comparison_table(
        c3_recs, c3_summ, refs, comparisons_n600, resource_ratios, mem_map
    )

    p3_vs_c3 = comparisons_n600["P3_reret_w2048_vs_C3_W32000"]
    c3_vs_c0 = comparisons_n600["C3_W32000_vs_C0_W2048"]

    def _opt_sup(key, sl="overall"):
        ck = key + "_vs_C3_W32000"
        return bool(comparisons_n600[ck][sl]["f1"]["superior"]) if ck in comparisons_n600 else None

    decision_flags = {
        "H4_1a_p3_vs_c3_all_f1_superior": bool(p3_vs_c3["overall"]["f1"]["superior"]),
        "H4_1a_p3_vs_c3_nm_f1_superior": bool(p3_vs_c3["non_memorized"]["f1"]["superior"]),
        "H4_1a_p3_peak_kv_ratio_lt_0_08": bool(resource_ratios["P3_vs_C3_W32000"]["peak_kv_ratio"] < 0.08),
        "H4_1b_p4_included": bool(p4_included),
        "H4_1b_p4_vs_c3_all_f1_superior": _opt_sup("P4_stepwise_w2048", "overall"),
        "H4_1b_p4_vs_c3_nm_f1_superior": _opt_sup("P4_stepwise_w2048", "non_memorized"),
        "H4_1c_c3_minus_c0_all_f1_lt_0": bool(c3_vs_c0["overall"]["f1"]["diff_pp"] < 0.0),
        "H4_1c_c3_minus_c0_all_f1_inferior": bool(c3_vs_c0["overall"]["f1"]["inferior"]),
        "H4_1c_c3_awm_comp_gt_c0": bool(c3_vs_c0["overall"]["active_wm_complete"]["diff_pp"] > 0.0),
        "H4_3c_exp3_included": exp3_included,
        "H4_3c_c0_rbs1500_hyb_vs_c3_all_f1_superior": _opt_sup("C0_RBS1500_HYB", "overall"),
        "H4_3c_p3_single4b_vs_c3_all_f1_superior": _opt_sup("P3_SINGLE4B", "overall"),
        "H4_3c_p3_single4b_vs_c3_nm_f1_superior": _opt_sup("P3_SINGLE4B", "non_memorized"),
        "H4_3c_p4_single4b_vs_c3_all_f1_superior": _opt_sup("P4_SINGLE4B", "overall"),
        "H4_3c_p4_single4b_vs_c3_nm_f1_superior": _opt_sup("P4_SINGLE4B", "non_memorized"),
    }

    output_sha = {
        "qa_c3_w32000_n600.jsonl": E.sha256_file(qa_path),
        "LATENCY_C3_BS1_N30.json": E.sha256_file(lat_path),
    }
    if ret_cache_path and os.path.exists(ret_cache_path):
        output_sha["ret_hold_c3_minilm32k.json"] = E.sha256_file(ret_cache_path)

    summary = {
        "spec": "SPRINT3_P4_SPEC.ko.md §1.1 실험 1 (C3_W32000 16K-MiniLM 1M 32K-RAG n=600)",
        "seed": E.SEED,
        "n_boot": int(n_boot),
        "n_total": 600,
        "c3_w32000_n600": c3_summ,
        "n30_latency_bs1": n30_lat,
        "unified_comparison_table": unified_table,
        "comparisons_n600": comparisons_n600,
        "n120_decomposition": n120_decomp,
        "resource_ratios": resource_ratios,
        "decision_flags": decision_flags,
        "p4_auto_included": bool(p4_included),
        "exp3_models_included": exp3_included,
        "optional_models_included": list(opt_refs.keys()),
        "peak_allocated_mib": float(peak_alloc_max) if peak_alloc_max is not None else None,
        "peak_reserved_mib": float(peak_res_max) if peak_res_max is not None else None,
        "wall_seconds": float(wall_seconds) if wall_seconds is not None else None,
        "reference_inputs": ref_sha,
        "output_files_sha256": output_sha,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    sum_path = E.FINAL_DIR + "/exp1_c3_w32000_summary.json"
    E.jdump(summary, sum_path)
    done_path = E.FINAL_DIR + "/exp1_c3_done.json"
    E.jdump({
        "done": True,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "p4_auto_included": bool(p4_included),
        "exp3_models_included": exp3_included,
        "optional_models_included": list(opt_refs.keys()),
        "summary_sha256": E.sha256_file(sum_path),
        "qa_sha256": output_sha["qa_c3_w32000_n600.jsonl"],
        "ret_sha256": output_sha.get("ret_hold_c3_minilm32k.json"),
        "latency_sha256": output_sha["LATENCY_C3_BS1_N30.json"],
    }, done_path)

    ov = c3_summ["overall"]
    p3d = p3_vs_c3["overall"]["f1"]
    p3nm = p3_vs_c3["non_memorized"]["f1"]
    c0d = comparisons_n600["C0_W2048_vs_C3_W32000"]["overall"]["f1"]
    E.log(
        "=== C3_W32000 집계 완료: EM=%.2f%% F1=%.2f%% NM_F1=%.2f%% SupRec=%.2f%% AWM-Comp=%.2f%% json=%.2f%% | "
        "P3-C3 %+.2f%%p CI[%.2f,%.2f] (NM %+.2f%%p [%.2f,%.2f]) | C0-C3 %+.2f%%p [%.2f,%.2f] | opt=%s ===" % (
            ov["ans_em"], ov["ans_f1"], c3_summ["non_memorized"]["ans_f1"], ov["sup_rec"],
            ov["active_wm_complete"], ov["json_ok"],
            p3d["diff_pp"], p3d["ci95"][0], p3d["ci95"][1],
            p3nm["diff_pp"], p3nm["ci95"][0], p3nm["ci95"][1],
            c0d["diff_pp"], c0d["ci95"][0], c0d["ci95"][1], list(opt_refs.keys()),
        ),
        "c3",
    )
    return summary


# ------------------------------ --smoke (probe_dev 첫 2문항) ------------------------------
def run_smoke():
    E.log("=== --smoke 시작 (probe_dev 첫 2문항 W=32000 1m, allow_holdout=False) ===", "c3")
    ctx = D2.load_eval_ctx("probe", allow_holdout=False)
    smoke_idx = [0, 1]

    ret_info = compute_c3_minilm_1m_retrieval(ctx, smoke_idx, cache_path=None, verify_holdout_refs=False)
    wm32k = ret_info["wm32k"]
    ret_sec = ret_info["ret_sec_per_q"]

    reader = BareQwenReader(device="cuda")
    _reset_vram()
    items = []
    try:
        for qi in smoke_idx:
            q = ctx.qs[qi]
            pool_idxs, pas_toks = wm32k[qi]
            assert pas_toks <= WM_BUDGET_32K, "pas_toks 초과: %d" % pas_toks
            blocks, pid2pool = M2.blocks_from_pool(ctx.paras, pool_idxs)
            pr, pf = M2.build_final_prompt(q["question"], blocks)
            out_txt, ptok, dt = reader.generate_one(pr, max_new_tokens=MAX_NEW_TOKENS)
            ans_l, parsed_l = M2.extract_lenient_a(pf, out_txt)
            ans_s, cites, _facts, parsed_s = M2.parse_final_output(pf, out_txt)
            rec = M2.score_qa_record(
                q, ans_l, ans_s, cites, pid2pool, pool_idxs, parsed_s or parsed_l,
                ptok, dt, WM_BUDGET_32K, pas_toks, ret_sec, COND_NAME,
            )
            items.append({
                "qid": q["qid"],
                "hop": int(q["hop"]),
                "n_passages": len(pool_idxs),
                "passage_tokens": int(pas_toks),
                "prompt_tokens": int(ptok),
                "theoretical_kv_mib": float(rec["theoretical_kv_mib"]),
                "reader_seconds": float(dt),
                "json_ok": bool(rec["json_ok"]),
                "strict_eq_lenient": bool(ans_s == ans_l),
                "em": float(rec["em"]),
                "f1": float(rec["f1"]),
                "awm_complete": float(rec["active_wm_complete"]),
            })
            E.log("[smoke] qid=%s hop=%d n_p=%d pas_tok=%d ptok=%d dt=%.2fs json=%s f1=%.2f" % (
                q["qid"], q["hop"], len(pool_idxs), pas_toks, ptok, dt, rec["json_ok"], rec["f1"]), "c3")
            _cleanup_vram()

        alloc, res = _read_vram()
        assert alloc < SMOKE_VRAM_LIMIT_MIB, "peak_allocated_mib 초과: %.1f >= %.1f" % (alloc, SMOKE_VRAM_LIMIT_MIB)
    finally:
        reader.close()
        _cleanup_vram()

    after_mib = E.gpu_memory_used_mib()
    out = {
        "status": "SMOKE_OK",
        "items": items,
        "peak_allocated_mib": float(alloc),
        "peak_reserved_mib": float(res),
        "threshold_mib": SMOKE_VRAM_LIMIT_MIB,
        "after_nvidia_smi_mib": int(after_mib),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    E.jdump(out, E.FINAL_DIR + "/smoke_c3_32k.json")
    E.log("SMOKE_OK (peak_alloc=%.1f MiB, peak_res=%.1f MiB, after_smi=%d MiB)" % (alloc, res, after_mib), "c3")
    print("SMOKE_OK", flush=True)


# ------------------------------ --run (holdout_eval n=600 본 실행) ------------------------------
def run_c3_full():
    t_all = time.time()
    E.log("=== --run 시작 (holdout_eval n=600 C3_W32000 16K-MiniLM 1M 32K-RAG) ===", "c3")
    ctx = D2.load_eval_ctx("hold", allow_holdout=True)
    qs = ctx.qs
    qsel = list(range(len(qs)))
    expected_qids = [q["qid"] for q in qs]
    assert len(qs) == 600

    # 1) MiniLM-MDR-16K 1M 회수 (wm32k 캐시 + wm2k 600/600 비트 일치 단언 + 즉시 VRAM 해제)
    ret_cache_path = E.RAW_DIR + "/ret_hold_c3_minilm32k.json"
    ret_info = compute_c3_minilm_1m_retrieval(
        ctx, qsel, cache_path=ret_cache_path, verify_holdout_refs=True
    )
    wm32k = ret_info["wm32k"]
    ret_sec_per_q = ret_info["ret_sec_per_q"]

    # 2) 20청크 x 30문항 bs=1 WDDM 안전 생성 & 증분 이어달리기
    qa_path = E.RAW_DIR + "/qa_c3_w32000_n600.jsonl"
    done_by_qid = load_resume_map(qa_path, expected_qids)
    if done_by_qid:
        E.log("[resume] 기존 qa_c3_w32000_n600.jsonl 에서 %d/600건 복원" % len(done_by_qid), "c3")

    todo_idx = [qi for qi in qsel if qs[qi]["qid"] not in done_by_qid]
    peak_alloc_max = 0.0
    peak_res_max = 0.0

    if todo_idx:
        reader = BareQwenReader(device="cuda")
        try:
            n_chunks = (len(todo_idx) + CHUNK_SIZE - 1) // CHUNK_SIZE
            for ci in range(n_chunks):
                chunk = todo_idx[ci * CHUNK_SIZE:(ci + 1) * CHUNK_SIZE]
                _reset_vram()
                t_c = time.time()
                chunk_recs = []
                for qi in chunk:
                    q = qs[qi]
                    pool_idxs, pas_toks = wm32k[qi]
                    blocks, pid2pool = M2.blocks_from_pool(ctx.paras, pool_idxs)
                    pr, pf = M2.build_final_prompt(q["question"], blocks)
                    out_txt, ptok, dt = reader.generate_one(pr, max_new_tokens=MAX_NEW_TOKENS)
                    ans_l, parsed_l = M2.extract_lenient_a(pf, out_txt)
                    ans_s, cites, _facts, parsed_s = M2.parse_final_output(pf, out_txt)
                    rec = M2.score_qa_record(
                        q, ans_l, ans_s, cites, pid2pool, pool_idxs, parsed_s or parsed_l,
                        ptok, dt, WM_BUDGET_32K, pas_toks, ret_sec_per_q, COND_NAME,
                    )
                    chunk_recs.append(rec)
                    done_by_qid[q["qid"]] = rec

                alloc, res = _read_vram()
                peak_alloc_max = max(peak_alloc_max, alloc)
                peak_res_max = max(peak_res_max, res)

                append_jsonl_chunk(chunk_recs, qa_path)
                _cleanup_vram()

                E.log(
                    "[chunk %d/%d] 완료=%d/600 (+%d건 %.1fs) chunk_f1=%.2f%% json=%.1f%% alloc=%.1fMiB res=%.1fMiB" % (
                        ci + 1, n_chunks, len(done_by_qid), len(chunk_recs), time.time() - t_c,
                        float(np.mean([r["f1"] for r in chunk_recs])) * 100.0,
                        float(np.mean([r["json_ok"] for r in chunk_recs])) * 100.0,
                        alloc, res,
                    ),
                    "c3",
                )
        finally:
            reader.close()
            _cleanup_vram()

    # 600문항 표준 순서로 정규화 저장 (중복 제거)
    ordered_recs = [done_by_qid[qid] for qid in expected_qids]
    assert len(ordered_recs) == 600
    E.write_jsonl(ordered_recs, qa_path)

    return aggregate_and_save_c3(
        ctx, ordered_recs, ret_cache_path, qa_path,
        peak_alloc_max=peak_alloc_max or None,
        peak_res_max=peak_res_max or None,
        wall_seconds=time.time() - t_all,
        n_boot=10000,
    )


def run_reagg_only():
    E.log("=== --reagg-only 시작 (GPU 미사용 재집계) ===", "c3")
    ctx = D2.load_eval_ctx("hold", allow_holdout=True)
    qa_path = E.RAW_DIR + "/qa_c3_w32000_n600.jsonl"
    ret_cache_path = E.RAW_DIR + "/ret_hold_c3_minilm32k.json"
    assert os.path.exists(qa_path), "기존 qa_c3_w32000_n600.jsonl 없음: " + qa_path
    recs = E.load_jsonl(qa_path)
    expected_qids = [q["qid"] for q in ctx.qs]
    by_qid = {r["qid"]: r for r in recs}
    ordered = [by_qid[qid] for qid in expected_qids]

    prev_alloc, prev_res, prev_wall = None, None, None
    sum_path = E.FINAL_DIR + "/exp1_c3_w32000_summary.json"
    if os.path.exists(sum_path):
        prev = E.jload(sum_path)
        prev_alloc = prev.get("peak_allocated_mib")
        prev_res = prev.get("peak_reserved_mib")
        prev_wall = prev.get("wall_seconds")

    return aggregate_and_save_c3(
        ctx, ordered, ret_cache_path, qa_path,
        peak_alloc_max=prev_alloc, peak_res_max=prev_res, wall_seconds=prev_wall, n_boot=10000,
    )


# ------------------------------ --cpu-check (GPU 미사용 전수 단위 검증) ------------------------------
def run_cpu_check():
    fails = []

    def chk(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:220] if detail != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    chk("expandable_segments 미설정", "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
    chk("env_setup WORK_D == stepwise_reduce_s3_p4", E.WORK_D.endswith("/stepwise_reduce_s3_p4"), E.WORK_D)

    # 1) probe_dev 패킹 & 프롬프트 빌드 검증 (holdout 미열람)
    pctx = D2.load_eval_ctx("probe", allow_holdout=False)
    rng = np.random.RandomState(E.SEED)
    syn_q0 = rng.randn(pctx.N).astype(np.float32)
    syn_chains = [((0, 1, 2, 3), -1.0), ((0, 4, 5, 6), -1.5)]
    p_idxs, p_toks = D2.pack_unified_wm(pctx, 0, syn_chains, syn_q0, WM_BUDGET_32K, scale="1m")
    chk("pack_unified_wm(32000, 1m) 예산·중복·충전 정상",
        len(p_idxs) == len(set(p_idxs)) and 30000 <= p_toks <= WM_BUDGET_32K,
        "n_p=%d pas_tok=%d" % (len(p_idxs), p_toks))

    blocks, pid2pool = M2.blocks_from_pool(pctx.paras, p_idxs)
    pr, pf = M2.build_final_prompt(pctx.qs[0]["question"], blocks)
    tok = E.get_tokenizer()
    ptok = E.token_len(tok, pr)
    chk("32K 프롬프트 빌드 토큰 수 정상 (30K~34K)", 30000 <= ptok <= 34000, "ptok=%d" % ptok)

    # 2) holdout 600 청크(20x30) · N_120 · N_30 분할 검증 (메타데이터만 대조, 원문 미출력)
    hctx = D2.load_eval_ctx("hold", allow_holdout=True)
    expected_qids = [q["qid"] for q in hctx.qs]
    chunks = [list(range(i, min(i + CHUNK_SIZE, len(hctx.qs)))) for i in range(0, len(hctx.qs), CHUNK_SIZE)]
    chk("holdout 600 청크 분할: 20청크 x 30문항",
        len(hctx.qs) == 600 and len(chunks) == 20 and all(len(c) == 30 for c in chunks))
    n120 = hctx.stratified_n120()
    n30 = hctx.stratified_n30()
    chk("N_30(30) subset N_120(120) subset holdout(600)",
        len(n120) == 120 and len(n30) == 30 and set(n30) <= set(n120))

    # 3) P2 vs P3 봉인 wm2k 600/600 비트 완전 일치 검증
    p2_ret = E.jload(E.P2_WORK + "/raw/ret_hold_minilm_16k.json")
    wm2k_p2 = {int(k): ([int(x) for x in v[0]], int(v[1])) for k, v in p2_ret["wm2k"].items()}
    try:
        verify_wm2k_bit_exact(wm2k_p2, expected_qids)
        chk("P2 vs P3 봉인 wm2k 600/600 비트 완전 일치", True)
    except Exception as ex:
        chk("P2 vs P3 봉인 wm2k 600/600 비트 완전 일치", False, ex)

    # 4) 봉인 참조 파일(C0/C1/C2/P3/P1a_32K/closed_book) 존재 및 행수·qid 일치 확인
    ref_checks = [
        ("C0_W2048", E.P2_WORK + "/raw/qa_minilm_16k_w2048_n600.jsonl", 600),
        ("C1_SameWM", E.P3_WORK + "/raw/qa_c1_samewm_w2048_n600.jsonl", 600),
        ("C2_W4096", E.P3_WORK + "/raw/qa_c2_w4096_n600.jsonl", 600),
        ("P3_reret_w2048", E.P3_WORK + "/raw/qa_p3_reret_w2048_n600.jsonl", 600),
        ("closed_book", E.S2_WORK + "/final/raw/closed_book_none.jsonl", 600),
        ("P1a_W32000_n120", E.S3P1_WORK + "/raw/p1a_w32000_n120.jsonl", 120),
    ]
    loaded_refs = {}
    for name, rp, exp_n in ref_checks:
        ok = os.path.exists(rp)
        rr = E.load_jsonl(rp) if ok else []
        ok = ok and len(rr) == exp_n
        if exp_n == 600:
            ok = ok and ({r["qid"] for r in rr} == set(expected_qids))
        else:
            ok = ok and ({r["qid"] for r in rr} == {hctx.qs[i]["qid"] for i in n120})
        chk("참조 JSONL 무결성(%s==%d)" % (name, exp_n), ok)
        loaded_refs[name] = rr

    # 5) 증분 이어달리기(resume) 중복 제거·정규 순서 단위 테스트 (임시 디렉터리)
    with tempfile.TemporaryDirectory() as td:
        tmp_p = os.path.join(td, "resume_test.jsonl")
        c0_sample = loaded_refs["C0_W2048"][:5]
        append_jsonl_chunk(c0_sample[:3], tmp_p)
        # 중복 qid 덮어쓰기 시뮬레이션
        dup = dict(c0_sample[1])
        dup["f1"] = 0.999
        append_jsonl_chunk([dup, c0_sample[3]], tmp_p)
        rmap = load_resume_map(tmp_p, [r["qid"] for r in c0_sample])
        todo = [r["qid"] for r in c0_sample if r["qid"] not in rmap]
        chk("증분 이어달리기 복원·중복 최신 우선·잔여 산출",
            len(rmap) == 4 and abs(rmap[c0_sample[1]["qid"]]["f1"] - 0.999) < 1e-9 and todo == [c0_sample[4]["qid"]])

    # 6) 부트스트랩·자원비율·N_30 지연 파이프라인 드라이런 (C2 vs C0 기준, n_boot=200)
    mem_map = {r["qid"]: float(r["em"]) for r in loaded_refs["closed_book"]}
    bs_test = _pair_slice_bootstraps(loaded_refs["P3_reret_w2048"], loaded_refs["C0_W2048"], hctx.qs, mem_map, n_boot=200)
    rr_test = _resource_ratio(loaded_refs["P3_reret_w2048"], loaded_refs["C2_W4096"])
    n30_test = _n30_latency_summary(loaded_refs["C2_W4096"], [hctx.qs[i]["qid"] for i in n30])
    chk("부트스트랩·자원비율·N_30 지연 집계 파이프라인 정상",
        bs_test["overall"]["f1"]["clusters"] == 53
        and bs_test["non_memorized"]["f1"]["n"] == 539
        and bs_test["hop_3_4"]["f1"]["n"] == 400
        and 0.50 < rr_test["peak_kv_ratio"] < 0.60
        and n30_test["n"] == 30,
        "P3-C0=%.2f%%p kv_ratio=%.4f" % (bs_test["overall"]["f1"]["diff_pp"], rr_test["peak_kv_ratio"]))

    # 7) P2 잠금 MiniLM 체크포인트 파일 존재 확인
    locked_p2 = E.jload(E.P2_WORK + "/tune/locked_p2_config.json")
    ml_ckpt = str(locked_p2["minilm_16k"]["ckpt"])
    chk("P2 잠금 MiniLM-MDR-16K 체크포인트 존재", os.path.exists(ml_ckpt), os.path.basename(ml_ckpt))

    # 8) Exp 2(P4) + Exp 3 4종 자동 탐지 & 통합 비교표/자원비율/부트스트랩 드라이런 (임시 디렉터리)
    with tempfile.TemporaryDirectory() as td:
        for fn in (
            "qa_p4_r4_m2_n600.jsonl",
            "qa_exp3_c0_rbs1500_n600.jsonl",
            "qa_exp3_c0_hyb_n600.jsonl",
            "qa_exp3_p3_single4b_n600.jsonl",
            "qa_exp3_p4_single4b_n600.jsonl",
        ):
            E.write_jsonl(loaded_refs["P3_reret_w2048"], os.path.join(td, fn))
        # 미완결 JSONL(300행) 은 자동 제외되어야 함
        E.write_jsonl(loaded_refs["C0_W2048"][:300], os.path.join(td, "qa_p4a_r2_m2_n600.jsonl"))
        opt_r, opt_s = _discover_optional_refs(td, expected_qids)
        exp_keys = {"P4_stepwise_w2048", "C0_RBS1500", "C0_RBS1500_HYB", "P3_SINGLE4B", "P4_SINGLE4B"}
        chk("Exp 2/Exp 3 완결 5종 자동 탐지 & 미완결 제외",
            set(opt_r.keys()) == exp_keys and set(opt_s.keys()) == exp_keys,
            "detected=%s" % sorted(opt_r.keys()))

        sim_c3 = loaded_refs["C2_W4096"]
        sim_c3_summ = M2.score_and_aggregate(sim_c3, mem_map=mem_map)
        sim_comps = {k + "_vs_C3_W32000": _pair_slice_bootstraps(rr, sim_c3, hctx.qs, mem_map, n_boot=50)
                     for k, rr in opt_r.items()}
        sim_rr = {k + "_vs_C3_W32000": _resource_ratio(rr, sim_c3) for k, rr in opt_r.items()}
        utbl = _build_unified_comparison_table(sim_c3, sim_c3_summ, opt_r, sim_comps, sim_rr, mem_map)
        chk("통합 비교표(C3 + Exp2/3) 생성·자원비율 정합",
            len(utbl) == 6 and utbl[0]["cond"] == COND_NAME and all(r["n"] == 600 for r in utbl),
            "rows=%d" % len(utbl))

    print("=== C3 CPU 검증 실패 %d건 %s ===" % (len(fails), fails), flush=True)
    sys.exit(1 if fails else 0)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu-check", action="store_true")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--reagg-only", action="store_true")
    args = ap.parse_args()

    if args.cpu_check:
        run_cpu_check()
    elif args.smoke:
        run_smoke()
    elif args.run:
        run_c3_full()
    elif args.reagg_only:
        run_reagg_only()


if __name__ == "__main__":
    main()
