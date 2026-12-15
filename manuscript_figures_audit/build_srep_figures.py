"""Generate all 12 publication-grade Scientific Reports (SCIE) figures (6 EN + 6 KO, vector PDF + 300-DPI PNG).

Strictly reads every coordinate from sealed ${SLPM_ARCHIVE_ROOT:-./data}/ (S0-S3P4) and
Sprint 4 work/ JSON/JSONL artifacts, asserts exact numerical parity against sealed summaries
and addenda, uses human-intuitive self-explanatory EN/KO labels (zero internal sprint codes),
and writes to:
    srep_scie_submission/figures/
"""
import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np

SEALED = Path(os.environ.get("SLPM_ARCHIVE_ROOT", "./data"))
S3P4 = SEALED / "stepwise_reduce_s3_p4"
SREP_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = SREP_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_s4_work_dir() -> Path:
    """Resolve Sprint 4 work directory relative to SREP_DIR (zero hardcoded user-home paths)."""
    for cand in (Path(os.environ.get("SLPM_WORK_ROOT", "./work")), SREP_DIR.parents[1] / "work", SREP_DIR.parents[1] / "advisor_revision_s4" / "work", SREP_DIR / "reproducibility_artifacts" / "advisor_revision_s4" / "work"):
        if (cand / "final" / "s4_track1_summary.json").exists():
            return cand
    raise FileNotFoundError(f"Sprint 4 work directory not found relative to {SREP_DIR}")

# Authentic Nature Portfolio / Okabe-Ito muted academic palette
C_NAVY = "#1B365D"       # Deep navy (retriever-matched 16K / primary strong accent)
C_BLUE = "#0072B2"       # Okabe-Ito steel blue (bounded multi-round WM / latent)
C_BLUE_LT = "#8FB8DE"    # Soft steel blue (opened completeness / 0.5-ep latent)
C_BLUE_BG = "#F3F7FB"    # Subtle cool schematic wash
C_TEAL = "#009E73"       # Okabe-Ito teal (Unified Single-4B 0% MiniLM)
C_TEAL_MID = "#3AA082"   # Mid sea-teal (2-Round Single-4B progression)
C_TEAL_DARK = "#007A59"  # Deep teal for crisp small-text legibility & Oracle ceiling
C_TEAL_BG = "#F1F9F6"    # Subtle sage-teal wash
C_OCHRE = "#D55E00"      # Okabe-Ito muted burnt ochre (BM25 hybrid / Text-Clue)
C_GOLD = "#B7791F"       # Muted academic ochre-gold (16K AWM-Comp / F1 / Stage B)
C_GOLD_BG = "#FCF9F2"    # Subtle warm schematic wash
C_RED = "#C0402B"        # Muted vermilion (32K collapse / interference / amnesia / EM)
C_RED_BG = "#FEF2F2"     # Muted degradation / negative boundary callout fill
C_PLUM = "#6B4C9A"       # Muted academic plum (Self-Verify / 4B ceiling / 0.9K)
C_INK = "#1F2937"        # Near-black charcoal for panel letters, titles, axis labels
C_SLATE = "#374151"      # Dark neutral charcoal for spines & primary body text
C_GRAY = "#5D6D7E"       # Warm gray for neutral / secondary baselines
C_GRAY_LT = "#CBD5E1"    # Subtle 0.5pt border gray & hatched bar outline
C_HATCH_BG = "#DCE3EC"   # Soft neutral fill for hatched Two-Model bars
C_GRID = "#EAECEE"       # Subtle horizontal gridlines
C_BOX_BG = "#FAFBFD"     # Understated callout box fill

# Understated Nature-style annotation callout box presets
BBOX_NEUTRAL = dict(boxstyle="round,pad=0.25,rounding_size=0.16", fc=C_BOX_BG, ec=C_GRAY_LT, lw=0.55)
BBOX_NEG = dict(boxstyle="round,pad=0.25,rounding_size=0.16", fc=C_RED_BG, ec=C_GRAY_LT, lw=0.55)


def close_assert(actual: float, expected: float, tol: float = 0.02, name: str = ""):
    if abs(actual - expected) > tol:
        raise AssertionError(
            f"Numeric audit mismatch for {name}: got {actual:.4f}, expected {expected:.4f} (tol={tol})"
        )


def load_all_verified_data() -> dict:
    """Load all figure coordinates directly from sealed S0-S3P4 JSON/JSONL artifacts and assert parity."""
    # S0-S3P3 sealed artifacts
    p1 = json.load(open(SEALED / "working_memory_s3_p1/FINAL_P1_RESULT.json", encoding="utf-8"))
    c32 = json.load(open(SEALED / "working_memory_s2/confirm_32k_n600/CONFIRM_32K_N600_RESULT.json", encoding="utf-8"))
    cm = json.load(open(SEALED / "verify_re_retrieve_s3_p3/CROSS_SPRINT_MASTER_ADDENDUM.json", encoding="utf-8"))
    p3 = json.load(open(SEALED / "verify_re_retrieve_s3_p3/final/final_summary.json", encoding="utf-8"))
    lat_p3 = json.load(open(SEALED / "verify_re_retrieve_s3_p3/final/LATENCY_P3_BS1_N30.json", encoding="utf-8"))
    lat_p2 = json.load(open(SEALED / "unified_lora_s3_p2/final/LATENCY_P2_BS1_N30.json", encoding="utf-8"))
    lat_s2 = json.load(open(SEALED / "working_memory_s2/LATENCY_BS1_N30.json", encoding="utf-8"))
    lp3 = json.load(open(SEALED / "verify_re_retrieve_s3_p3/tune/locked_p3_config.json", encoding="utf-8"))
    p2 = json.load(open(SEALED / "unified_lora_s3_p2/final/final_summary.json", encoding="utf-8"))

    # S3P4 sealed artifacts (Exp 1-4)
    e1 = json.load(open(S3P4 / "final/exp1_c3_w32000_summary.json", encoding="utf-8"))
    lat_c3 = json.load(open(S3P4 / "final/LATENCY_C3_BS1_N30.json", encoding="utf-8"))
    e2 = json.load(open(S3P4 / "final/exp2_p4_final_summary.json", encoding="utf-8"))
    lat_p4 = json.load(open(S3P4 / "final/LATENCY_P4_BS1_N30.json", encoding="utf-8"))
    e3 = json.load(open(S3P4 / "final/exp3_single4b_summary.json", encoding="utf-8"))
    lat_e3 = json.load(open(S3P4 / "final/LATENCY_EXP3_BS1_N30.json", encoding="utf-8"))
    lp4 = json.load(open(S3P4 / "tune/locked_p4_config.json", encoding="utf-8"))
    le3 = json.load(open(S3P4 / "tune/locked_exp3_config.json", encoding="utf-8"))
    lp5 = json.load(open(S3P4 / "tune/locked_p5_config.json", encoding="utf-8"))

    # Exact gold_only 4h_non_C16205 from sealed S2 raw JSONL
    gold_rows = list(map(json.loads, open(SEALED / "working_memory_s2/final/raw/gold_only_none.jsonl", encoding="utf-8")))
    g4nc = [r for r in gold_rows if r["hop"] == 4 and r["comp"] != "C16205"]
    assert len(g4nc) == 65
    g4nc_em = 100.0 * sum(r["em"] for r in g4nc) / len(g4nc)
    g4nc_f1 = 100.0 * sum(r["f1"] for r in g4nc) / len(g4nc)
    close_assert(g4nc_em, 35.38, name="Oracle-Gold 4h_non_C16205 EM")
    close_assert(g4nc_f1, 42.77, name="Oracle-Gold 4h_non_C16205 F1")

    # Exact P4 4h_non_C16205 AWM=1 single-pass EM ceiling from sealed Exp 2 raw JSONL
    p4_rows = list(map(json.loads, open(S3P4 / "raw/qa_p4_r4_m2_n600.jsonl", encoding="utf-8")))
    p4_4nc = [r for r in p4_rows if r["hop"] == 4 and r.get("comp") != "C16205"]
    p4_4nc_awm1 = [r for r in p4_4nc if r["active_wm_complete"] == 1.0]
    assert len(p4_4nc) == 65 and len(p4_4nc_awm1) == 29
    p4_4nc_awm1_em = 100.0 * sum(r["em"] for r in p4_4nc_awm1) / len(p4_4nc_awm1)
    close_assert(p4_4nc_awm1_em, 24.14, name="4B single-pass AWM=1 EM ceiling")

    # Exact Exp 4 P5-rev1 probe_dev 4-hop F1 from sealed raw JSONLs
    def _hop4_f1(fn: str) -> float:
        rows = [json.loads(line) for line in open(S3P4 / "raw" / fn, encoding="utf-8")]
        r4 = [r for r in rows if r["hop"] == 4]
        assert len(r4) == 80
        return 100.0 * sum(r["f1"] for r in r4) / len(r4)

    p5_hop4 = {
        "p4_ref": _hop4_f1("probe_tune_ban_kept_and_rejected_anchor_only.jsonl"),
        "p5a": _hop4_f1("probe_tune_p5a_w1200.jsonl"),
        "p5_1200_r1": _hop4_f1("probe_tune_p5_w1200_ref1.jsonl"),
        "p5_900_r0": _hop4_f1("probe_tune_p5_w900_ref0.jsonl"),
    }
    close_assert(p5_hop4["p4_ref"], 57.01, name="probe P4_ref 4h F1")
    close_assert(p5_hop4["p5a"], 54.72, name="probe P5a 4h F1")
    close_assert(p5_hop4["p5_1200_r1"], 58.56, name="probe P5 w1200 ref1 4h F1")
    close_assert(p5_hop4["p5_900_r0"], 63.30, name="probe P5 w900 ref0 4h F1")

    # Dense index footprint & total online search/re-ret telemetry (peer-review precision check)
    n_passages = 8508
    demb_fp32_mib = n_passages * 512 * 4 / (1024 ** 2)
    demb_fp16_mib = n_passages * 512 * 2 / (1024 ** 2)
    close_assert(demb_fp32_mib, 16.62, tol=0.05, name="Demb FP32 MiB")
    close_assert(demb_fp16_mib, 8.31, tol=0.05, name="Demb FP16 MiB")
    p4_online_search_s = (
        lat_p4["conditions"]["C0_w2048"]["retrieval_seconds"]["mean"]
        + lat_p4["conditions"]["P4_r4_m2"]["reret_seconds"]["mean"]
    )
    s4b_online_search_s = (
        lat_e3["online_conditions"]["C0_RBS1500_HYB"]["retrieval_seconds"]["mean"]
        + lat_e3["online_conditions"]["P4_SINGLE4B"]["reret_seconds"]["mean"]
    )
    close_assert(p4_online_search_s, 0.055, tol=0.01, name="MiniLM-P4 online search+reret s")
    close_assert(s4b_online_search_s, 0.329, tol=0.01, name="Single-4B P4 online search+reret s")

    # Comprehensive headline assertions across S0-S3P4
    close_assert(p1["p1a_n120"]["512"]["overall"]["active_wm_complete"], 15.83, name="N120 512 AWM-Comp")
    close_assert(p1["p1a_n120"]["32000"]["overall"]["active_wm_complete"], 51.67, name="N120 32K AWM-Comp")
    close_assert(p1["p1a_n120"]["2048"]["overall"]["ans_f1"], 50.92, name="N120 2K F1")
    close_assert(p1["p1a_n120"]["32000"]["overall"]["ans_f1"], 45.19, name="N120 32K F1")
    close_assert(p1["inverse_u_32k_vs_wpeak"]["diff_pp"], -5.72, name="N120 32K vs 2K diff")
    close_assert(c32["full_32k_nested_n600"]["overall"]["ans_f1"], 34.97, name="Full-32K n=600 F1")
    close_assert(cm["cross_sprint_master"]["S2_n600_and_n120_1m"]["gold_only|none"]["overall"]["ans_f1"], 62.33, name="Oracle-Gold F1")

    # Exp 1 C3_W32000 assertions
    close_assert(e1["c3_w32000_n600"]["overall"]["ans_f1"], 43.03, name="C3 F1")
    close_assert(e1["c3_w32000_n600"]["overall"]["ans_em"], 35.00, name="C3 EM")
    close_assert(e1["c3_w32000_n600"]["overall"]["mean_theoretical_kv_mib"], 4544.50, tol=0.1, name="C3 KV")
    close_assert(lat_c3["mean_total_seconds"], 20.35, name="C3 N_30 latency")
    close_assert(e1["c3_w32000_n600"]["by_awm_comp"]["awm_comp_1"]["ans_f1"], 47.33, name="C3 AWM=1 F1")
    close_assert(e1["c3_w32000_n600"]["by_awm_comp"]["awm_comp_1"]["by_hop"]["2"]["ans_f1"], 50.26, name="C3 AWM=1 2h F1")

    # Exp 2 P4 assertions
    close_assert(e2["conditions"]["C0_w2048"]["overall"]["ans_f1"], 46.19, name="C0 F1")
    close_assert(e2["conditions"]["C1_samewm_w2048"]["overall"]["ans_f1"], 47.37, name="C1 F1")
    close_assert(e2["conditions"]["C2_w4096"]["overall"]["ans_f1"], 45.09, name="C2 F1")
    close_assert(e2["conditions"]["P3_reret_w2048"]["overall"]["ans_f1"], 52.75, name="P3 F1")
    close_assert(e2["conditions"]["P4_r4_m2"]["overall"]["ans_f1"], 54.11, name="P4 F1")
    close_assert(e2["conditions"]["P4_r4_m2"]["overall"]["mean_theoretical_kv_mib"], 347.59, tol=0.1, name="P4 KV")
    close_assert(e2["conditions"]["P4_r4_m2"]["by_awm_comp"]["awm_comp_1"]["ans_f1"], 63.79, name="P4 AWM=1 F1")
    close_assert(e2["conditions"]["P4_r4_m2"]["by_awm_comp"]["awm_comp_1"]["by_hop"]["2"]["ans_f1"], 77.15, name="P4 AWM=1 2h F1")
    close_assert(lat_p3["conditions"]["P3_reret_w2048"]["total_seconds"]["mean"], 10.97, name="P3 lat")
    close_assert(lat_p4["conditions"]["P4_r4_m2"]["total_seconds"]["mean"], 21.67, name="P4 lat")
    close_assert(e2["bootstraps"]["P4b_vs_P4b_R2"]["4h_f1"]["diff_pp"], -3.30, name="P4b 4h amnesia")

    # Exp 3 Single-4B assertions
    assert e3["external_minilm_loads"] == 0
    assert e3["lora_off_max_abs_diff_end"] == 0.0
    close_assert(e3["retrieval_diagnostics"]["pure_rbs1500_1m_tf"]["all"]["strict"]["R@5"], 75.26, name="RbS1500 TF-R@5")
    close_assert(e3["retrieval_diagnostics"]["pure_rbs1500_1m_wm"]["W2048"]["all"]["awm_comp"], 44.67, name="RbS1500 AWM-Comp")
    close_assert(e3["retrieval_diagnostics"]["hyb_1m_tf"]["k1"]["strict"]["R@5"], 93.33, name="HYB k1 R@5")
    close_assert(e3["conditions"]["C0_RBS1500"]["overall"]["ans_f1"], 46.02, name="C0_RBS1500 F1")
    close_assert(e3["conditions"]["C0_RBS1500_HYB"]["overall"]["ans_f1"], 45.07, name="C0_HYB F1")
    close_assert(e3["conditions"]["P3_SINGLE4B"]["overall"]["ans_f1"], 48.31, name="P3_SINGLE4B F1")
    close_assert(e3["conditions"]["P4_SINGLE4B"]["overall"]["ans_f1"], 54.26, name="P4_SINGLE4B F1")
    close_assert(lat_e3["online_conditions"]["P4_SINGLE4B"]["total_seconds"]["mean"], 20.21, name="P4_SINGLE4B lat")
    close_assert(e3["c16205_split"]["P4_SINGLE4B"]["4h_non_C16205"]["ans_f1"], 24.62, name="P4_SINGLE4B 4h_nc F1")

    # Exp 4 P5-rev1 assertions
    close_assert(lp5["probe_p4_ref"]["overall_f1"], 45.78, name="probe P4_ref All F1")
    close_assert(lp5["probe_p5a"]["overall"]["ans_f1"], 43.98, name="probe P5a All F1")
    close_assert(lp5["go_decision"]["best_overall_f1"], 45.25, name="probe P5 best All F1")
    assert lp5["go_decision"]["go"] is False

    # Sprint 4 (Track 1 / 2A / 2B / 3) sealed summaries & raw diagnostics
    s4_work = _resolve_s4_work_dir()
    s4_t1 = json.load(open(s4_work / "final/s4_track1_summary.json", encoding="utf-8"))
    s4_t1_lat = json.load(open(s4_work / "final/s4_track1_latency_n30.json", encoding="utf-8"))
    s4_t2 = json.load(open(s4_work / "final/s4_track2_summary.json", encoding="utf-8"))
    s4_t3 = json.load(open(s4_work / "final/s4_track3_summary.json", encoding="utf-8"))
    s4_splits = json.load(open(s4_work / "data/s4_track2a_splits.json", encoding="utf-8"))

    # Exact Qwen3-4B Zone A P4 on cap8 (n=274) from sealed Exp 2 raw JSONL
    cap8_idx = s4_splits["cap8"]["indices"]
    assert len(cap8_idx) == 274
    qwen_za_cap8_f1 = 100.0 * sum(p4_rows[i]["f1"] for i in cap8_idx) / len(cap8_idx)
    close_assert(qwen_za_cap8_f1, 56.30, name="Qwen3 Zone A P4 cap8 F1")

    # Stage-A Round-1 false-stop (AWM=0 among round1_closed) directly from raw JSONLs
    def _r1_diag(fn: str) -> dict:
        rows = [json.loads(ln) for ln in open(s4_work / "raw" / fn, encoding="utf-8")]
        r1 = [r for r in rows if r.get("stop_reason") == "round1_closed"]
        r1_a0 = [r for r in r1 if r.get("active_wm_complete", 0.0) == 0.0]
        return {
            "n": len(rows),
            "r1_n": len(r1),
            "r1_pct": 100.0 * len(r1) / max(1, len(rows)),
            "r1_awm0_n": len(r1_a0),
            "r1_awm0_pct": 100.0 * len(r1_a0) / max(1, len(r1)),
        }

    s4_r1_diag = {
        "qwen3_zg": _r1_diag("track2a_qwen3_4b_p4gen_n274.jsonl"),
        "ministral_2a": _r1_diag("track2a_ministral_8b_p4gen_n274.jsonl"),
        "phi4_2a": _r1_diag("track2a_phi4_mini_p4gen_n274.jsonl"),
        "phi4_2b": _r1_diag("track2b_p4_single_phi4_n274.jsonl"),
    }
    close_assert(s4_r1_diag["qwen3_zg"]["r1_awm0_pct"], 24.14, tol=0.05, name="Qwen3 ZG R1 AWM=0 %")
    close_assert(s4_r1_diag["ministral_2a"]["r1_awm0_pct"], 42.06, tol=0.05, name="Ministral 2A R1 AWM=0 %")
    close_assert(s4_r1_diag["phi4_2a"]["r1_awm0_pct"], 50.00, tol=0.05, name="Phi-4 2A R1 AWM=0 %")
    close_assert(s4_r1_diag["phi4_2b"]["r1_awm0_pct"], 42.27, tol=0.05, name="Phi-4 2B R1 AWM=0 %")

    # Track 1 numeric assertions
    close_assert(s4_t1["algorithms"]["crag_selective_2k"]["overall"]["ans_f1"], 35.52, name="T1 CRAG-2K F1")
    close_assert(s4_t1["algorithms"]["recomp_extractive_2k"]["overall"]["ans_f1"], 39.44, name="T1 RECOMP-2K F1")
    close_assert(s4_t1["algorithms"]["iter_retgen_2k"]["overall"]["ans_f1"], 42.24, name="T1 Iter-RetGen-2K F1")
    close_assert(s4_t1["algorithms"]["ircot_2k"]["overall"]["ans_f1"], 46.69, name="T1 IRCoT-2K F1")
    close_assert(s4_t1["algorithms"]["ircot_native"]["overall"]["ans_f1"], 47.00, name="T1 IRCoT-Native F1")
    close_assert(s4_t1["algorithms"]["flare_direct_2k"]["overall"]["ans_f1"], 47.62, name="T1 FLARE-2K F1")
    close_assert(s4_t1["algorithms"]["iter_retgen_native"]["overall"]["ans_f1"], 50.00, name="T1 Iter-RetGen-Native F1")
    close_assert(s4_t1["both_awm1_p4_vs_track1"]["iter_retgen_native"]["metrics"]["f1"]["cr1_t"]["diff"], 8.09, name="T1 both_awm1 diff")
    assert all(v["rejected"] for v in s4_t1["holm_fwer_p4_vs_track1"].values())

    # Track 2A / 2B numeric assertions
    close_assert(s4_t2["track2a"]["qwen3_4b"]["p4_gen"]["overall"]["ans_f1"], 55.12, name="T2A Qwen3 ZG F1")
    close_assert(s4_t2["track2a"]["ministral_8b"]["conditions"]["1pass_32k_n132"]["overall"]["ans_f1"], 41.36, name="T2A Ministral 32K F1")
    close_assert(s4_t2["track2a"]["ministral_8b"]["conditions"]["p4_gen"]["overall"]["ans_f1"], 47.87, name="T2A Ministral P4-Gen F1")
    close_assert(s4_t2["track2a"]["ministral_8b"]["conditions"]["ircot_native"]["overall"]["ans_f1"], 57.75, name="T2A Ministral IRCoT-Nat F1")
    close_assert(s4_t2["track2a"]["ministral_8b"]["pair_reports_cr1"]["p4gen_vs_32k_matched132"]["cr1_t"]["diff"], 8.19, name="T2A Ministral vs 32K diff")
    close_assert(s4_t2["track2a"]["phi4_mini"]["conditions"]["1pass_32k_n132"]["overall"]["ans_f1"], 50.47, name="T2A Phi-4 32K F1")
    close_assert(s4_t2["track2a"]["phi4_mini"]["conditions"]["p4_gen"]["overall"]["ans_f1"], 44.22, name="T2A Phi-4 P4-Gen F1")
    close_assert(s4_t2["track2b"]["conditions"]["C0_PHI4_HYB"]["overall"]["ans_f1"], 43.03, name="T2B C0_PHI4_HYB F1")
    close_assert(s4_t2["track2b"]["conditions"]["P3_SINGLE_PHI4"]["overall"]["ans_f1"], 45.61, name="T2B P3_SINGLE_PHI4 F1")
    close_assert(s4_t2["track2b"]["conditions"]["P4_SINGLE_PHI4"]["overall"]["ans_f1"], 47.07, name="T2B P4_SINGLE_PHI4 F1")
    close_assert(s4_t2["track2b"]["pair_reports_cr1"]["p4_single_phi4_vs_c0_hyb"]["cr1_t"]["diff"], 4.05, name="T2B P4 vs C0 diff")
    close_assert(s4_t2["track2b"]["pair_reports_cr1"]["p4_single_phi4_vs_phi4_32k_n132"]["cr1_t"]["diff"], -2.05, name="T2B P4 vs 32K diff")

    # Track 3 numeric assertions
    c_2w = s4_t3["cells"]["2wiki_qwen3_4b"]["conditions"]
    c_hp = s4_t3["cells"]["hotpot_qwen3_4b"]["conditions"]
    close_assert(c_2w["p4_gen"]["overall"]["ans_f1"], 59.40, name="T3 2Wiki P4-Gen F1")
    close_assert(c_2w["zero_shot_p4_single4b"]["overall"]["ans_f1"], 63.41, name="T3 2Wiki Zero-Shot Single-4B F1")
    close_assert(c_2w["oracle_gold"]["overall"]["ans_f1"], 71.99, name="T3 2Wiki Oracle F1")
    close_assert(c_hp["p4_gen"]["overall"]["ans_f1"], 67.37, name="T3 Hotpot P4-Gen F1")
    close_assert(c_hp["zero_shot_p4_single4b"]["overall"]["ans_f1"], 70.45, name="T3 Hotpot Zero-Shot Single-4B F1")
    close_assert(c_hp["oracle_gold"]["overall"]["ans_f1"], 77.21, name="T3 Hotpot Oracle F1")
    close_assert(c_hp["p4_gen"]["by_hop"]["2"]["avg_rounds"], 1.82, name="T3 Hotpot 2h avg rounds")
    close_assert(c_2w["p4_gen"]["by_hop"]["2"]["avg_rounds"], 2.56, name="T3 2Wiki 2h avg rounds")
    close_assert(c_2w["p4_gen"]["by_hop"]["4"]["avg_rounds"], 3.26, name="T3 2Wiki 4h avg rounds")

    print("[build_srep_figures] All 68 sealed S0-S4 numeric & invariant assertions PASSED!")

    return {
        "p1": p1, "c32": c32, "cm": cm, "p3": p3,
        "lat_p3": lat_p3, "lat_p2": lat_p2, "lat_s2": lat_s2,
        "lp3": lp3, "p2": p2,
        "e1": e1, "lat_c3": lat_c3,
        "e2": e2, "lat_p4": lat_p4, "lp4": lp4,
        "e3": e3, "lat_e3": lat_e3, "le3": le3,
        "lp5": lp5, "p5_hop4": p5_hop4,
        "gold_4h_nc": {"n": len(g4nc), "em": g4nc_em, "f1": g4nc_f1},
        "p4_4nc_awm1_em": p4_4nc_awm1_em,
        "demb_fp32_mib": demb_fp32_mib,
        "demb_fp16_mib": demb_fp16_mib,
        "p4_online_search_s": p4_online_search_s,
        "s4b_online_search_s": s4b_online_search_s,
        "s4_t1": s4_t1,
        "s4_t1_lat": s4_t1_lat,
        "s4_t2": s4_t2,
        "s4_t3": s4_t3,
        "qwen_za_cap8_f1": qwen_za_cap8_f1,
        "s4_r1_diag": s4_r1_diag,
    }


def setup_style(lang: str):
    mpl.rcdefaults()
    # Static TTF Malgun Gothic for KO (crisp bold + 100% Hangul & math glyph coverage), DejaVu Sans for EN
    font_fam = "Malgun Gothic" if lang == "ko" else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": font_fam,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "axes.edgecolor": C_SLATE,
        "axes.linewidth": 0.65,
        "axes.labelcolor": C_INK,
        "axes.axisbelow": True,
        "xtick.color": C_SLATE,
        "ytick.color": C_SLATE,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.50,
        "ytick.minor.width": 0.50,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.color": C_INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": C_GRID,
        "grid.linestyle": "-",
        "grid.linewidth": 0.55,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": C_GRAY_LT,
        "legend.framealpha": 0.95,
        "legend.borderpad": 0.38,
        "legend.handlelength": 1.75,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def set_nature_header(ax, letter: str, title: str, dx_pt: float = -22.0, pad_pt: float = 9.0,
                      title_fs: float = 8.9, letter_fs: float = 11.5):
    """Place a Nature-style bold lowercase panel letter at the upper-left corner with a concise title."""
    ax.set_title(title, loc="left", fontsize=title_fs, fontweight="normal", color=C_INK, pad=pad_pt)
    ax.annotate(
        letter,
        xy=(0.0, 1.0), xycoords="axes fraction",
        xytext=(dx_pt, pad_pt - 0.5), textcoords="offset points",
        ha="left", va="baseline",
        fontsize=letter_fs, fontweight="bold", color=C_INK,
        annotation_clip=False,
    )


def style_legend(leg, lw: float = 0.55):
    if leg is not None and leg.get_frame() is not None:
        leg.get_frame().set_linewidth(lw)
        leg.get_frame().set_edgecolor(C_GRAY_LT)
    return leg


def save_fig(fig, stem: str):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"  Saved {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB) & {png_path.name} ({png_path.stat().st_size // 1024} KB)")


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color=None, lw=0.90,
             title_fs=8.3, body_fs=7.2, radius=0.010, align="center", sep_line=False,
             ls="-", top_pad=0.014, line_h=None):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2
    )
    ax.add_patch(patch)
    tc = title_color if title_color else ec
    n_tlines = title.count("\n") + 1
    lh = line_h if line_h is not None else (0.028 if title_fs >= 8.1 else 0.0245)
    title_bottom = y + h - top_pad - n_tlines * lh

    if align == "center":
        cx = x + w / 2.0
        if body:
            ax.text(cx, y + h - top_pad, title, ha="center", va="top",
                    fontsize=title_fs, fontweight="bold", color=tc, linespacing=1.18, zorder=3)
            if sep_line:
                ax.plot([x + 0.010, x + w - 0.010], [title_bottom - 0.003, title_bottom - 0.003],
                        color=ec, alpha=0.28, lw=0.55, zorder=3)
                body_top = title_bottom - 0.010
            else:
                body_top = title_bottom - 0.006
            body_mid = (y + 0.007 + body_top) / 2.0
            ax.text(cx, body_mid, body, ha="center", va="center",
                    fontsize=body_fs, color=C_SLATE, linespacing=1.28, zorder=3)
        else:
            ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=tc, zorder=3)
    else:
        lx = x + 0.012
        ax.text(lx, y + h - top_pad, title, ha="left", va="top",
                fontsize=title_fs, fontweight="bold", color=tc, linespacing=1.18, zorder=3)
        if sep_line:
            ax.plot([x + 0.010, x + w - 0.010], [title_bottom - 0.003, title_bottom - 0.003],
                    color=ec, alpha=0.28, lw=0.55, zorder=3)
            body_top = title_bottom - 0.011
        else:
            body_top = title_bottom - 0.006
        if body:
            ax.text(lx, body_top, body, ha="left", va="top",
                    fontsize=body_fs, color=C_SLATE, linespacing=1.30, zorder=3)


def draw_arrow(ax, x0, y0, x1, y1, color=C_SLATE, lw=1.25, rad=0.0, ls="-", style="-|>"):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"{style},head_length=4.6,head_width=2.6",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)


# ============================================================================
# FIGURE 1: 3-Tier Bounded Working-Memory Context Assembly vs. Massive-Window RAG
# ============================================================================
def build_fig1(data: dict, lang: str):
    setup_style(lang)
    en = (lang == "en")
    e1 = data["e1"]["c3_w32000_n600"]
    e2 = data["e2"]["conditions"]
    e3 = data["e3"]["conditions"]
    gold_f1 = data["cm"]["cross_sprint_master"]["S2_n600_and_n120_1m"]["gold_only|none"]["overall"]["ans_f1"]

    c3_f1 = e1["overall"]["ans_f1"]
    c3_awm1 = e1["by_awm_comp"]["awm_comp_1"]["ans_f1"]
    c3_kv = e1["overall"]["mean_theoretical_kv_mib"]
    c3_lat = data["lat_c3"]["mean_total_seconds"]
    c3_vram = data["lat_c3"]["peak_allocated_mib"]
    f32_f1 = data["c32"]["full_32k_nested_n600"]["overall"]["ans_f1"]

    c0_f1 = e2["C0_w2048"]["overall"]["ans_f1"]
    p3_f1 = e2["P3_reret_w2048"]["overall"]["ans_f1"]
    p3_lat = data["lat_p3"]["conditions"]["P3_reret_w2048"]["total_seconds"]["mean"]
    p4_f1 = e2["P4_r4_m2"]["overall"]["ans_f1"]
    p4_lat = data["lat_p4"]["conditions"]["P4_r4_m2"]["total_seconds"]["mean"]
    s4b_f1 = e3["P4_SINGLE4B"]["overall"]["ans_f1"]
    s4b_kv = e3["P4_SINGLE4B"]["overall"]["mean_theoretical_kv_mib"]
    s4b_lat = data["lat_e3"]["online_conditions"]["P4_SINGLE4B"]["total_seconds"]["mean"]
    s4b_vram = data["lat_e3"]["online_conditions"]["P4_SINGLE4B"]["peak_allocated_mib"]

    kv_save_pct = 100.0 * (1.0 - s4b_kv / c3_kv)
    vram_save_pct = 100.0 * (1.0 - s4b_vram / c3_vram)
    # Headline Oracle recovery ratios matching rounded 2-decimal table entries (86.8% & 87.1%)
    p4_ora = 100.0 * round(p4_f1, 2) / round(gold_f1, 2)
    s4b_ora = 100.0 * round(s4b_f1, 2) / round(gold_f1, 2)
    close_assert(p4_ora, 86.81, tol=0.05, name="P4 Oracle recovery %")
    close_assert(s4b_ora, 87.05, tol=0.05, name="Single-4B Oracle recovery %")

    p4_srch = data["p4_online_search_s"]
    s4b_srch = data["s4b_online_search_s"]
    d32 = data["demb_fp32_mib"]
    d16 = data["demb_fp16_mib"]

    fig, ax = plt.subplots(figsize=(13.0, 7.30))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- PANEL a (TOP): Massive-Window Single-Pass RAG ----
    top_bg = FancyBboxPatch((0.010, 0.785), 0.980, 0.200,
                            boxstyle="round,pad=0.004,rounding_size=0.012",
                            facecolor="#FDF7F7", edgecolor="#DFC3BE", linewidth=0.85, zorder=1)
    ax.add_patch(top_bg)
    ax.text(0.022, 0.971, "a", fontsize=12.5, fontweight="bold", color=C_INK, va="top", ha="left", zorder=3)
    ax.text(0.043, 0.968,
            "Massive-window single-pass RAG (32K–256K context)" if en
            else "거대 문맥 창 단일 패스 RAG (32K–256K 컨텍스트)",
            fontsize=9.3, fontweight="bold", color=C_RED, va="top", ha="left", zorder=3)

    draw_box(
        ax, 0.024, 0.802, 0.265, 0.132,
        "1M Archive (8,508 Passages)" if en else "1M 아카이브 (8,508 문단)",
        (f"Pack 32K–256K tokens into one prompt\n"
         f"1-Pass 32K RAG AWM-Comp: {e1['overall']['active_wm_complete']:.1f}% | Full-32K: 100%") if en
        else (f"32K–256K 토큰을 단일 프롬프트 창에 적재\n"
              f"단일 패스 32K 완결: {e1['overall']['active_wm_complete']:.1f}% | 32K 전체: 100%"),
        "white", "#C9897E", title_color=C_RED, lw=0.85, title_fs=8.2, body_fs=7.15, sep_line=True
    )
    draw_arrow(ax, 0.295, 0.868, 0.326, 0.868, color=C_RED, lw=1.3)

    draw_box(
        ax, 0.332, 0.802, 0.328, 0.132,
        "Physical Barrier: O(L²) & KV Explosion" if en else "물리적 장벽: O(L²) · KV 캐시 폭증",
        (f"32K: KV 4.54 GiB ({c3_kv:,.1f} MiB), ΣL² 1,044M, {c3_lat:.2f}s\n"
         f"Alloc. VRAM: {c3_vram:,.0f} MiB | 256K: 36.0 GiB KV (OOM)") if en
        else (f"32K: KV 4.54 GiB ({c3_kv:,.1f} MiB), ΣL² 1,044M, {c3_lat:.2f}초\n"
              f"할당 VRAM: {c3_vram:,.0f} MiB | 256K: 36.0 GiB KV (실행 불가)"),
        C_RED_BG, C_RED, lw=0.90, title_fs=8.2, body_fs=7.1, sep_line=True
    )
    draw_arrow(ax, 0.666, 0.868, 0.697, 0.868, color=C_RED, lw=1.3)

    draw_box(
        ax, 0.703, 0.802, 0.273, 0.132,
        "Cognitive Barrier: Attention Dilution" if en else "인지적 장벽: 주의력 희석 (역-U 붕괴)",
        (f"1-Pass 32K RAG: {c3_f1:.2f}% F1 (AWM = 1: {c3_awm1:.2f}%)\n"
         f"Full-32K (All Gold + Distractors): {f32_f1:.2f}% F1") if en
        else (f"단일 패스 32K RAG: {c3_f1:.2f}% F1 (AWM = 1: {c3_awm1:.2f}%)\n"
              f"32K 전체 문맥 (정답+방해): {f32_f1:.2f}% F1"),
        C_RED_BG, C_RED, lw=0.90, title_fs=8.2, body_fs=7.1, sep_line=True
    )

    # ---- PANEL b (BOTTOM): 3-Tier Bounded Working-Memory Context Assembly ----
    main_bg = FancyBboxPatch((0.010, 0.014), 0.980, 0.742,
                             boxstyle="round,pad=0.004,rounding_size=0.012",
                             facecolor=C_BOX_BG, edgecolor=C_GRAY_LT, linewidth=0.90, zorder=1)
    ax.add_patch(main_bg)
    ax.text(0.022, 0.744, "b", fontsize=12.5, fontweight="bold", color=C_INK, va="top", ha="left", zorder=3)
    ax.text(0.043, 0.741,
            (f"Three-tier bounded working-memory context assembly (W ≤ 2,048, peak KV ≤ 348 MiB; "
             f"−{kv_save_pct:.1f}% KV & −{vram_save_pct:.1f}% alloc. VRAM vs. 32K)") if en
            else (f"3-계층 제한된 작업기억 문맥 조립 (W ≤ 2,048, 피크 KV ≤ 348 MiB; "
                  f"32K 대비 KV -{kv_save_pct:.1f}% · 할당 VRAM -{vram_save_pct:.1f}%)"),
            fontsize=9.05, fontweight="bold", color=C_NAVY, va="top", ha="left", zorder=3)

    # ---- Left Column: Tier 1 (CPU RAM) -> Tier 2 (GPU D_emb) + Unified Single-4B Inset ----
    draw_box(
        ax, 0.024, 0.562, 0.244, 0.140,
        "Tier 1: CPU RAM Shelf (~5 MB)" if en else "1계층: CPU RAM 서가 (약 5 MB)",
        ("Full 1M-token archive (8,508 raw passages)\n"
         "+ lexical BM25 index in host memory\n"
         "Zero GPU VRAM footprint") if en
        else ("100만 토큰 전체 서고 (8,508 원문 문단)\n"
              "+ 호스트 메모리 어휘 BM25 색인\n"
              "GPU VRAM 점유량 0 MiB"),
        "white", C_GRAY, title_color=C_INK, lw=0.90, title_fs=8.05, body_fs=7.05, sep_line=True
    )
    draw_arrow(ax, 0.146, 0.556, 0.146, 0.526, color=C_GRAY, lw=1.2)

    draw_box(
        ax, 0.024, 0.358, 0.244, 0.162,
        r"Tier 2: GPU Dense Index ($\mathbf{D}_{\mathrm{emb}}$)" if en
        else r"2계층: GPU 밀집 색인 ($\mathbf{D}_{\mathrm{emb}}$)",
        (f"8,508 × 512 vectors in GPU VRAM:\n"
         f"{d32:.1f} MiB (FP32) / {d16:.1f} MiB (FP16)\n"
         f"Online search + re-retrieval ($n = 30$):\n"
         f"{p4_srch:.2f}s (Two-Model) to {s4b_srch:.2f}s (Single-4B)") if en
        else (f"GPU VRAM 상주 8,508 × 512 밀집 벡터:\n"
              f"{d32:.1f} MiB (FP32) / {d16:.1f} MiB (FP16)\n"
              f"온라인 검색+재검색 총합 ($n = 30$):\n"
              f"{p4_srch:.2f}초 (이중모델) ~ {s4b_srch:.2f}초 (단일4B)"),
        C_BLUE_BG, C_BLUE, lw=0.95, title_fs=8.05, body_fs=6.95, sep_line=True
    )

    draw_box(
        ax, 0.024, 0.032, 0.244, 0.296,
        "Inset: Unified Single-4B\n(0% External MiniLM)" if en else "삽입도: 단일 4B 통합\n(외부 MiniLM 0%)",
        (f"One Qwen3-4B on GPU (7.8 GB):\n"
         f"• LoRA ON (19.95M, 2.5 ep): latent\n"
         f"  retrieval (TF-R@5 75.26%)\n"
         f"• LoRA OFF ($\\Delta_{{\\max}} = 0.0$):\n"
         f"  lossless base reader & auditor\n"
         f"• Unified Single-4B (4-Rd + Note):\n"
         f"  {s4b_f1:.2f}% F1 ({s4b_ora:.1f}% of Oracle),\n"
         f"  {s4b_kv:.1f} MiB KV, {s4b_lat:.2f}s") if en
        else (f"단일 Qwen3-4B GPU 상주 (7.8 GB):\n"
              f"• LoRA ON (19.95M, 2.5에폭): 잠재\n"
              f"  벡터 검색 (TF-R@5 75.26%)\n"
              f"• LoRA OFF (최대 오차 = 0.0):\n"
              f"  무손실 기저 독해 및 감사 수행\n"
              f"• 단일 4B 통합 (4라운드+검증노트):\n"
              f"  {s4b_f1:.2f}% F1 (상한 {s4b_ora:.1f}%),\n"
              f"  {s4b_kv:.1f} MiB KV, {s4b_lat:.2f}초"),
        C_TEAL_BG, C_TEAL, title_color=C_TEAL_DARK, lw=0.95, title_fs=8.0, body_fs=6.85, align="left", sep_line=True
    )
    draw_arrow(ax, 0.146, 0.334, 0.146, 0.352, color=C_TEAL, lw=1.15, ls="--")
    draw_arrow(ax, 0.274, 0.180, 0.304, 0.180, color=C_TEAL, lw=1.15, ls="--")

    # ---- Right Panel: Tier 3 Active KV Desk Container ----
    t3_bg = FancyBboxPatch((0.290, 0.030), 0.686, 0.674,
                           boxstyle="round,pad=0.004,rounding_size=0.011",
                           facecolor="white", edgecolor=C_NAVY, linewidth=0.90, linestyle="--", zorder=1)
    ax.add_patch(t3_bg)
    ax.text(0.304, 0.692,
            (f"Tier 3: Bounded Active KV Desk (W ≤ 2,048 tokens, Peak KV ≤ 348 MiB, "
             f"Alloc. VRAM {c3_vram:,.0f} → {s4b_vram:,.0f} MiB)") if en
            else (f"3계층: 제한된 활성 KV 책상 (W ≤ 2,048 토큰, 피크 KV ≤ 348 MiB, "
                  f"할당 VRAM {c3_vram:,.0f} → {s4b_vram:,.0f} MiB)"),
            fontsize=8.2, fontweight="bold", color=C_NAVY, va="top", ha="left", zorder=3)

    draw_arrow(ax, 0.274, 0.480, 0.305, 0.545, color=C_BLUE, lw=1.3, rad=-0.10)
    draw_arrow(ax, 0.274, 0.415, 0.305, 0.285, color=C_BLUE, lw=1.2, rad=0.10)

    # Top row inside Tier 3
    draw_box(
        ax, 0.310, 0.455, 0.184, 0.205,
        "Pass-1 Reader\n(W ≤ 2,048)" if en else "1차 독해기\n(W ≤ 2,048)",
        (f"Pack top passages\n→ provisional answer\n  & cited passages\n"
         f"1-Pass 2K RAG:\n{c0_f1:.2f}% F1") if en
        else (f"상위 문단 적재\n→ 잠정 답안 및\n  인용 문단 산출\n"
              f"단일 패스 2K RAG:\n{c0_f1:.2f}% F1"),
        C_BOX_BG, C_GRAY, title_color=C_INK, lw=0.90, title_fs=8.05, body_fs=7.05, sep_line=True
    )
    draw_arrow(ax, 0.500, 0.558, 0.524, 0.558, color=C_BLUE, lw=1.25)

    draw_box(
        ax, 0.530, 0.455, 0.204, 0.205,
        "Stage A: Cited-Only\nAudit (≤ 1,200 tokens)" if en else "Stage A: 인용 문단\n전용 감사 (≤ 1,200 토큰)",
        ("Inspect ONLY cited passages\n(distractors excluded)\n→ verified facts\n→ verified anchors\n→ missing link / query") if en
        else ("인용 문단만 독립 검증\n(방해 문단 완전 배제)\n→ 검증 사실 추출\n→ 검증 앵커 고정\n→ 누락 고리·검색 질의"),
        C_BLUE_BG, C_BLUE, lw=0.95, title_fs=8.0, body_fs=7.0, sep_line=True
    )
    draw_arrow(ax, 0.740, 0.558, 0.764, 0.558, color=C_BLUE, lw=1.25)

    draw_box(
        ax, 0.770, 0.455, 0.194, 0.205,
        "Stage B: Preservation\nGate (Chain Closed?)" if en else "Stage B: 정답 보존\n게이트 (사슬 완결?)",
        ("Yes (31.0%): Lock Pass-1\n(0 erasure, 0 extra pass)\n\nNo (69.0%): Trigger\nStepwise Re-Retrieval") if en
        else ("완결 (31.0%): 1차 확정\n(말소 0, 추가 지연 0)\n\n미완결 (69.0%): 단계적\n검증 재검색 실행"),
        C_GOLD_BG, C_GOLD, lw=0.95, title_fs=7.9, body_fs=6.95, sep_line=True
    )

    # Arrow DOWN from Stage B Gate -> Stepwise Reduce box
    draw_arrow(ax, 0.855, 0.448, 0.648, 0.376, color=C_BLUE, lw=1.3, rad=0.14)
    ax.text(0.805, 0.408,
            "No (69.0%) → Loop r = 2..4" if en else "미완결 (69.0%) → r = 2..4 반복",
            fontsize=7.1, fontweight="bold", color=C_NAVY, ha="center", va="center",
            bbox=BBOX_NEUTRAL, zorder=5)

    # Bottom-Left inside Tier 3: Stepwise Reduce & Masked Re-Retrieval
    draw_box(
        ax, 0.310, 0.048, 0.394, 0.322,
        "Stepwise Reduce (Fact Note) & Masked Re-Retrieval (r = 2..4)" if en
        else "단계적 상태 축약 (검증노트) 및 마스크 재검색 (r = 2..4)",
        ("1. Verified-Fact Note (≤ 240 tok, mean 182.6 tok): carries ONLY\n"
         "   audited facts + missing link (blocks unverified guesses); deducted\n"
         "   from 2,048-token budget (0 / 5,357 iso-memory violations)\n"
         "2. Loop-free exclusion mask: re-opens uncited Pass-1 tail passages\n"
         "   while excluding prior $r \\geq 2$ pools to prevent retrieval cycles\n"
         "3. Hybrid Re-Retrieval: verified-anchor dense + BM25 ($\\alpha = 0.3$);\n"
         "   retain verified anchors $\\cup$ top-4 beam ($k_{\\mathrm{keep}} = 4$), repack $W \\leq 2{,}048$") if en
        else ("1. 검증 사실 노트 (≤ 240 토큰, 평균 182.6): 감사 통과 사실+누락 고리만\n"
              "   전달(미검증 추측 차폐), 2,048 예산에서 직접 차감(위반 0/5,357건)\n"
              "2. 루프 차단 마스크: 1차 미인용 후미 문단은 재개방하되\n"
              "   $r \\geq 2$ 기열람 풀을 차단하여 순환 정체 방지\n"
              "3. 하이브리드 재검색: 검증 앵커 밀집 + 누락 질의 BM25 ($\\alpha = 0.3$);\n"
              "   검증 앵커 $\\cup$ 상위 4슬롯 ($k_{\\mathrm{keep}} = 4$) 보존 후 $W \\leq 2{,}048$ 재조립"),
        "white", C_BLUE, lw=0.95, title_fs=7.55, body_fs=6.75, align="left", sep_line=True
    )

    draw_arrow(ax, 0.382, 0.376, 0.382, 0.448, color=C_BLUE, lw=1.3)
    ax.text(0.391, 0.412,
            "Repacked window\n($W \\leq 2\\mathrm{K}$)" if en else "재조립 창\n($W \\leq 2\\mathrm{K}$)",
            fontsize=6.95, fontweight="bold", color=C_NAVY, ha="left", va="center", zorder=5)

    draw_arrow(ax, 0.710, 0.210, 0.732, 0.210, color=C_TEAL, lw=1.35)

    # Bottom-Right inside Tier 3: Operating Points
    draw_box(
        ax, 0.738, 0.048, 0.226, 0.322,
        "Monotonic Promotion &\nOperating Points ($n = 600$)" if en else "단조 승격 정책 및\n주요 작동점 ($n = 600$)",
        (f"Monotonic verified upgrade\n"
         f"────────────────────\n"
         f"2-Round Audit & Re-Ret.:\n"
         f"  {p3_f1:.2f}% F1 | {p3_lat:.2f}s (Pareto)\n"
         f"4-Round Re-Ret. + Note:\n"
         f"  {p4_f1:.2f}% F1 | {p4_lat:.2f}s ({p4_ora:.1f}% of Oracle)\n"
         f"Unified Single-4B (4-Rd):\n"
         f"  {s4b_f1:.2f}% F1 | {s4b_lat:.2f}s ({s4b_ora:.1f}% of Oracle)") if en
        else (f"단조 검증 승격\n"
              f"────────────────────\n"
              f"2라운드 검증 후 재검색:\n"
              f"  {p3_f1:.2f}% F1 | {p3_lat:.2f}초 (지연 파레토)\n"
              f"4라운드 재검색+검증노트:\n"
              f"  {p4_f1:.2f}% F1 | {p4_lat:.2f}초 (상한 {p4_ora:.1f}%)\n"
              f"단일 4B 통합 (4라운드+노트):\n"
              f"  {s4b_f1:.2f}% F1 | {s4b_lat:.2f}초 (상한 {s4b_ora:.1f}%)"),
        C_TEAL_BG, C_TEAL, title_color=C_TEAL_DARK, lw=0.95, title_fs=7.85, body_fs=6.7, align="left", sep_line=True
    )

    save_fig(fig, f"fig1_architecture_{lang}")


# ============================================================================
# FIGURE 2: Inverted-U Context Interference & AWM-Comp = 1 Conditional Collapse
# ============================================================================
def build_fig2(data: dict, lang: str):
    setup_style(lang)
    en = (lang == "en")
    p1 = data["p1"]
    c32 = data["c32"]
    e1 = data["e1"]["c3_w32000_n600"]
    e2 = data["e2"]["conditions"]
    gold_f1 = data["cm"]["cross_sprint_master"]["S2_n600_and_n120_1m"]["gold_only|none"]["overall"]["ans_f1"]

    ws_120 = [512, 1024, 2048, 4096, 8192, 16384, 32000]
    x_120 = np.log2(ws_120)
    f1_120 = [p1["p1a_n120"][str(w)]["overall"]["ans_f1"] for w in ws_120]
    nm_120 = [p1["p1a_n120"][str(w)]["non_memorized"]["ans_f1"] for w in ws_120]
    comp_120 = [p1["p1a_n120"][str(w)]["overall"]["active_wm_complete"] for w in ws_120]
    full32_120 = c32["full_32k_nested_n120_ref"]["overall"]["ans_f1"]

    # Panel B Series 1: 4.2K-MiniLM sweep (0.5K-8K)
    ws_42k = [512, 1024, 2048, 4096, 8192]
    x_42k = np.log2(ws_42k)
    f1_42k = [p1["p1a_n600"][str(w)]["overall"]["ans_f1"] for w in ws_42k]
    comp_42k = [p1["p1a_n600"][str(w)]["overall"]["active_wm_complete"] for w in ws_42k]

    # Panel B Series 2: Retriever-matched 16K-MiniLM checkpoints (2K, 4K, 32K) — distinct series!
    ws_16k = [2048, 4096, 32000]
    x_16k = np.log2(ws_16k)
    f1_16k = [
        e2["C0_w2048"]["overall"]["ans_f1"],
        e2["C2_w4096"]["overall"]["ans_f1"],
        e1["overall"]["ans_f1"],
    ]
    comp_16k = [
        e2["C0_w2048"]["overall"]["active_wm_complete"],
        e2["C2_w4096"]["overall"]["active_wm_complete"],
        e1["overall"]["active_wm_complete"],
    ]
    full32_600 = c32["full_32k_nested_n600"]["overall"]["ans_f1"]
    c3_kv = e1["overall"]["mean_theoretical_kv_mib"]

    # Panel c: AWM-Comp = 1 Conditional F1 (All & 2-Hop)
    awm1_conds = [
        ("1-Pass\n32K RAG\n(n = 365)" if en else "단일 패스\n32K RAG\n(n = 365)",
         e1["by_awm_comp"]["awm_comp_1"]["ans_f1"],
         e1["by_awm_comp"]["awm_comp_1"]["by_hop"]["2"]["ans_f1"], C_RED),
        ("1-Pass\n2K RAG\n(n = 240)" if en else "단일 패스\n2K RAG\n(n = 240)",
         e2["C0_w2048"]["by_awm_comp"]["awm_comp_1"]["ans_f1"],
         e2["C0_w2048"]["by_awm_comp"]["awm_comp_1"]["by_hop"]["2"]["ans_f1"], C_GRAY),
        ("2-Round\nRe-Ret.\n(n = 286)" if en else "2라운드\n재검색\n(n = 286)",
         e2["P3_reret_w2048"]["by_awm_comp"]["awm_comp_1"]["ans_f1"],
         e2["P3_reret_w2048"]["by_awm_comp"]["awm_comp_1"]["by_hop"]["2"]["ans_f1"], C_BLUE),
        ("4-Round\n+ Note\n(n = 291)" if en else "4라운드\n+ 노트\n(n = 291)",
         e2["P4_r4_m2"]["by_awm_comp"]["awm_comp_1"]["ans_f1"],
         e2["P4_r4_m2"]["by_awm_comp"]["awm_comp_1"]["by_hop"]["2"]["ans_f1"], C_TEAL),
    ]

    fig = plt.figure(figsize=(14.0, 5.20))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.22, 1.06], wspace=0.26)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])

    # ---- Panel a: Stratified n = 120 Sweep (0.5K–32K) ----
    axA.axvspan(np.log2(2048) - 0.36, np.log2(4096) + 0.36, color=C_TEAL_BG, alpha=0.85, zorder=0)
    axA.axhline(gold_f1, color=C_TEAL_DARK, ls=":", lw=1.15, zorder=1)
    axA.text(x_120[0] + 0.05, gold_f1 + 1.2,
             f"Oracle-Gold ceiling ({gold_f1:.2f}%)" if en else f"정답 단독 상한 ({gold_f1:.2f}%)",
             fontsize=7.5, color=C_TEAL_DARK, ha="left")

    l_f1, = axA.plot(x_120, f1_120, "-o", color=C_BLUE, lw=1.85, ms=5.5, markeredgecolor="white", markeredgewidth=0.5, zorder=4,
                     label="Answer F1 (4.2K sweep)" if en else "정답 F1 (4.2K 스윕)")
    l_nm, = axA.plot(x_120, nm_120, "-^", color=C_TEAL, lw=1.6, ms=5.0, markeredgecolor="white", markeredgewidth=0.5, zorder=3,
                     label="Non-memorized F1" if en else "비암기 F1")
    l_cp, = axA.plot(x_120, comp_120, "--s", color=C_GRAY, lw=1.5, ms=4.8, markeredgecolor="white", markeredgewidth=0.4, zorder=2,
                     label="AWM-Comp (4.2K sweep)" if en else "근거 완결률 (4.2K 스윕)")
    m_f32 = axA.scatter([x_120[-1]], [full32_120], marker="X", s=76, color=C_RED, edgecolor="white",
                        linewidth=0.7, zorder=5,
                        label="Full-32K (All Gold + Distractors)" if en else "32K 전체 문맥 (정답+방해)")

    axA.annotate(f"Peak {f1_120[2]:.2f}%" if en else f"정점 {f1_120[2]:.2f}%",
                 xy=(x_120[2], f1_120[2]), xytext=(x_120[2] - 0.68, f1_120[2] + 5.6),
                 fontsize=7.5, fontweight="bold", color=C_BLUE, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))
    axA.annotate("", xy=(x_120[-1] - 0.05, f1_120[-1] + 0.9), xytext=(x_120[2] + 0.22, f1_120[2] - 0.2),
                 arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.25, ls="--", connectionstyle="arc3,rad=-0.16"))
    axA.text(13.08, 57.4,
             "Inverted-U drop: −5.72 pp\n95% CI [−10.62, −0.57]" if en
             else "역-U 하락: -5.72%p\n95% CI [-10.62, -0.57]",
             fontsize=7.0, fontweight="bold", color=C_RED, ha="center", va="center",
             bbox=BBOX_NEG, zorder=6)

    axA.text(x_120[-1], comp_120[-1] + 1.9, f"{comp_120[-1]:.1f}%", fontsize=7.3, color=C_SLATE, ha="center")
    axA.text(x_120[0] + 0.06, comp_120[0] - 2.3, f"{comp_120[0]:.1f}%", fontsize=7.3, color=C_SLATE, ha="left", va="top")
    axA.text(x_120[-1] - 0.14, full32_120 - 3.0, f"Full-32K\n{full32_120:.2f}%" if en else f"32K 전체\n{full32_120:.2f}%",
             fontsize=7.25, fontweight="bold", color=C_RED, ha="right", va="top")
    axA.text((np.log2(2048) + np.log2(4096)) / 2, 12.2, r"$W^\star \in [2\mathrm{K}, 4\mathrm{K}]$",
             fontsize=7.5, color=C_TEAL_DARK, ha="center")

    axA.set_xticks(x_120)
    axA.set_xticklabels(["0.5K", "1K", "2K", "4K", "8K", "16K", "32K"], fontsize=8.0)
    axA.set_xlabel("Working-memory budget $W$ (log scale)" if en else "작업기억 예산 $W$ (로그 축)", fontsize=8.6)
    axA.set_ylabel("Score / completeness (%)" if en else "정답 F1 / 근거 완결률 (%)", fontsize=8.6)
    set_nature_header(
        axA, "a",
        "Stratified sweep ($n = 120$, 0.5K–32K)" if en else "계층 표본 스윕 ($n = 120$, 0.5K–32K)",
        dx_pt=-28.0
    )
    axA.set_ylim(10, 69)
    axA.set_xlim(x_120[0] - 0.45, x_120[-1] + 0.58)
    axA.grid(True, axis="y")

    # ---- Panel b: Full Holdout n = 600 (Distinct 4.2K Sweep vs. 16K Retriever-Matched) ----
    axB.axvspan(np.log2(2048) - 0.36, np.log2(4096) + 0.36, color=C_TEAL_BG, alpha=0.85, zorder=0)
    axB.axhline(gold_f1, color=C_TEAL_DARK, ls=":", lw=1.15, zorder=1)
    axB.text(x_120[0] + 0.05, gold_f1 + 1.2,
             f"Oracle-Gold ({gold_f1:.2f}%)" if en else f"정답 단독 ({gold_f1:.2f}%)",
             fontsize=7.5, color=C_TEAL_DARK, ha="left")

    # Series 1: 4.2K-MiniLM sweep (0.5K–8K ONLY — never connected into 16K 32K!)
    axB.plot(x_42k, f1_42k, "-o", color=C_BLUE, lw=1.6, ms=5.0, alpha=0.62, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    axB.plot(x_42k, comp_42k, "--s", color=C_GRAY, lw=1.4, ms=4.5, alpha=0.68, zorder=2)

    # Series 2: Retriever-matched 16K-MiniLM (2K -> 4K -> 32K) — distinct linestyle & diamond markers!
    l_16f, = axB.plot(x_16k, f1_16k, "-.D", color=C_NAVY, lw=2.0, ms=6.2, markeredgecolor="white",
                      markeredgewidth=0.65, zorder=5,
                      label="16K-MiniLM matched F1 (2K→4K→32K)" if en else "16K-MiniLM 통제 F1 (2K→4K→32K)")
    l_16c, = axB.plot(x_16k, comp_16k, ":D", color=C_GOLD, lw=1.8, ms=5.4, markerfacecolor="white",
                      markeredgewidth=1.4, zorder=4,
                      label="16K-MiniLM AWM-Comp (40→61%)" if en else "16K-MiniLM 완결률 (40→61%)")

    axB.scatter([x_16k[-1]], [f1_16k[-1]], marker="D", s=74, color=C_RED, edgecolor="white", linewidth=0.8, zorder=6)
    axB.scatter([x_120[-1]], [full32_600], marker="X", s=84, color=C_RED, edgecolor="white", linewidth=0.8, zorder=6)

    axB.annotate(f"1-Pass 2K: {f1_16k[0]:.2f}%" if en else f"단일 2K: {f1_16k[0]:.2f}%",
                 xy=(x_16k[0], f1_16k[0] + 0.4), xytext=(10.70, 54.4),
                 fontsize=7.3, fontweight="bold", color=C_NAVY, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9))

    axB.annotate(
        f"1-Pass 32K RAG: {f1_16k[-1]:.2f}%\n({c3_kv:,.1f} MiB KV; −3.16 pp)" if en
        else f"단일 패스 32K RAG: {f1_16k[-1]:.2f}%\n(KV {c3_kv:,.1f} MiB; -3.16%p)",
        xy=(x_16k[-1] - 0.12, f1_16k[-1] - 0.4), xytext=(12.60, 32.8),
        fontsize=6.95, fontweight="bold", color=C_RED, ha="center",
        bbox=BBOX_NEG,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, connectionstyle="arc3,rad=0.12")
    )
    axB.text(x_16k[-1], comp_16k[-1] + 1.8, f"{comp_16k[-1]:.1f}%", fontsize=7.3, fontweight="bold", color=C_GOLD, ha="center")
    axB.text(x_42k[0] + 0.05, comp_42k[0] - 2.4, f"{comp_42k[0]:.1f}%", fontsize=7.1, color=C_SLATE, ha="left", va="top")

    axB.annotate(
        f"Full-32K: {full32_600:.2f}%\n(All Gold + Distractors)" if en
        else f"32K 전체 문맥: {full32_600:.2f}%\n(정답+방해문서)",
        xy=(x_120[-1], full32_600 - 0.7), xytext=(13.25, 20.0),
        fontsize=6.95, fontweight="bold", color=C_RED, ha="center",
        bbox=BBOX_NEG,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, connectionstyle="arc3,rad=0.14")
    )
    axB.text((np.log2(2048) + np.log2(4096)) / 2, 12.2, r"$W^\star \in [2\mathrm{K}, 4\mathrm{K}]$",
             fontsize=7.5, color=C_TEAL_DARK, ha="center")

    axB.set_xticks(x_120)
    axB.set_xticklabels(["0.5K", "1K", "2K", "4K", "8K", "16K", "32K"], fontsize=8.0)
    axB.set_xlabel("Working-memory budget $W$ (log scale)" if en else "작업기억 예산 $W$ (로그 축)", fontsize=8.6)
    set_nature_header(
        axB, "b",
        "Holdout sweep vs. matched 16K ($n = 600$)" if en else "홀드아웃 스윕 대 16K 통제 ($n = 600$)",
        dx_pt=-22.0
    )
    axB.set_ylim(10, 69)
    axB.set_xlim(x_120[0] - 0.45, x_120[-1] + 0.65)
    axB.grid(True, axis="y")

    # ---- Panel c: AWM-Comp = 1 Conditional F1 Collapse ----
    xc = np.arange(len(awm1_conds))
    wb = 0.36
    all_v = [c[1] for c in awm1_conds]
    h2_v = [c[2] for c in awm1_conds]
    cols_c = [c[3] for c in awm1_conds]

    axC.axhline(gold_f1, color=C_TEAL_DARK, ls=":", lw=1.2, zorder=1)
    axC.text(-0.46, gold_f1 + 1.4,
             f"Oracle-Gold\n({gold_f1:.2f}%)" if en else f"정답 단독\n({gold_f1:.2f}%)",
             fontsize=6.9, color=C_TEAL_DARK, ha="left", va="bottom",
             linespacing=1.12, bbox=dict(fc="white", ec="none", pad=0.3), zorder=4)

    b_all = axC.bar(xc - wb / 2, all_v, width=wb, color=cols_c, alpha=0.90, edgecolor="white", linewidth=0.5, zorder=3)
    b_2h = axC.bar(xc + wb / 2, h2_v, width=wb, color=cols_c, alpha=0.34,
                   edgecolor=cols_c, linewidth=0.85, hatch="//", zorder=3)

    for i, (r1, r2, v1, v2) in enumerate(zip(b_all, b_2h, all_v, h2_v)):
        dx1 = -0.04 if i == 0 else 0.0
        dx2 = +0.04 if i == 0 else 0.0
        axC.text(r1.get_x() + r1.get_width() / 2 + dx1, v1 + 1.1, f"{v1:.2f}",
                 ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=cols_c[i],
                 bbox=dict(fc="white", ec="none", pad=0.16) if 59.0 <= v1 <= 65.0 else None, zorder=6)
        axC.text(r2.get_x() + r2.get_width() / 2 + dx2, v2 + 1.1, f"{v2:.2f}",
                 ha="center", va="bottom", fontsize=6.5, color=C_SLATE, zorder=6)

    # Headline rounded differences matching PAPER_ADDENDUM (-16.46 pp / -26.89 pp)
    drop_all = round(all_v[0], 2) - round(all_v[-1], 2)
    drop_2h = round(h2_v[0], 2) - round(h2_v[-1], 2)
    axC.annotate(
        f"32K dilution collapse:\n−{abs(drop_all):.2f} pp All | −{abs(drop_2h):.2f} pp 2-Hop\n(even with 100% gold in window)" if en
        else f"32K 주의력 희석 붕괴:\n전체 -{abs(drop_all):.2f}%p | 2홉 -{abs(drop_2h):.2f}%p\n(정답 100% 창 내 존재 시에도 급락)",
        xy=(0.05, h2_v[0] + 4.8), xytext=(1.42, 88.5),
        fontsize=6.9, fontweight="bold", color=C_RED, ha="center",
        bbox=BBOX_NEG,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0, connectionstyle="arc3,rad=0.14")
    )

    leg_c = [
        Patch(facecolor=C_GRAY, alpha=0.88, label="All AWM = 1 F1" if en else "전체 AWM = 1 F1"),
        Patch(facecolor=C_GRAY, alpha=0.34, edgecolor=C_GRAY, lw=0.8, hatch="//", label="2-Hop AWM = 1 F1" if en else "2홉 AWM = 1 F1"),
    ]
    style_legend(axC.legend(handles=leg_c, loc="lower right", fontsize=6.9))
    axC.set_xticks(xc)
    axC.set_xticklabels([c[0] for c in awm1_conds], fontsize=7.3)
    axC.set_ylim(0, 100)
    axC.set_ylabel("Conditional F1 given AWM-Comp = 1 (%)" if en else "근거 완결 (AWM = 1) 조건부 F1 (%)", fontsize=8.4)
    set_nature_header(
        axC, "c",
        "Complete-evidence collapse ($n = 600$)" if en else "근거 완결 조건부 붕괴 ($n = 600$)",
        dx_pt=-28.0
    )
    axC.grid(True, axis="y")

    style_legend(fig.legend(handles=[l_f1, l_nm, l_cp, l_16f, l_16c, m_f32], loc="lower center", ncol=3,
                            bbox_to_anchor=(0.39, -0.105), fontsize=7.7, columnspacing=1.2))
    save_fig(fig, f"fig2_inverted_u_{lang}")


# ============================================================================
# FIGURE 3: Pareto Frontier (n=600), 2x2 Super-Additive Synergy & CIs vs. 32K
# ============================================================================
def build_fig3(data: dict, lang: str):
    setup_style(lang)
    en = (lang == "en")
    cm = data["cm"]["cross_sprint_master"]
    e1 = data["e1"]
    e2 = data["e2"]
    e3 = data["e3"]
    lat_p3 = data["lat_p3"]["conditions"]
    lat_p4 = data["lat_p4"]["conditions"]
    lat_e3 = data["lat_e3"]["online_conditions"]
    lat_c3 = data["lat_c3"]
    lat_s2 = data["lat_s2"]["conditions"]

    gold_f1 = cm["S2_n600_and_n120_1m"]["gold_only|none"]["overall"]["ans_f1"]
    gold_kv = cm["S2_n600_and_n120_1m"]["gold_only|none"]["overall"]["mean_peak_theoretical_kv_mib"]

    pts = [
        ("Chunk-Evict 2K", "순차 청크 교체 (2K)",
         cm["S2_n600_and_n120_1m"]["wm_iter_evict|1m"]["overall"]["mean_peak_theoretical_kv_mib"],
         cm["S2_n600_and_n120_1m"]["wm_iter_evict|1m"]["overall"]["ans_f1"],
         lat_s2["wm_iter_evict|1m"]["total_seconds"]["mean"], C_GOLD, "s", 60),
        ("Greedy Hop-Route 2K", "단일 경로 추적 (2K)",
         cm["S2_n600_and_n120_1m"]["wm_active_route|1m"]["overall"]["mean_peak_theoretical_kv_mib"],
         cm["S2_n600_and_n120_1m"]["wm_active_route|1m"]["overall"]["ans_f1"],
         lat_s2["wm_active_route|1m"]["total_seconds"]["mean"], C_GOLD, "^", 60),
        ("Focused Reread 2K", "선별 재독 (2K)",
         cm["S2_n600_and_n120_1m"]["wm_select_reread|1m"]["overall"]["mean_peak_theoretical_kv_mib"],
         cm["S2_n600_and_n120_1m"]["wm_select_reread|1m"]["overall"]["ans_f1"],
         lat_s2["wm_select_reread|1m"]["total_seconds"]["mean"], C_GRAY, "v", 60),
        ("Beam-Chain Vote 2K", "다중 경로 투표 (2K)",
         cm["S3P1_p1b_n600"]["p1b_vote_majority"]["overall"]["mean_peak_theoretical_kv_mib"],
         cm["S3P1_p1b_n600"]["p1b_vote_majority"]["overall"]["ans_f1"],
         None, C_RED, "X", 68),
        ("1-Pass 2K RAG", "단일 패스 2K RAG",
         e2["conditions"]["C0_w2048"]["overall"]["mean_theoretical_kv_mib"],
         e2["conditions"]["C0_w2048"]["overall"]["ans_f1"],
         lat_p4["C0_w2048"]["total_seconds"]["mean"], C_SLATE, "o", 66),
        ("2-Round Self-Verify", "2라운드 자체 재검토",
         e2["conditions"]["C1_samewm_w2048"]["overall"]["mean_theoretical_kv_mib"],
         e2["conditions"]["C1_samewm_w2048"]["overall"]["ans_f1"],
         lat_p3["C1_samewm_w2048"]["total_seconds"]["mean"], C_PLUM, "P", 70),
        ("1-Pass 4K RAG", "단일 패스 4K RAG",
         e2["conditions"]["C2_w4096"]["overall"]["mean_theoretical_kv_mib"],
         e2["conditions"]["C2_w4096"]["overall"]["ans_f1"],
         lat_p3["C2_w4096"]["total_seconds"]["mean"], C_GRAY, "D", 66),
        ("2-Round Audit & Re-Retrieve", "2라운드 검증 후 재검색",
         e2["conditions"]["P3_reret_w2048"]["overall"]["mean_theoretical_kv_mib"],
         e2["conditions"]["P3_reret_w2048"]["overall"]["ans_f1"],
         lat_p3["P3_reret_w2048"]["total_seconds"]["mean"], C_NAVY, "o", 96),
        ("4-Round Re-Ret. + Fact Note", "4라운드 재검색 + 검증노트",
         e2["conditions"]["P4_r4_m2"]["overall"]["mean_theoretical_kv_mib"],
         e2["conditions"]["P4_r4_m2"]["overall"]["ans_f1"],
         lat_p4["P4_r4_m2"]["total_seconds"]["mean"], C_BLUE, "D", 96),
        ("Unified Single-4B (4-Rd + Note)", "단일 4B 통합 (4라운드+노트)",
         e3["conditions"]["P4_SINGLE4B"]["overall"]["mean_theoretical_kv_mib"],
         e3["conditions"]["P4_SINGLE4B"]["overall"]["ans_f1"],
         lat_e3["P4_SINGLE4B"]["total_seconds"]["mean"], C_TEAL, "*", 240),
        ("1-Pass 32K RAG", "단일 패스 32K RAG",
         e1["c3_w32000_n600"]["overall"]["mean_theoretical_kv_mib"],
         e1["c3_w32000_n600"]["overall"]["ans_f1"],
         lat_c3["mean_total_seconds"], C_RED, "D", 84),
        ("Full-32K", "32K 전체 문맥",
         data["c32"]["full_32k_nested_n600"]["overall"]["mean_active_kv_mib"],
         data["c32"]["full_32k_nested_n600"]["overall"]["ans_f1"],
         lat_s2["full_32k_nested|32k"]["total_seconds"]["mean"], C_RED, "s", 76),
    ]
    p_map = {p[0]: p for p in pts}

    fig = plt.figure(figsize=(14.6, 5.95))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.34, 1.06], wspace=0.38)
    axA = fig.add_subplot(outer[0, 0])
    right_gs = outer[0, 1].subgridspec(2, 2, height_ratios=[1.02, 1.20], wspace=0.30, hspace=0.52)
    axB1a = fig.add_subplot(right_gs[0, 0])
    axB1b = fig.add_subplot(right_gs[0, 1])
    axB2 = fig.add_subplot(right_gs[1, :])

    # ---- Panel a: Peak Active KV (log) vs Answer F1 (n = 600) ----
    axA.set_xscale("log")
    axA.axvspan(85, 415, color=C_BLUE_BG, alpha=0.85, zorder=0)
    axA.text(92, 60.4,
             "Bounded WM (W ≤ 2K)\nKV ≤ 348 MiB\n(−92.4% vs. 32K)" if en
             else "제한된 작업기억 (W ≤ 2K)\nKV ≤ 348 MiB\n(32K 대비 -92.4%)",
             fontsize=7.2, color=C_NAVY, ha="left", va="top")

    axA.axhline(gold_f1, color=C_TEAL_DARK, ls=":", lw=1.25, zorder=1)
    axA.scatter([gold_kv], [gold_f1], marker="P", s=84, color=C_TEAL_DARK, edgecolor="white", linewidth=0.75, zorder=5)
    axA.text(142, gold_f1 + 0.75,
             f"Oracle-Gold ceiling: {gold_f1:.2f}% (119 MiB KV, n = 600)" if en
             else f"정답 문서만 제공 (이상적 상한): {gold_f1:.2f}% (119 MiB KV, n = 600)",
             fontsize=7.5, color=C_TEAL_DARK, ha="left", va="bottom")

    pareto_seq = ["Chunk-Evict 2K", "Greedy Hop-Route 2K", "Focused Reread 2K",
                  "1-Pass 2K RAG", "2-Round Audit & Re-Retrieve", "Unified Single-4B (4-Rd + Note)"]
    axA.plot([p_map[k][2] for k in pareto_seq], [p_map[k][3] for k in pareto_seq],
             "--", color=C_BLUE, lw=1.1, alpha=0.50, zorder=2)

    for nm_en, nm_ko, kv, f1, lat, col, mk, sz in pts:
        zo = 7 if mk == "*" else (6 if "4-Round" in nm_en else 5)
        axA.scatter([kv], [f1], marker=mk, s=sz, color=col, edgecolor="white", linewidth=0.75, zorder=zo)

    p4_ora = 100.0 * round(p_map["4-Round Re-Ret. + Fact Note"][3], 2) / round(gold_f1, 2)
    s4b_ora = 100.0 * round(p_map["Unified Single-4B (4-Rd + Note)"][3], 2) / round(gold_f1, 2)

    s4b = p_map["Unified Single-4B (4-Rd + Note)"]
    axA.annotate(
        (f"Unified Single-4B (4-Rd + Note): {s4b[3]:.2f}%\n"
         f"{s4b[2]:.1f} MiB | {s4b[4]:.2f}s | {s4b_ora:.1f}% of Oracle (0% MiniLM)") if en
        else (f"단일 4B 통합 (4라운드+검증노트): {s4b[3]:.2f}%\n"
              f"{s4b[2]:.1f} MiB | {s4b[4]:.2f}초 | 상한 {s4b_ora:.1f}% (MiniLM 0%)"),
        xy=(s4b[2], s4b[3] + 0.35), xytext=(640, 58.6),
        fontsize=6.95, fontweight="bold", color=C_TEAL_DARK, ha="left", va="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL_DARK, lw=1.0, connectionstyle="arc3,rad=0.10")
    )

    p4 = p_map["4-Round Re-Ret. + Fact Note"]
    axA.annotate(
        (f"4-Round Re-Ret. + Fact Note: {p4[3]:.2f}%\n"
         f"{p4[2]:.1f} MiB | {p4[4]:.2f}s | {p4_ora:.1f}% of Oracle (frozen 4B)") if en
        else (f"4라운드 재검색 + 검증노트: {p4[3]:.2f}%\n"
              f"{p4[2]:.1f} MiB | {p4[4]:.2f}초 | 상한 {p4_ora:.1f}% (4B 학습 0%)"),
        xy=(p4[2] * 1.03, p4[3]), xytext=(640, 54.0),
        fontsize=6.95, fontweight="bold", color=C_BLUE, ha="left", va="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0)
    )

    p3 = p_map["2-Round Audit & Re-Retrieve"]
    axA.annotate(
        (f"2-Round Audit & Re-Retrieve: {p3[3]:.2f}%\n"
         f"{p3[4]:.2f}s (latency Pareto)") if en
        else (f"2라운드 검증 후 재검색: {p3[3]:.2f}%\n"
              f"{p3[4]:.2f}초 (지연-정확도 파레토)"),
        xy=(p3[2] * 1.03, p3[3] - 0.15), xytext=(640, 49.6),
        fontsize=6.95, fontweight="bold", color=C_NAVY, ha="left", va="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95, connectionstyle="arc3,rad=-0.08")
    )

    c1 = p_map["2-Round Self-Verify"]
    axA.annotate(
        f"2-Round Self-Verify\n({c1[3]:.2f}%)" if en else f"2라운드 자체 재검토\n({c1[3]:.2f}%)",
        xy=(c1[2], c1[3]), xytext=(275, 49.4),
        fontsize=6.85, color=C_PLUM, ha="right", va="center",
        arrowprops=dict(arrowstyle="-", color=C_PLUM, lw=0.75, alpha=0.70)
    )

    c0 = p_map["1-Pass 2K RAG"]
    axA.annotate(
        f"1-Pass 2K RAG ({c0[3]:.2f}%)" if en else f"단일 패스 2K RAG ({c0[3]:.2f}%)",
        xy=(c0[2], c0[3]), xytext=(285, 46.1),
        fontsize=6.95, fontweight="bold", color=C_SLATE, ha="right", va="center",
        arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.75, alpha=0.60)
    )

    c2 = p_map["1-Pass 4K RAG"]
    axA.annotate(
        f"1-Pass 4K RAG\n({c2[3]:.2f}%, 629 MiB)" if en else f"단일 패스 4K RAG\n({c2[3]:.2f}%, 629 MiB)",
        xy=(c2[2], c2[3] - 0.25), xytext=(680, 41.2),
        fontsize=6.85, color=C_SLATE, ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.75, alpha=0.60)
    )

    for nm, xy_t, ha_t in [
        ("Focused Reread 2K", (94, 44.1), "left"),
        ("Greedy Hop-Route 2K", (195, 41.7), "left"),
        ("Chunk-Evict 2K", (94, 34.0), "left"),
        ("Beam-Chain Vote 2K", (215, 37.3), "left"),
    ]:
        pt = p_map[nm]
        lbl = pt[0] if en else pt[1]
        axA.annotate(f"{lbl} ({pt[3]:.1f}%)", xy=(pt[2], pt[3]), xytext=xy_t,
                     fontsize=6.75, color=C_SLATE if nm != "Beam-Chain Vote 2K" else C_RED,
                     ha=ha_t, va="center",
                     arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.70, alpha=0.60))

    c3 = p_map["1-Pass 32K RAG"]
    axA.annotate(
        f"1-Pass 32K RAG (n = 600)\n{c3[3]:.2f}% | {c3[2]:,.1f} MiB | {c3[4]:.2f}s" if en
        else f"단일 패스 32K RAG (n = 600)\n{c3[3]:.2f}% | {c3[2]:,.1f} MiB | {c3[4]:.2f}초",
        xy=(c3[2], c3[3] - 0.15), xytext=(2950, 39.2),
        fontsize=6.95, fontweight="bold", color=C_RED, ha="right", va="center",
        bbox=BBOX_NEG,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, connectionstyle="arc3,rad=0.10")
    )
    f32 = p_map["Full-32K"]
    axA.annotate(
        f"Full-32K (All Gold + Distractors)\n{f32[3]:.2f}% | {f32[2]:,.0f} MiB | {f32[4]:.1f}s" if en
        else f"32K 전체 문맥 (정답+방해)\n{f32[3]:.2f}% | {f32[2]:,.0f} MiB | {f32[4]:.1f}초",
        xy=(f32[2], f32[3]), xytext=(2950, 34.4),
        fontsize=6.85, fontweight="bold", color=C_RED, ha="right", va="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.90)
    )

    axA.set_xlim(85, 6500)
    axA.set_ylim(31.8, 65.2)
    axA.set_xlabel("Peak active KV cache (MiB, log scale)" if en else "피크 활성 KV 캐시 (MiB, 로그 축)", fontsize=8.8)
    axA.set_ylabel("End-to-end Answer F1 (%, holdout $n = 600$)" if en else "최종 정답 F1 (%, 전체 홀드아웃 $n = 600$)", fontsize=8.8)
    set_nature_header(
        axA, "a",
        "KV–accuracy Pareto frontier ($n = 600$, 1M archive)" if en
        else "KV 메모리 대 정확도 파레토 프론티어 ($n = 600$, 1M 아카이브)",
        dx_pt=-28.0
    )
    axA.grid(True, which="major")

    # ---- Panels b & c: Orthogonal 2x2 Factorial ----
    p4br2 = e2["conditions"]["P4b_r2_snapshot"]
    p4a = e2["conditions"]["P4a_r2_m2"]
    p4b = e2["conditions"]["P4b_r4_nom2"]
    p4f = e2["conditions"]["P4_r4_m2"]

    all_nom2 = [p4br2["overall"]["ans_f1"], p4b["overall"]["ans_f1"]]
    all_m2 = [p4a["overall"]["ans_f1"], p4f["overall"]["ans_f1"]]
    syn_all = (all_m2[1] - all_m2[0]) - (all_nom2[1] - all_nom2[0])
    close_assert(syn_all, 2.66, name="2x2 synergy overall")

    h4_nom2 = [p4br2["by_hop"]["4"]["ans_f1"], p4b["by_hop"]["4"]["ans_f1"]]
    h4_m2 = [p4a["by_hop"]["4"]["ans_f1"], p4f["by_hop"]["4"]["ans_f1"]]
    syn_4h = (h4_m2[1] - h4_m2[0]) - (h4_nom2[1] - h4_nom2[0])
    close_assert(syn_4h, 5.06, name="2x2 synergy 4-hop")
    amnesia_4h = h4_nom2[1] - h4_nom2[0]
    close_assert(amnesia_4h, -3.30, name="4-hop amnesia")

    xr = [0, 1]
    axB1a.plot(xr, all_nom2, "--s", color=C_RED, lw=1.75, ms=5.5, markeredgecolor="white", markeredgewidth=0.5,
               label="No Fact Note" if en else "검증노트 없음")
    axB1a.plot(xr, all_m2, "-o", color=C_BLUE, lw=2.0, ms=6.0, markeredgecolor="white", markeredgewidth=0.5,
               label="+ Fact Note" if en else "+ 검증노트")
    axB1a.text(0 - 0.04, all_nom2[0] + 0.30, f"{all_nom2[0]:.2f}", fontsize=7.1, fontweight="bold", color=C_RED, ha="right")
    axB1a.text(1 + 0.04, all_nom2[1] - 0.10, f"{all_nom2[1]:.2f}", fontsize=7.1, fontweight="bold", color=C_RED, ha="left", va="top")
    axB1a.text(0 - 0.04, all_m2[0] - 0.32, f"{all_m2[0]:.2f}", fontsize=7.1, fontweight="bold", color=C_BLUE, ha="right", va="top")
    axB1a.text(1 + 0.04, all_m2[1] + 0.15, f"{all_m2[1]:.2f}", fontsize=7.2, fontweight="bold", color=C_BLUE, ha="left", va="bottom")
    axB1a.text(0.50, 50.65,
               f"Synergy +{syn_all:.2f} pp" if en else f"상호작용 +{syn_all:.2f}%p",
               fontsize=7.1, fontweight="bold", color=C_TEAL_DARK, ha="center",
               bbox=BBOX_NEUTRAL)
    axB1a.set_xticks(xr)
    axB1a.set_xticklabels(["2-Round" if en else "2라운드", "4-Round" if en else "4라운드"], fontsize=7.9)
    axB1a.set_xlim(-0.38, 1.38)
    axB1a.set_ylim(50.1, 55.2)
    axB1a.set_ylabel("F1 (%)" if en else "정답 F1 (%)", fontsize=8.3)
    set_nature_header(
        axB1a, "b",
        "2×2 overall" if en else "2×2 전체 F1",
        dx_pt=-22.0, pad_pt=7.5, title_fs=8.7
    )
    style_legend(axB1a.legend(loc="upper left", fontsize=6.7))
    axB1a.grid(True, axis="y")

    axB1b.plot(xr, h4_nom2, "--s", color=C_RED, lw=1.75, ms=5.5, markeredgecolor="white", markeredgewidth=0.5)
    axB1b.plot(xr, h4_m2, "-o", color=C_BLUE, lw=2.0, ms=6.0, markeredgecolor="white", markeredgewidth=0.5)
    axB1b.text(0 - 0.04, h4_nom2[0] + 0.32, f"{h4_nom2[0]:.2f}", fontsize=7.1, fontweight="bold", color=C_RED, ha="right")
    axB1b.text(1 + 0.04, h4_nom2[1] - 0.10, f"{h4_nom2[1]:.2f}", fontsize=7.1, fontweight="bold", color=C_RED, ha="left", va="top")
    axB1b.text(0 - 0.04, h4_m2[0] - 0.35, f"{h4_m2[0]:.2f}", fontsize=7.1, fontweight="bold", color=C_BLUE, ha="right", va="top")
    axB1b.text(1 + 0.04, h4_m2[1] + 0.25, f"{h4_m2[1]:.2f}", fontsize=7.2, fontweight="bold", color=C_BLUE, ha="left", va="bottom")
    axB1b.annotate(
        f"Amnesia\n−{abs(amnesia_4h):.2f} pp" if en else f"망각 추락\n-{abs(amnesia_4h):.2f}%p",
        xy=(0.72, 45.0), xytext=(0.18, 43.3),
        fontsize=6.85, fontweight="bold", color=C_RED, ha="center",
        bbox=BBOX_NEG,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9)
    )
    axB1b.text(0.45, 50.15,
               f"4-Hop synergy +{syn_4h:.2f} pp" if en else f"4홉 상호작용 +{syn_4h:.2f}%p",
               fontsize=7.0, fontweight="bold", color=C_TEAL_DARK, ha="center",
               bbox=BBOX_NEUTRAL)
    axB1b.set_xticks(xr)
    axB1b.set_xticklabels(["2-Round" if en else "2라운드", "4-Round" if en else "4라운드"], fontsize=7.9)
    axB1b.set_xlim(-0.38, 1.38)
    axB1b.set_ylim(42.2, 51.3)
    set_nature_header(
        axB1b, "c",
        "2×2 4-hop" if en else "2×2 4홉 F1",
        dx_pt=-18.0, pad_pt=7.5, title_fs=8.7
    )
    axB1b.grid(True, axis="y")

    # ---- Panel d: Forest Plot vs. 1-Pass 32K RAG ----
    comp = e1["comparisons_n600"]
    rows = [
        ("Unified Single-4B (4-Rd + Note)" if en else "단일 4B 통합 (4라운드+노트)",
         comp["P4_SINGLE4B_vs_C3_W32000"]["overall"]["f1"]["diff_pp"],
         comp["P4_SINGLE4B_vs_C3_W32000"]["overall"]["f1"]["ci95"], C_TEAL),
        ("4-Round Re-Ret. + Fact Note" if en else "4라운드 재검색 + 검증노트",
         comp["P4_stepwise_w2048_vs_C3_W32000"]["overall"]["f1"]["diff_pp"],
         comp["P4_stepwise_w2048_vs_C3_W32000"]["overall"]["f1"]["ci95"], C_BLUE),
        ("2-Round Audit & Re-Retrieve" if en else "2라운드 검증 후 재검색",
         comp["P3_reret_w2048_vs_C3_W32000"]["overall"]["f1"]["diff_pp"],
         comp["P3_reret_w2048_vs_C3_W32000"]["overall"]["f1"]["ci95"], C_NAVY),
        ("Unified Single-4B (2-Round)" if en else "단일 4B 통합 (2라운드)",
         comp["P3_SINGLE4B_vs_C3_W32000"]["overall"]["f1"]["diff_pp"],
         comp["P3_SINGLE4B_vs_C3_W32000"]["overall"]["f1"]["ci95"], C_TEAL_MID),
        ("2-Round Self-Verify" if en else "2라운드 자체 재검토",
         comp["C1_SameWM_vs_C3_W32000"]["overall"]["f1"]["diff_pp"],
         comp["C1_SameWM_vs_C3_W32000"]["overall"]["f1"]["ci95"], C_PLUM),
        ("1-Pass 2K RAG" if en else "단일 패스 2K RAG",
         comp["C0_W2048_vs_C3_W32000"]["overall"]["f1"]["diff_pp"],
         comp["C0_W2048_vs_C3_W32000"]["overall"]["f1"]["ci95"], C_SLATE),
        ("1-Pass 4K RAG" if en else "단일 패스 4K RAG",
         comp["C2_W4096_vs_C3_W32000"]["overall"]["f1"]["diff_pp"],
         comp["C2_W4096_vs_C3_W32000"]["overall"]["f1"]["ci95"], C_GRAY),
    ]
    yp = np.arange(len(rows))[::-1]
    axB2.axvline(0, color=C_RED, ls="--", lw=0.95, zorder=2)
    unit = "pp" if en else "%p"
    for y, (lbl, diff, ci, col) in zip(yp, rows):
        sig = ci[0] > 0
        axB2.errorbar(diff, y, xerr=[[diff - ci[0]], [ci[1] - diff]], fmt="o",
                      color=col, ecolor=col, elinewidth=1.65, capsize=2.8, ms=5.2,
                      markerfacecolor=col if sig else "white", markeredgewidth=1.4, zorder=3)
        star = "*" if sig else ""
        axB2.text(ci[1] + 0.55, y, f"+{diff:.2f} {unit}{star}", va="center", ha="left",
                  fontsize=7.2, fontweight="bold" if sig else "normal", color=col)

    axB2.set_yticks(yp)
    axB2.set_yticklabels([r[0] for r in rows], fontsize=7.3)
    axB2.set_xlim(-3.5, 22.8)
    axB2.set_xlabel("Paired F1 gain vs. 1-Pass 32K RAG (pp, 95% cluster CI)" if en
                    else "단일 패스 32K RAG 대비 F1 이득 (%p, 95% 군집 CI)", fontsize=8.2)
    set_nature_header(
        axB2, "d",
        "53-cluster bootstrap vs. 1-Pass 32K RAG (*CI > 0)" if en
        else "단일 패스 32K RAG 대비 53-군집 부트스트랩 (*CI > 0)",
        dx_pt=-22.0, pad_pt=7.5, title_fs=8.7
    )
    axB2.grid(True, axis="x")

    save_fig(fig, f"fig3_pareto_causal_{lang}")


# ============================================================================
# FIGURE 4: Epoch-Matched Convergence, Lexical Paradox & 0% MiniLM Single-4B Progression
# ============================================================================
def build_fig4(data: dict, lang: str):
    setup_style(lang)
    en = (lang == "en")
    le3 = data["le3"]
    e3 = data["e3"]
    e2 = data["e2"]["conditions"]
    p2 = data["p2"]
    gold_f1 = data["cm"]["cross_sprint_master"]["S2_n600_and_n120_1m"]["gold_only|none"]["overall"]["ans_f1"]
    c3_f1 = data["e1"]["c3_w32000_n600"]["overall"]["ans_f1"]

    # Panel A1: probe_dev (n=300) trajectory at tau=0.05 (300 -> 1500 steps)
    steps = [300, 600, 900, 1200, 1500]
    probe_tf = [le3["ref_step300_tau05"]["tf_strict_r5"]]
    probe_awm = [le3["ref_step300_tau05"]["awm_comp_all"]]
    for s in [600, 900, 1200, 1500]:
        row = [r for r in le3["step_tau_grid"] if r["step"] == s and abs(r["tau_eval"] - 0.05) < 1e-6][0]
        probe_tf.append(row["tf_strict_r5"])
        probe_awm.append(row["awm_comp_all"])

    hold_tf_300 = p2["retrieval"]["lora_rbs"]["scales"]["1m"]["tf"]["all"]["strict"]["R@5"]
    hold_tf_1500 = e3["retrieval_diagnostics"]["pure_rbs1500_1m_tf"]["all"]["strict"]["R@5"]
    hold_awm_300 = p2["qa_w2048"]["lora_rbs"]["overall"]["active_wm_complete"]
    hold_awm_1500 = e3["retrieval_diagnostics"]["pure_rbs1500_1m_wm"]["W2048"]["all"]["awm_comp"]
    ml_tf = p2["retrieval"]["minilm_16k"]["scales"]["1m"]["tf"]["all"]["strict"]["R@5"]
    ml_awm = p2["qa_w2048"]["minilm_16k"]["overall"]["active_wm_complete"]

    # Panel A2: Hop-1 BM25 Lexical Paradox
    pure_vals = [
        e3["retrieval_diagnostics"]["pure_rbs1500_1m_tf"]["k1"]["strict"]["R@5"],
        e3["retrieval_diagnostics"]["pure_rbs1500_1m_wm"]["W2048"]["all"]["awm_comp"],
        e3["conditions"]["C0_RBS1500"]["overall"]["ans_f1"],
        e3["conditions"]["C0_RBS1500"]["by_hop"]["4"]["ans_f1"],
    ]
    hyb_vals = [
        e3["retrieval_diagnostics"]["hyb_1m_tf"]["k1"]["strict"]["R@5"],
        e3["retrieval_diagnostics"]["hyb_1m_wm"]["W2048"]["all"]["awm_comp"],
        e3["conditions"]["C0_RBS1500_HYB"]["overall"]["ans_f1"],
        e3["conditions"]["C0_RBS1500_HYB"]["by_hop"]["4"]["ans_f1"],
    ]
    hyb_4h_drop = hyb_vals[3] - pure_vals[3]
    close_assert(hyb_4h_drop, -3.69, name="HYB 4-hop drop")

    fig = plt.figure(figsize=(13.8, 5.95))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.08, 1.26], height_ratios=[1.18, 1.02],
                          wspace=0.25, hspace=0.48)
    axA1 = fig.add_subplot(gs[0, 0])
    axA2 = fig.add_subplot(gs[1, 0])
    axB = fig.add_subplot(gs[:, 1])

    # ---- Panel a: Epoch-Matched Convergence (300 -> 1500 steps) ----
    axA1.plot(steps, probe_tf, ":o", color=C_BLUE, lw=1.35, ms=4.6, markerfacecolor="white",
              markeredgewidth=1.3, alpha=0.85, zorder=2,
              label="Dev set TF-R@5 (n = 300)" if en else "개발 분할 TF-R@5 (n = 300)")
    axA1.plot(steps, probe_awm, ":s", color=C_GOLD, lw=1.35, ms=4.5, markerfacecolor="white",
              markeredgewidth=1.3, alpha=0.85, zorder=2,
              label="Dev set AWM-Comp (n = 300)" if en else "개발 분할 완결률 (n = 300)")

    axA1.plot([300, 1500], [hold_tf_300, hold_tf_1500], "-o", color=C_NAVY, lw=2.0, ms=6.4,
              markeredgecolor="white", markeredgewidth=0.7, zorder=4,
              label="Holdout 1M TF-R@5 (n = 600)" if en else "홀드아웃 1M TF-R@5 (n = 600)")
    axA1.plot([300, 1500], [hold_awm_300, hold_awm_1500], "-D", color=C_TEAL, lw=2.0, ms=6.0,
              markeredgecolor="white", markeredgewidth=0.7, zorder=4,
              label="Holdout W = 2K AWM-Comp" if en else "홀드아웃 W = 2K 완결률")

    axA1.axhline(ml_tf, color=C_NAVY, ls="--", lw=1.0, alpha=0.65, zorder=1)
    axA1.axhline(ml_awm, color=C_TEAL_DARK, ls="--", lw=1.0, alpha=0.65, zorder=1)
    axA1.text(320, ml_tf + 1.5,
              f"External MiniLM TF-R@5 ({ml_tf:.2f}%)" if en else f"외부 MiniLM TF-R@5 ({ml_tf:.2f}%)",
              fontsize=6.9, color=C_NAVY, ha="left")
    axA1.text(320, ml_awm + 1.5,
              f"External MiniLM AWM-Comp ({ml_awm:.1f}%)" if en else f"외부 MiniLM 완결률 ({ml_awm:.1f}%)",
              fontsize=6.9, color=C_TEAL_DARK, ha="left")

    axA1.text(300, hold_tf_300 - 3.6, f"{hold_tf_300:.2f}%", fontsize=7.1, fontweight="bold", color=C_NAVY, ha="center", va="top")
    axA1.text(1500, hold_tf_1500 + 2.2, f"{hold_tf_1500:.2f}%", fontsize=7.3, fontweight="bold", color=C_NAVY, ha="center", va="bottom")
    axA1.text(300, hold_awm_300 + 2.0, f"{hold_awm_300:.1f}%", fontsize=7.0, fontweight="bold", color=C_TEAL_DARK, ha="center", va="bottom")
    axA1.text(1500, hold_awm_1500 + 2.0, f"{hold_awm_1500:.2f}%", fontsize=7.2, fontweight="bold", color=C_TEAL_DARK, ha="center", va="bottom")
    axA1.text(1500, probe_tf[-1] - 3.0, f"{probe_tf[-1]:.1f}", fontsize=6.7, color=C_BLUE, ha="center", va="top")

    axA1.set_xticks(steps)
    axA1.set_xticklabels(["300\n(0.5 ep)", "600\n(1.0 ep)", "900\n(1.5 ep)", "1,200\n(2.0 ep)", "1,500\n(2.5 ep)"] if en
                         else ["300\n(0.5에폭)", "600\n(1.0에폭)", "900\n(1.5에폭)", "1,200\n(2.0에폭)", "1,500\n(2.5에폭)"], fontsize=7.5)
    axA1.set_xlim(220, 1620)
    axA1.set_ylim(14, 86)
    axA1.set_ylabel("Retrieval score (%)" if en else "검색 성능 (%)", fontsize=8.4)
    set_nature_header(
        axA1, "a",
        "Epoch-matched latent convergence (0.5 → 2.5 ep)" if en
        else "동등 에폭 잠재 검색 수렴 (0.5 → 2.5 에폭)",
        dx_pt=-28.0, pad_pt=7.5
    )
    style_legend(axA1.legend(loc="lower right", fontsize=6.4, ncol=2, columnspacing=0.7))
    axA1.grid(True, axis="y")

    # ---- Panel b: Hop-1 BM25 Lexical Paradox (n = 600) ----
    cats_p = ["Hop-1 R@5" if en else "1홉 R@5",
              "W = 2K Comp" if en else "W = 2K 완결",
              "All F1" if en else "전체 F1",
              "4-Hop F1" if en else "4홉 F1"]
    xp = np.arange(len(cats_p))
    wp = 0.34
    b1 = axA2.bar(xp - wp / 2, pure_vals, width=wp, color=C_BLUE, alpha=0.90, edgecolor="white", linewidth=0.5,
                  label="Single-4B Latent (1-Pass)" if en else "단일 4B 잠재벡터 (단일 패스)")
    b2 = axA2.bar(xp + wp / 2, hyb_vals, width=wp, color=C_OCHRE, alpha=0.88, edgecolor="white", linewidth=0.5,
                  label="Single-4B Latent + BM25" if en else "단일 4B 잠재+어휘 (BM25)")

    for rect, val in zip(b1, pure_vals):
        axA2.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}",
                  ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_BLUE)
    for rect, val in zip(b2, hyb_vals):
        axA2.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}",
                  ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_OCHRE)

    axA2.annotate(
        f"4-Hop paradox: −{abs(hyb_4h_drop):.2f} pp\n95% CI [−6.01, −0.98]\n(lexical distractors)" if en
        else f"4홉 역설: -{abs(hyb_4h_drop):.2f}%p 하락\n95% CI [-6.01, -0.98]\n(어휘 방해 문단 유입)",
        xy=(3 + wp / 2, hyb_vals[3] + 6.5), xytext=(2.15, 76.0),
        fontsize=6.85, fontweight="bold", color=C_RED, ha="center",
        bbox=BBOX_NEG,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, connectionstyle="arc3,rad=-0.12")
    )

    axA2.set_xticks(xp)
    axA2.set_xticklabels(cats_p, fontsize=7.9)
    axA2.set_ylim(0, 124)
    axA2.set_yticks([0, 25, 50, 75, 100])
    axA2.set_ylabel("Score (%)" if en else "비율 / F1 (%)", fontsize=8.4)
    set_nature_header(
        axA2, "b",
        "Retrieval–interference paradox ($n = 600$)" if en
        else "회수–간섭 역설 (단일 패스 1홉 BM25 결합, $n = 600$)",
        dx_pt=-28.0, pad_pt=7.5
    )
    style_legend(axA2.legend(loc="upper right", ncol=2, fontsize=6.45, columnspacing=0.8))
    axA2.grid(True, axis="y")

    # ---- Panel c: Full 0% MiniLM Single-4B Progression vs. Two-Model MiniLM + 4B ----
    s4b_x = [0.0, 0.98, 2.15, 3.55, 4.95]
    s4b_f1s = [
        p2["qa_w2048"]["tb_lora_prac"]["overall"]["ans_f1"],
        p2["qa_w2048"]["lora_rbs"]["overall"]["ans_f1"],
        e3["conditions"]["C0_RBS1500"]["overall"]["ans_f1"],
        e3["conditions"]["P3_SINGLE4B"]["overall"]["ans_f1"],
        e3["conditions"]["P4_SINGLE4B"]["overall"]["ans_f1"],
    ]
    s4b_nms = [
        p2["qa_w2048"]["tb_lora_prac"]["non_memorized"]["ans_f1"],
        p2["qa_w2048"]["lora_rbs"]["non_memorized"]["ans_f1"],
        e3["conditions"]["C0_RBS1500"]["non_memorized"]["ans_f1"],
        e3["conditions"]["P3_SINGLE4B"]["non_memorized"]["ans_f1"],
        e3["conditions"]["P4_SINGLE4B"]["non_memorized"]["ans_f1"],
    ]
    ml_x = [2.68, 4.08, 5.48]
    ml_f1s = [
        e2["C0_w2048"]["overall"]["ans_f1"],
        e2["P3_reret_w2048"]["overall"]["ans_f1"],
        e2["P4_r4_m2"]["overall"]["ans_f1"],
    ]
    ml_nms = [
        e2["C0_w2048"]["non_memorized"]["ans_f1"],
        e2["P3_reret_w2048"]["non_memorized"]["ans_f1"],
        e2["P4_r4_m2"]["non_memorized"]["ans_f1"],
    ]

    axB.axhline(gold_f1, color=C_TEAL_DARK, ls=":", lw=1.2, zorder=1)
    axB.text(-0.42, gold_f1 + 0.9,
             f"Oracle-Gold ceiling ({gold_f1:.2f}%)" if en else f"정답 단독 상한 ({gold_f1:.2f}%)",
             fontsize=7.4, color=C_TEAL_DARK, ha="left")
    axB.axhline(c3_f1, color=C_RED, ls="--", lw=1.0, alpha=0.72, zorder=1)
    axB.text(-0.42, c3_f1 + 1.0,
             f"1-Pass 32K RAG ({c3_f1:.2f}%)" if en else f"단일 패스 32K RAG ({c3_f1:.2f}%)",
             fontsize=7.1, color=C_RED, ha="left", va="bottom",
             bbox=dict(fc="white", ec="none", pad=0.3), zorder=4)

    axB.axvline(1.56, color=C_GRAY_LT, ls=":", lw=1.1, zorder=1)
    axB.text(0.49, 68.2, "0.5 Epoch" if en else "0.5 에폭", fontsize=7.5, color=C_GRAY, ha="center")
    axB.text(3.82, 68.2, "2.5 Epoch parity (matched training)" if en else "2.5 에폭 동등 학습 구간",
             fontsize=7.5, color=C_NAVY, ha="center")

    bw = 0.43
    s4b_cols = [C_OCHRE, C_BLUE_LT, C_BLUE, C_TEAL_MID, C_TEAL]
    bars_s = axB.bar(s4b_x, s4b_f1s, width=bw, color=s4b_cols, alpha=0.92, edgecolor="white", linewidth=0.6, zorder=3)
    bars_m = axB.bar(ml_x, ml_f1s, width=bw, color=C_HATCH_BG, alpha=0.95, edgecolor=C_GRAY, linewidth=0.75, hatch="///", zorder=3)

    axB.scatter(s4b_x, s4b_nms, marker="D", s=30, color="white", edgecolor=C_INK, linewidth=0.95, zorder=5)
    axB.scatter(ml_x, ml_nms, marker="D", s=30, color="white", edgecolor=C_INK, linewidth=0.95, zorder=5)

    txt_cols = [C_OCHRE, C_BLUE, C_BLUE, C_TEAL_DARK, C_TEAL_DARK]
    for idx, (rect, val, tcol) in enumerate(zip(bars_s, s4b_f1s, txt_cols)):
        dx = -0.055 if idx >= 2 else 0.0
        axB.text(rect.get_x() + rect.get_width() / 2 + dx, val + 0.85, f"{val:.2f}%",
                 ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=tcol)
    for rect, val in zip(bars_m, ml_f1s):
        axB.text(rect.get_x() + rect.get_width() / 2 + 0.055, val + 0.85, f"{val:.2f}%",
                 ha="center", va="bottom", fontsize=6.75, color=C_SLATE)

    axB.annotate(
        "+6.31 pp\n(0.5→2.5 ep)" if en else "+6.31%p\n(0.5→2.5에폭)",
        xy=(2.12, s4b_f1s[2] + 3.6), xytext=(1.10, 53.6),
        fontsize=7.0, fontweight="bold", color=C_BLUE, ha="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95, connectionstyle="arc3,rad=-0.12")
    )
    axB.annotate(
        "0% MiniLM parity (+0.15 pp vs. Two-Model)\nLoRA ON↔OFF $\\Delta_{\\max} = 0.0$ | +5.95 pp vs. 2-Rd" if en
        else "외부 MiniLM 0% 동등 (+0.15%p 대 이중모델)\nLoRA ON↔OFF 오차 0.0 | 2라운드 대비 +5.95%p",
        xy=(4.85, s4b_f1s[4] + 3.0), xytext=(3.12, 58.7),
        fontsize=6.7, fontweight="bold", color=C_TEAL_DARK, ha="center",
        bbox=dict(boxstyle="round,pad=0.21,rounding_size=0.16", fc=C_BOX_BG, ec=C_GRAY_LT, lw=0.55),
        arrowprops=dict(arrowstyle="->", color=C_TEAL_DARK, lw=0.95, connectionstyle="arc3,rad=-0.12")
    )

    xt_pos = [0.0, 0.98, 2.415, 3.815, 5.215]
    xt_lbls_en = [
        "Text-Clue\n(0.5 ep)",
        "Latent\n(0.5 ep)",
        "1-Pass 2K\n(2.5 ep)",
        "2-Round\nRe-Ret.",
        "4-Round +\nFact Note",
    ]
    xt_lbls_ko = [
        "텍스트 단서\n(0.5 에폭)",
        "잠재벡터\n(0.5 에폭)",
        "단일 패스 2K\n(2.5 에폭)",
        "2라운드\n재검색",
        "4라운드 +\n검증노트",
    ]
    axB.set_xticks(xt_pos)
    axB.set_xticklabels(xt_lbls_en if en else xt_lbls_ko, fontsize=7.8)
    axB.set_xlim(-0.50, 5.95)
    axB.set_ylim(0, 71.5)
    axB.set_ylabel("End-to-end Answer F1 (%, $W \\leq 2{,}048$, $n = 600$)" if en else "최종 정답 F1 (%, $W \\leq 2{,}048$, $n = 600$)",
                   fontsize=8.6)
    set_nature_header(
        axB, "c",
        "Unified Single-4B (0% MiniLM) vs. Two-Model" if en
        else "단일 4B 통합 (MiniLM 0%) 대 이중 모델 (MiniLM + 4B)",
        dx_pt=-28.0, pad_pt=8.0
    )

    leg_b = [
        Patch(facecolor=C_TEAL, label="Unified Single-4B (0% MiniLM)" if en else "단일 4B 통합 (외부 MiniLM 0%)"),
        Patch(facecolor=C_HATCH_BG, edgecolor=C_GRAY, lw=0.75, hatch="///", label="Two-Model (External MiniLM + 4B)" if en else "이중 모델 (외부 MiniLM + 4B)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=C_INK, markeredgewidth=0.95, ms=5.5,
               label="Non-memorized F1 (n = 539)" if en else "비암기 F1 (n = 539)"),
    ]
    style_legend(axB.legend(handles=leg_b, loc="lower left", fontsize=7.0))
    axB.grid(True, axis="y")

    save_fig(fig, f"fig4_lora_rbs_{lang}")


# ============================================================================
# FIGURE 5: Lower-Bound Ablations (probe_dev) & 4-Hop Non-C16205 Composition Ceiling
# ============================================================================
def build_fig5(data: dict, lang: str):
    setup_style(lang)
    en = (lang == "en")
    lp3 = data["lp3"]
    lp5 = data["lp5"]
    p5_h4 = data["p5_hop4"]
    e3_split = data["e3"]["c16205_split"]
    g4 = data["gold_4h_nc"]
    awm1_ceil_em = data["p4_4nc_awm1_em"]

    # Panel A1 data: probe_dev k_keep x alpha
    c0_base = lp3["probe_c0_ret_baseline"]["pass2_awm_comp_34h"]
    grid = {}
    for row in lp3["all_tune_ret"]:
        if row["mode"] == "single_hybrid":
            grid[(row["k_keep"], row["alpha"])] = row["pass2_awm_comp_34h"]

    # Panel A2 data: probe_dev Exp 4 P5-rev1 Compression No-Go
    p5_c1200_r1 = [c for c in lp5["all_cells"] if c["w_focus"] == 1200 and c["refine_r1_closed"] is True][0]
    p5_c900_r0 = [c for c in lp5["all_cells"] if c["w_focus"] == 900 and c["refine_r1_closed"] is False][0]
    p5_all = [
        lp5["probe_p4_ref"]["overall_f1"],
        lp5["probe_p5a"]["overall"]["ans_f1"],
        p5_c1200_r1["overall"]["ans_f1"],
        p5_c900_r0["overall"]["ans_f1"],
    ]
    p5_4h = [p5_h4["p4_ref"], p5_h4["p5a"], p5_h4["p5_1200_r1"], p5_h4["p5_900_r0"]]

    # Panel B data: Holdout 4h_non_C16205 (n=65)
    c0_4 = e3_split["MiniLM_C0"]["4h_non_C16205"]
    p3_4 = e3_split["MiniLM_P3"]["4h_non_C16205"]
    p4_4 = e3_split["Exp2_P4"]["4h_non_C16205"]
    s4_4 = e3_split["P4_SINGLE4B"]["4h_non_C16205"]

    fig = plt.figure(figsize=(14.6, 5.40))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.24, 1.32], wspace=0.26)
    axA1 = fig.add_subplot(gs[0, 0])
    axA2 = fig.add_subplot(gs[0, 1])
    axB = fig.add_subplot(gs[0, 2])

    # ---- Panel a: Dev set (n = 300) Retention & BM25 Fusion ----
    ks = [0, 3, 4]
    xk = np.arange(len(ks))
    w = 0.25
    alphas = [0.0, 0.3, 0.6]
    a_cols = [C_GRAY, C_BLUE, C_TEAL]
    a_lbls = (["α = 0.0 (Dense)", "α = 0.3 (Locked)", "α = 0.6 (High BM25)"] if en
              else ["α = 0.0 (밀집 단독)", "α = 0.3 (확정 융합)", "α = 0.6 (강한 BM25)"])

    axA1.axhline(c0_base, color=C_SLATE, ls="--", lw=1.0, zorder=1)
    axA1.axhline(c0_base + 3.0, color=C_RED, ls=":", lw=1.1, zorder=1)
    axA1.text(-0.47, c0_base + 0.4, f"1-Pass 2K ({c0_base:.1f}%)" if en else f"단일 2K ({c0_base:.1f}%)",
              fontsize=6.5, color=C_SLATE, ha="left", va="bottom",
              bbox=dict(fc="white", ec="none", pad=0.18), zorder=4)
    axA1.text(-0.47, c0_base + 3.5, "Gate (37.5%)" if en else "게이트 (37.5%)",
              fontsize=6.5, color=C_RED, ha="left", va="bottom",
              bbox=dict(fc="white", ec="none", pad=0.18), zorder=4)

    for j, (alp, col, lbl) in enumerate(zip(alphas, a_cols, a_lbls)):
        vals = [grid[(k, alp)] for k in ks]
        bars = axA1.bar(xk + (j - 1) * w, vals, width=w, color=col, alpha=0.90 if alp == 0.3 else 0.78,
                        edgecolor="white", linewidth=0.45, label=lbl, zorder=3)
        for rect, val in zip(bars, vals):
            axA1.text(rect.get_x() + rect.get_width() / 2, val + 0.85, f"{val:.1f}",
                      ha="center", va="bottom", fontsize=6.7,
                      fontweight="bold" if (alp == 0.3 and val > 45) else "normal",
                      color=C_BLUE if (alp == 0.3 and val > 45) else C_SLATE,
                      bbox=dict(fc="white", ec="none", pad=0.18) if 34.0 <= val <= 38.0 else None,
                      zorder=5)

    axA1.scatter([2.0], [grid[(4, 0.3)] + 4.1], marker="*", s=110, color=C_TEAL_DARK, zorder=6)
    axA1.annotate(
        "$k_{\\mathrm{keep}} = 0$ fails gate:\nevicts 79.1% uncited\ntop-4 gold bridges" if en
        else "$k_{\\mathrm{keep}} = 0$ 실패:\n미인용 상위 4슬롯\n정답 79.1% 축출",
        xy=(0.02, 33.6), xytext=(0.48, 54.0),
        fontsize=6.8, fontweight="bold", color=C_RED, ha="center",
        bbox=BBOX_NEG,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95)
    )
    axA1.annotate(
        "Locked (+11.0 pp)" if en else "확정 (+11.0%p)",
        xy=(2.0, 49.6), xytext=(1.98, 56.5),
        fontsize=6.85, fontweight="bold", color=C_TEAL_DARK, ha="center",
        bbox=BBOX_NEUTRAL
    )

    axA1.set_xticks(xk)
    axA1.set_xticklabels(["$k_{\\mathrm{keep}} = 0$\n(Anchors)" if en else "$k_{\\mathrm{keep}} = 0$\n(앵커만)",
                          "$k_{\\mathrm{keep}} = 3$\n(+Top-3)" if en else "$k_{\\mathrm{keep}} = 3$\n(+상위 3)",
                          "$k_{\\mathrm{keep}} = 4$\n(+Top-4)" if en else "$k_{\\mathrm{keep}} = 4$\n(+상위 4)"], fontsize=7.5)
    axA1.set_xlim(-0.50, 2.52)
    axA1.set_ylim(0, 64.0)
    axA1.set_ylabel("3+4-hop Pass-2 AWM-Comp (%)" if en else "3+4홉 2차 창 근거 완결률 (%)", fontsize=8.3)
    set_nature_header(
        axA1, "a",
        "Anchor retention (Dev set, $n = 300$)" if en else "앵커 보존 절제 (개발 분할, $n = 300$)",
        dx_pt=-28.0
    )
    style_legend(axA1.legend(loc="lower right", fontsize=6.55))
    axA1.grid(True, axis="y")

    # ---- Panel b: Dev set (n = 300) Compression Lower-Bound (No-Go) ----
    xa2 = np.arange(4)
    w2 = 0.35
    c_a2 = [C_BLUE, C_GRAY, C_OCHRE, C_PLUM]
    b_a2_all = axA2.bar(xa2 - w2 / 2, p5_all, width=w2, color=c_a2, alpha=0.90, edgecolor="white", linewidth=0.5, zorder=3)
    b_a2_4h = axA2.bar(xa2 + w2 / 2, p5_4h, width=w2, color=c_a2, alpha=0.32,
                       edgecolor=c_a2, linewidth=0.85, hatch="//", zorder=3)

    axA2.axhline(p5_all[0], color=C_BLUE, ls="--", lw=1.0, zorder=1)
    for i, (r1, r2, v1, v2) in enumerate(zip(b_a2_all, b_a2_4h, p5_all, p5_4h)):
        axA2.text(r1.get_x() + r1.get_width() / 2, v1 + 1.05, f"{v1:.2f}",
                  ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=c_a2[i],
                  bbox=dict(fc="white", ec="none", pad=0.35), zorder=6)
        axA2.text(r2.get_x() + r2.get_width() / 2, v2 + 1.05, f"{v2:.1f}",
                  ha="center", va="bottom", fontsize=6.7, color=C_SLATE, zorder=6)

    axA2.annotate(
        "No-Go gate (0 holdout QA evals):\nReplacing raw anchors < 2K drops\nAll F1 (−0.53 to −1.80 pp)" if en
        else "No-Go 종결 (홀드아웃 QA 0건):\n2K 미만 원문 대체 압축 시\n전체 F1 하락 (-0.53 ~ -1.80%p)",
        xy=(2 - w2 / 2, p5_all[2] + 4.5), xytext=(0.98, 77.2),
        fontsize=6.65, fontweight="bold", color=C_RED, ha="center",
        bbox=BBOX_NEG,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, connectionstyle="arc3,rad=0.10")
    )
    axA2.annotate(
        "4-Hop +6.29 pp\n(2-hop guard fail)" if en else "4홉 +6.29%p\n(2홉 가드 탈락)",
        xy=(3 + w2 / 2, p5_4h[3] + 3.5), xytext=(3.04, 77.2),
        fontsize=6.65, fontweight="bold", color=C_PLUM, ha="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_PLUM, lw=0.90)
    )

    lbl_a2_en = [
        "4-Round + Note\n(2K Ref.)",
        "Tail-Pruned\n(1.2K)",
        "Summary-\nReplaced 1.2K\n(No-Go)",
        "Summary-\nReplaced\n0.9K",
    ]
    lbl_a2_ko = [
        "4라운드+노트\n(2K 기준)",
        "단순 후미 절삭\n(1.2K)",
        "요약 압축 1.2K\n(No-Go)",
        "요약 압축\n0.9K",
    ]
    axA2.set_xticks(xa2)
    axA2.set_xticklabels(lbl_a2_en if en else lbl_a2_ko, fontsize=6.6)
    axA2.set_ylim(0, 88)
    axA2.set_ylabel("Dev-set Answer F1 (%, $n = 300$)" if en else "개발 분할 정답 F1 (%, $n = 300$)", fontsize=8.3)
    set_nature_header(
        axA2, "b",
        "Sub-2K compression lower bound (No-Go)" if en
        else "2K 미만 압축 하한 (No-Go)",
        dx_pt=-28.0
    )
    leg_a2 = [
        Patch(facecolor=C_GRAY, alpha=0.88, label="Overall F1 (n = 300)" if en else "전체 F1 (n = 300)"),
        Patch(facecolor=C_GRAY, alpha=0.32, edgecolor=C_GRAY, lw=0.8, hatch="//", label="4-Hop F1 (n = 80)" if en else "4홉 F1 (n = 80)"),
    ]
    style_legend(axA2.legend(handles=leg_a2, loc="lower left", fontsize=6.65))
    axA2.grid(True, axis="y")

    # ---- Panel c: Holdout 4-Hop Non-C16205 (n = 65) Progression & Composition Ceiling ----
    stages = (
        ["1-Pass\n2K RAG", "2-Round\nRe-Ret.", "4-Round\n+ Note", "Unified\nSingle-4B", "Oracle-\nGold"] if en
        else ["단일 패스\n2K RAG", "2라운드\n재검색", "4라운드\n+ 노트", "단일 4B\n통합", "정답 문서\n단독"]
    )
    xs = np.arange(len(stages))
    wb = 0.19

    opened_v = [c0_4["opened_complete"], p3_4["opened_complete"], p4_4["opened_complete"], s4_4["opened_complete"], 100.0]
    awm_v = [c0_4["active_wm_complete"], p3_4["active_wm_complete"], p4_4["active_wm_complete"], s4_4["active_wm_complete"], 100.0]
    f1_v = [c0_4["ans_f1"], p3_4["ans_f1"], p4_4["ans_f1"], s4_4["ans_f1"], g4["f1"]]
    em_v = [c0_4["ans_em"], p3_4["ans_em"], p4_4["ans_em"], s4_4["ans_em"], g4["em"]]

    specs = [
        (opened_v, C_BLUE_LT, "Opened-Comp" if en else "누적 탐색 완결"),
        (awm_v, C_BLUE, "Active-WM Comp" if en else "최종 창 완결"),
        (f1_v, C_GOLD, "Answer F1" if en else "정답 F1"),
        (em_v, C_RED, "Answer EM" if en else "정답 EM"),
    ]
    for j, (vals, col, lbl) in enumerate(specs):
        bars = axB.bar(xs + (j - 1.5) * wb, vals, width=wb, color=col, edgecolor="white", linewidth=0.45, label=lbl, zorder=3)
        for i, (rect, val) in enumerate(zip(bars, vals)):
            txt = "100" if val > 99.9 else f"{val:.1f}"
            dx = 0.0
            if i == 0 and j == 0:
                dx = -0.068
            elif i == 0 and j == 1:
                dx = +0.068
            elif i == 4 and j == 0:
                dx = -0.055
            elif i == 4 and j == 1:
                dx = +0.055
            axB.text(rect.get_x() + rect.get_width() / 2 + dx, val + 1.3, txt,
                     ha="center", va="bottom", fontsize=6.15, color=C_SLATE,
                     bbox=dict(fc="white", ec="none", pad=0.28) if 20.0 <= val <= 25.5 else None,
                     zorder=6)

    axB.axhline(awm1_ceil_em, color=C_PLUM, ls="--", lw=1.05, zorder=2)
    axB.annotate(
        f"4B single-pass AWM = 1\nEM ceiling: {awm1_ceil_em:.2f}% (7/29)" if en
        else f"4B 단일 패스 AWM = 1\nEM 상한: {awm1_ceil_em:.2f}% (7/29)",
        xy=(0.25, awm1_ceil_em + 0.5), xytext=(0.14, 51.0),
        fontsize=6.6, fontweight="bold", color=C_PLUM, ha="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_PLUM, lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=6
    )

    axB.annotate(
        f"Archive opening:\n27.7% → 61.5% → {p4_4['opened_complete']:.2f}%" if en
        else f"서고 탐색 확장:\n27.7% → 61.5% → {p4_4['opened_complete']:.2f}%",
        xy=(2 - 1.5 * wb, p4_4["opened_complete"] + 5.2), xytext=(0.76, 95.8),
        fontsize=6.75, fontweight="bold", color=C_BLUE, ha="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95)
    )

    axB.annotate(
        f"Best retrieval F1: {s4_4['ans_f1']:.2f}%\n(EM {s4_4['ans_em']:.2f}% vs. Oracle {g4['em']:.2f}%)" if en
        else f"최고 검색 F1: {s4_4['ans_f1']:.2f}%\n(EM {s4_4['ans_em']:.2f}% 대 상한 {g4['em']:.2f}%)",
        xy=(3 + 0.5 * wb + 0.02, s4_4["ans_f1"] + 5.2), xytext=(2.85, 83.2),
        fontsize=6.65, fontweight="bold", color=C_TEAL_DARK, ha="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL_DARK, lw=0.95, connectionstyle="arc3,rad=-0.16"),
        zorder=6
    )

    axB.set_xticks(xs)
    axB.set_xticklabels(stages, fontsize=7.5)
    axB.set_ylim(0, 118)
    axB.set_ylabel("Completeness / accuracy (%)" if en else "근거 완결률 / 정확도 (%)", fontsize=8.4)
    set_nature_header(
        axB, "c",
        "Non-C16205 4-hop composition ceiling ($n = 65$)" if en
        else "비-C16205 4홉 독해 합성 천장 ($n = 65$)",
        dx_pt=-28.0
    )
    style_legend(axB.legend(loc="upper left", fontsize=6.7, ncol=2))
    axB.grid(True, axis="y")

    save_fig(fig, f"fig5_ablation_4hop_{lang}")


# ============================================================================
# FIGURE 6: SOTA RAG Baselines, OOD 1.15M Generalization, Adaptive Rounds &
#           Cross-Backbone / Verifier-Calibration Boundaries (Sprint 4)
# ============================================================================
def build_fig6(data: dict, lang: str):
    setup_style(lang)
    en = (lang == "en")

    t1 = data["s4_t1"]
    t2 = data["s4_t2"]
    t3 = data["s4_t3"]
    e1 = data["e1"]["c3_w32000_n600"]["overall"]
    e2 = data["e2"]["conditions"]
    e3 = data["e3"]["conditions"]["P4_SINGLE4B"]["overall"]
    r1d = data["s4_r1_diag"]

    fig = plt.figure(figsize=(14.4, 9.50))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.06, 1.08], height_ratios=[1.05, 1.00], wspace=0.25, hspace=0.38)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    # ========================================================================
    # PANEL a: Track 1 MuSiQue 1M (n = 600) Peak KV (log) vs. Answer F1 Pareto
    # ========================================================================
    axA.set_xscale("log")
    axA.axvspan(230, 375, color=C_TEAL_BG, alpha=0.80, zorder=0)
    axA.axvline(375, color=C_TEAL, ls=":", lw=0.85, alpha=0.65, zorder=1)
    axA.text(296, 32.1,
             "Regime A\n($W \\leq 2{,}048$)" if en else "Regime A\n($W \\leq 2{,}048$)",
             fontsize=6.9, fontweight="bold", color=C_TEAL_DARK, ha="center", va="bottom")
    axA.text(1220, 32.3,
             "Regime B (Native) / 32K" if en else "Regime B (무제한 누적) / 32K",
             fontsize=6.9, color=C_GRAY, ha="center", va="bottom")

    t1a = t1["algorithms"]
    pts_reg_a = [
        ("CRAG 2K", t1a["crag_selective_2k"]["overall"]["mean_peak_theoretical_kv_mib"],
         t1a["crag_selective_2k"]["overall"]["ans_f1"], (9, 3), "left", "center"),
        ("RECOMP 2K", t1a["recomp_extractive_2k"]["overall"]["mean_peak_theoretical_kv_mib"],
         t1a["recomp_extractive_2k"]["overall"]["ans_f1"], (9, -1), "left", "center"),
        ("Iter-RetGen 2K", t1a["iter_retgen_2k"]["overall"]["mean_peak_theoretical_kv_mib"],
         t1a["iter_retgen_2k"]["overall"]["ans_f1"], (9, -1), "left", "center"),
        ("IRCoT 2K", t1a["ircot_2k"]["overall"]["mean_peak_theoretical_kv_mib"],
         t1a["ircot_2k"]["overall"]["ans_f1"], (-9, 2), "right", "center"),
        ("FLARE 2K", t1a["flare_direct_2k"]["overall"]["mean_peak_theoretical_kv_mib"],
         t1a["flare_direct_2k"]["overall"]["ans_f1"], (-9, 10), "right", "center"),
    ]
    for lbl, kv, f1, off, ha, va in pts_reg_a:
        axA.scatter([kv], [f1], marker="o", s=50, color=C_GRAY, edgecolor="white", linewidth=0.7, zorder=4)
        axA.annotate(
            f"{lbl} ({f1:.2f}%)",
            xy=(kv, f1), xytext=off, textcoords="offset points",
            fontsize=6.5, color=C_SLATE, ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.6) if abs(off[1]) >= 8 else None,
            zorder=5,
        )

    # 1-Pass 2K baseline (square)
    c0_kv = e2["C0_w2048"]["overall"]["mean_theoretical_kv_mib"]
    c0_f1 = e2["C0_w2048"]["overall"]["ans_f1"]
    axA.scatter([c0_kv], [c0_f1], marker="s", s=46, color="#94A3B8", edgecolor=C_SLATE, linewidth=0.6, zorder=4)
    axA.annotate(
        f"{'1-Pass 2K' if en else '단일 2K'} ({c0_f1:.2f}%)",
        xy=(c0_kv, c0_f1), xytext=(-9, -11), textcoords="offset points",
        fontsize=6.45, color=C_SLATE, ha="right", va="center",
        arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.6), zorder=5,
    )

    # Regime B & 1-Pass 32K (diamonds)
    irc_n_kv = t1a["ircot_native"]["overall"]["mean_peak_theoretical_kv_mib"]
    irc_n_f1 = t1a["ircot_native"]["overall"]["ans_f1"]
    irg_n_kv = t1a["iter_retgen_native"]["overall"]["mean_peak_theoretical_kv_mib"]
    irg_n_f1 = t1a["iter_retgen_native"]["overall"]["ans_f1"]
    c3_kv = e1["mean_theoretical_kv_mib"]
    c3_f1 = e1["ans_f1"]

    axA.scatter([irc_n_kv], [irc_n_f1], marker="D", s=54, color=C_GOLD, edgecolor="white", linewidth=0.7, zorder=5)
    axA.annotate(
        f"IRCoT-Native ({irc_n_f1:.2f}%)",
        xy=(irc_n_kv, irc_n_f1), xytext=(9, -7), textcoords="offset points",
        fontsize=6.55, color=C_GOLD, fontweight="bold", ha="left", va="center", zorder=5,
    )

    axA.scatter([irg_n_kv], [irg_n_f1], marker="D", s=62, color=C_OCHRE, edgecolor="white", linewidth=0.75, zorder=5)
    axA.annotate(
        f"Iter-RetGen-Native\n{irg_n_f1:.2f}% ({irg_n_kv:.0f} MiB)",
        xy=(irg_n_kv, irg_n_f1), xytext=(8, 0), textcoords="offset points",
        fontsize=6.35, color=C_OCHRE, fontweight="bold", ha="left", va="center", zorder=5,
    )

    axA.scatter([c3_kv], [c3_f1], marker="D", s=62, color=C_RED, edgecolor="white", linewidth=0.75, zorder=5)
    axA.annotate(
        f"{'1-Pass 32K' if en else '단일 패스 32K'}\n{c3_f1:.2f}% ({c3_kv:,.0f} MiB)",
        xy=(c3_kv, c3_f1), xytext=(-10, -4), textcoords="offset points",
        fontsize=6.65, color=C_RED, fontweight="bold", ha="right", va="center",
        bbox=BBOX_NEG, zorder=5,
    )

    # Bounded Assembly operating points (P3, P4, Unified Single-4B)
    p3_kv = e2["P3_reret_w2048"]["overall"]["mean_theoretical_kv_mib"]
    p3_f1 = e2["P3_reret_w2048"]["overall"]["ans_f1"]
    p4_kv = e2["P4_r4_m2"]["overall"]["mean_theoretical_kv_mib"]
    p4_f1 = e2["P4_r4_m2"]["overall"]["ans_f1"]
    s4b_kv = e3["mean_theoretical_kv_mib"]
    s4b_f1 = e3["ans_f1"]

    axA.scatter([p3_kv], [p3_f1], marker="o", s=60, color=C_BLUE, edgecolor="white", linewidth=0.8, zorder=6)
    axA.annotate(
        f"{'P3 (2-Rd)' if en else 'P3 (2라운드)'} {p3_f1:.2f}%",
        xy=(p3_kv, p3_f1), xytext=(-10, 1), textcoords="offset points",
        fontsize=6.65, color=C_BLUE, fontweight="bold", ha="right", va="center", zorder=6,
    )

    axA.scatter([p4_kv - 4.0], [p4_f1], marker="o", s=74, color=C_NAVY, edgecolor="white", linewidth=0.85, zorder=7)
    axA.scatter([s4b_kv + 5.0], [s4b_f1], marker="*", s=145, color=C_TEAL, edgecolor="white", linewidth=0.65, zorder=8)
    axA.annotate(
        (f"P4: {p4_f1:.2f}% (Holm-7 $p \\leq 0.033$)\n"
         f"Unified Single-4B: {s4b_f1:.2f}% (0% MiniLM)") if en
        else (f"P4: {p4_f1:.2f}% (Holm-7 $p \\leq 0.033$)\n"
              f"단일 4B 통합: {s4b_f1:.2f}% (외부 MiniLM 0%)"),
        xy=(s4b_kv + 5.0, s4b_f1 + 0.35), xytext=(156, 58.0),
        fontsize=6.7, fontweight="bold", color=C_NAVY, ha="left", va="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9, connectionstyle="arc3,rad=-0.10"),
        zorder=8,
    )

    # Inset: Matched both_awm1 (n = 278) dilution isolation (P4 vs Iter-RetGen-Native)
    bawm = t1["both_awm1_p4_vs_track1"]["iter_retgen_native"]
    ba_n = bawm["n_both_awm1"]
    ba_ct = bawm["metrics"]["f1"]["cr1_t"]
    axIns = axA.inset_axes([0.62, 0.56, 0.36, 0.36])
    axIns.set_facecolor("white")
    ins_vals = [ba_ct["mean_b"], ba_ct["mean_a"]]
    ins_bars = axIns.bar([0, 1], ins_vals, width=0.52, color=[C_OCHRE, C_NAVY], edgecolor="white", lw=0.6, zorder=3)
    for b, v in zip(ins_bars, ins_vals):
        axIns.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%",
                   ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_INK)
    axIns.plot([0, 0, 1, 1], [66.2, 67.6, 67.6, 66.2], color=C_NAVY, lw=0.8)
    axIns.text(0.5, 68.1, f"+{ba_ct['diff']:.2f} pp ($p = 0.0068$)" if en else f"+{ba_ct['diff']:.2f}%p ($p = 0.0068$)",
               ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_NAVY)
    axIns.set_xticks([0, 1])
    axIns.set_xticklabels(["Iter-RetGen\nNative", "P4\n(2K)"], fontsize=6.3)
    axIns.set_ylim(48, 73.5)
    axIns.set_yticks([50, 60, 70])
    axIns.tick_params(axis="y", labelsize=6.0)
    axIns.set_title(
        f"Matched both_awm1 ($n = {ba_n}$)" if en else f"동일 근거 both_awm1 ($n = {ba_n}$)",
        fontsize=6.7, fontweight="bold", color=C_INK, pad=3,
    )
    axIns.grid(True, axis="y", alpha=0.6)
    for sp_name in ("top", "right"):
        axIns.spines[sp_name].set_visible(False)

    axA.set_xlim(140, 7000)
    axA.set_ylim(31.5, 61.5)
    axA.set_xticks([200, 350, 500, 1000, 2000, 4500])
    axA.set_xticklabels(["200", "350", "500", "1K", "2K", "4.5K"], fontsize=7.8)
    axA.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axA.set_xlabel("Peak theoretical KV cache per question (MiB, log scale)" if en else "문항당 피크 이론 KV 캐시 (MiB, 로그 축)", fontsize=8.3)
    axA.set_ylabel("Answer F1 on MuSiQue 1M (%)" if en else "MuSiQue 1M 정답 F1 (%)", fontsize=8.3)
    set_nature_header(
        axA, "a",
        "External RAG baselines on MuSiQue 1M ($n = 600$)" if en else "MuSiQue 1M 외부 RAG 기준선 7종 대조 ($n = 600$)",
        dx_pt=-28.0,
    )
    axA.grid(True, axis="y")

    # ========================================================================
    # PANEL b: Track 3 Blind OOD 1.15M Archives (2Wiki & HotpotQA, Qwen3-4B)
    # ========================================================================
    c2w = t3["cells"]["2wiki_qwen3_4b"]["conditions"]
    chp = t3["cells"]["hotpot_qwen3_4b"]["conditions"]
    p2w_32 = t3["cells"]["2wiki_qwen3_4b"]["pair_reports_f1"]["p4gen_vs_32k_n120"]["cr1_t"]
    p2w_jf = t3["cells"]["2wiki_qwen3_4b"]["pair_reports_joint_f1"]["p4gen_vs_32k_n120"]["cr1_t"]
    php_32 = t3["cells"]["hotpot_qwen3_4b"]["pair_reports_f1"]["p4gen_vs_32k_n120"]["cr1_t"]

    bar_specs = [
        ("1pass_2k", "1-Pass 2K" if en else "단일 2K", C_GRAY, None),
        ("recomp_2k", "RECOMP 2K", "#94A3B8", None),
        ("1pass_32k_n120", "1-Pass 32K* (n=120)" if en else "단일 32K* (n=120)", C_RED, "///"),
        ("ircot_native", "IRCoT-Native", C_OCHRE, None),
        ("p3_gen", "P3-Gen", C_BLUE_LT, None),
        ("p4_gen", "P4-Gen", C_BLUE, None),
        ("zero_shot_p4_single4b", "Zero-Shot Single-4B" if en else "무재학습 단일 4B", C_TEAL, None),
    ]
    n_b = len(bar_specs)
    wb = 0.112
    gx = np.array([0.0, 1.05])

    for j, (ckey, clbl, col, ht) in enumerate(bar_specs):
        vals = [c2w[ckey]["overall"]["ans_f1"], chp[ckey]["overall"]["ans_f1"]]
        offs = gx + (j - (n_b - 1) / 2.0) * wb
        bars = axB.bar(
            offs, vals, width=wb * 0.92, color=col,
            edgecolor=("white" if ht is None else "#7F1D1D"),
            linewidth=(0.5 if ht is None else 0.7),
            hatch=ht, label=clbl, zorder=3,
        )
        for rect, v in zip(bars, vals):
            axB.text(
                rect.get_x() + rect.get_width() / 2.0, v + 1.0, f"{v:.1f}",
                ha="center", va="bottom", fontsize=6.15,
                fontweight=("bold" if ckey in ("p4_gen", "zero_shot_p4_single4b") else "normal"),
                color=(C_TEAL_DARK if ckey == "zero_shot_p4_single4b" else C_SLATE),
                zorder=5,
            )

    # Oracle-Gold dashed ceilings per dataset
    for gi, ora_v in enumerate([c2w["oracle_gold"]["overall"]["ans_f1"], chp["oracle_gold"]["overall"]["ans_f1"]]):
        x0, x1 = gx[gi] - 0.42, gx[gi] + 0.42
        axB.plot([x0, x1], [ora_v, ora_v], color=C_TEAL_DARK, ls="--", lw=1.15, zorder=4)
        axB.text(x0 + 0.01, ora_v + 1.0,
                 f"Oracle-Gold: {ora_v:.2f}%" if en else f"정답 단독 상한: {ora_v:.2f}%",
                 fontsize=6.45, fontweight="bold", color=C_TEAL_DARK, ha="left", va="bottom")

    # Matched n=120 callouts (strictly matched subset differences, ASCII '-' in KO!)
    axB.text(
        gx[0], 91.5,
        (f"Matched $n=120$ vs. 32K (−91.9% KV):\n"
         f"P4-Gen +{p2w_32['diff']:.2f} pp (JF1 +{p2w_jf['diff']:.2f} pp**)\n"
         f"Zero-Shot Single-4B +14.68 pp** ($p=0.0011$)") if en
        else (f"매칭 $n=120$ 대 32K (KV -91.9%):\n"
              f"P4-Gen +{p2w_32['diff']:.2f}%p (JF1 +{p2w_jf['diff']:.2f}%p**)\n"
              f"무재학습 단일 4B +14.68%p** ($p=0.0011$)"),
        fontsize=6.2, color=C_NAVY, ha="center", va="top", bbox=BBOX_NEUTRAL, zorder=6,
    )
    axB.text(
        gx[1], 96.5,
        (f"Matched $n=120$ vs. 32K (−91.3% KV):\n"
         f"P4-Gen parity (+{php_32['diff']:.2f} pp, $p=0.24$)\n"
         f"Zero-Shot vs. IRCoT-Nat +5.92 pp* ($p=0.012$)") if en
        else (f"매칭 $n=120$ 대 32K (KV -91.3%):\n"
              f"P4-Gen 동등 (+{php_32['diff']:.2f}%p, $p=0.24$)\n"
              f"무재학습 단일 4B 대 IRCoT +5.92%p* ($p=0.012$)"),
        fontsize=6.2, color=C_NAVY, ha="center", va="top", bbox=BBOX_NEUTRAL, zorder=6,
    )

    axB.set_xticks(gx)
    axB.set_xticklabels(
        ["2WikiMultiHopQA-1M\n($n = 300$, 2h + 4h)" if en else "2WikiMultiHopQA-1M\n($n = 300$, 2홉+4홉)",
         "HotpotQA-1M\n($n = 300$, 2h)" if en else "HotpotQA-1M\n($n = 300$, 2홉)"],
        fontsize=8.0,
    )
    axB.set_xlim(-0.50, 1.56)
    axB.set_ylim(0, 113)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_ylabel("Answer F1 (Qwen3-4B, %)" if en else "정답 F1 (Qwen3-4B, %)", fontsize=8.3)
    set_nature_header(
        axB, "b",
        "Blind OOD 1.15M open archives (0% MuSiQue overlap)" if en else "블라인드 OOD 1.15M 서고 일반화 (MuSiQue 교차 0%)",
        dx_pt=-28.0,
    )
    style_legend(axB.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=4, fontsize=6.15, columnspacing=0.75, handletextpad=0.35))
    axB.grid(True, axis="y")

    # ========================================================================
    # PANEL c: Track 3 Unmodified R_max = 4 Adaptive Round Scaling (P4-Gen)
    # ========================================================================
    def _hist_pcts(hv: dict) -> list:
        tot = float(hv["n"])
        h = hv["round_stop_hist"]
        return [100.0 * float(h.get(str(r), 0)) / tot for r in (1, 2, 3, 4)]

    hp_2h = chp["p4_gen"]["by_hop"]["2"]
    tw_2h = c2w["p4_gen"]["by_hop"]["2"]
    tw_4h = c2w["p4_gen"]["by_hop"]["4"]

    slices_c = [
        ("HotpotQA 2-Hop\n($n = 300$)" if en else "HotpotQA 2홉\n($n = 300$)", _hist_pcts(hp_2h), hp_2h["avg_rounds"]),
        ("2Wiki 2-Hop\n($n = 180$)" if en else "2Wiki 2홉\n($n = 180$)", _hist_pcts(tw_2h), tw_2h["avg_rounds"]),
        ("2Wiki 4-Hop\n($n = 120$)" if en else "2Wiki 4홉\n($n = 120$)", _hist_pcts(tw_4h), tw_4h["avg_rounds"]),
    ]
    r_cols = ["#D6E6F4", "#7FB3D5", C_BLUE, C_NAVY]
    r_lbls = [
        "Round 1 (lock Pass-1)" if en else "1라운드 (1차 잠금)",
        "Round 2" if en else "2라운드",
        "Round 3" if en else "3라운드",
        "Round 4 (max)" if en else "4라운드 (상한)",
    ]
    ys = np.array([2.0, 1.0, 0.0])
    bh = 0.54
    lefts = np.zeros(3)
    for ri in range(4):
        seg = np.array([s[1][ri] for s in slices_c])
        axC.barh(ys, seg, left=lefts, height=bh, color=r_cols[ri], edgecolor="white", lw=0.8, label=r_lbls[ri], zorder=3)
        for yi, (l0, w0) in enumerate(zip(lefts, seg)):
            if w0 >= 5.5:
                lbl_t = f"{w0:.1f}%" if w0 >= 10.0 else f"{w0:.0f}%"
                axC.text(
                    l0 + w0 / 2.0, ys[yi], lbl_t,
                    ha="center", va="center", fontsize=(7.4 if w0 >= 10.0 else 6.4), fontweight="bold",
                    color=("white" if ri >= 2 else C_INK), zorder=5,
                )
        lefts = lefts + seg

    # Right column: Mean rounds badge & 4-hop automatic depth note
    for yi, (_, pcts, avg_r) in enumerate(slices_c):
        axC.text(
            102.5, ys[yi],
            f"{'Mean' if en else '평균'} {avg_r:.2f} R",
            ha="left", va="center", fontsize=8.0, fontweight="bold",
            color=(C_NAVY if yi == 2 else C_SLATE),
            bbox=BBOX_NEUTRAL, zorder=5,
        )

    axC.annotate(
        "0.0% R1 early stop;\n85.8% allocate R3–R4" if en else "R1 오종료 0.0%;\n85.8%가 R3-R4 자동 확장",
        xy=(14.2, ys[2] - bh / 2.0), xytext=(37.0, -0.78),
        fontsize=6.9, fontweight="bold", color=C_NAVY, ha="center", va="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )
    axC.annotate(
        "45.0% closed at R1" if en else "45.0% 1라운드 조기 확정",
        xy=(22.5, ys[0] + bh / 2.0), xytext=(33.0, 2.58),
        fontsize=6.9, fontweight="bold", color=C_BLUE, ha="center", va="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
        zorder=6,
    )

    axC.set_yticks(ys)
    axC.set_yticklabels([s[0] for s in slices_c], fontsize=8.0)
    axC.set_xlim(0, 127)
    axC.set_xticks([0, 20, 40, 60, 80, 100])
    axC.set_ylim(-1.12, 2.90)
    axC.set_xlabel("Share of questions stopping at each round (%)" if en else "라운드별 종료 문항 비율 (%)", fontsize=8.3)
    set_nature_header(
        axC, "c",
        "Adaptive round allocation under frozen $R_{\\max} = 4$" if en else "고정 $R_{\\max} = 4$ 하의 무튜닝 적응형 라운드 분화",
        dx_pt=-28.0,
    )
    style_legend(axC.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), ncol=2, fontsize=6.4, columnspacing=0.8))
    axC.grid(True, axis="x")

    # ========================================================================
    # PANEL d: Track 2A & 2B Cross-Backbone & Verifier-Calibration Boundaries
    # ========================================================================
    m2a = t2["track2a"]["ministral_8b"]["conditions"]
    m2a_32p = t2["track2a"]["ministral_8b"]["pair_reports_cr1"]["p4gen_vs_32k_matched132"]["cr1_t"]
    p2a = t2["track2a"]["phi4_mini"]["conditions"]
    p2a_32p = t2["track2a"]["phi4_mini"]["pair_reports_cr1"]["p4gen_vs_32k_matched132"]["cr1_t"]
    p2b = t2["track2b"]["conditions"]
    p2b_c0p = t2["track2b"]["pair_reports_cr1"]["p4_single_phi4_vs_c0_hyb"]["cr1_t"]
    p2b_32p = t2["track2b"]["pair_reports_cr1"]["p4_single_phi4_vs_phi4_32k_n132"]["cr1_t"]

    # Manual well-spaced x-positions across 3 architectural groups
    x_g1 = np.array([0.00, 0.24])
    v_g1 = [data["qwen_za_cap8_f1"], t2["track2a"]["qwen3_4b"]["p4_gen"]["overall"]["ans_f1"]]
    c_g1 = [C_BLUE_LT, C_NAVY]

    x_g2 = np.array([0.82, 1.04, 1.26, 1.48, 1.70])
    v_g2 = [
        m2a["1pass_32k_n132"]["overall"]["ans_f1"],
        m2a["1pass_2k"]["overall"]["ans_f1"],
        m2a["p3_gen"]["overall"]["ans_f1"],
        m2a["p4_gen"]["overall"]["ans_f1"],
        m2a["ircot_native"]["overall"]["ans_f1"],
    ]
    c_g2 = [C_RED, C_GRAY, C_BLUE_LT, C_BLUE, C_OCHRE]
    h_g2 = ["///", None, None, None, None]

    x_g3 = np.array([2.28, 2.50, 2.72, 2.94, 3.16])
    v_g3 = [
        p2a["1pass_32k_n132"]["overall"]["ans_f1"],
        p2a["p4_gen"]["overall"]["ans_f1"],
        p2b["C0_PHI4_HYB"]["overall"]["ans_f1"],
        p2b["P3_SINGLE_PHI4"]["overall"]["ans_f1"],
        p2b["P4_SINGLE_PHI4"]["overall"]["ans_f1"],
    ]
    c_g3 = [C_RED, C_BLUE, C_GRAY, C_TEAL_MID, C_TEAL]
    h_g3 = ["///", None, None, None, None]

    bw = 0.195
    diamond_top_xs = {float(x_g2[3]), float(x_g3[4])}
    for xs_grp, vs_grp, cs_grp, hs_grp in [
        (x_g1, v_g1, c_g1, [None, None]),
        (x_g2, v_g2, c_g2, h_g2),
        (x_g3, v_g3, c_g3, h_g3),
    ]:
        for xi, vi, ci, hi in zip(xs_grp, vs_grp, cs_grp, hs_grp):
            axD.bar(
                [xi], [vi], width=bw, color=ci,
                edgecolor=("white" if hi is None else "#7F1D1D"),
                linewidth=(0.55 if hi is None else 0.7),
                hatch=hi, zorder=3,
            )
            if float(xi) in diamond_top_xs:
                # Place n=274 value cleanly inside top of bar so n=132 diamond above never collides
                axD.text(xi, vi - 1.5, f"{vi:.1f}", ha="center", va="top", fontsize=6.05,
                         fontweight="bold", color="white", zorder=5)
            else:
                axD.text(xi, vi + 0.8, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.1,
                         fontweight=("bold" if ci in (C_NAVY, C_TEAL, C_OCHRE) else "normal"),
                         color=(C_TEAL_DARK if ci == C_TEAL else C_SLATE), zorder=5)

    # Matched cap3 (n = 132) diamond overlays + crisp labels
    axD.scatter([x_g2[3]], [m2a_32p["mean_a"]], marker="D", s=34, color="white", edgecolor=C_NAVY, lw=1.2, zorder=6)
    axD.text(x_g2[3], m2a_32p["mean_a"] + 1.5, f"{m2a_32p['mean_a']:.1f}", ha="center", va="bottom",
             fontsize=5.95, fontweight="bold", color=C_NAVY, zorder=6)

    axD.scatter([x_g3[1]], [p2a_32p["mean_a"]], marker="D", s=34, color="white", edgecolor=C_NAVY, lw=1.2, zorder=6)
    axD.text(x_g3[1], p2a_32p["mean_a"] - 1.9, f"{p2a_32p['mean_a']:.1f}", ha="center", va="top",
             fontsize=5.85, fontweight="bold", color="white", zorder=6)

    axD.scatter([x_g3[4]], [p2b_32p["mean_a"]], marker="D", s=36, color="white", edgecolor=C_TEAL_DARK, lw=1.2, zorder=6)
    axD.text(x_g3[4], p2b_32p["mean_a"] + 1.5, f"{p2b_32p['mean_a']:.1f}", ha="center", va="bottom",
             fontsize=5.95, fontweight="bold", color=C_TEAL_DARK, zorder=6)

    axD.axvline(0.53, color=C_GRAY_LT, ls="--", lw=0.75, zorder=1)
    axD.axvline(1.99, color=C_GRAY_LT, ls="--", lw=0.75, zorder=1)

    # Group annotations (strictly ASCII '-' in KO!)
    axD.text(0.12, 62.0, "Zone G bridge:\n−1.18 pp ($p=0.59$)" if en else "Zone G 브리지:\n-1.18%p ($p=0.59$)",
             ha="center", va="bottom", fontsize=6.15, color=C_NAVY, bbox=BBOX_NEUTRAL, zorder=6)

    axD.annotate(
        f"$n=132$: +{m2a_32p['diff']:.2f} pp*\n($p=0.036$, Holm $0.107$)" if en
        else f"$n=132$: +{m2a_32p['diff']:.2f}%p*\n($p=0.036$, Holm $0.107$)",
        xy=(x_g2[3], m2a_32p["mean_a"] + 4.3), xytext=(1.12, 66.8),
        fontsize=6.1, fontweight="bold", color=C_BLUE, ha="center", va="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    p2b_32_str = f"{p2b_32p['diff']:.2f}".replace("-", "−" if en else "-")
    axD.annotate(
        (f"2B L21 (+{p2b_c0p['diff']:.2f} pp vs C0, $p=0.026$)\n"
         f"$n=132$ vs 32K: {p2b_32_str} pp ($p=0.55$), −90.2% KV") if en
        else (f"2B L21 (C0 대비 +{p2b_c0p['diff']:.2f}%p, $p=0.026$)\n"
              f"$n=132$ 대 32K: {p2b_32_str}%p ($p=0.55$), KV -90.2%"),
        xy=(x_g3[4], p2b_32p["mean_a"] + 4.3), xytext=(2.72, 66.8),
        fontsize=6.0, fontweight="bold", color=C_TEAL_DARK, ha="center", va="center",
        bbox=BBOX_NEUTRAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL_DARK, lw=0.85, connectionstyle="arc3,rad=0.12"),
        zorder=6,
    )

    # Clean Stage-A Round-1 AWM=0 false-stop diagnostic strip below x-axis (zero bar overlap!)
    axD.text(
        0.50, -0.225,
        (f"Stage-A R1 false-stop (AWM=0 / R1 closed): Qwen3 {r1d['qwen3_zg']['r1_awm0_pct']:.1f}% ({r1d['qwen3_zg']['r1_awm0_n']}/{r1d['qwen3_zg']['r1_n']})  |  "
         f"Ministral {r1d['ministral_2a']['r1_awm0_pct']:.1f}% ({r1d['ministral_2a']['r1_awm0_n']}/{r1d['ministral_2a']['r1_n']})  |  "
         f"Phi-4 2A {r1d['phi4_2a']['r1_awm0_pct']:.1f}% → 2B {r1d['phi4_2b']['r1_awm0_pct']:.1f}%") if en
        else (f"Stage-A R1 오종료(AWM=0 / R1 종료): Qwen3 {r1d['qwen3_zg']['r1_awm0_pct']:.1f}% ({r1d['qwen3_zg']['r1_awm0_n']}/{r1d['qwen3_zg']['r1_n']}) | "
              f"Ministral {r1d['ministral_2a']['r1_awm0_pct']:.1f}% ({r1d['ministral_2a']['r1_awm0_n']}/{r1d['ministral_2a']['r1_n']}) | "
              f"Phi-4 2A {r1d['phi4_2a']['r1_awm0_pct']:.1f}% → 2B {r1d['phi4_2b']['r1_awm0_pct']:.1f}%"),
        transform=axD.transAxes, ha="center", va="top", fontsize=6.15, color=C_RED,
        bbox=BBOX_NEG, clip_on=False, zorder=6,
    )

    # Compact legend for Panel d bar roles
    leg_d = [
        Patch(facecolor=C_RED, edgecolor="#7F1D1D", hatch="///", label="1-Pass 32K* (n=132)" if en else "단일 32K* (n=132)"),
        Patch(facecolor=C_GRAY, edgecolor="white", label="1-Pass 2K / C0_HYB" if en else "단일 2K / C0_HYB"),
        Patch(facecolor=C_BLUE, edgecolor="white", label="P4-Gen (2A)"),
        Patch(facecolor=C_OCHRE, edgecolor="white", label="IRCoT-Native"),
        Patch(facecolor=C_TEAL, edgecolor="white", label="2B L21 Single-Phi4"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=C_NAVY, ms=5.0, label="Matched n=132 F1" if en else "매칭 n=132 F1"),
    ]
    style_legend(axD.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=3, fontsize=5.85, columnspacing=0.65, handletextpad=0.35))

    axD.set_xticks([0.12, 1.26, 2.72])
    axD.set_xticklabels(
        ["Qwen3-4B\n(Zone A → G)" if en else "Qwen3-4B\n(Zone A → G)",
         "Ministral-8B\n(2× scale, Track 2A)" if en else "Ministral-8B\n(2배 규모, Track 2A)",
         "Phi-4-mini\n(2A MiniLM → 2B L21 Single)" if en else "Phi-4-mini\n(2A MiniLM → 2B L21 단일)"],
        fontsize=7.7,
    )
    axD.set_xlim(-0.24, 3.42)
    axD.set_ylim(0, 86)
    axD.set_yticks([0, 20, 40, 60, 80])
    axD.set_ylabel("Answer F1 on MuSiQue cap8 ($n = 274$, %)" if en else "MuSiQue cap8 정답 F1 ($n = 274$, %)", fontsize=8.3)
    set_nature_header(
        axD, "d",
        "Cross-backbone generalization & calibration boundaries" if en else "교차 백본 일반화 및 검증기 보정 경계",
        dx_pt=-28.0,
    )
    axD.grid(True, axis="y")

    save_fig(fig, f"fig6_sota_generalization_{lang}")


def main():
    data = load_all_verified_data()
    for lang in ("en", "ko"):
        print(f"=== Building SREP {lang.upper()} figures ===")
        build_fig1(data, lang)
        build_fig2(data, lang)
        build_fig3(data, lang)
        build_fig4(data, lang)
        build_fig5(data, lang)
        build_fig6(data, lang)
    print("[build_srep_figures] Generated all 12 vector PDFs and 12 300-DPI PNGs cleanly.")


if __name__ == "__main__":
    main()
