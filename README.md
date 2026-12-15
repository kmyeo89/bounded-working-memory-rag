# Bounded Working-Memory Context Assembly Outperforms Long-Context Prompting in Single-Backbone Multi-Hop Reasoning

Official code and reproducibility repository accompanying the *Scientific Reports* manuscript:

> **Bounded Working-Memory Context Assembly Outperforms Long-Context Prompting in Single-Backbone Multi-Hop Reasoning**
> Kangmo Yeo¹, Youna Lee¹, and Soo-Hyung Kim²,*
> ¹ Independent Researcher, Republic of Korea
> ² College of AI Convergence, Chonnam National University, Gwangju, Republic of Korea
> * Corresponding author: `shkim@jnu.ac.kr`

Repository: <https://github.com/kmyeo89/bounded-working-memory-rag>

---

## Overview

Widening single-pass prompts to $32\text{K}$--$256\text{K}$ tokens incurs quadratic attention compute, linear key-value (KV) cache growth, and distractor dilution. This repository implements and evaluates a **three-tier memory hierarchy** with bounded working-memory context assembly ($W \le 2{,}048$ tokens, $\le 348\text{ MiB}$ active KV) across leak-free MuSiQue, 2WikiMultiHopQA, and HotpotQA $1\text{M}$-token archives:

1. **Tier 1 — Host-RAM Archive ($\sim 5\text{ MB}$):** Holds raw passages and inverted BM25 indexes in CPU RAM at zero GPU memory cost.
2. **Tier 2 — GPU-Resident Dense Index ($\mathbf{D}_{\text{emb}}$, $16.6\text{ MiB}$ FP32 / $8.3\text{ MiB}$ FP16):** Normalized $512$-dimensional passage embeddings in VRAM for $0.06\text{s}$--$0.33\text{s}$ online dense search.
3. **Tier 3 — Bounded HBM KV Workspace ($W \le 2{,}048$ tokens, $\le 348\text{ MiB}$ KV):** Iterative **Cited-Only Auditing**, **Preservation Gating**, **Loop-Free Masked Re-Retrieval**, and **Verified-Fact Notes** ($\le 240$ tokens), plus **Unified Single-Backbone LoRA Toggling** ($0\%$ external neural retriever, $0.0$ adapter-off numerical divergence).

---

## Repository Structure

```text
.
├── s1_latent_working_memory/   # S0 reader gate, connected-component leak-free split, S1 latent probe
├── s2_working_memory/          # S2 bounded WM policies, 32K nested subpool confirm, latency bs=1
├── s3_p1_window_scaling/       # S3-P1 window sweep (512..32000) & majority-vote/preservation failure
├── s3_p2_unified_lora/         # S3-P2 Split-Prefix GradCache LoRA & P1b Sup-Rec addendum
├── s3_p3_verify_reretrieve/    # S3-P3 2-Round Audit & Re-Retrieve + cross-sprint master ledger
├── s3_p4_stepwise_reduce/      # S3-P4 1-Pass 32K RAG, 4-Round + Fact Note, Single-4B, P5-rev1 ablation
├── s4_advisor_revision/        # S4 7 iterative/compressive baselines, cross-backbone & OOD 1M transfer, guardrails
├── manuscript_figures_audit/   # Scientific Reports figure generator & EN/KO PDF/LaTeX build auditor
├── reproducibility_artifacts/  # 33 compact Table S6 JSON summaries/configs + SHA256_MANIFEST_49.json
├── CITATION.cff
├── LICENSE                     # MIT License
├── README.md
├── requirements.txt
└── .zenodo.json
```

---

## Quick Start & Environment Configuration

### 1. Install dependencies

```bash
git clone https://github.com/kmyeo89/bounded-working-memory-rag.git
cd bounded-working-memory-rag
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verify bundled SHA-256 reproducibility artifacts (zero GPU required)

All 33 compact JSON summaries, locked configs, and split manifests from Supplementary Table S6 (`<= 2.5 MB` each; raw large archives and `.pt` model checkpoints excluded) are bundled verbatim under `reproducibility_artifacts/` alongside `SHA256_MANIFEST_49.json` covering all 49 sealed files:

```bash
python reproducibility_artifacts/verify_sha256_manifest.py --check-bundled
```

Expected output:

```text
[SHA256-VERIFY:bundled] checked=33 passed=33 failed=0
```

If you also hold the full local data archive and checkpoints, verify all 49 Table S6 entries via:

```bash
export SLPM_ARCHIVE_ROOT=/path/to/archive_root
export SLPM_WORK_ROOT=/path/to/s4_work_root
python reproducibility_artifacts/verify_sha256_manifest.py --archive-root "$SLPM_ARCHIVE_ROOT" --s4-work-root "$SLPM_WORK_ROOT"
```

### 3. Running stage scripts & guardrail tests

Stage scripts read data and write outputs relative to two environment variables (defaulting to `./data` and `./work`):

```bash
export SLPM_ARCHIVE_ROOT=/path/to/archive_root
export SLPM_WORK_ROOT=/path/to/work_root

# Compile check all Python modules
python -m compileall -q s1_latent_working_memory s2_working_memory s3_p1_window_scaling s3_p2_unified_lora s3_p3_verify_reretrieve s3_p4_stepwise_reduce s4_advisor_revision manuscript_figures_audit reproducibility_artifacts

# Run Sprint 4 guardrail unit tests (see s4_advisor_revision/RUN_S4_TRACK{1,2,3}.ko.md for full track runs)
pytest s4_advisor_revision/test_s4_guardrails.py -v
```

---

## Citation

If you use this codebase or reproducibility manifest in your research, please cite the accompanying *Scientific Reports* paper (see `CITATION.cff`).

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Kangmo Yeo, Youna Lee, and Soo-Hyung Kim.
