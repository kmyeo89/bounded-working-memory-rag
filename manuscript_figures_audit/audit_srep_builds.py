#!/usr/bin/env python3
"""
Independent Scientific Reports (SCIE Q1) EN/KO Build Auditor & Page Renderer.

Verifies MANUSCRIPT_SREP_SCIE.{en,ko}.tex, build logs, figures, and compiled PDFs against
sealed ${SLPM_ARCHIVE_ROOT:-./data}/ JSONs/JSONLs and Scientific Reports rules:
  1. Scientific Reports format & COPE/Nature AI compliance:
     - EN Title <= 20 words, 0 colons (KO Title also 0 colons)
     - EN Abstract <= 200 words, single unstructured paragraph, 0 citations/subheadings
     - EN Main text (Introduction + Results + Discussion) <= 4,500 words; Discussion has 0 \\subsections
     - Main display items == 10 (6 figures + 4 streamlined tables with 9/11/8/12 data rows);
       each EN figure legend <= 350 words; intuitive DOE labels in Main Tables 1-4 & raw code map in Supp S5
     - 0 \\footnote inside tables; human-only author placeholder; 6 mandatory declarations
       (Data Availability referencing 49 files; Generative AI referencing 35 citations & 6 figures)
     - Numbered [1]-[35] citations (35/35 references.bib keys); 0 local-drive paths,
       TODO/PENDING/??/[?]/U+FFFD/Overfull \\hbox in .tex/.pdf/build logs
  2. 100% presence & exact match of all S0-S4 headline/supplementary numbers, CIs, p-values,
     sample sizes, and all 49 sealed SHA-256 hashes + byte sizes (Supp Table S6 Panels A & B).
  3. 1:1 EN <-> KO structural parity (Abstract, Intro, Results 5 subsecs, Discussion 0 subsecs,
     Methods, 6 Declarations, 35 References, Figures 1-6, Main Tables 1-4 [9/11/8/12 rows],
     Algorithm 1, Supp Box S1, Supp Tables S1-S8).
  4. Renders every PDF page at 180 DPI (150-200 DPI) to srep_scie_submission/qa_renders/{en,ko}_page_NN.png
     and checks bounding boxes for margin overflow / clipping.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF


SREP_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SREP_DIR.parents[2]
SEALED_ROOT = Path(os.environ.get("SLPM_ARCHIVE_ROOT", "./data"))


def _resolve_s4_work_dir() -> Path:
    env_work = os.environ.get("SLPM_WORK_ROOT")
    if env_work:
        return Path(env_work)
    cand = SREP_DIR.parents[1] / "work"
    if cand.exists():
        return cand
    return SREP_DIR.parents[1] / "advisor_revision_s4" / "work"


S4_WORK_DIR = _resolve_s4_work_dir()
QA_RENDERS_DIR = SREP_DIR / "qa_renders"

SEALED_30_FILES = [
    # Original 17 (S0-S3P3)
    "latent_working_memory_s1/results/s0/S0_SUMMARY.json",
    "latent_working_memory_s1/results/s1/final/S1_RESULT.json",
    "working_memory_s2/final/FINAL_RESULT.json",
    "working_memory_s2/LATENCY_BS1_N30.json",
    "working_memory_s2/confirm_32k_n600/CONFIRM_32K_N600_RESULT.json",
    "working_memory_s2/confirm_32k_n600/raw/full_32k_nested_32k_n600.jsonl",
    "working_memory_s3_p1/FINAL_P1_RESULT.json",
    "working_memory_s3_p1/P1B_SUPREC_ADDENDUM.json",
    "unified_lora_s3_p2/final/final_summary.json",
    "unified_lora_s3_p2/final/LATENCY_P2_BS1_N30.json",
    "unified_lora_s3_p2/P2_K4_C16205_ADDENDUM.json",
    "verify_re_retrieve_s3_p3/final/final_summary.json",
    "verify_re_retrieve_s3_p3/final/LATENCY_P3_BS1_N30.json",
    "verify_re_retrieve_s3_p3/tune/locked_p3_config.json",
    "working_memory_s3_p1/raw/p1a_w32000_n120.jsonl",
    "verify_re_retrieve_s3_p3/raw/qa_p3_reret_w2048_n600.jsonl",
    "verify_re_retrieve_s3_p3/CROSS_SPRINT_MASTER_ADDENDUM.json",
    # Added 13 (S3-P4, items #18-#30 from board message #51)
    "stepwise_reduce_s3_p4/final/exp1_c3_w32000_summary.json",
    "stepwise_reduce_s3_p4/final/LATENCY_C3_BS1_N30.json",
    "stepwise_reduce_s3_p4/raw/qa_c3_w32000_n600.jsonl",
    "stepwise_reduce_s3_p4/tune/locked_p4_config.json",
    "stepwise_reduce_s3_p4/final/exp2_p4_final_summary.json",
    "stepwise_reduce_s3_p4/final/LATENCY_P4_BS1_N30.json",
    "stepwise_reduce_s3_p4/raw/qa_p4_r4_m2_n600.jsonl",
    "stepwise_reduce_s3_p4/raw/qa_p4b_r4_nom2_n600.jsonl",
    "stepwise_reduce_s3_p4/tune/locked_exp3_config.json",
    "stepwise_reduce_s3_p4/final/exp3_single4b_summary.json",
    "stepwise_reduce_s3_p4/final/LATENCY_EXP3_BS1_N30.json",
    "stepwise_reduce_s3_p4/raw/qa_exp3_p4_single4b_n600.jsonl",
    "stepwise_reduce_s3_p4/tune/locked_p5_config.json",
]

SEALED_19_S4_FILES = [
    # Sprint 4 Advisor Revision (Panel B, items #31-#49)
    "final/s4_track1_summary.json",
    "final/s4_track1_latency_n30.json",
    "final/s4_track2_summary.json",
    "final/s4_track3_summary.json",
    "tune/locked_track1_cfg.json",
    "tune/locked_track2a_cfg.json",
    "tune/locked_track2b_cfg.json",
    "tune/locked_track3_cfg.json",
    "data/SPLIT_MANIFEST_S4.json",
    "data/s4_track2a_splits.json",
    "data/2wiki_archive_1m.json",
    "data/2wiki_tune_dev.json",
    "data/2wiki_iter_val.json",
    "data/private/2wiki_blind_holdout.json",
    "data/hotpot_archive_1m.json",
    "data/hotpot_tune_dev.json",
    "data/hotpot_iter_val.json",
    "data/private/hotpot_blind_holdout.json",
    "ckpts/phi4_L21_rbs/phi4_L21_s1500.pt",
]

EXPECTED_BIB_KEYS = [
    # Original 12
    "behnamghader2024llm2vec",
    "gao2021gradcache",
    "huang2024selfcorrect",
    "jiang2024prompteol",
    "gutierrez2025hipporag2",
    "lee2024readagent",
    "liu2024lost",
    "muennighoff2025gritlm",
    "packer2023memgpt",
    "trivedi2022musique",
    "trivedi2023ircot",
    "xiong2021mdr",
    # Expanded 20 prior-work keys
    "lewis2020rag",
    "robertson2009bm25",
    "hu2022lora",
    "shi2023distracted",
    "xu2024retrievalmeets",
    "levy2024sametask",
    "cuconasu2024noise",
    "jiang2024longrag",
    "khattab2021baleen",
    "shao2023iterretgen",
    "jiang2023flare",
    "asai2024selfrag",
    "xu2024recomp",
    "yan2024crag",
    "jeong2024adaptiverag",
    "joren2025sufficient",
    "wang2024e5mistral",
    "yu2024rankrag",
    "zhang2024onegen",
    "zhu2025rolerag",
    # S3-P4 addition -> 33 total
    "chen2023memwalker",
    # S4 addition -> 35 total
    "yang2018hotpotqa",
    "ho2020twowiki",
]

EXPECTED_AUTHOR_SNIPPETS = [
    "BehnamGhader",
    "Gao",
    "Huang",
    "Jiang",
    "Jim",
    "Lee",
    "Liu",
    "Muennighoff",
    "Packer",
    "Trivedi",
    "Xiong",
    "Lewis",
    "Robertson",
    "Hu",
    "Shi",
    "Xu",
    "Levy",
    "Cuconasu",
    "Khattab",
    "Shao",
    "Asai",
    "Yan",
    "Jeong",
    "Joren",
    "Wang",
    "Yu",
    "Zhang",
    "Zhu",
    "Chen",
    "Yang",
    "Ho",
]


def norm_text(text: str) -> str:
    """Normalize unicode punctuation/whitespace for robust matching."""
    t = (
        text.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\xa0", " ")
        .replace("\u2009", " ")
        .replace("\u202f", " ")
    )
    return re.sub(r"\s+", " ", t)


def strip_tex_comments(tex: str) -> str:
    """Remove TeX % comments outside escaped \\%."""
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def extract_brace_arg(text: str, start_pos: int) -> tuple[str, int]:
    """Extract balanced {...} argument starting at start_pos (which points to '{')."""
    if start_pos >= len(text) or text[start_pos] != "{":
        return "", start_pos
    depth = 0
    i = start_pos
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_pos + 1 : i], i + 1
        i += 1
    return text[start_pos + 1 :], len(text)


def latex_to_plain_words(tex_snippet: str) -> list[str]:
    """Approximate visible word count from LaTeX source snippet."""
    s = strip_tex_comments(tex_snippet)
    # Remove environments that aren't prose (figures, tables) if passed
    s = re.sub(r"\\begin\{(?:figure|table)\*?\}.*?\\end\{(?:figure|table)\*?\}", " ", s, flags=re.DOTALL)
    # Remove citations/labels/refs commands or replace with short token
    s = re.sub(r"\\(?:label|ref|eqref|autoref|cref)\{[^}]*\}", " 1 ", s)
    s = re.sub(r"\\cite[a-zA-Z*]*\{[^}]*\}", " [1] ", s)
    # Unwrap common formatting commands while keeping inner text
    for _ in range(4):
        s = re.sub(r"\\(?:textbf|textit|emph|texttt|textrm|text|mathrm|mathbf|mathsf|underline|mbox)\{([^{}]*)\}", r" \1 ", s)
    # Remove remaining commands like \item, \par, \vspace{...}, etc.
    s = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?", " ", s)
    s = s.replace("{", " ").replace("}", " ").replace("$", " ").replace("~", " ")
    s = s.replace("\\\\", " ").replace("\\", " ")
    words = [w for w in re.split(r"\s+", s.strip()) if w and not re.fullmatch(r"[\W_]+", w)]
    return words


def extract_pdf_text(pdf_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Extract full PDF text and per-page metadata + bounding-box checks."""
    doc = fitz.open(pdf_path)
    pages_text = []
    page_reports = []
    for idx, page in enumerate(doc, start=1):
        txt = page.get_text("text")
        pages_text.append(txt)
        rect = page.rect
        repl_count = txt.count("\ufffd")
        overflow_spans = []
        d = page.get_text("dict")
        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    stxt = span.get("text", "").strip()
                    if not stxt:
                        continue
                    x0, y0, x1, y1 = span["bbox"]
                    # A4 is 595.28 x 841.89 pt, 22mm margin (~62.36pt).
                    # Flag spans extending within 22pt of page border or outside page rect.
                    if (
                        x0 < 22.0
                        or x1 > rect.width - 22.0
                        or y0 < 12.0
                        or y1 > rect.height - 12.0
                    ):
                        overflow_spans.append(
                            {
                                "text": stxt[:60],
                                "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                                "page_wh": [round(rect.width, 1), round(rect.height, 1)],
                            }
                        )
        page_reports.append(
            {
                "page": idx,
                "char_count": len(txt.strip()),
                "replacement_glyphs": repl_count,
                "overflow_spans": overflow_spans,
            }
        )
    doc.close()
    return "\n".join(pages_text), page_reports


def render_pdf_pages(pdf_path: Path, prefix: str, dpi: int = 180) -> list[str]:
    """Render every page of pdf_path to qa_renders/{prefix}_page_NN.png."""
    QA_RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    for old in QA_RENDERS_DIR.glob(f"{prefix}_page_*.png"):
        old.unlink()

    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    rendered = []
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_path = QA_RENDERS_DIR / f"{prefix}_page_{idx:02d}.png"
        pix.save(out_path)
        rendered.append(str(out_path))
    doc.close()
    return rendered


def count_table_data_rows(table_tex: str) -> int:
    """Count data rows between the first \\midrule and \\bottomrule in a LaTeX table."""
    m = re.search(r"\\midrule(.*?)\\bottomrule", table_tex, flags=re.DOTALL)
    if not m:
        return 0
    body = m.group(1)
    # Split on row endings \\ (with optional spacing like \\[2pt])
    raw_rows = re.split(r"\\\\(?:\[[^\]]*\])?", body)
    data_rows = 0
    for r in raw_rows:
        cleaned = re.sub(r"\\(?:midrule|cmidrule(?:\([^)]*\))?\{[^}]*\}|hline|cline\{[^}]*\})", "", r).strip()
        if cleaned:
            data_rows += 1
    return data_rows


def check_hygiene(lang: str, tex_text: str, pdf_text: str, log_files: list[Path]) -> dict[str, Any]:
    """Check 0 TODO/PENDING/??/U+FFFD/local paths/placeholders/panel mismatches/Overfull hbox."""
    tex_nocomment = strip_tex_comments(tex_text)
    findings: list[str] = []

    sources: list[tuple[str, str]] = [("tex", tex_nocomment), ("pdf", pdf_text)]
    if lang == "ko":
        ko_sty = SREP_DIR / "style" / "srep_nature_ko.sty"
        if ko_sty.exists():
            sources.append(("srep_nature_ko.sty", strip_tex_comments(ko_sty.read_text(encoding="utf-8"))))

    raw_patterns: list[tuple[str, str, int]] = [
        ("TODO", r"\bTODO\b", re.IGNORECASE),
        ("PENDING", r"\bPENDING\b", re.IGNORECASE),
        ("TBD", r"\bTBD\b", re.IGNORECASE),
        ("FIXME", r"\bFIXME\b", re.IGNORECASE),
        ("double_qmark", r"\?\?", 0),
        ("stale_10200", r"\b10,?200\b", 0),
        ("replacement_glyph", "\ufffd", 0),
        ("local_drive_path", r"(?:[CDE]" r":[/\\](?:Users|wk|AI_Research_Restart_20261205)?|[DE]" r":[/\\])", re.IGNORECASE),
    ]
    pre_advisor_forbidden: list[tuple[str, str, int]] = [
        ("forbidden_affil_en", r"\bSam" r"sung\b", re.IGNORECASE),
        ("forbidden_affil_ko", "\uc0bc\uc131", 0),
        ("bracket_Corresponding", r"\[Corresponding", re.IGNORECASE),
        ("bracket_author_email", r"\[author@email\]", re.IGNORECASE),
        ("bracket_Zenodo", r"\[Zenodo", re.IGNORECASE),
        ("bracket_after_accept", r"\[수락\s*후", 0),
        ("ko_symmetric_tag", r"\(한국어\s*대칭판\)", 0),
        ("bracket_corresp_ko", r"\[교신저자", 0),
        ("bracket_affil_ko", r"\[소속", 0),
        ("panel_Sub_chart", r"Sub-?chart", re.IGNORECASE),
        ("panel_Panel_A1", r"Panel\s+A1\b", re.IGNORECASE),
        ("panel_Panel_B1a", r"Panel\s+B1a\b", re.IGNORECASE),
        ("panel_ko_subchart", r"세부\s*도표", 0),
        ("panel_ko_B1a", r"패널\s*B1a", 0),
    ]

    for label, src in sources:
        for pat_name, pat, flags in raw_patterns:
            matches = list(re.finditer(pat, src, flags=flags))
            if matches:
                samples = [src[max(0, m.start() - 25) : m.end() + 25].replace("\n", " ") for m in matches[:3]]
                findings.append(f"[{lang} {label}] {pat_name} count={len(matches)}: {samples}")

        src_norm = norm_text(src)
        for pat_name, pat, flags in pre_advisor_forbidden:
            matches = list(re.finditer(pat, src_norm, flags=flags))
            if matches:
                samples = [src_norm[max(0, m.start() - 25) : m.end() + 25] for m in matches[:3]]
                findings.append(f"[{lang} {label}] forbidden_{pat_name} count={len(matches)}: {samples}")

        if label == "pdf":
            q_cites = re.findall(r"\[\s*\?\s*\]", src)
            if q_cites:
                findings.append(f"[{lang} pdf] [?] citation markers={len(q_cites)}")

    log_warnings: list[str] = []
    for lf in log_files:
        if not lf.exists():
            continue
        ltxt = lf.read_text(encoding="utf-8", errors="replace")
        for line in ltxt.splitlines():
            if lf.suffix == ".blg":
                if "Warning--" in line or "error message" in line.lower():
                    log_warnings.append(f"{lf.name}: {line.strip()}")
            elif any(
                k in line
                for k in [
                    "LaTeX Warning: Reference",
                    "LaTeX Warning: Citation",
                    "There were undefined",
                    "Undefined control sequence",
                    "Multiply defined",
                    "Package natbib Warning: Citation",
                    "Package natbib Warning: There were undefined",
                    "Overfull \\hbox",
                ]
            ):
                log_warnings.append(f"{lf.name}: {line.strip()}")

    return {
        "pass": len(findings) == 0 and len(log_warnings) == 0,
        "findings": findings,
        "log_warnings": log_warnings,
    }


def check_srep_compliance(lang: str, tex_text: str, pdf_text: str) -> dict[str, Any]:
    """Check Scientific Reports formatting & COPE/Nature AI compliance."""
    tex_nc = strip_tex_comments(tex_text)
    issues: list[str] = []

    # 1. Title <= 20 words, 0 colons, & Human-only author check
    title_m = re.search(r"\\title\{", tex_nc)
    title_words = 0
    title_colons = 0
    if title_m:
        title_body, _ = extract_brace_arg(tex_nc, title_m.end() - 1)
        title_words = len(latex_to_plain_words(title_body))
        title_colons = title_body.count(":")
        if title_colons > 0:
            issues.append(f"[{lang}] Title contains {title_colons} colon(s) (expected 0)")
        if lang == "en" and title_words > 20:
            issues.append(f"[en] Title word count {title_words} > 20")
    else:
        issues.append(f"[{lang}] Missing \\title{{...}}")

    author_m = re.search(r"\\author\{", tex_nc)
    author_block = ""
    if author_m:
        author_block, _ = extract_brace_arg(tex_nc, author_m.end() - 1)
    for ai_name in ["Gemini", "Claude", "GPT", "ChatGPT", "Antigravity", "LLM", "AI Assistant"]:
        if re.search(rf"\b{re.escape(ai_name)}\b", author_block, re.IGNORECASE):
            issues.append(f"[{lang}] AI name '{ai_name}' found in \\author{{...}}")

    # 1b. Explicit two-author metadata & plural author declaration verification (TeX & PDF)
    tex_norm = norm_text(tex_nc)
    pdf_norm = norm_text(pdf_text)
    pdf_nospace = pdf_norm.replace(" ", "")
    if lang == "en":
        req_authorship = [
            "Kangmo Yeo",
            "Youna Lee",
            "Soo-Hyung Kim",
            "Independent Researcher",
            "College of AI Convergence, Chonnam National University",
            "shkim@jnu.ac.kr",
            "Liebe",
        ]
        plural_pat_tex = r"\bthe\s+authors\s+declare\b"
        plural_pat_pdf = r"\bthe\s+authors\s+declare\b"
    else:
        req_authorship = [
            "여강모",
            "이유나",
            "김수형",
            "개인 연구자",
            "전남대학교 인공지능융합대학",
            "shkim@jnu.ac.kr",
            "리베",
            "Liebe",
        ]
        plural_pat_tex = r"저자들은\s+본\s+연구와\s+관련된"
        # xeCJK inter-word glue is often collapsed by PyMuPDF text extraction
        plural_pat_pdf = r"저자들은\s*본\s*연구와\s*관련된"

    authorship_missing: list[str] = []
    for token in req_authorship:
        if token not in tex_norm:
            authorship_missing.append(f"tex:{token}")
            issues.append(f"[{lang} tex] Missing authorship metadata: {token}")
        ok_pdf = (token in pdf_norm) or (lang == "ko" and token.replace(" ", "") in pdf_nospace)
        if not ok_pdf:
            authorship_missing.append(f"pdf:{token}")
            issues.append(f"[{lang} pdf] Missing authorship metadata: {token}")

    plural_in_tex = bool(re.search(plural_pat_tex, tex_norm, flags=re.IGNORECASE))
    plural_in_pdf = bool(re.search(plural_pat_pdf, pdf_norm, flags=re.IGNORECASE))
    if not plural_in_tex:
        issues.append(f"[{lang} tex] Missing plural author declaration phrase ({plural_pat_tex})")
    if not plural_in_pdf:
        issues.append(f"[{lang} pdf] Missing plural author declaration phrase ({plural_pat_pdf})")

    # 2. Split Main vs Supplementary
    supp_split = re.split(
        r"(?:\\appendix\b|\\section\*?\{Supplementary|\\section\*?\{보충)",
        tex_nc,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    main_tex = supp_split[0]
    supp_tex = supp_split[1] if len(supp_split) > 1 else ""

    # 3. Abstract check
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, flags=re.DOTALL)
    abs_words = 0
    abs_has_cite = False
    abs_multipar = False
    if not abs_m:
        issues.append(f"[{lang}] Missing abstract environment")
    else:
        abs_body = abs_m.group(1).strip()
        abs_has_cite = bool(re.search(r"\\cite|\\subsection", abs_body))
        abs_multipar = bool(re.search(r"\n\s*\n|\\par\b", abs_body))
        abs_words = len(latex_to_plain_words(abs_body))
        if abs_has_cite:
            issues.append(f"[{lang}] Abstract contains citation or subsection")
        if abs_multipar:
            issues.append(f"[{lang}] Abstract has multiple paragraphs")
        if lang == "en" and abs_words > 200:
            issues.append(f"[en] Abstract word count {abs_words} > 200")

    # 4. Main prose word count (Introduction + Results + Discussion)
    # Locate Methods start to stop before Methods/Declarations/References
    intro_m = re.search(r"\\section\*?\{(?:Introduction|서론)", main_tex)
    methods_m = re.search(r"\\section\*?\{(?:Methods|방법)", main_tex)
    main_prose_words = 0
    if intro_m and methods_m and methods_m.start() > intro_m.start():
        ird_tex = main_tex[intro_m.start() : methods_m.start()]
        main_prose_words = len(latex_to_plain_words(ird_tex))
        if lang == "en" and main_prose_words > 4500:
            issues.append(f"[en] Intro+Results+Discussion word count {main_prose_words} > 4500")
    else:
        issues.append(f"[{lang}] Could not isolate Introduction..Methods span")

    # 4b. Discussion must have no subsections, and no separate Conclusion section
    disc_m = re.search(r"\\section\*?\{(?:Discussion|논의)[^}]*\}(.*?)\\section\*?\{(?:Methods|방법)", main_tex, flags=re.DOTALL)
    if disc_m:
        if re.search(r"\\subsection", disc_m.group(1)):
            issues.append(f"[{lang}] Discussion contains forbidden \\subsection")
    else:
        issues.append(f"[{lang}] Could not locate Discussion..Methods span")
    if re.search(r"\\section\*?\{(?:Conclusion|결론)", main_tex, flags=re.IGNORECASE):
        issues.append(f"[{lang}] Separate Conclusion section found (forbidden in SREP)")

    # 5. Main display items == 10 (6 figures + 4 streamlined tables with 9 / 11 / 8 / 12 data rows)
    main_figs = re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", main_tex, flags=re.DOTALL)
    main_tabs = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", main_tex, flags=re.DOTALL)
    if len(main_figs) != 6:
        issues.append(f"[{lang}] Main figures count={len(main_figs)} (expected 6)")
    if len(main_tabs) != 4:
        issues.append(f"[{lang}] Main tables count={len(main_tabs)} (expected 4)")
    main_table_rows = [count_table_data_rows(tbl) for tbl in main_tabs]
    if main_table_rows != [9, 11, 8, 12]:
        issues.append(f"[{lang}] Main tables data row counts={main_table_rows} (expected [9, 11, 8, 12])")

    # 5b. Intuitive DOE labels in Main Tables 1-4 & raw code mapping in Supp Table S5
    main_tables_text = norm_text("\n".join(main_tabs))
    if lang == "en":
        expected_main_doe = [
            "Closed-Book",
            "1-Pass 2K RAG",
            "1-Pass 32K RAG",
            "Full-32K",
            "Oracle-Gold",
            "Chunk-Evict 2K",
            "Beam-Chain Vote 2K",
            "2-Round Self-Verify",
            "2-Round Audit",
            "4-Round Re-Retrieve + Fact Note",
            "Single-4B Text-Clue",
            "Single-4B Latent",
            "Unified Single-4B",
            "Two-Model",
            "CRAG-Selective",
            "RECOMP-Extractive",
            "Iter-RetGen",
            "IRCoT",
            "FLARE-Direct",
        ]
    else:
        expected_main_doe = [
            "무문맥",
            "단일 패스 2K RAG",
            "단일 패스 32K RAG",
            "32K 전체 문맥",
            "정답 문서만 제공",
            "순차 청크 교체",
            "다중 경로 투표",
            "2라운드 자체 재검토",
            "2라운드 검증 후 재검색",
            "4라운드 재검색 + 검증노트",
            "단일 4B 텍스트 단서",
            "단일 4B 잠재벡터",
            "단일 4B 통합 모델",
            "이중 모델",
            "CRAG-Selective",
            "RECOMP-Extractive",
            "Iter-RetGen",
            "IRCoT",
            "FLARE-Direct",
        ]
    for doe_lbl in expected_main_doe:
        if doe_lbl not in main_tables_text:
            issues.append(f"[{lang}] Main Tables 1-4 missing label: {doe_lbl}")

    supp_tabs = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", supp_tex, flags=re.DOTALL)
    s5_tab = next((t for t in supp_tabs if "\\label{tab:s5}" in t), "")
    if not s5_tab:
        issues.append(f"[{lang}] Missing Supp Table S5 (\\label{{tab:s5}})")
    else:
        s5_norm = norm_text(s5_tab).replace("\\_", "_")
        for raw_code in [
            "closed_book|none",
            "full_32k_nested",
            "C3_W32000",
            "wm_iter_evict",
            "P3_reret_w2048",
            "P4b@R2",
            "P4_r4_m2",
            "C0_RBS1500",
            "P4_SINGLE4B",
            "P5-rev1",
            "p4_gen",
            "P4_SINGLE_PHI4",
        ]:
            if raw_code not in s5_norm:
                issues.append(f"[{lang}] Supp Table S5 missing raw code mapping: {raw_code}")
    for s_lbl in ("\\label{tab:s7}", "\\label{tab:s8}"):
        if s_lbl not in supp_tex:
            issues.append(f"[{lang}] Missing Supp Table ({s_lbl})")

    # 6. Figure legend word counts (<= 350 words in EN)
    fig_legend_words = []
    for i, fig_blk in enumerate(main_figs, start=1):
        cap_m = re.search(r"\\caption\{", fig_blk)
        if not cap_m:
            issues.append(f"[{lang}] Figure {i} missing \\caption")
            fig_legend_words.append(0)
            continue
        cap_txt, _ = extract_brace_arg(fig_blk, cap_m.end() - 1)
        wc = len(latex_to_plain_words(cap_txt))
        fig_legend_words.append(wc)
        if lang == "en" and wc > 350:
            issues.append(f"[en] Figure {i} legend word count {wc} > 350")

    # 7. No \footnote inside any table/tabular
    all_tables = re.findall(r"\\begin\{(?:table\*?|longtable)\}.*?\\end\{(?:table\*?|longtable)\}", tex_nc, flags=re.DOTALL)
    for idx, tbl in enumerate(all_tables, start=1):
        if re.search(r"\\footnote\b|\\footnotemark\b", tbl):
            issues.append(f"[{lang}] Table #{idx} contains \\footnote or \\footnotemark")

    # 8. Mandatory 6 declarations (+ Data Availability '30', Generative AI '33' & '5')
    if lang == "en":
        req_decls = [
            ("Data Availability", r"Data\s+Availability"),
            ("Code Availability", r"Code\s+Availability"),
            ("Generative AI Declaration", r"Generative\s+AI"),
            ("Acknowledgements", r"Acknowledg(?:e)?ments"),
            ("Author Contributions", r"Author\s+Contributions"),
            ("Competing Interests", r"Competing\s+Interests"),
        ]
    else:
        req_decls = [
            ("데이터 가용성", r"데이터\s*가용성"),
            ("코드 가용성", r"코드\s*가용성"),
            ("생성형 AI 선언", r"생성형\s*AI"),
            ("감사의 글", r"감사의\s*글"),
            ("저자 기여", r"저자\s*기여"),
            ("이해상충", r"이해상충"),
        ]
    decl_hits = {}
    for dname, dpat in req_decls:
        hit = bool(re.search(dpat, tex_nc, flags=re.IGNORECASE)) and bool(
            re.search(dpat, pdf_text, flags=re.IGNORECASE)
        )
        decl_hits[dname] = hit
        if not hit:
            issues.append(f"[{lang}] Missing mandatory declaration: {dname}")

    # Check declaration specifics (Data Availability -> 49 files; Generative AI -> 35 citations & 6 figures)
    da_pat = r"\\section\*?\{(?:Data Availability|데이터 가용성)[^}]*\}(.*?)\\section\*?\{"
    da_m = re.search(da_pat, main_tex, flags=re.DOTALL | re.IGNORECASE)
    if not da_m or not re.search(r"\b49\b|49종|49개", da_m.group(1)):
        issues.append(f"[{lang}] Data Availability declaration does not reference 49 files")
    gai_pat = r"\\section\*?\{(?:Declaration of Generative AI|연구 및 논문 작성 과정의 생성형 AI)[^}]*\}(.*?)\\section\*?\{"
    gai_m = re.search(gai_pat, main_tex, flags=re.DOTALL | re.IGNORECASE)
    if not gai_m or not re.search(r"\b35\b|35편", gai_m.group(1)) or not re.search(r"\b6\b|6개", gai_m.group(1)):
        issues.append(f"[{lang}] Generative AI declaration does not reference 35 citations and 6 figures")

    # 9. Numbered [1]-[35] check in PDF
    pdf_norm = norm_text(pdf_text)
    numbered_refs_ok = all(f"[{i}]" in pdf_norm or f"{i}." in pdf_norm for i in range(1, 36))
    if not numbered_refs_ok:
        issues.append(f"[{lang}] Missing numbered reference markers 1..35 in PDF")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "title_words": title_words,
        "title_colons": title_colons,
        "abstract_words": abs_words,
        "main_prose_words": main_prose_words,
        "main_figures_count": len(main_figs),
        "main_tables_count": len(main_tabs),
        "main_table_rows": main_table_rows,
        "figure_legend_words": fig_legend_words,
        "declarations": decl_hits,
        "authorship_verified": len(authorship_missing) == 0,
        "plural_author_phrase": plural_in_tex and plural_in_pdf,
        "has_supplementary": bool(supp_tex),
    }


def check_figures_valid(lang: str) -> tuple[dict[str, Any], str]:
    """Verify all 6 PDF figures for lang exist, are non-empty, open in PyMuPDF, and return extracted text."""
    figs_dir = SREP_DIR / "figures"
    items = []
    figs_text_parts = []
    ok = True
    for stem in [
        f"fig1_architecture_{lang}.pdf",
        f"fig2_inverted_u_{lang}.pdf",
        f"fig3_pareto_causal_{lang}.pdf",
        f"fig4_lora_rbs_{lang}.pdf",
        f"fig5_ablation_4hop_{lang}.pdf",
        f"fig6_sota_generalization_{lang}.pdf",
    ]:
        fp = figs_dir / stem
        if not fp.exists() or fp.stat().st_size == 0:
            ok = False
            items.append({"fig": stem, "exists": fp.exists(), "bytes": fp.stat().st_size if fp.exists() else 0, "valid": False})
            continue
        try:
            d = fitz.open(fp)
            pages = len(d)
            for p in d:
                figs_text_parts.append(p.get_text("text"))
            d.close()
            valid = pages >= 1
        except Exception:
            valid = False
        if not valid:
            ok = False
        items.append({"fig": stem, "exists": True, "bytes": fp.stat().st_size, "valid": valid})
    return {"pass": ok, "items": items}, "\n".join(figs_text_parts)


def check_49_sha256(tex_text: str, pdf_text: str) -> dict[str, Any]:
    """Compute live SHA-256 & byte sizes of all 49 sealed files (30 S0-S3P4 + 19 S4) and verify in Table S6 & PDF."""
    s6_m = re.search(r"\\begin\{table\*?\}.*?\\label\{tab:s6\}.*?\\end\{table\*?\}", tex_text, flags=re.DOTALL)
    s6_tex = s6_m.group(0) if s6_m else ""

    def prep_tex(src: str) -> tuple[str, str, str]:
        clean = re.sub(r"\\(?:texttt|path|seqsplit|nolinkurl)\{|\\newline|\\\\|[{}]", "", src)
        compact = re.sub(r"\s+", "", clean).upper()
        norm = norm_text(src).replace("{,}", ",").replace("\\_", "_")
        return compact, norm, norm.replace(" ", "")

    tex_compact, tex_norm, tex_nospace = prep_tex(tex_text)
    s6_compact, s6_norm, s6_nospace = prep_tex(s6_tex)

    pdf_compact = re.sub(r"\s+", "", pdf_text).upper()
    pdf_compact_nohyphen = pdf_compact.replace("-", "")
    pdf_norm = norm_text(pdf_text)
    pdf_nospace = pdf_norm.replace(" ", "")

    targets = [(SEALED_ROOT, rel) for rel in SEALED_30_FILES] + [
        (S4_WORK_DIR, rel) for rel in SEALED_19_S4_FILES
    ]
    results = []
    all_pass = True
    for base_dir, rel in targets:
        fp = base_dir / rel
        if not fp.exists():
            all_pass = False
            results.append({"file": rel, "exists": False, "pass": False})
            continue
        raw = fp.read_bytes()
        size = len(raw)
        sha = hashlib.sha256(raw).hexdigest().upper()
        size_plain = str(size)
        size_comma = f"{size:,}"
        fname = Path(rel).name

        in_tex_sha = sha in tex_compact
        in_s6_sha = sha in s6_compact
        in_pdf_sha = (sha in pdf_compact) or (sha in pdf_compact_nohyphen)
        in_tex_size = (size_plain in tex_norm) or (size_comma in tex_norm)
        in_s6_size = (size_plain in s6_norm) or (size_comma in s6_norm)
        in_pdf_size = (size_plain in pdf_norm) or (size_comma in pdf_norm)
        in_tex_name = (fname in tex_norm) or (fname in tex_nospace)
        in_s6_name = (rel in s6_norm) or (fname in s6_norm) or (fname in s6_nospace)
        in_pdf_name = (fname in pdf_norm) or (fname in pdf_nospace)

        ok = (
            in_tex_sha
            and in_s6_sha
            and in_pdf_sha
            and in_tex_size
            and in_s6_size
            and in_pdf_size
            and in_tex_name
            and in_s6_name
            and in_pdf_name
        )
        if not ok:
            all_pass = False
        results.append(
            {
                "file": rel,
                "bytes": size,
                "sha256": sha,
                "in_tex_sha": in_tex_sha,
                "in_s6_sha": in_s6_sha,
                "in_pdf_sha": in_pdf_sha,
                "in_tex_size": in_tex_size,
                "in_s6_size": in_s6_size,
                "in_pdf_size": in_pdf_size,
                "in_tex_name": in_tex_name,
                "in_s6_name": in_s6_name,
                "in_pdf_name": in_pdf_name,
                "pass": ok,
            }
        )
    return {"pass": all_pass, "count": len(results), "items": results}


def fmt_options(val: float, decimals: tuple[int, ...] = (2, 1)) -> list[str]:
    """Return formatted decimal variants (with and without comma grouping)."""
    opts = []
    for d in decimals:
        s = f"{val:.{d}f}"
        opts.append(s)
        if abs(val) >= 1000:
            opts.append(f"{val:,.{d}f}")
    return list(dict.fromkeys(opts))


def build_required_numbers_from_sealed() -> list[tuple[str, list[str]]]:
    """Load exact numbers directly from sealed JSONs to enforce 100% match."""
    cma = json.loads(
        (SEALED_ROOT / "verify_re_retrieve_s3_p3" / "CROSS_SPRINT_MASTER_ADDENDUM.json").read_text(
            encoding="utf-8"
        )
    )
    m = cma["cross_sprint_master"]
    s0 = json.loads(
        (SEALED_ROOT / "latent_working_memory_s1/results/s0/S0_SUMMARY.json").read_text(
            encoding="utf-8"
        )
    )
    confirm = json.loads(
        (
            SEALED_ROOT / "working_memory_s2/confirm_32k_n600/CONFIRM_32K_N600_RESULT.json"
        ).read_text(encoding="utf-8")
    )
    p3_sum = json.loads(
        (SEALED_ROOT / "verify_re_retrieve_s3_p3/final/final_summary.json").read_text(
            encoding="utf-8"
        )
    )
    p3_tune = json.loads(
        (SEALED_ROOT / "verify_re_retrieve_s3_p3/tune/locked_p3_config.json").read_text(
            encoding="utf-8"
        )
    )
    p2_sum = json.loads(
        (SEALED_ROOT / "unified_lora_s3_p2/final/final_summary.json").read_text(encoding="utf-8")
    )
    p2_k4 = json.loads(
        (SEALED_ROOT / "unified_lora_s3_p2/P2_K4_C16205_ADDENDUM.json").read_text(
            encoding="utf-8"
        )
    )
    p1b_add = json.loads(
        (SEALED_ROOT / "working_memory_s3_p1/P1B_SUPREC_ADDENDUM.json").read_text(encoding="utf-8")
    )

    checks: list[tuple[str, list[str]]] = []

    def add_val(label: str, val: float, decimals: tuple[int, ...] = (2,)) -> None:
        checks.append((label, fmt_options(val, decimals)))

    def add_lit(label: str, *literals: str) -> None:
        checks.append((label, list(literals)))

    # 1. Dataset & Leakage Isolation & S0 Gate & 9,960 rows
    add_lit("rows_total", "19,938", "19938")
    add_lit("train_pool", "16,611", "16611")
    add_lit("probe_dev", "300")
    add_lit("holdout_eval", "600")
    add_lit("holdout_1m_passages", "8,508", "8508")
    add_lit("probe_1m_passages", "8,594", "8594")
    add_lit("components_total", "866")
    add_lit("holdout_components", "53")
    add_lit("probe_components", "48")
    add_lit("protected_hashes", "932")
    add_lit("holdout_digest", "f3f9da650611e77632cb73aa")
    add_lit("non_memorized_n600", "539")
    add_lit("memorized_n600", "61")
    add_lit("non_memorized_pct", "10.17")
    add_lit("n_boot", "10,000", "10000")
    add_lit("seed", "20261207")
    add_lit("s2_format_audit_rows", "9,960", "9960")

    add_val("S0_gold_only_f1", s0["conditions"]["gold_only"]["overall"]["f1"])
    add_val("S0_gold_only_non_mem", s0["non_memorized"]["gold_only"]["f1"])
    add_val("S0_closed_book_f1", s0["conditions"]["closed_book"]["overall"]["f1"])
    add_val("S0_orig_20_f1", s0["conditions"]["orig_20"]["overall"]["f1"])
    add_val("S0_full_32k_f1", s0["conditions"]["full_32k"]["overall"]["f1"])

    # 2. Law 1: S2 & P1a Sweep + Confirm 32K N=600 + Format Audit
    s2 = m["S2_n600_and_n120_1m"]
    for cond in ["closed_book|none", "gold_only|none", "wm_2k_batch|1m", "wm_iter_evict|1m", "wm_select_reread|1m", "wm_active_route|1m"]:
        ov = s2[cond]["overall"]
        add_val(f"S2_{cond}_em", ov["ans_em"], (2, 1))
        add_val(f"S2_{cond}_f1", ov["ans_f1"], (2, 1))
        add_val(f"S2_{cond}_nonmem_f1", s2[cond]["non_memorized"]["ans_f1"], (2, 1))
    add_val("S2_rag32k_f1", s2["rag_32k_mdr|1m"]["overall"]["ans_f1"], (2, 1))
    add_val("S2_full32k_n120_f1", s2["full_32k_nested|32k"]["overall"]["ans_f1"], (2, 1))

    c32 = confirm["full_32k_nested_n600"]["overall"]
    add_val("Confirm32K_n600_em", c32["ans_em"], (2, 1))
    add_val("Confirm32K_n600_f1", c32["ans_f1"], (2, 1))
    add_val("Confirm32K_n600_nonmem_f1", confirm["full_32k_nested_n600"]["non_memorized"]["ans_f1"], (2, 1))

    for w in ["512", "1024", "2048", "4096", "8192"]:
        ov = m["S3P1_p1a_n600"][w]["overall"]
        add_val(f"P1a_n600_W{w}_em", ov["ans_em"], (2, 1))
        add_val(f"P1a_n600_W{w}_f1", ov["ans_f1"], (2, 1))
    for w in ["512", "1024", "2048", "4096", "8192", "16384", "32000"]:
        ov = m["S3P1_p1a_n120"][w]["overall"]
        add_val(f"P1a_n120_W{w}_f1", ov["ans_f1"], (2, 1))
    add_val("P1a_n120_W32000_awm_comp", m["S3P1_p1a_n120"]["32000"]["overall"]["awm_comp"], (2, 1))

    add_lit("Confirm32K_ivb_diff", "16.40")
    add_lit("aux480_trunc_pct", "13.33", "64/480")
    add_lit("aux480_f1_shift", "0.52")
    add_lit("aux480_json_87", "87.71")

    add_lit("InvU_32k_vs_2k_diff", "5.72")
    add_lit("InvU_32k_vs_2k_ci_lo", "-10.62")
    add_lit("InvU_32k_vs_2k_ci_hi", "-0.57")

    # 3. Law 2: P1b & P3
    ov_maj = m["S3P1_p1b_n600"]["p1b_vote_majority"]["overall"]
    add_val("P1b_p1b_vote_majority_em", ov_maj["ans_em"], (2, 1))
    add_val("P1b_p1b_vote_majority_f1", ov_maj["ans_f1"], (2, 1))
    add_lit("P1b_suprec_maj", "42.82", "42.8")
    add_lit("P1b_suprec_wgt", "43.12", "43.1")
    add_lit("P1b_jaccard", "0.552")

    for cond in ["C0_w2048", "C1_samewm_w2048", "C2_w4096", "P3_reret_w2048"]:
        ov = m["S3P3_n600"][cond]["overall"]
        add_val(f"S3P3_{cond}_em", ov["ans_em"], (2, 1))
        add_val(f"S3P3_{cond}_f1", ov["ans_f1"], (2, 1))
        add_val(f"S3P3_{cond}_nonmem_f1", m["S3P3_n600"][cond]["non_memorized"]["ans_f1"], (2, 1))
        add_val(f"S3P3_{cond}_suprec", ov["sup_rec"], (2, 1))
        add_val(f"S3P3_{cond}_awm_comp", ov["awm_comp"], (2, 1))
    add_val("S3P3_P3_opened_comp", m["S3P3_n600"]["P3_reret_w2048"]["overall"]["opened_comp"], (2, 1))

    add_lit("P3_vs_C0_f1_diff", "6.55")
    add_lit("P3_vs_C1_f1_diff", "5.38")
    add_lit("C1_preservation", "99.58")
    add_lit("P3_rescue", "11.29")
    add_lit("C1_rescue", "1.93")
    add_lit("P3_triggered_pct", "69.00", "69.0")
    add_lit("json_ok_100", "100.00", "100%")

    # 4. Law 3: S1 & S3-P2
    for cond in ["minilm_16k", "tb_lora_prac", "lora_rbs"]:
        ov = m["S3P2_n600"][cond]["overall"]
        add_val(f"S3P2_{cond}_em", ov["ans_em"], (2, 1))
        add_val(f"S3P2_{cond}_f1", ov["ans_f1"], (2, 1))
        add_val(f"S3P2_{cond}_nonmem_f1", m["S3P2_n600"][cond]["non_memorized"]["ans_f1"], (2, 1))
    add_lit("S1_frozen_soft4_oh2k", "3.00", "3.0")
    add_lit("S1_edge_cov", "23.74", "23.7")
    add_lit("S3P2_trainable_params", "19.95")
    add_lit("S3P2_h3_1_qa_diff", "6.25")
    add_lit("S3P2_k1_rbs", "68.83", "68.8")
    add_lit("S3P2_k1_mdr", "93.50", "93.5")

    # 5. Latency & VRAM (N_30 bs=1)
    add_lit("lat_s2_wm2k", "3.48", "3.481")
    add_lit("lat_s2_full32k", "19.92", "19.922")
    add_lit("lat_s2_rag32k", "21.02", "21.020")
    add_lit("lat_p3_c0", "3.74", "3.737")
    add_lit("lat_p3_c1", "10.60", "10.596")
    add_lit("lat_p3_c2", "4.60", "4.602")
    add_lit("lat_p3_p3", "10.97", "10.974")
    add_lit("lat_p2_tb", "5.12", "5.120")
    add_lit("lat_p2_rbs", "3.89", "3.892")
    add_lit("lat_p2_mdr", "3.76", "3.761")

    # 6. Section 5 / Supp: probe_dev k_keep, C16205 4-hop, Box S1
    add_lit("probe_uncited_top4", "79.13")
    add_lit("probe_uncited_91", "91")
    add_lit("probe_uncited_115", "115")
    add_lit("probe_kkeep0_p2", "31.50", "31.5")
    add_lit("probe_kkeep4_p2", "45.50", "45.5")
    add_lit("c16205_n", "85")
    add_lit("non_c16205_n", "65")
    add_lit("non_c16205_p3_em", "12.31")
    add_lit("non_c16205_p3_opcomp", "61.54", "61.5")
    add_lit("non_c16205_gold_em", "35.38")
    add_lit("non_c16205_gold_f1", "42.77")
    add_lit("erasure_rocky", "Rocky Mountains")
    add_lit("erasure_northern_rocky", "Northern Rocky Mountains")
    add_lit("erasure_f1_080", "0.80")

    # 7. S3-P4 Exp 1 (C3_W32000), Exp 2 (P4 2x2), Exp 3 (Single-4B), Exp 4 (P5-rev1)
    s3p4 = SEALED_ROOT / "stepwise_reduce_s3_p4"
    exp1 = json.loads((s3p4 / "final/exp1_c3_w32000_summary.json").read_text(encoding="utf-8"))
    lat1 = json.loads((s3p4 / "final/LATENCY_C3_BS1_N30.json").read_text(encoding="utf-8"))
    exp2 = json.loads((s3p4 / "final/exp2_p4_final_summary.json").read_text(encoding="utf-8"))
    lat2 = json.loads((s3p4 / "final/LATENCY_P4_BS1_N30.json").read_text(encoding="utf-8"))
    exp3 = json.loads((s3p4 / "final/exp3_single4b_summary.json").read_text(encoding="utf-8"))
    lat3 = json.loads((s3p4 / "final/LATENCY_EXP3_BS1_N30.json").read_text(encoding="utf-8"))
    p5_cfg = json.loads((s3p4 / "tune/locked_p5_config.json").read_text(encoding="utf-8"))

    # Exp 1 C3_W32000
    c3_ov = exp1["c3_w32000_n600"]["overall"]
    add_val("Exp1_C3_em", c3_ov["ans_em"])
    add_val("Exp1_C3_f1", c3_ov["ans_f1"])
    add_val("Exp1_C3_nonmem_f1", exp1["c3_w32000_n600"]["non_memorized"]["ans_f1"])
    add_val("Exp1_C3_awm_comp", c3_ov["active_wm_complete"], (2, 1))
    add_val("Exp1_C3_peak_kv", c3_ov["mean_theoretical_kv_mib"], (1, 2))
    add_val("Exp1_C3_n30_lat", lat1["mean_total_seconds"])
    add_val("Exp1_C3_n30_peak_alloc", lat1["peak_allocated_mib"], (0, 1))
    c3_a1 = exp1["c3_w32000_n600"]["by_awm_comp"]["awm_comp_1"]
    add_val("Exp1_C3_awm1_f1", c3_a1["ans_f1"])
    add_val("Exp1_C3_awm1_2h_f1", c3_a1["by_hop"]["2"]["ans_f1"])

    # AWM=1 2-hop controlled comparison (C0 vs P4 vs C3)
    c0_a1 = exp2["conditions"]["C0_w2048"]["by_awm_comp"]["awm_comp_1"]
    p4_a1 = exp2["conditions"]["P4_r4_m2"]["by_awm_comp"]["awm_comp_1"]
    add_val("Exp2_C0_awm1_f1", c0_a1["ans_f1"])
    add_val("Exp2_C0_awm1_2h_f1", c0_a1["by_hop"]["2"]["ans_f1"])
    add_val("Exp2_P4_awm1_f1", p4_a1["ans_f1"])
    add_val("Exp2_P4_awm1_2h_f1", p4_a1["by_hop"]["2"]["ans_f1"])

    # Exp 2 (P4b@R2, P4a, P4b, P4)
    for cname in ["P4b_r2_snapshot", "P4a_r2_m2", "P4b_r4_nom2", "P4_r4_m2"]:
        cv = exp2["conditions"][cname]
        add_val(f"Exp2_{cname}_em", cv["overall"]["ans_em"])
        add_val(f"Exp2_{cname}_f1", cv["overall"]["ans_f1"])
        add_val(f"Exp2_{cname}_nonmem_f1", cv["non_memorized"]["ans_f1"])
        add_val(f"Exp2_{cname}_34h_f1", cv["by_hop"]["3+4"]["ans_f1"])
        add_val(f"Exp2_{cname}_4h_f1", cv["by_hop"]["4"]["ans_f1"])
    add_val("Exp2_P4b_4h_amnesia", exp2["bootstraps"]["P4b_vs_P4b_R2"]["4h_f1"]["diff_pp"])
    add_val("Exp2_P4_vs_P4bR2_diff", exp2["bootstraps"]["P4_vs_P4b_R2"]["overall_f1"]["diff_pp"])
    add_val("Exp2_P4_vs_P4bR2_34h_diff", exp2["bootstraps"]["P4_vs_P4b_R2"]["3+4h_f1"]["diff_pp"])
    add_val("Exp2_P4_vs_P3_diff", exp2["bootstraps"]["P4_vs_P3"]["overall_f1"]["diff_pp"])
    add_val("Exp2_P4_vs_C3_diff", exp1["comparisons_n600"]["P4_stepwise_w2048_vs_C3_W32000"]["overall"]["f1"]["diff_pp"])
    add_val("Exp2_P4_n30_lat", lat2["conditions"]["P4_r4_m2"]["total_seconds"]["mean"])
    add_lit("Exp2_syn_overall", "2.66")
    add_lit("Exp2_syn_4h", "5.06")
    add_lit("Exp2_iso_rounds_5357", "5,357", "5357")
    add_lit("Exp2_m2_mean_182_59", "182.59")

    # Exp 3 (Single-4B 0% MiniLM)
    assert exp3["external_minilm_loads"] == 0
    assert exp3["lora_off_max_abs_diff_end"] == 0.0
    add_val("Exp3_C0_RBS1500_tfr5", exp3["retrieval_diagnostics"]["pure_rbs1500_1m_tf"]["all"]["strict"]["R@5"])
    add_val("Exp3_C0_RBS1500_awm", exp3["conditions"]["C0_RBS1500"]["overall"]["active_wm_complete"], (2, 1))
    add_val("Exp3_C0_RBS1500_f1", exp3["conditions"]["C0_RBS1500"]["overall"]["ans_f1"])
    add_val("Exp3_C0_RBS1500_vs_P2_diff", exp3["bootstraps"]["C0_RBS1500_vs_P2_RBS300"]["overall_f1"]["diff_pp"])
    add_lit("Exp3_C0_RBS1500_vs_MiniLM_diff", "-0.17", "0.17")
    add_val("Exp3_C0_HYB_k1_r5", exp3["retrieval_diagnostics"]["hyb_1m_tf"]["k1"]["strict"]["R@5"])
    add_val("Exp3_C0_HYB_f1", exp3["conditions"]["C0_RBS1500_HYB"]["overall"]["ans_f1"])
    add_val(
        "Exp3_C0_HYB_4h_drop",
        exp3["conditions"]["C0_RBS1500_HYB"]["by_hop"]["4"]["ans_f1"]
        - exp3["conditions"]["C0_RBS1500"]["by_hop"]["4"]["ans_f1"],
    )
    add_val("Exp3_P3_SINGLE4B_f1", exp3["conditions"]["P3_SINGLE4B"]["overall"]["ans_f1"])
    add_val("Exp3_P3_SINGLE4B_lat", lat3["online_conditions"]["P3_SINGLE4B"]["total_seconds"]["mean"])
    add_val("Exp3_P4_SINGLE4B_em", exp3["conditions"]["P4_SINGLE4B"]["overall"]["ans_em"])
    add_val("Exp3_P4_SINGLE4B_f1", exp3["conditions"]["P4_SINGLE4B"]["overall"]["ans_f1"])
    add_val("Exp3_P4_SINGLE4B_vs_P3_diff", exp3["bootstraps"]["P4_SINGLE4B_vs_P3_SINGLE4B"]["overall_f1"]["diff_pp"])
    add_val("Exp3_P4_SINGLE4B_vs_C3_diff", exp1["comparisons_n600"]["P4_SINGLE4B_vs_C3_W32000"]["overall"]["f1"]["diff_pp"])
    add_lit("Exp3_P4_SINGLE4B_vs_Full32K_diff", "19.29")
    add_val("Exp3_P4_SINGLE4B_lat", lat3["online_conditions"]["P4_SINGLE4B"]["total_seconds"]["mean"])
    add_val("Exp3_P4_SINGLE4B_peak_alloc", lat3["online_conditions"]["P4_SINGLE4B"]["peak_allocated_mib"], (0, 1))
    add_val("Exp3_offline_encode_s", lat3["offline_corpus_index"]["encode_corpus_seconds"])
    add_val("Exp3_offline_bm25_s", lat3["offline_corpus_index"]["bm25_index_seconds"])
    add_lit("Exp3_oracle_pct_87_1", "87.1")
    add_lit("Exp2_oracle_pct_86_8", "86.8")
    add_lit("Exp3_lora_off_diff_0", "0.0")
    add_lit("Exp3_zero_minilm", "0%", "0\\%")
    add_lit("Exp3_online_ret_min_0_06", "0.06")
    add_lit("Exp3_online_ret_max_0_33", "0.33")
    add_lit("Exp3_decode_share_98_4", "98.4")
    add_lit("Exp3_decode_share_99_7", "99.7")
    add_lit("Exp3_demb_fp32_16_6", "16.6")
    add_lit("Exp3_demb_fp16_8_3", "8.3")
    add_lit("Exp3_vram_8383", "8,383", "8383")

    # Exp 4 P5-rev1 (probe_dev n=300)
    assert p5_cfg["go_decision"]["go"] is False
    add_val("Exp4_P4_ref_f1", p5_cfg["probe_p4_ref"]["overall_f1"])
    add_val("Exp4_P5a_f1", p5_cfg["probe_p5a"]["overall"]["ans_f1"])
    add_val("Exp4_P5_best_f1", p5_cfg["go_decision"]["best_overall_f1"])
    p5_900_rows = [
        json.loads(line)
        for line in (s3p4 / "raw/probe_tune_p5_w900_ref0.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    p5_900_4h = [r for r in p5_900_rows if r.get("hop") == 4]
    p5_900_0_4h = (sum(r["f1"] for r in p5_900_4h) / len(p5_900_4h)) * 100.0
    add_val("Exp4_P5_w900_ref0_4h", p5_900_0_4h)
    add_lit("Exp4_NoGo", "No-Go")

    _ = (p3_tune["best_k_keep"], p2_sum["qa_w2048"], p2_k4["holdout_4hop_cluster_summary"], p1b_add["per_chain_rank"])

    # 8. Sprint 4 Advisor Revision (Track 1, Track 2A/2B, Track 3)
    t1_sum = json.loads((S4_WORK_DIR / "final/s4_track1_summary.json").read_text(encoding="utf-8"))
    t1_lat = json.loads((S4_WORK_DIR / "final/s4_track1_latency_n30.json").read_text(encoding="utf-8"))
    t2_sum = json.loads((S4_WORK_DIR / "final/s4_track2_summary.json").read_text(encoding="utf-8"))
    t3_sum = json.loads((S4_WORK_DIR / "final/s4_track3_summary.json").read_text(encoding="utf-8"))

    for algo in (
        "recomp_extractive_2k",
        "crag_selective_2k",
        "flare_direct_2k",
        "iter_retgen_2k",
        "iter_retgen_native",
        "ircot_2k",
        "ircot_native",
    ):
        ov = t1_sum["algorithms"][algo]["overall"]
        add_val(f"S4_T1_{algo}_em", ov["ans_em"])
        add_val(f"S4_T1_{algo}_f1", ov["ans_f1"])
        add_val(f"S4_T1_{algo}_kv", ov["mean_peak_theoretical_kv_mib"], (1,))
        add_val(f"S4_T1_{algo}_lat", t1_lat["algorithms"][algo]["mean_total_seconds"], (2,))

    add_val(
        "S4_T1_both_awm1_iter_nat_diff",
        t1_sum["both_awm1_p4_vs_track1"]["iter_retgen_native"]["metrics"]["f1"]["cr1_t"]["diff"],
    )
    add_val("S4_T2A_qwen_zg_f1", t2_sum["track2a"]["qwen3_4b"]["p4_gen"]["overall"]["ans_f1"])
    add_val("S4_T2A_min_p4_f1", t2_sum["track2a"]["ministral_8b"]["conditions"]["p4_gen"]["overall"]["ans_f1"])
    add_val("S4_T2A_min_ircot_f1", t2_sum["track2a"]["ministral_8b"]["conditions"]["ircot_native"]["overall"]["ans_f1"])
    add_val("S4_T2A_min_32k_f1", t2_sum["track2a"]["ministral_8b"]["conditions"]["1pass_32k_n132"]["overall"]["ans_f1"])
    add_val("S4_T2A_phi4_p4_f1", t2_sum["track2a"]["phi4_mini"]["conditions"]["p4_gen"]["overall"]["ans_f1"])
    add_val("S4_T2A_phi4_32k_f1", t2_sum["track2a"]["phi4_mini"]["conditions"]["1pass_32k_n132"]["overall"]["ans_f1"])
    add_val("S4_T2B_c0_f1", t2_sum["track2b"]["conditions"]["C0_PHI4_HYB"]["overall"]["ans_f1"])
    add_val("S4_T2B_p4_f1", t2_sum["track2b"]["conditions"]["P4_SINGLE_PHI4"]["overall"]["ans_f1"])
    add_val("S4_T3_2w_p4_f1", t3_sum["cells"]["2wiki_qwen3_4b"]["conditions"]["p4_gen"]["overall"]["ans_f1"])
    add_val("S4_T3_2w_zs_f1", t3_sum["cells"]["2wiki_qwen3_4b"]["conditions"]["zero_shot_p4_single4b"]["overall"]["ans_f1"])
    add_val("S4_T3_hp_p4_f1", t3_sum["cells"]["hotpot_qwen3_4b"]["conditions"]["p4_gen"]["overall"]["ans_f1"])
    add_val("S4_T3_hp_zs_f1", t3_sum["cells"]["hotpot_qwen3_4b"]["conditions"]["zero_shot_p4_single4b"]["overall"]["ans_f1"])
    add_val("S4_T3_phi4_2w_p4_f1", t3_sum["cells"]["2wiki_phi4_mini"]["conditions"]["p4_gen"]["overall"]["ans_f1"])
    add_lit("S4_T2A_phi4_probe_json_95", "95.0", "95.00")
    return checks


def check_numbers(tex_text: str, pdf_text: str, required: list[tuple[str, list[str]]]) -> dict[str, Any]:
    """Check 100% presence of required numbers/CIs/boundaries in both TeX and PDF."""
    tex_norm = norm_text(tex_text).replace("{,}", ",").replace("$", "")
    pdf_norm = norm_text(pdf_text)
    pdf_nospace = pdf_norm.replace(" ", "")
    tex_nospace = tex_norm.replace(" ", "")

    missing_tex = []
    missing_pdf = []
    for label, options in required:
        ok_tex = any((opt in tex_norm) or (opt.replace(" ", "") in tex_nospace) for opt in options)
        ok_pdf = any((opt in pdf_norm) or (opt.replace(" ", "") in pdf_nospace) for opt in options)
        if not ok_tex:
            missing_tex.append({"label": label, "expected_any": options})
        if not ok_pdf:
            missing_pdf.append({"label": label, "expected_any": options})

    return {
        "pass": len(missing_tex) == 0 and len(missing_pdf) == 0,
        "total_checked": len(required),
        "missing_tex": missing_tex,
        "missing_pdf": missing_pdf,
    }


def analyze_structure(tex_text: str, pdf_text: str, lang: str) -> dict[str, Any]:
    """Inspect structural elements in SREP TeX and PDF for 1:1 parity."""
    tex_nc = strip_tex_comments(tex_text)
    supp_split = re.split(
        r"(?:\\appendix\b|\\section\*?\{Supplementary|\\section\*?\{보충)",
        tex_nc,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    main_tex = supp_split[0]
    supp_tex = supp_split[1] if len(supp_split) > 1 else ""

    main_sections = re.findall(r"\\section\*?\{([^}]+)\}", main_tex)
    main_subsections = re.findall(r"\\subsection\*?\{([^}]+)\}", main_tex)
    supp_sections = re.findall(r"\\(?:sub)?section\*?\{([^}]+)\}", supp_tex)

    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_nc)
    expected_figs = [
        f"fig1_architecture_{lang}.pdf",
        f"fig2_inverted_u_{lang}.pdf",
        f"fig3_pareto_causal_{lang}.pdf",
        f"fig4_lora_rbs_{lang}.pdf",
        f"fig5_ablation_4hop_{lang}.pdf",
        f"fig6_sota_generalization_{lang}.pdf",
    ]
    figs_present = {ef: any(ef in f for f in figures) for ef in expected_figs}

    main_tabs = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", main_tex, flags=re.DOTALL)
    main_table_envs = len(main_tabs)
    main_table_rows = [count_table_data_rows(tbl) for tbl in main_tabs]
    supp_table_envs = len(re.findall(r"\\begin\{(?:table\*?|longtable)\}", supp_tex))

    has_abstract = bool(re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}", tex_nc, re.DOTALL))
    has_algo1 = bool(
        re.search(r"Algorithm[\s~]*1|알고리즘[\s~]*1|\\begin\{alg(?:o)?box\}|\\begin\{algorithm\}", tex_nc)
    ) and bool(re.search(r"Algorithm\s*1|알고리즘\s*1", pdf_text))
    has_box_s1 = bool(
        re.search(r"Box[\s~]*S1|박스[\s~]*S1|\\begin\{suppbox\}|\\begin\{srepbox\}", tex_nc)
    ) and bool(re.search(r"Box\s*S1|박스\s*S1", pdf_text))

    cited_keys = set()
    for m in re.finditer(r"\\cite[a-zA-Z*]*\{([^}]+)\}", tex_nc):
        for k in m.group(1).split(","):
            cited_keys.add(k.strip())
    missing_bib_keys = [k for k in EXPECTED_BIB_KEYS if k not in cited_keys]

    pdf_norm = norm_text(pdf_text)
    missing_ref_authors = [a for a in EXPECTED_AUTHOR_SNIPPETS if a not in pdf_norm]

    return {
        "has_abstract": has_abstract,
        "has_supplementary": len(supp_split) == 2,
        "main_sections": main_sections,
        "main_subsections": main_subsections,
        "supp_sections": supp_sections,
        "figures_included": figures,
        "expected_figs_present": figs_present,
        "all_6_figs_present": all(figs_present.values()),
        "main_table_envs": main_table_envs,
        "main_table_rows": main_table_rows,
        "supp_table_envs": supp_table_envs,
        "has_algo1": has_algo1,
        "has_box_s1": has_box_s1,
        "cited_bib_keys": sorted(cited_keys),
        "cited_bib_keys_count": len(cited_keys),
        "missing_bib_keys": missing_bib_keys,
        "missing_ref_authors_in_pdf": missing_ref_authors,
    }


def check_parity(en_struct: dict[str, Any], ko_struct: dict[str, Any]) -> dict[str, Any]:
    """Verify 1:1 structural parity between EN and KO Scientific Reports builds."""
    reasons: list[str] = []
    for key in ["has_abstract", "has_supplementary", "all_6_figs_present", "has_algo1", "has_box_s1"]:
        if not en_struct[key]:
            reasons.append(f"EN missing {key}")
        if not ko_struct[key]:
            reasons.append(f"KO missing {key}")

    if len(en_struct["main_sections"]) != len(ko_struct["main_sections"]):
        reasons.append(
            f"main_sections mismatch: EN={len(en_struct['main_sections'])} vs KO={len(ko_struct['main_sections'])}"
        )
    if len(en_struct["main_subsections"]) != len(ko_struct["main_subsections"]):
        reasons.append(
            f"main_subsections mismatch: EN={len(en_struct['main_subsections'])} vs KO={len(ko_struct['main_subsections'])}"
        )
    if en_struct["main_table_envs"] != 4 or ko_struct["main_table_envs"] != 4:
        reasons.append(
            f"main_table_envs must be 4: EN={en_struct['main_table_envs']} KO={ko_struct['main_table_envs']}"
        )
    if en_struct["main_table_rows"] != [9, 11, 8, 12] or ko_struct["main_table_rows"] != [9, 11, 8, 12]:
        reasons.append(
            f"main_table_rows must be [9, 11, 8, 12]: EN={en_struct['main_table_rows']} KO={ko_struct['main_table_rows']}"
        )
    if en_struct["supp_table_envs"] != 8 or ko_struct["supp_table_envs"] != 8:
        reasons.append(
            f"supp_table_envs must be 8 (S1-S8): EN={en_struct['supp_table_envs']} KO={ko_struct['supp_table_envs']}"
        )
    if en_struct["supp_table_envs"] != ko_struct["supp_table_envs"]:
        reasons.append(
            f"supp_table_envs mismatch: EN={en_struct['supp_table_envs']} vs KO={ko_struct['supp_table_envs']}"
        )
    if en_struct["cited_bib_keys_count"] != len(EXPECTED_BIB_KEYS) or ko_struct["cited_bib_keys_count"] != len(EXPECTED_BIB_KEYS):
        reasons.append(
            f"cited_bib_keys_count must be {len(EXPECTED_BIB_KEYS)}: EN={en_struct['cited_bib_keys_count']} KO={ko_struct['cited_bib_keys_count']}"
        )
    if en_struct["missing_bib_keys"]:
        reasons.append(f"EN missing bib keys: {en_struct['missing_bib_keys']}")
    if ko_struct["missing_bib_keys"]:
        reasons.append(f"KO missing bib keys: {ko_struct['missing_bib_keys']}")
    if en_struct["cited_bib_keys"] != ko_struct["cited_bib_keys"]:
        reasons.append(
            f"EN/KO cited_bib_keys mismatch: en_only={set(en_struct['cited_bib_keys'])-set(ko_struct['cited_bib_keys'])}, "
            f"ko_only={set(ko_struct['cited_bib_keys'])-set(en_struct['cited_bib_keys'])}"
        )
    if en_struct["missing_ref_authors_in_pdf"]:
        reasons.append(f"EN PDF missing ref authors: {en_struct['missing_ref_authors_in_pdf']}")
    if ko_struct["missing_ref_authors_in_pdf"]:
        reasons.append(f"KO PDF missing ref authors: {ko_struct['missing_ref_authors_in_pdf']}")

    return {"pass": len(reasons) == 0, "reasons": reasons}


def find_logs(lang: str) -> list[Path]:
    """Locate final LaTeX/Tectonic .log and BibTeX .blg files for a language."""
    candidates = [
        SREP_DIR / f"build_{lang}" / f"MANUSCRIPT_SREP_SCIE.{lang}.log",
        SREP_DIR / f"build_{lang}" / f"MANUSCRIPT_SREP_SCIE.{lang}.blg",
        SREP_DIR / f"MANUSCRIPT_SREP_SCIE.{lang}.log",
        SREP_DIR / f"MANUSCRIPT_SREP_SCIE.{lang}.blg",
    ]
    seen = []
    for p in candidates:
        if p not in seen:
            seen.append(p)
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit EN & KO Scientific Reports LaTeX/PDF builds.")
    parser.add_argument("--dpi", type=int, default=180, help="Render DPI (150-200 recommended)")
    parser.add_argument("--audit-only", action="store_true", help="Skip PNG rendering")
    parser.add_argument("--render-only", action="store_true", help="Only render PNG pages")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(QA_RENDERS_DIR / "audit_summary.json"),
        help="Path to write JSON audit report",
    )
    args = parser.parse_args()

    if not (150 <= args.dpi <= 200):
        print(f"WARNING: DPI {args.dpi} is outside 150-200 range", file=sys.stderr)

    paths = {
        "en": {
            "tex": SREP_DIR / "MANUSCRIPT_SREP_SCIE.en.tex",
            "pdf": SREP_DIR / "MANUSCRIPT_SREP_SCIE.en.pdf",
            "logs": find_logs("en"),
        },
        "ko": {
            "tex": SREP_DIR / "MANUSCRIPT_SREP_SCIE.ko.tex",
            "pdf": SREP_DIR / "MANUSCRIPT_SREP_SCIE.ko.pdf",
            "logs": find_logs("ko"),
        },
    }

    for lang, pdict in paths.items():
        if not pdict["pdf"].exists():
            print(f"ERROR: Missing PDF: {pdict['pdf']}", file=sys.stderr)
            return 2
        if not args.render_only and not pdict["tex"].exists():
            print(f"ERROR: Missing TeX: {pdict['tex']}", file=sys.stderr)
            return 2

    if args.render_only:
        for lang, pdict in paths.items():
            imgs = render_pdf_pages(pdict["pdf"], lang, dpi=args.dpi)
            print(f"[{lang}] Rendered {len(imgs)} pages at {args.dpi} DPI to {QA_RENDERS_DIR}")
        return 0

    required_numbers = build_required_numbers_from_sealed()
    report: dict[str, Any] = {"srep_dir": str(SREP_DIR), "dpi": args.dpi, "languages": {}}
    overall_pass = True

    structs = {}
    for lang, pdict in paths.items():
        tex_text = pdict["tex"].read_text(encoding="utf-8")
        pdf_text, page_reports = extract_pdf_text(pdict["pdf"])

        hygiene = check_hygiene(lang, tex_text, pdf_text, pdict["logs"])
        compliance = check_srep_compliance(lang, tex_text, pdf_text)
        figs_valid, figs_text = check_figures_valid(lang)
        sha49 = check_49_sha256(tex_text, pdf_text)
        nums = check_numbers(tex_text + "\n" + figs_text, pdf_text, required_numbers)
        struct = analyze_structure(tex_text, pdf_text, lang)
        structs[lang] = struct

        repl_pages = [p["page"] for p in page_reports if p["replacement_glyphs"] > 0]
        empty_pages = [p["page"] for p in page_reports if p["char_count"] == 0]
        overflow_pages = [
            {"page": p["page"], "spans": p["overflow_spans"][:5]}
            for p in page_reports
            if p["overflow_spans"]
        ]

        rendered_imgs: list[str] = []
        if not args.audit_only:
            rendered_imgs = render_pdf_pages(pdict["pdf"], lang, dpi=args.dpi)

        lang_pass = (
            hygiene["pass"]
            and compliance["pass"]
            and figs_valid["pass"]
            and sha49["pass"]
            and nums["pass"]
            and len(repl_pages) == 0
            and len(empty_pages) == 0
        )
        if not lang_pass:
            overall_pass = False

        report["languages"][lang] = {
            "pass": lang_pass,
            "page_count": len(page_reports),
            "hygiene": hygiene,
            "compliance": compliance,
            "figures_valid": figs_valid,
            "sha49": sha49,
            "numbers": nums,
            "structure": struct,
            "pdf_page_checks": {
                "replacement_glyph_pages": repl_pages,
                "empty_pages": empty_pages,
                "overflow_pages_advisory": overflow_pages,
            },
            "rendered_pages": rendered_imgs,
        }

    bib_text = (SREP_DIR / "references.bib").read_text(encoding="utf-8")
    bib_entries = set(re.findall(r"@\w+\{([^,\s]+)", bib_text))
    missing_from_bib = [k for k in EXPECTED_BIB_KEYS if k not in bib_entries]
    extra_in_bib = sorted(bib_entries - set(EXPECTED_BIB_KEYS))
    bib_ok = (len(bib_entries) == 35) and not missing_from_bib and not extra_in_bib
    if not bib_ok:
        overall_pass = False
    report["references_bib"] = {
        "pass": bib_ok,
        "count": len(bib_entries),
        "missing_keys": missing_from_bib,
        "extra_keys": extra_in_bib,
    }

    parity = check_parity(structs["en"], structs["ko"])
    if not parity["pass"]:
        overall_pass = False
    report["parity"] = parity
    report["overall_pass"] = overall_pass

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== Scientific Reports Audit Summary (overall_pass={overall_pass}) ===")
    for lang in ("en", "ko"):
        lr = report["languages"][lang]
        c = lr["compliance"]
        print(
            f"[{lang.upper()}] pages={lr['page_count']} | pass={lr['pass']} | "
            f"hygiene={lr['hygiene']['pass']} | srep={c['pass']} "
            f"(title_w={c['title_words']}, colons={c['title_colons']}, abs_w={c['abstract_words']}, "
            f"main_w={c['main_prose_words']}, figs={c['main_figures_count']}, "
            f"tabs={c['main_tables_count']}, rows={c['main_table_rows']}, "
            f"leg_w={c['figure_legend_words']}) | "
            f"figs_pdf={lr['figures_valid']['pass']} | "
            f"sha49={sum(1 for x in lr['sha49']['items'] if x.get('pass'))}/49 | "
            f"bib={lr['structure']['cited_bib_keys_count']}/35 | "
            f"nums={lr['numbers']['pass']} (miss_tex={len(lr['numbers']['missing_tex'])}, "
            f"miss_pdf={len(lr['numbers']['missing_pdf'])}) | "
            f"repl_pages={lr['pdf_page_checks']['replacement_glyph_pages']} | "
            f"overflow_adv={[x['page'] for x in lr['pdf_page_checks']['overflow_pages_advisory']]}"
        )
        if not lr["hygiene"]["pass"]:
            print("  hygiene:", lr["hygiene"])
        if not c["pass"]:
            print("  srep_issues:", c["issues"])
        if not lr["figures_valid"]["pass"]:
            print("  bad_figs:", [x for x in lr["figures_valid"]["items"] if not x["valid"]])
        if not lr["numbers"]["pass"]:
            print("  missing_tex:", lr["numbers"]["missing_tex"][:10])
            print("  missing_pdf:", lr["numbers"]["missing_pdf"][:10])
        if not lr["sha49"]["pass"]:
            print("  failed_sha49:", [x["file"] for x in lr["sha49"]["items"] if not x.get("pass")])
    print(f"[BIB] pass={bib_ok} (entries={len(bib_entries)}/35, missing={missing_from_bib}, extra={extra_in_bib})")
    print(f"[PARITY] pass={parity['pass']} | reasons={parity['reasons']}")
    print(f"Full JSON written to: {out_json}")

    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
