"""S0 판독기 천장 게이트 (SPRINT1_SPEC v1.1 §4). 상주 단일 적재 Qwen3-4B BF16, probe_dev 대상.

조건: closed_book(300) / gold_only(300) / orig_20(300) / full_32k(96: 홉별 32).
- full_32k 방해 패딩은 BM25 상위 문단(S0 전용), 블록 순서는 결정적 해시 순으로 섞는다.
- 모든 생성은 do_sample=False 를 명시 전달한다 (generation_config의 do_sample=true 무력화).
- S0 점수는 S1 실행을 막지 않으며, S2 판독기 선택과 gold_only F1 상한 보고에만 쓴다.
실행: python s0_reader_gate.py [--limit N] [--conditions closed_book gold_only orig_20 full_32k] [--force]
"""
import argparse
import hashlib
import json
import os
import re
import time

import numpy as np
import torch

import env_setup as E
from bm25 import BM25
from metrics.answer import AnswerMetric
from metrics.support import SupportMetric

FEWSHOT = """Example 1 (format only)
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

INSTR = ("Answer the question using the passages. Reply with exactly one JSON object and nothing else, in the form "
         '{"facts": [{"source": "Pxxxx", "fact": "..."}], "answer": "...", "citations": ["Pxxxx", ...]}.\n'
         '- "facts": at most 3 items, each one short sentence (at most 20 words) condensed from a single passage.\n'
         '- "answer": the shortest correct answer: a bare entity name, person name, date, number or short noun '
         "phrase. Never a full sentence. Always give your best answer; never leave it empty or say unknown.\n"
         '- "citations": ids of the passages you used.\n')


def build_prompt(question, blocks):
    """blocks: [(pid, title, text)]. 반환 (프롬프트, 어시스턴트 프리필)."""
    if blocks:
        ps = "Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks) + "\n"
        prefill = '{"facts": ['
    else:
        ps = "Passages: (none; answer from your own knowledge)\n"
        prefill = '{"facts": [], "answer": "'
    body = INSTR + "\n" + FEWSHOT + "\nNow the real task.\n" + ps + "Question: " + question + "\nOutput:"
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


def parse_output(prefill, gen):
    s = prefill + gen
    ans, cites, facts = "", [], []
    i = s.find("{")
    obj = None
    if i >= 0:
        depth = 0
        for j in range(i, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[i:j + 1])
                    except Exception:
                        obj = None
                    break
    if isinstance(obj, dict):
        ans = str(obj.get("answer", "")).strip()
        cites = [c for c in obj.get("citations", []) if isinstance(c, str)]
        facts = obj.get("facts", [])
        return ans, cites, True
    m = re.search(r'"answer"\s*:\s*"([^"\n]*)', s)
    if m:
        ans = m.group(1).strip()
    cites = re.findall(r"P\d{4}", s[s.find('"citations"'):]) if '"citations"' in s else []
    return ans, cites, False


def score_one(q, ans, cites, pid2idx):
    gold = [q["answer"]] + list(q.get("aliases", []))
    am = AnswerMetric()
    am(ans, gold)
    em, f1 = am.get_metric()
    pred_idx = []
    for k, c in enumerate(cites):
        pred_idx.append(pid2idx.get(c, -1 - k))
    sm = SupportMetric()
    sm(pred_idx, q["chain"])
    sem, sf1 = sm.get_metric()
    return em, f1, sem, sf1, sm._total_precision, sm._total_recall


def stratified_96(questions):
    out = []
    for h in (2, 3, 4):
        qs = sorted([q for q in questions if q["hop"] == h],
                    key=lambda q: hashlib.sha256((q["qid"] + "s0").encode()).hexdigest())
        out += qs[:32]
    return out


def make_blocks(cond, q, pool, bm25, ntok_of):
    if cond == "closed_book":
        return [], {}
    if cond == "gold_only":
        ps = [p for p in q["paras"] if p["sup"]]
    elif cond == "orig_20":
        ps = list(q["paras"])
    else:
        ps = list(q["paras"])
    items = [(p["title"], p["text"], p["idx"], p["h"]) for p in ps]
    if cond == "full_32k":
        own_h = {p["h"] for p in q["paras"]}
        total = sum(ntok_of[h] for _, _, _, h in items)
        rank = bm25.topk(q["question"], 6000, exclude=set(q["own_pool"]))
        for r in rank:
            pp = pool["paragraphs"][int(r)]
            if pp["h"] in own_h:
                continue
            if total + pp["ntok"] > 32000:
                if total >= 30000:
                    break
                continue
            items.append((pp["title"], pp["text"], -1000 - int(r), pp["h"]))
            total += pp["ntok"]
            if total >= 31900:
                break
        items.sort(key=lambda t: hashlib.sha256((q["qid"] + t[3]).encode()).hexdigest())
    blocks = []
    pid2idx = {}
    for k, (t, x, idx, h) in enumerate(items):
        pid = "P%04d" % (k + 1)
        blocks.append((pid, t, x))
        pid2idx[pid] = idx
    return blocks, pid2idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conditions", nargs="+", default=["closed_book", "gold_only", "orig_20", "full_32k"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=E.RESULTS + "/s0")
    ap.add_argument("--bs", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    questions = E.jload(E.SPLITS + "/probe_dev.json")
    pool = E.jload(E.SPLITS + "/probe_dev_pool.json")
    if args.limit:
        questions = questions[:args.limit] if args.limit >= 3 else questions[:args.limit]
    ntok_of = {p["h"]: p["ntok"] for p in pool["paragraphs"]}
    bm25 = BM25([p["title"] + "\n" + p["text"] for p in pool["paragraphs"]]) if "full_32k" in args.conditions else None
    from qwen_encoder import QwenEncoder
    enc = QwenEncoder()
    summary = {"generation": {"do_sample": False, "max_new_tokens": 256, "model": "Qwen3-4B-Instruct-2507(BF16,sdpa)"},
               "conditions": {}}
    closed_em = {}
    for cond in args.conditions:
        qs = questions
        if cond == "full_32k":
            qs = stratified_96(questions) if not args.limit else questions
        rawp = args.out + "/%s_raw.jsonl" % cond
        if os.path.exists(rawp) and not args.force:
            E.log("건너뜀(이미 존재): " + rawp, "s0")
            continue
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        recs = []
        bs = 1 if cond == "full_32k" else args.bs
        for i in range(0, len(qs), bs):
            chunk = qs[i:i + bs]
            prompts, prefills, pid_maps, ntoks = [], [], [], []
            for q in chunk:
                blocks, pid2idx = make_blocks(cond, q, pool, bm25, ntok_of)
                pr, pf = build_prompt(q["question"], blocks)
                prompts.append(pr)
                prefills.append(pf)
                pid_maps.append(pid2idx)
                ntoks.append(sum(ntok_of.get(h, 0) for h in []))
            pre_t = None
            if cond == "full_32k":
                ids = enc.tok(prompts[0], add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
                torch.cuda.synchronize()
                tp = time.time()
                with torch.no_grad():
                    enc.model(input_ids=ids, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                pre_t = time.time() - tp
                n_prompt_tokens = ids.shape[1]
                torch.cuda.empty_cache()
            tg = time.time()
            outs = enc.generate(prompts, max_new_tokens=40 if cond == "closed_book" else 256, max_bs=bs,
                                max_tokens_batch=40000)
            gen_t = time.time() - tg
            for q, pf, pm, out, pr in zip(chunk, prefills, pid_maps, outs, prompts):
                ans, cites, parsed = parse_output(pf, out)
                em, f1, sem, sf1, sp, sr = score_one(q, ans, cites, pm)
                rec = {"qid": q["qid"], "hop": q["hop"], "cond": cond, "answer_pred": ans, "citations": cites,
                       "json_ok": parsed, "em": em, "f1": f1, "sup_em": sem, "sup_f1": sf1, "sup_prec": sp,
                       "sup_rec": sr, "raw": pf + out, "gold": q["answer"], "gen_seconds": gen_t / len(chunk)}
                if pre_t is not None:
                    rec["prefill_seconds"] = pre_t
                    rec["prompt_tokens"] = n_prompt_tokens
                recs.append(rec)
                if cond == "closed_book":
                    closed_em[q["qid"]] = em
            if (i // bs) % 10 == 0:
                E.log("%s %d/%d" % (cond, min(i + bs, len(qs)), len(qs)), "s0")
        with open(rawp, "w", encoding="utf8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
        summary["conditions"][cond] = cond_summary(recs, peak, time.time() - t0)
        E.log("%s 요약: %s" % (cond, json.dumps(summary["conditions"][cond]["overall"], ensure_ascii=False)), "s0")
    if os.path.exists(args.out + "/closed_book_raw.jsonl"):
        cb = {}
        for line in open(args.out + "/closed_book_raw.jsonl", encoding="utf8"):
            r = json.loads(line)
            cb[r["qid"]] = r["em"]
        summary["memorized_closed_book_em1"] = sorted(k for k, v in cb.items() if v >= 1.0)
        for cond in ("gold_only", "orig_20", "full_32k"):
            p = args.out + "/%s_raw.jsonl" % cond
            if os.path.exists(p):
                rs = [json.loads(l) for l in open(p, encoding="utf8")]
                nm = [r for r in rs if cb.get(r["qid"], 0.0) < 1.0]
                if nm:
                    summary.setdefault("non_memorized", {})[cond] = {
                        "n": len(nm), "f1": float(np.mean([r["f1"] for r in nm])) * 100,
                        "em": float(np.mean([r["em"] for r in nm])) * 100}
    summary["reference_gate"] = {"gold_only_f1_ge_45": None, "non_memorized_gold_only_f1_ge_40": None,
                                 "note": "S0는 S1을 막지 않는다(S2 판독기 선택용)."}
    go = summary["conditions"].get("gold_only") or {}
    if go:
        summary["reference_gate"]["gold_only_f1_ge_45"] = go["overall"]["f1"] >= 45.0
    nm = summary.get("non_memorized", {}).get("gold_only")
    if nm:
        summary["reference_gate"]["non_memorized_gold_only_f1_ge_40"] = nm["f1"] >= 40.0
    E.jdump(summary, args.out + "/S0_SUMMARY.json")
    E.jdump(summary, args.out + "/S0_RESULT.json")
    enc.close()
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:4000])


def cond_summary(recs, peak_mib, seconds):
    def agg(rs):
        return {"n": len(rs), "em": float(np.mean([r["em"] for r in rs])) * 100,
                "f1": float(np.mean([r["f1"] for r in rs])) * 100,
                "sup_f1": float(np.mean([r["sup_f1"] for r in rs])) * 100,
                "sup_recall": float(np.mean([r["sup_rec"] for r in rs])) * 100,
                "json_ok": float(np.mean([r["json_ok"] for r in rs])) * 100}
    out = {"overall": agg(recs), "by_hop": {}, "peak_vram_mib": peak_mib, "seconds": seconds}
    for h in (2, 3, 4):
        rs = [r for r in recs if r["hop"] == h]
        if rs:
            out["by_hop"][str(h)] = agg(rs)
    if recs and "prefill_seconds" in recs[0]:
        out["mean_prefill_seconds"] = float(np.mean([r["prefill_seconds"] for r in recs]))
        out["mean_gen_seconds"] = float(np.mean([r["gen_seconds"] for r in recs]))
        out["mean_prompt_tokens"] = float(np.mean([r["prompt_tokens"] for r in recs]))
    return out


if __name__ == "__main__":
    main()
