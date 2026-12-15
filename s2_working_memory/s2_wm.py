"""Sprint 2 작업기억 프롬프트, JSON 파서, 스크래치패드 상한/축출, 포인터 재열람 무결성."""
import json
import re

import env_setup as E

MAX_FINAL_NEW_TOKENS = 192
MAX_SELECT_NEW_TOKENS = 96
MAX_EVICT_NEW_TOKENS = 112
MAX_ROUTE_NEW_TOKENS = 128

MAX_SCRATCH_LINES = 5
MAX_SCRATCH_TOKENS = 150
MAX_ACTIVE_TOKENS = 900
MAX_REOPEN_PASSAGES = 5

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


def build_final_prompt(question, blocks):
    """모든 조건 공통 최종 판독 프롬프트. blocks: [(pid, title, text)]. 반환 (prompt, prefill)."""
    if blocks:
        ps = "Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks) + "\n"
        prefill = '{"facts": ['
    else:
        ps = "Passages: (none; answer from your own knowledge)\n"
        prefill = '{"facts": [], "answer": "'
    body = INSTR_FINAL + "\n" + FEWSHOT_FINAL + "\nNow the real task.\n" + ps + "Question: " + question + "\nOutput:"
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


def _extract_first_json_obj(s):
    i = s.find("{")
    if i < 0:
        return None
    depth = 0
    in_str = False
    esc = False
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
    """최종 JSON 파싱. 반환 (answer, citations_list, facts_list, parsed_ok)."""
    s = prefill + gen
    obj = _extract_first_json_obj(s)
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


# ------------------------------ 스크래치패드 및 활성 창 제한 ------------------------------
def format_scratchpad(items):
    if not items:
        return "(empty)"
    return "\n".join("[%s] %s" % (it["source"], it["fact"]) for it in items)


def _clean_fact(fact):
    return re.sub(r"\s+", " ", str(fact or "")).strip()


def enforce_scratchpad_limits(raw_items, valid_pids, tok,
                              max_lines=MAX_SCRATCH_LINES, max_tokens=MAX_SCRATCH_TOKENS):
    """스크래치패드 항목을 valid_pids로 검증하고 최대 5줄, <=150토큰으로 강제 제한.

    반환: (kept_items, formatted_text, evicted_by_cap_count, invalid_pid_count).
    """
    valid_set = set(valid_pids)
    dedup = []
    seen = set()
    invalid_pid_cnt = 0
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        src = str(it.get("source", "")).strip()
        fact = _clean_fact(it.get("fact", ""))
        if not src or not fact:
            continue
        if src not in valid_set:
            invalid_pid_cnt += 1
            continue
        key = (src, E.norm_text(fact))
        if key in seen:
            continue
        seen.add(key)
        dedup.append({"source": src, "fact": fact})
    evicted = 0
    if len(dedup) > max_lines:
        evicted += len(dedup) - max_lines
        dedup = dedup[:max_lines]
    while len(dedup) > 1 and E.token_len(tok, format_scratchpad(dedup)) > max_tokens:
        dedup.pop()
        evicted += 1
    if len(dedup) == 1 and E.token_len(tok, format_scratchpad(dedup)) > max_tokens:
        words = dedup[0]["fact"].split()
        lo, hi = 1, len(words)
        best = words[0] if words else ""
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = [{"source": dedup[0]["source"], "fact": " ".join(words[:mid])}]
            if E.token_len(tok, format_scratchpad(cand)) <= max_tokens:
                best = " ".join(words[:mid])
                lo = mid + 1
            else:
                hi = mid - 1
        dedup[0]["fact"] = best
        evicted += 1
    return dedup, format_scratchpad(dedup), evicted, invalid_pid_cnt


# ------------------------------ 중간 단계 프롬프트 & 파서 ------------------------------
def build_select_prompt(question, blocks):
    """④b wm_select_reread: 2K 문단을 1회 읽어 최대 5개 Pxxxx 포인터 선택."""
    ps = "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks)
    body = (
        "Select up to 5 passage IDs from Passages that together provide the evidence chain needed to answer the Question.\n"
        'Reply with exactly one JSON object: {"selected": ["Pxxxx", ...]}.\n\n'
        f"Question: {question}\n"
        f"Passages:\n{ps}\n"
        "Output:"
    )
    prefill = '{"selected": ['
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


def parse_select_output(prefill, gen, valid_pids, max_k=MAX_REOPEN_PASSAGES):
    """④b 선택 출력 파싱. 반환 (selected_pids, parsed_ok, invalid_pid_cnt)."""
    s = prefill + gen
    obj = _extract_first_json_obj(s)
    valid_set = set(valid_pids)
    raw_pids = []
    parsed_ok = False
    if isinstance(obj, dict) and isinstance(obj.get("selected"), list):
        raw_pids = [str(x).strip() for x in obj["selected"] if isinstance(x, str)]
        parsed_ok = True
    else:
        raw_pids = re.findall(r"P\d{4}", gen)
        if raw_pids or gen.strip().startswith("]"):
            parsed_ok = False
    selected = []
    seen = set()
    invalid_cnt = 0
    for pid in raw_pids:
        if pid not in valid_set:
            invalid_cnt += 1
            continue
        if pid in seen:
            continue
        seen.add(pid)
        selected.append(pid)
        if len(selected) >= max_k:
            break
    return selected, parsed_ok, invalid_cnt


def _build_step_prompt_raw(mode, question, scratchpad_text, blocks):
    ps = "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks)
    if mode == "evict":
        instr = (
            "Update the scratchpad with only key facts needed to answer the Question. "
            "Keep still-needed items from Current scratchpad (with their exact source IDs) and add/replace with key facts from New passages. "
            "Drop irrelevant lines.\n"
            'Reply with one JSON object: {"scratchpad": [{"source": "Pxxxx", "fact": "<=18 words>"}]} '
            f"(at most {MAX_SCRATCH_LINES} items, <={MAX_SCRATCH_TOKENS} tokens).\n\n"
        )
    elif mode == "route":
        instr = (
            "Decide whether you have enough facts to answer the Question, and update the scratchpad. "
            "Keep still-needed items from Current scratchpad (exact source IDs) and add key facts from New passages.\n"
            "Reply with exactly one compact JSON object:\n"
            '{"sufficient": true/false, "next_query": "short <=12-word search query if false else empty", '
            '"scratchpad": [{"source": "Pxxxx", "fact": "<=12 words>"}]}\n'
            f"Limits: at most {MAX_SCRATCH_LINES} scratchpad items (<={MAX_SCRATCH_TOKENS} tokens).\n\n"
        )
    else:
        raise ValueError(mode)
    body = (
        instr
        + f"Question: {question}\n"
        + f"Current scratchpad:\n{scratchpad_text}\n"
        + f"New passages:\n{ps}\n"
        + "Output:"
    )
    prefill = '{"sufficient": ' if mode == "route" else '{"scratchpad": ['
    return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + prefill, prefill


def pack_active_step_prompt(tok, mode, question, scratchpad_items, cand_blocks, max_active_tokens=MAX_ACTIVE_TOKENS):
    """활성 창 <=900 토큰을 엄격 보장하며 최대 3문단을 포장한다.

    cand_blocks: [(pid, pool_idx, title, text)].
    반환: (prompt, prefill, chosen_blocks, deferred_blocks, prompt_tokens).
    """
    stext = format_scratchpad(scratchpad_items)
    chosen = []
    for idx, (pid, pi, title, text) in enumerate(cand_blocks):
        trial = [(b[0], b[2], b[3]) for b in chosen] + [(pid, title, text)]
        pr, pf = _build_step_prompt_raw(mode, question, stext, trial)
        if E.token_len(tok, pr) <= max_active_tokens:
            chosen.append((pid, pi, title, text))
        else:
            if len(chosen) == 0:
                words = text.split()
                lo, hi = 1, len(words)
                best_txt = ""
                while lo <= hi:
                    mid = (lo + hi) // 2
                    t_try = " ".join(words[:mid])
                    pr_try, _ = _build_step_prompt_raw(mode, question, stext, [(pid, title, t_try)])
                    if E.token_len(tok, pr_try) <= max_active_tokens:
                        best_txt = t_try
                        lo = mid + 1
                    else:
                        hi = mid - 1
                chosen.append((pid, pi, title, best_txt))
                deferred = cand_blocks[idx + 1:]
            else:
                deferred = cand_blocks[idx:]
            pr, pf = _build_step_prompt_raw(mode, question, stext, [(b[0], b[2], b[3]) for b in chosen])
            ptok = E.token_len(tok, pr)
            return pr, pf, chosen, deferred, ptok
    pr, pf = _build_step_prompt_raw(mode, question, stext, [(b[0], b[2], b[3]) for b in chosen])
    ptok = E.token_len(tok, pr)
    return pr, pf, chosen, [], ptok


_ITEM_RE = re.compile(r'\{\s*"source"\s*:\s*"(P\d{4})"\s*,\s*"fact"\s*:\s*"([^"\n]*)"\s*\}')


def parse_evict_output(prefill, gen, prev_scratchpad, valid_pids, tok):
    """④ wm_iter_evict 중간 출력 파싱. 실패 시 직전 스크래치 유지."""
    s = prefill + gen
    obj = _extract_first_json_obj(s)
    parsed_ok = False
    raw_items = None
    if isinstance(obj, dict) and isinstance(obj.get("scratchpad"), list):
        raw_items = obj["scratchpad"]
        parsed_ok = True
    else:
        matches = _ITEM_RE.findall(s)
        if matches:
            raw_items = [{"source": m[0], "fact": m[1]} for m in matches]
            parsed_ok = True
        elif gen.lstrip().startswith("]"):
            raw_items = []
            parsed_ok = True
    if not parsed_ok:
        return list(prev_scratchpad), format_scratchpad(prev_scratchpad), False, 0, 0
    kept, stext, evicted, inv = enforce_scratchpad_limits(raw_items, valid_pids, tok)
    return kept, stext, True, evicted, inv


def parse_route_output(prefill, gen, prev_scratchpad, valid_pids, tok):
    """⑤ wm_active_route 중간 출력 파싱: sufficient + next_query + scratchpad."""
    s = prefill + gen
    obj = _extract_first_json_obj(s)
    if isinstance(obj, dict) and ("sufficient" in obj) and isinstance(obj.get("scratchpad"), list):
        kept, stext, evicted, inv = enforce_scratchpad_limits(obj["scratchpad"], valid_pids, tok)
        suf = bool(obj.get("sufficient", False))
        nq = _clean_fact(obj.get("next_query", ""))
        return kept, stext, suf, nq, True, evicted, inv
    # 부분 JSON 복구: sufficient와 next_query가 먼저 출력되고 scratchpad 뒤쪽만 잘린 경우 포함
    msuf = re.search(r'"sufficient"\s*:\s*(true|false)', s, flags=re.I)
    mnq = re.search(r'"next_query"\s*:\s*"([^"\n]*)', s)
    matches = _ITEM_RE.findall(s)
    has_sp_key = '"scratchpad"' in s
    if msuf and (matches or has_sp_key):
        raw_items = [{"source": m[0], "fact": m[1]} for m in matches]
        if raw_items:
            kept, stext, evicted, inv = enforce_scratchpad_limits(raw_items, valid_pids, tok)
        else:
            kept, stext, evicted, inv = list(prev_scratchpad), format_scratchpad(prev_scratchpad), 0, 0
        suf = msuf.group(1).lower() == "true"
        nq = _clean_fact(mnq.group(1)) if mnq else ""
        ok = bool(matches) or ('"scratchpad": []' in s.replace(" ", ""))
        return kept, stext, suf, nq, ok, evicted, inv
    return list(prev_scratchpad), format_scratchpad(prev_scratchpad), False, "", False, 0, 0


# ------------------------------ 포인터 재열람 무결성 ------------------------------
def reopen_passages(selected_pids, pid2pool, paras, fallback_pool_idxs=(), max_k=MAX_REOPEN_PASSAGES):
    """스크래치패드/선택 포인터 Pxxxx를 원문 저장소에서 해시 대조해 재열람한다.

    반환: dict(blocks, pid2pool_final, pool_idxs, used_fallback, hash_ok, selected_valid_count).
    """
    final_pool = []
    seen = set()
    hash_ok = True
    for pid in selected_pids:
        pi = pid2pool.get(pid)
        if pi is None or pi < 0 or pi >= len(paras):
            hash_ok = False
            continue
        p = paras[pi]
        if E.para_hash(p["title"], p["text"]) != p["h"]:
            hash_ok = False
            continue
        if pi not in seen:
            seen.add(pi)
            final_pool.append(int(pi))
            if len(final_pool) >= max_k:
                break
    selected_valid_count = len(final_pool)
    used_fallback = False
    if not final_pool and fallback_pool_idxs:
        used_fallback = True
        for pi in fallback_pool_idxs:
            pi = int(pi)
            if pi not in seen and 0 <= pi < len(paras):
                p = paras[pi]
                if E.para_hash(p["title"], p["text"]) != p["h"]:
                    hash_ok = False
                seen.add(pi)
                final_pool.append(pi)
                if len(final_pool) >= max_k:
                    break
    blocks = []
    pid2pool_final = {}
    for k, pi in enumerate(final_pool):
        pid = "P%04d" % (k + 1)
        p = paras[pi]
        blocks.append((pid, p["title"], p["text"]))
        pid2pool_final[pid] = pi
    return {
        "blocks": blocks,
        "pid2pool": pid2pool_final,
        "pool_idxs": final_pool,
        "used_fallback": used_fallback,
        "hash_ok": hash_ok,
        "selected_valid_count": selected_valid_count,
    }
