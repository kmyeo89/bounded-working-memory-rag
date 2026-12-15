"""Sprint 3 Phase 1 P1b 다중 체인 독립 독해 프롬프트 및 Lenient-A/confidence 파서."""
import json
import re

MAX_NEW_TOKENS_P1 = 256

FEWSHOT_P1B = """Example 1 (format only)
Passages:
[P0001] Lake Alder
Lake Alder is a freshwater lake in the north of the fictional country of Norlandia. It was named after the explorer Mira Venn.
[P0002] Mira Venn
Mira Venn (born 1802) was a cartographer who charted the northern coast of Norlandia.
Question: In what year was the person after whom Lake Alder is named born?
Output: {"facts": [{"source": "P0001", "fact": "Lake Alder was named after Mira Venn."}, {"source": "P0002", "fact": "Mira Venn was born in 1802."}], "answer": "1802", "confidence": 95, "citations": ["P0001", "P0002"]}

Example 2 (format only)
Passages:
[P0001] Harbor Bell
The Harbor Bell is a ship built in the city of Tarsa.
Question: In which city was the Harbor Bell built?
Output: {"facts": [{"source": "P0001", "fact": "The Harbor Bell was built in Tarsa."}], "answer": "Tarsa", "confidence": 95, "citations": ["P0001"]}
"""

INSTR_P1B = (
    "Answer the question using ONLY the passages below. Reply with exactly one JSON object and nothing else, in the form "
    '{"facts": [{"source": "Pxxxx", "fact": "..."}], "answer": "...", "confidence": 0-100, "citations": ["Pxxxx", ...]}.\n'
    '- "facts": at most 4 items, each one short sentence (at most 18 words) condensed from a single passage.\n'
    '- "answer": the shortest correct answer: a bare entity name, person name, date, number or short noun '
    'phrase. Never a full sentence. If the passages clearly do not support an answer, reply "unknown" with low confidence (0-20).\n'
    '- "confidence": an integer from 0 to 100 reflecting how completely the passages support your answer.\n'
    '- "citations": ids of the passages you used.\n'
)


def build_p1b_prompt(question, blocks):
    """P1b 독립 체인 판독 프롬프트. blocks: [(pid, title, text)]. 반환 (prompt, prefill)."""
    if blocks:
        ps = "Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks) + "\n"
        prefill = '{"facts": ['
    else:
        ps = "Passages: (none)\n"
        prefill = '{"facts": [], "answer": "'
    body = INSTR_P1B + "\n" + FEWSHOT_P1B + "\nNow the real task.\n" + ps + "Question: " + question + "\nOutput:"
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


def extract_lenient_a_fallback(prefill, gen_text):
    """FORMAT_AUDIT.ko.md 기준 Lenient-A 폴백 추출기(이스케이프/미닫힘/비인용/평문 Answer: 복구)."""
    s = prefill + gen_text
    obj = _extract_first_json_obj(s)
    if isinstance(obj, dict):
        return str(obj.get("answer", "")).strip(), True
    # 1. 이스케이프 따옴표(\") 포함 완전/미닫힘 "answer": "..."
    m = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)"?', s)
    if m:
        raw_val = m.group(1)
        try:
            ans = json.loads('"' + raw_val.rstrip("\\") + '"')
        except Exception:
            ans = raw_val.replace('\\"', '"').replace("\\\\", "\\")
        return ans.strip(), False
    # 2. 작은따옴표/비인용 "answer": ...
    m2 = re.search(r'"answer"\s*:\s*\'([^\'\n]*)\'?', s)
    if m2:
        return m2.group(1).strip(), False
    m3 = re.search(r'"answer"\s*:\s*([^,\}\]\n]+)', s)
    if m3:
        return m3.group(1).strip().strip('"').strip("'"), False
    # 3. 평문 Answer: ...
    m4 = re.search(r'(?i)\bAnswer\s*:\s*([^\n]+)', s)
    if m4:
        return m4.group(1).strip(), False
    return "", False


def _parse_confidence(val, default=50):
    if val is None:
        return default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return max(0, min(100, int(round(float(val)))))
    m = re.search(r"\d+", str(val))
    if m:
        return max(0, min(100, int(m.group(0))))
    return default


def parse_p1b_output(prefill, gen_text, lenient_fn=None):
    """P1b 체인 응답 파싱. 반환 dict(answer, strict_answer, confidence, citations, facts, json_ok)."""
    s = prefill + gen_text
    obj = _extract_first_json_obj(s)
    if isinstance(obj, dict):
        ans_strict = str(obj.get("answer", "")).strip()
        ans_lenient = lenient_fn(prefill, gen_text) if lenient_fn is not None else ans_strict
        if isinstance(ans_lenient, tuple):
            ans_lenient = ans_lenient[0]
        conf = _parse_confidence(obj.get("confidence"), default=50)
        cites = [c for c in obj.get("citations", []) if isinstance(c, str)]
        facts = obj.get("facts", [])
        if not isinstance(facts, list):
            facts = []
        return {
            "answer": ans_lenient or ans_strict,
            "strict_answer": ans_strict,
            "confidence": conf,
            "citations": cites,
            "facts": facts,
            "json_ok": True,
        }

    # 폴백 복구
    m_strict = re.search(r'"answer"\s*:\s*"([^"\n]*)', s)
    ans_strict = m_strict.group(1).strip() if m_strict else ""
    if lenient_fn is not None:
        res_l = lenient_fn(prefill, gen_text)
        ans_lenient = res_l[0] if isinstance(res_l, tuple) else str(res_l)
    else:
        ans_lenient, _ = extract_lenient_a_fallback(prefill, gen_text)
    m_conf = re.search(r'"confidence"\s*:\s*(\d+(?:\.\d+)?)', s)
    conf = _parse_confidence(m_conf.group(1) if m_conf else None, default=50)
    cites = re.findall(r"P\d{4}", s[s.find('"citations"'):]) if '"citations"' in s else []
    return {
        "answer": ans_lenient or ans_strict,
        "strict_answer": ans_strict,
        "confidence": conf,
        "citations": cites,
        "facts": [],
        "json_ok": False,
    }
