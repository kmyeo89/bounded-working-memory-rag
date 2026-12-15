"""Sprint 4 (advisor_revision_s4) 다중 백본 통합 어댑터 (Qwen3-4B / Phi-4-mini-3.8B / Ministral-8B).

SPRINT4_ADVISOR_SPEC.ko.md §2.1, §2.2 및 안전핀 A1, B2, M1, M2 준수:
- Qwen 전용 ChatML 문자열 하드코딩 완전 폐기 -> tokenizer.apply_chat_template(..., add_generation_prompt=True) + 네이티브 eos_token_id.
- 백본 자체 토크나이저 실시간 토큰 계수(ntok) -> Qwen ntok 캐시 타 백본 재사용 금지.
- 모델 config.json 기반 BF16 KV MiB/1K 계산 및 실측 past_key_values 바이트 계측기 제공.
- RoPE 안전 캡 불변식(B2): W_32K_PASSAGE_CAP = min(32000, max_pos - prompt_ovh - max_new_tokens - ROPE_SAFETY_MARGIN(256)).
- Zone G (P4-Gen) JSON 스키마(A1):
    {"facts": [...], "answer": "...", "citations": ["P..."], "status": "SUFFICIENT"|"NEED_MORE"}
    MAX_NEW_TOKENS = 512 (Zone M 호환 시 256t 스위치 지원), 비오염 합성 예시(Lake Alder / Mira Venn / Harbor Bell),
    코드펜스·부분매치·'So the answer is:' 대칭 관대 파서.
"""
import gc
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

import s4_env as E

MAX_NEW_TOKENS_ZONE_G = 512
MAX_NEW_TOKENS_ZONE_M = 256
ROPE_SAFETY_MARGIN = 256

BACKBONE_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen3_4b": {
        "name": "Qwen3-4B-Instruct-2507",
        "path": E.QWEN_DIR,
        "family": "qwen3",
        "default_max_pos": 262144,
    },
    "phi4_mini": {
        "name": "Phi-4-mini-instruct",
        "path": E.MODELS_DIR + "/Phi-4-mini-instruct",
        "family": "phi3",
        "default_max_pos": 131072,
    },
    "ministral_8b": {
        "name": "Ministral-8B-Instruct-2410",
        "path": E.MODELS_DIR + "/Ministral-8B-Instruct-2410",
        "family": "mistral",
        "default_max_pos": 32768,
    },
}

# ------------------------------ 비오염 합성 예시 & Zone G/M 프롬프트 (A1) ------------------------------
FEWSHOT_ZONE_G = """Example 1 (format only)
Passages:
[P0001] Lake Alder
Lake Alder is a freshwater lake in the north of the fictional country of Norlandia. It was named after the explorer Mira Venn.
[P0002] Mira Venn
Mira Venn (born 1802) was a cartographer who charted the northern coast of Norlandia.
Question: In what year was the person after whom Lake Alder is named born?
Output: {"facts": [{"source": "P0001", "fact": "Lake Alder was named after Mira Venn."}, {"source": "P0002", "fact": "Mira Venn was born in 1802."}], "answer": "1802", "citations": ["P0001", "P0002"], "status": "SUFFICIENT"}

Example 2 (format only)
Passages:
[P0001] Harbor Bell
The Harbor Bell is a ship built in the city of Tarsa.
Question: In which city was the Harbor Bell built?
Output: {"facts": [{"source": "P0001", "fact": "The Harbor Bell was built in Tarsa."}], "answer": "Tarsa", "citations": ["P0001"], "status": "SUFFICIENT"}
"""

INSTR_ZONE_G = (
    "Answer the question using the passages. Reply with exactly one JSON object and nothing else, in the form "
    '{"facts": [{"source": "Pxxxx", "fact": "..."}], "answer": "...", "citations": ["Pxxxx", ...], "status": "SUFFICIENT"|"NEED_MORE"}.\n'
    '- "facts": include ONLY the 1 to 4 key atomic facts strictly needed to answer the question (at most 15 words each); NEVER summarize unused or irrelevant passages.\n'
    '- "answer": ALWAYS give your best shortest answer candidate (a bare entity name, person name, date, number, or short noun phrase; never a full sentence, never empty or "unknown", even when status is "NEED_MORE").\n'
    '- "citations": passage IDs you used.\n'
    '- "status": "SUFFICIENT" if the passages fully close every reasoning hop to the final answer; otherwise "NEED_MORE".\n'
)

FEWSHOT_ZONE_M = """Example 1 (format only)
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

INSTR_ZONE_M = (
    "Answer the question using the passages. Reply with exactly one JSON object and nothing else, in the form "
    '{"facts": [{"source": "Pxxxx", "fact": "..."}], "answer": "...", "citations": ["Pxxxx", ...]}.\n'
    '- "facts": at most 4 items, each one short sentence (at most 18 words) condensed from a single passage.\n'
    '- "answer": the shortest correct answer: a bare entity name, person name, date, number or short noun '
    "phrase. Never a full sentence. Always give your best answer; never leave it empty or say unknown.\n"
    '- "citations": ids of the passages you used.\n'
)


def blocks_from_pool(paras: Sequence[Dict], pool_idxs: Sequence[int]) -> Tuple[List[Tuple[str, str, str]], Dict[str, int]]:
    blocks = []
    pid2pool = {}
    for k, pi in enumerate(pool_idxs):
        pid = "P%04d" % (k + 1)
        p = paras[int(pi)]
        blocks.append((pid, str(p["title"]), str(p["text"])))
        pid2pool[pid] = int(pi)
    return blocks, pid2pool


def build_qa_user_content(question: str, blocks: Sequence[Tuple[str, str, str]],
                          zone: str = "G", note_block: str = "", extra_instr: str = "") -> Tuple[str, str]:
    """Zone G (P4-Gen) 또는 Zone M 호환 사용자 본문과 assistant prefill 생성."""
    instr = INSTR_ZONE_G if zone.upper() == "G" else INSTR_ZONE_M
    fewshot = FEWSHOT_ZONE_G if zone.upper() == "G" else FEWSHOT_ZONE_M
    if extra_instr:
        instr = instr + extra_instr.rstrip() + "\n"
    if blocks:
        ps = "Passages:\n" + "\n".join("[%s] %s\n%s" % (pid, t, x) for pid, t, x in blocks) + "\n"
        prefill = '{"facts": ['
    else:
        ps = "Passages: (none; answer from your own knowledge)\n"
        prefill = '{"facts": [], "answer": "'
    note_part = (note_block.rstrip() + "\n") if note_block else ""
    user_text = (
        instr + "\n" + fewshot + "\nNow the real task.\n"
        + note_part + ps + "Question: " + str(question) + "\nOutput:"
    )
    return user_text, prefill


# ------------------------------ 코드펜스/부분매치 대칭 관대 파서 ------------------------------
def strip_code_fences(text: str) -> str:
    s = str(text or "")
    s = re.sub(r"^\s*```(?:json|JSON)?\s*", "", s)
    s = re.sub(r"\s*```\s*$", "", s)
    return s


def extract_first_json_obj(text: str) -> Optional[Dict[str, Any]]:
    s = strip_code_fences(text)
    i = s.find("{")
    if i < 0:
        return None
    depth, in_str, esc = 0, False, False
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
                    obj = json.loads(s[i : j + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def _extract_answer_lenient_from_str(s: str) -> str:
    m = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\\n])*)', s)
    if m:
        raw = m.group(1)
        while raw.endswith("\\") and not raw.endswith("\\\\"):
            raw = raw[:-1]
        try:
            return json.loads('"' + raw + '"').strip()
        except Exception:
            return raw.replace('\\"', '"').replace("\\\\", "\\").strip()
    m = re.search(r'"answer"\s*:\s*\'([^\'\n]*)', s)
    if m:
        return m.group(1).strip()
    m = re.search(r'"answer"\s*:\s*([^,\}\]\n"\']+)', s)
    if m:
        return m.group(1).strip()
    m = re.search(r"(?i)so\s+the\s+answer\s+is\s*:\s*([^\n\.]+)", s)
    if m:
        return m.group(1).strip().strip('"').strip("'")
    m = re.search(r"(?i)\banswer\s*:\s*([^\n]+)", s)
    if m:
        return m.group(1).strip().strip('"').strip("'")
    return ""


def parse_structured_output(prefill: str, gen_text: str) -> Dict[str, Any]:
    """Zone G / Zone M / 코드펜스 / 외부 알고리즘 단답 통합 대칭 파서."""
    raw = str(prefill) + strip_code_fences(gen_text)
    obj = extract_first_json_obj(raw)
    if isinstance(obj, dict):
        ans = str(obj.get("answer", "")).strip()
        cites = [str(c).strip() for c in obj.get("citations", []) if isinstance(c, str)]
        facts = obj.get("facts", [])
        if not isinstance(facts, list):
            facts = []
        status = str(obj.get("status", "")).strip().upper()
        if status not in ("SUFFICIENT", "NEED_MORE"):
            status = "SUFFICIENT" if ans and ans.lower() != "unknown" else "NEED_MORE"
        return {
            "answer": ans,
            "answer_strict": ans,
            "citations": cites,
            "facts": facts,
            "status": status,
            "json_ok": True,
            "parse_ok": True,
        }

    # 부분매치·정규식 관대 복구
    ans_l = _extract_answer_lenient_from_str(raw)
    cites = re.findall(r"P\d{4}", raw[raw.find('"citations"'):]) if '"citations"' in raw else re.findall(r"P\d{4}", raw)
    # 중복 제거 순서 보존
    cites = list(dict.fromkeys(cites))
    ms = re.search(r'"status"\s*:\s*"(SUFFICIENT|NEED_MORE)"', raw, re.IGNORECASE)
    status = ms.group(1).upper() if ms else ("SUFFICIENT" if ans_l and ans_l.lower() != "unknown" else "NEED_MORE")
    return {
        "answer": ans_l,
        "answer_strict": ans_l,
        "citations": cites,
        "facts": [],
        "status": status,
        "json_ok": False,
        "parse_ok": bool(ans_l != ""),
    }


# ------------------------------ Config 기반 KV 캐시 및 RoPE 안전 캡 (B2) ------------------------------
def kv_mib_per_1k_from_config(cfg: Any, dtype_bytes: int = 2) -> float:
    """모델 config 에서 BF16(2B) 기준 1K(1024) 토큰당 이론 KV 캐시(MiB) 계산."""
    get = (lambda k, d=None: cfg.get(k, d)) if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
    n_layers = int(get("num_hidden_layers", 36))
    n_heads = int(get("num_attention_heads", 32))
    n_kv = int(get("num_key_value_heads", n_heads))
    hidden = int(get("hidden_size", 2560))
    head_dim = get("head_dim", None)
    head_dim = int(head_dim) if head_dim is not None else int(hidden // n_heads)
    # 2 (K,V) * L * H_kv * d_h * dtype_bytes * 1024 / 2^20
    return float(2 * n_layers * n_kv * head_dim * int(dtype_bytes) * 1024) / float(2 ** 20)


def kv_mib_for_tokens(tokens: float, kv_mib_per_1k: float) -> float:
    return float(tokens) / 1024.0 * float(kv_mib_per_1k)


def compute_kv_mib_from_past(past_key_values: Any) -> float:
    """실제 Transformers past_key_values / DynamicCache 텐서 바이트 합계(MiB) 계측."""
    if past_key_values is None:
        return 0.0
    total_bytes = 0
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for t in list(past_key_values.key_cache) + list(past_key_values.value_cache):
            if isinstance(t, torch.Tensor):
                total_bytes += t.numel() * t.element_size()
        return float(total_bytes) / float(2 ** 20)
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if isinstance(t, torch.Tensor):
                    total_bytes += t.numel() * t.element_size()
        if total_bytes > 0:
            return float(total_bytes) / float(2 ** 20)
    try:
        for item in past_key_values:
            if isinstance(item, (tuple, list)):
                for t in item:
                    if isinstance(t, torch.Tensor):
                        total_bytes += t.numel() * t.element_size()
            elif isinstance(item, torch.Tensor):
                total_bytes += item.numel() * item.element_size()
    except TypeError:
        pass
    return float(total_bytes) / float(2 ** 20)


def compute_rope_safe_32k_cap(max_position_embeddings: int, prompt_ovh: int,
                              max_new_tokens: int, margin: int = ROPE_SAFETY_MARGIN) -> int:
    """B2 RoPE 안전 캡 불변식: W_32K_PASSAGE_CAP = min(32000, max_pos - ovh - max_new - margin)."""
    cap = min(32000, int(max_position_embeddings) - int(prompt_ovh) - int(max_new_tokens) - int(margin))
    if cap <= 0:
        raise ValueError(
            "RoPE 안전 캡 산출 불가: max_pos=%d ovh=%d max_new=%d margin=%d"
            % (max_position_embeddings, prompt_ovh, max_new_tokens, margin)
        )
    return int(cap)


def resolve_native_eos_ids(tokenizer: Any, model_config: Any = None) -> List[int]:
    """백본 네이티브 eos_token_id 리스트 수집 (Qwen/Phi-4/Ministral 호환)."""
    ids: List[int] = []

    def _add(val):
        if val is None:
            return
        if isinstance(val, (list, tuple)):
            for x in val:
                _add(x)
        else:
            iv = int(val)
            if iv >= 0 and iv not in ids:
                ids.append(iv)

    _add(getattr(tokenizer, "eos_token_id", None))
    if model_config is not None:
        _add(getattr(model_config, "eos_token_id", None))
    # 모델 어휘에 실제 존재하는 알려진 턴 종료 특수 토큰만 추가
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for tok_str in ("<|im_end|>", "<|end|>", "<|endoftext|>", "</s>", "<end_of_turn>"):
        if tok_str in vocab:
            _add(vocab[tok_str])
    return ids if ids else [0]


def format_chat_prompt(tokenizer: Any, user_text: str, system_text: Optional[str] = None,
                       assistant_prefill: str = "") -> str:
    """apply_chat_template 기반 백본 중립 프롬프트 조립 (Qwen ChatML 하드코딩 배제)."""
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": str(system_text)})
    msgs.append({"role": "user", "content": str(user_text)})
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        return str(rendered) + str(assistant_prefill)
    # 토크나이저 템플릿 없는 경량 모의 토크나이저 폴백
    sys_p = ("System: " + str(system_text) + "\n") if system_text else ""
    return sys_p + "User:\n" + str(user_text) + "\nAssistant:\n" + str(assistant_prefill)


def detect_missing_bos_id(tokenizer: Any) -> Optional[int]:
    """[Patch P-4] apply_chat_template(tokenize=True) vs tokenize=False 재토크나이징 BOS 누락 탐지."""
    if not (hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None)):
        return None
    try:
        probe_msgs = [{"role": "user", "content": "x"}]
        ids_true = tokenizer.apply_chat_template(probe_msgs, tokenize=True, add_generation_prompt=True)
        if hasattr(ids_true, "input_ids"):
            ids_true = ids_true["input_ids"]
        ids_true = [int(t) for t in ids_true]
        txt = tokenizer.apply_chat_template(probe_msgs, tokenize=False, add_generation_prompt=True)
        ids_false = [int(t) for t in tokenizer(str(txt), add_special_tokens=False)["input_ids"]]
        if ids_true and ids_false and ids_true[0] != ids_false[0] and ids_true[1:] == ids_false:
            return int(ids_true[0])
    except Exception:
        return None
    return None


def encode_with_bos_guard(tokenizer: Any, prompt: str, prepend_bos_id: Optional[int]) -> List[int]:
    """[Patch P-4] add_special_tokens=False 인코딩 시 누락된 네이티브 BOS 를 자동 선두 부착."""
    ids = [int(t) for t in tokenizer(str(prompt), add_special_tokens=False)["input_ids"]]
    if prepend_bos_id is not None:
        if not ids or ids[0] != int(prepend_bos_id):
            ids = [int(prepend_bos_id)] + ids
    return ids


@dataclass
class GenResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    seconds: float
    truncated: bool
    kv_mib_theoretical: float
    token_ids: Optional[List[int]] = None
    token_probs: Optional[List[float]] = None
    token_strings: Optional[List[str]] = None


def ensure_sdpa_contiguous_mask_patch() -> None:
    """[Hotfix #347] PyTorch 2.7 SDPA non-contiguous attn_mask 슬라이스 크래시 100% 무손실 방어."""
    import torch.nn.functional as _F
    if getattr(_F.scaled_dot_product_attention, "_s4_contig_wrapped", False):
        return
    _orig_sdpa = _F.scaled_dot_product_attention

    def _wrapped_sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        if attn_mask is not None and isinstance(attn_mask, torch.Tensor) and not attn_mask.is_contiguous():
            attn_mask = attn_mask.contiguous()
        return _orig_sdpa(query, key, value, attn_mask, *args, **kwargs)

    _wrapped_sdpa._s4_contig_wrapped = True
    _F.scaled_dot_product_attention = _wrapped_sdpa


# ------------------------------ 다중 백본 통합 어댑터 ------------------------------
class BackboneAdapter:
    """Qwen3-4B / Phi-4-mini-3.8B / Ministral-8B 통합 추론·토크나이징·KV 어댑터."""

    def __init__(self, backbone_key: str = "qwen3_4b", model_path: Optional[str] = None,
                 device: str = "cuda", load_model: bool = True):
        spec = BACKBONE_SPECS.get(backbone_key, {})
        self.backbone_key = str(backbone_key)
        self.model_path = str(model_path or spec.get("path", backbone_key))
        self.device = str(device)
        self.model = None

        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.config = AutoConfig.from_pretrained(self.model_path)
        if spec.get("family") == "mistral":
            try:
                self.tok = AutoTokenizer.from_pretrained(self.model_path, fix_mistral_regex=True)
            except TypeError:
                self.tok = AutoTokenizer.from_pretrained(self.model_path)
        else:
            self.tok = AutoTokenizer.from_pretrained(self.model_path)
        self.tok.padding_side = "right"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

        self.max_position_embeddings = int(
            getattr(self.config, "max_position_embeddings", spec.get("default_max_pos", 32768))
        )
        self.kv_mib_per_1k = kv_mib_per_1k_from_config(self.config, dtype_bytes=2)
        self.eos_token_ids = resolve_native_eos_ids(self.tok, self.config)
        self._prepend_bos_id = detect_missing_bos_id(self.tok)
        self._ntok_cache: Dict[int, int] = {}

        if load_model:
            import transformers.integrations.sdpa_attention as _sa
            _sa.use_gqa_in_sdpa = lambda attention_mask, key: False
            ensure_sdpa_contiguous_mask_patch()
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
            ).to(self.device)
            self.model.eval()

    def close(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def count_tokens(self, text: str) -> int:
        return len(self.tok(str(text), add_special_tokens=False)["input_ids"])

    def passage_token_lengths(self, paras: Sequence[Dict], use_cache: bool = True) -> List[int]:
        """백본 자체 토크나이저로 문단 토큰 수 실시간 계수 (M2: Qwen ntok 재사용 금지)."""
        out = []
        for idx, p in enumerate(paras):
            if use_cache and idx in self._ntok_cache:
                out.append(self._ntok_cache[idx])
                continue
            txt = "[P0001] %s\n%s\n" % (p["title"], p["text"])
            nt = self.count_tokens(txt)
            if use_cache:
                self._ntok_cache[idx] = nt
            out.append(nt)
        return out

    def prompt_overhead_tokens(self, zone: str = "G", sample_question: str = "What is the answer?",
                               note_block: str = "", extra_instr: str = "") -> int:
        user_text, prefill = build_qa_user_content(
            sample_question, [], zone=zone, note_block=note_block, extra_instr=extra_instr
        )
        full = format_chat_prompt(self.tok, user_text, assistant_prefill=prefill)
        return self.count_tokens(full)

    def rope_safe_32k_cap(self, zone: str = "G", max_new_tokens: Optional[int] = None,
                          sample_question: str = "") -> int:
        mnt = int(max_new_tokens or (MAX_NEW_TOKENS_ZONE_G if zone.upper() == "G" else MAX_NEW_TOKENS_ZONE_M))
        ovh = self.prompt_overhead_tokens(zone=zone, sample_question=sample_question or ("word " * 40))
        return compute_rope_safe_32k_cap(self.max_position_embeddings, ovh, mnt, margin=ROPE_SAFETY_MARGIN)

    def format_prompt(self, user_text: str, system_text: Optional[str] = None,
                      assistant_prefill: str = "") -> str:
        return format_chat_prompt(self.tok, user_text, system_text=system_text, assistant_prefill=assistant_prefill)

    def encode_prompt_ids(self, prompt: str) -> List[int]:
        """[Patch P-4] 네이티브 BOS 보존 프롬프트 인코딩."""
        return encode_with_bos_guard(self.tok, prompt, self._prepend_bos_id)

    @torch.no_grad()
    def generate_one(self, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS_ZONE_G,
                     return_token_probs: bool = False) -> GenResult:
        """bs=1 결정적 greedy 생성 (do_sample=False, logits_to_keep=1, RoPE 상한 단언)."""
        assert self.model is not None, "load_model=True 로 모델을 적재해야 generate_one 호출 가능"
        ids = self.encode_prompt_ids(prompt)
        L = len(ids)
        assert L + int(max_new_tokens) <= self.max_position_embeddings, (
            "RoPE 상한 초과: prompt(%d) + max_new(%d) > max_pos(%d)"
            % (L, max_new_tokens, self.max_position_embeddings)
        )
        ids_dev = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask_dev = torch.ones_like(ids_dev)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        gen_kwargs = dict(
            input_ids=ids_dev,
            attention_mask=mask_dev,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            logits_to_keep=1,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.eos_token_ids,
        )
        if return_token_probs:
            gen_kwargs["output_scores"] = True
            gen_kwargs["return_dict_in_generate"] = True
        g = self.model.generate(**gen_kwargs)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0

        if return_token_probs:
            seq = g.sequences[0, L:].tolist()
            probs = []
            for step_idx, sc in enumerate(g.scores):
                tok_id = int(seq[step_idx])
                p_row = torch.softmax(sc[0].float(), dim=-1)
                probs.append(float(p_row[tok_id].item()))
            tok_strs = [self.tok.decode([tid], skip_special_tokens=False) for tid in seq]
        else:
            seq = g[0, L:].tolist()
            probs = None
            tok_strs = None

        text = self.tok.decode(seq, skip_special_tokens=True)
        ended_with_eos = bool(seq and int(seq[-1]) in self.eos_token_ids)
        truncated = bool(len(seq) >= int(max_new_tokens) and not ended_with_eos)
        kv_mib = kv_mib_for_tokens(L, self.kv_mib_per_1k)
        del g, ids_dev, mask_dev
        return GenResult(
            text=text,
            prompt_tokens=int(L),
            generated_tokens=int(len(seq)),
            seconds=float(dt),
            truncated=truncated,
            kv_mib_theoretical=kv_mib,
            token_ids=[int(x) for x in seq] if return_token_probs else None,
            token_probs=probs,
            token_strings=tok_strs,
        )

    @torch.no_grad()
    def _run_left_padded_subbatch(self, id_lists: List[List[int]], max_new_tokens: int) -> List[GenResult]:
        """[Patch P-2] left-padding 강제 배치 추론 (입력 길이 슬라이싱 디코딩, OOM 자동 분할 폴백)."""
        B = len(id_lists)
        maxlen = max(len(x) for x in id_lists)
        assert maxlen + int(max_new_tokens) <= self.max_position_embeddings, (
            "RoPE 상한 초과(batch): maxlen(%d) + max_new(%d) > max_pos(%d)"
            % (maxlen, max_new_tokens, self.max_position_embeddings)
        )
        pad_id = int(self.tok.pad_token_id)
        ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        mask = torch.zeros((B, maxlen), dtype=torch.long)
        for r, seq in enumerate(id_lists):
            L = len(seq)
            ids[r, maxlen - L :] = torch.tensor(seq, dtype=torch.long)
            mask[r, maxlen - L :] = 1
        ids_dev = ids.to(self.device)
        mask_dev = mask.to(self.device)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        try:
            g = self.model.generate(
                input_ids=ids_dev,
                attention_mask=mask_dev,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                logits_to_keep=1,
                pad_token_id=pad_id,
                eos_token_id=self.eos_token_ids,
            )
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize()
            dt = (time.time() - t0) / max(1, B)
            results: List[GenResult] = []
            for r, seq_in in enumerate(id_lists):
                gen_seq = g[r, maxlen:].tolist()
                # 첫 EOS 까지만 유효 생성 토큰으로 절단 (배치 내 조기 종료 항목 패딩 제거)
                cut_seq = []
                ended_with_eos = False
                for tid in gen_seq:
                    cut_seq.append(int(tid))
                    if int(tid) in self.eos_token_ids:
                        ended_with_eos = True
                        break
                txt = self.tok.decode(cut_seq, skip_special_tokens=True)
                truncated = bool(len(cut_seq) >= int(max_new_tokens) and not ended_with_eos)
                L_in = len(seq_in)
                results.append(GenResult(
                    text=txt,
                    prompt_tokens=int(L_in),
                    generated_tokens=int(len(cut_seq)),
                    seconds=float(dt),
                    truncated=truncated,
                    kv_mib_theoretical=kv_mib_for_tokens(L_in, self.kv_mib_per_1k),
                ))
            del g, ids, mask, ids_dev, mask_dev
            return results
        except RuntimeError as ex:
            del ids, mask, ids_dev, mask_dev
            msg_low = str(ex).lower()
            if ("out of memory" in msg_low or "contiguous" in msg_low) and B > 1:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mid = max(1, B // 2)
                return (
                    self._run_left_padded_subbatch(id_lists[:mid], max_new_tokens)
                    + self._run_left_padded_subbatch(id_lists[mid:], max_new_tokens)
                )
            raise

    @torch.no_grad()
    def generate_batch(self, prompts: Sequence[str], max_new_tokens: int = MAX_NEW_TOKENS_ZONE_G,
                       batch_size: int = 8, max_tokens_batch: int = 20000,
                       return_token_probs: bool = False) -> List[GenResult]:
        """[Patch P-2] padding_side='left' 강제 배치 생성 (OOM 시 bs 자동 축소, 원래 순서 복원)."""
        if not prompts:
            return []
        if return_token_probs or int(batch_size) <= 1:
            return [self.generate_one(p, max_new_tokens=max_new_tokens, return_token_probs=return_token_probs) for p in prompts]

        assert self.model is not None, "load_model=True 로 모델을 적재해야 generate_batch 호출 가능"
        prev_pad = self.tok.padding_side
        self.tok.padding_side = "left"
        try:
            enc = [self.encode_prompt_ids(p) for p in prompts]
            n = len(enc)
            order = sorted(range(n), key=lambda i: len(enc[i]))
            outs: List[Optional[GenResult]] = [None] * n
            i = 0
            while i < n:
                j = i
                maxlen = 0
                while j < n and (j - i) < int(batch_size):
                    ml = max(maxlen, len(enc[order[j]]))
                    if ml * (j - i + 1) > int(max_tokens_batch) and j > i:
                        break
                    maxlen = ml
                    j += 1
                sub_idx = order[i:j]
                sub_res = self._run_left_padded_subbatch([enc[k] for k in sub_idx], int(max_new_tokens))
                for k, gr in zip(sub_idx, sub_res):
                    outs[k] = gr
                i = j
            return [r for r in outs if r is not None]
        finally:
            self.tok.padding_side = prev_pad


# ------------------------------ CPU 단위 테스트용 경량 모의 어댑터 ------------------------------
class MockBackboneAdapter:
    """GPU 없이 Track 1 / P3-Gen / P4-Gen 전체 파이프라인을 검증하기 위한 결정적 CPU 모의 어댑터."""

    def __init__(self, responder: Callable[[str, int, bool], GenResult],
                 max_position_embeddings: int = 32768, kv_mib_per_1k: float = 144.0,
                 backbone_key: str = "mock_backbone"):
        self.backbone_key = backbone_key
        self.responder = responder
        self.max_position_embeddings = int(max_position_embeddings)
        self.kv_mib_per_1k = float(kv_mib_per_1k)
        self.eos_token_ids = [2]
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        # 공백+구두점 기준 보수적 토큰 근사 (CPU 테스트용)
        return max(1, len(re.findall(r"\w+|[^\w\s]", str(text)))) if str(text).strip() else 0

    def passage_token_lengths(self, paras: Sequence[Dict], use_cache: bool = True) -> List[int]:
        return [self.count_tokens("[P0001] %s\n%s\n" % (p["title"], p["text"])) for p in paras]

    def format_prompt(self, user_text: str, system_text: Optional[str] = None,
                      assistant_prefill: str = "") -> str:
        return "USER:\n" + str(user_text) + "\nASSISTANT:\n" + str(assistant_prefill)

    def rope_safe_32k_cap(self, zone: str = "G", max_new_tokens: Optional[int] = None,
                          sample_question: str = "") -> int:
        mnt = int(max_new_tokens or (MAX_NEW_TOKENS_ZONE_G if zone.upper() == "G" else MAX_NEW_TOKENS_ZONE_M))
        return compute_rope_safe_32k_cap(self.max_position_embeddings, 520, mnt, margin=ROPE_SAFETY_MARGIN)

    def generate_one(self, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS_ZONE_G,
                     return_token_probs: bool = False) -> GenResult:
        self.calls += 1
        return self.responder(prompt, int(max_new_tokens), bool(return_token_probs))

    def generate_batch(self, prompts: Sequence[str], max_new_tokens: int = MAX_NEW_TOKENS_ZONE_G,
                       batch_size: int = 8, max_tokens_batch: int = 20000,
                       return_token_probs: bool = False) -> List[GenResult]:
        return [self.generate_one(p, max_new_tokens=max_new_tokens, return_token_probs=return_token_probs) for p in prompts]
