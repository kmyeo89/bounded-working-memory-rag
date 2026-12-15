"""Qwen3-4B 상주 적재 인코더: 배치(right-padding) 은닉 상태 추출 + 짧은 탐욕 생성 (SPRINT1_SPEC §5).

hidden_states 색인 규약: 0=임베딩, 36=최종 RMSNorm 이후 (HF `output_hidden_states`).
문단 키: title + "\\n" + text + "\\nThis passage is about:" 의 끝 토큰(PromptEOL식) / 본문 평균 / 누적 접두 구간 끝 토큰 3개.
평균 풀은 첫 토큰(어텐션 싱크, 거대 활성)을 제외한 본문 토큰(질의는 전체 입력 토큰)에 대해 계산한다.
"""
import re
import time

import numpy as np
import torch

import env_setup as E

SUFFIX = "\nThis passage is about:"
Q_SUFFIX = "\nNext missing fact is about:"
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def passage_prompt(title, text):
    return title + "\n" + text + SUFFIX


def query_prompt(question, evidence=()):
    s = "Question: " + question + "\n"
    for i, (t, x) in enumerate(evidence):
        s += "Evidence %d: %s\n%s\n" % (i + 1, t, x)
    return s + Q_SUFFIX.lstrip("\n")


def tb_prompt(question, answers=()):
    s = "Question: " + question + "\n"
    if answers:
        s += "Known: " + "; ".join(a.strip() for a in answers) + "\n"
    return s + Q_SUFFIX.lstrip("\n")


def segment_ends(text, n_seg=3):
    """문장 경계 기준 최대 n_seg 구간의 끝 문자 위치(text 내부 좌표). 항상 길이 n_seg (부족하면 마지막 반복)."""
    L = len(text)
    ends = []
    pos = 0
    for m in _SENT_RE.finditer(text):
        ends.append(m.start())
    ends.append(L)
    ends = sorted(set(e for e in ends if e > 0))
    if not ends:
        ends = [L]
    chosen = []
    for k in range(1, n_seg + 1):
        target = L * k / n_seg
        e = min(ends, key=lambda x: (abs(x - target), x))
        chosen.append(e)
    chosen = sorted(set(chosen))
    if chosen[-1] != ends[-1]:
        chosen[-1] = ends[-1]
    while len(chosen) < n_seg:
        chosen.append(chosen[-1])
    return chosen[:n_seg]


def seg_token_index(offs, ec, L):
    """문자 끝 위치 ec 이하에서 끝나는 마지막 토큰 색인."""
    cnt = sum(1 for (s, e) in offs if e <= ec)
    return max(0, min(L - 1, cnt - 1))


class QwenEncoder:
    def __init__(self, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # RTX 5090(sm_120)/torch 2.7.1: flash 커널 없음 + enable_gqa 경로는 math 커널로 떨어져 32K에서 L^2 OOM.
        # GQA를 SDPA에 위임하지 않고 repeat_kv + is_causal(메모리 효율 커널)로 강제한다.
        import transformers.integrations.sdpa_attention as _sa
        _sa.use_gqa_in_sdpa = lambda attention_mask, key: False
        self.tok = AutoTokenizer.from_pretrained(E.QWEN_DIR)
        self.tok.padding_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(
            E.QWEN_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
        self.model.eval()
        self.device = device
        self.base = self.model.model

    def close(self):
        del self.model, self.base
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def encode(self, prompts, mean_end_char=None, seg_char_lists=None, layers=E.LAYERS,
               max_tokens_batch=16384, max_bs=32, max_len=4096, desc=""):
        """prompts: 문자열 목록. mean_end_char[i]: 평균 풀 대상 본문의 끝 문자 위치(없으면 전체).
        seg_char_lists[i]: 구간 끝 문자 위치 3개(프롬프트 좌표). 반환 dict: end/mean [L,N,H], seg [L,N,3,H] (fp16)."""
        n = len(prompts)
        enc = self.tok(prompts, return_offsets_mapping=True, add_special_tokens=False, truncation=True,
                       max_length=max_len)
        ids_all = enc["input_ids"]
        offs = enc["offset_mapping"]
        order = sorted(range(n), key=lambda i: len(ids_all[i]))
        H = self.model.config.hidden_size
        out_end = np.zeros((len(layers), n, H), dtype=np.float16)
        out_mean = np.zeros((len(layers), n, H), dtype=np.float16)
        out_seg = np.zeros((len(layers), n, 3, H), dtype=np.float16) if seg_char_lists is not None else None
        pad = self.tok.pad_token_id
        i = 0
        t0 = time.time()
        while i < n:
            j = i
            maxlen = 0
            while j < n and (j - i) < max_bs:
                ml = max(maxlen, len(ids_all[order[j]]))
                if ml * (j - i + 1) > max_tokens_batch and j > i:
                    break
                maxlen = ml
                j += 1
            batch = order[i:j]
            B = len(batch)
            ids = torch.full((B, maxlen), pad, dtype=torch.long)
            mask = torch.zeros((B, maxlen), dtype=torch.long)
            for r, k in enumerate(batch):
                L = len(ids_all[k])
                ids[r, :L] = torch.tensor(ids_all[k])
                mask[r, :L] = 1
            o = self.base(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                          output_hidden_states=True, use_cache=False)
            hs = o.hidden_states
            ends_idx = torch.tensor([len(ids_all[k]) - 1 for k in batch], device=self.device)
            ar = torch.arange(B, device=self.device)
            mean_mask = torch.zeros((B, maxlen), device=self.device)
            seg_idx = None
            if seg_char_lists is not None:
                seg_idx = torch.zeros((B, 3), dtype=torch.long, device=self.device)
            for r, k in enumerate(batch):
                L = len(ids_all[k])
                stop = L
                if mean_end_char is not None and mean_end_char[k] is not None:
                    ec = mean_end_char[k]
                    stop = max(2, sum(1 for (s, e) in offs[k] if e <= ec))
                mean_mask[r, 1:max(2, min(stop, L))] = 1.0
                if seg_idx is not None:
                    for m, ec in enumerate(seg_char_lists[k]):
                        seg_idx[r, m] = seg_token_index(offs[k], ec, L)
            denom = mean_mask.sum(1, keepdim=True).clamp(min=1.0)
            for li, l in enumerate(layers):
                h = hs[l]
                e = h[ar, ends_idx].float()
                mm = (h.float() * mean_mask.unsqueeze(-1)).sum(1) / denom
                out_end[li, batch] = e.clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
                out_mean[li, batch] = mm.clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
                if seg_idx is not None:
                    for m in range(3):
                        sv = h[ar, seg_idx[:, m]].float()
                        out_seg[li, batch, m] = sv.clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
            del o, hs
            i = j
            if desc and (i // max(1, B)) % 50 == 0:
                E.log("%s 인코딩 %d/%d (%.0fs)" % (desc, i, n, time.time() - t0), "encode")
        res = {"end": out_end, "mean": out_mean}
        if out_seg is not None:
            res["seg"] = out_seg
        return res

    def encode_passages(self, items, desc="passages", **kw):
        """items: [(title, text)] -> encode() 결과 (끝 토큰/평균/구간 3노드)."""
        prompts, mend, segs = [], [], []
        for t, x in items:
            prompts.append(passage_prompt(t, x))
            mend.append(len(t) + 1 + len(x))
            off = len(t) + 1
            segs.append([off + e for e in segment_ends(x)])
        return self.encode(prompts, mean_end_char=mend, seg_char_lists=segs, desc=desc, **kw)

    def encode_queries(self, prompts, desc="queries", **kw):
        return self.encode(prompts, desc=desc, **kw)

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=16, max_bs=16, max_tokens_batch=24000):
        """결정적(do_sample=False 명시) 탐욕 생성. 반환 문자열 목록(입력 순서)."""
        self.tok.padding_side = "left"
        try:
            n = len(prompts)
            enc = self.tok(prompts, add_special_tokens=False)["input_ids"]
            order = sorted(range(n), key=lambda i: len(enc[i]))
            outs = [None] * n
            i = 0
            while i < n:
                j = i
                maxlen = 0
                while j < n and (j - i) < max_bs:
                    ml = max(maxlen, len(enc[order[j]]))
                    if ml * (j - i + 1) > max_tokens_batch and j > i:
                        break
                    maxlen = ml
                    j += 1
                batch = order[i:j]
                B = len(batch)
                ids = torch.full((B, maxlen), self.tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((B, maxlen), dtype=torch.long)
                for r, k in enumerate(batch):
                    L = len(enc[k])
                    ids[r, maxlen - L:] = torch.tensor(enc[k])
                    mask[r, maxlen - L:] = 1
                g = self.model.generate(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                                        max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                        top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id,
                                        eos_token_id=[151645, 151643])
                for r, k in enumerate(batch):
                    outs[k] = self.tok.decode(g[r, maxlen:], skip_special_tokens=True)
                i = j
            return outs
        finally:
            self.tok.padding_side = "right"


EXTRACT_TMPL = ("<|im_start|>user\nQuestion: {q}\n\nPassage:\n{title}\n{text}\n\n"
                "State, in at most a few words, the key fact or entity from this passage that is needed as an "
                "intermediate step to answer the question. Reply with only that short phrase.<|im_end|>\n"
                "<|im_start|>assistant\n")


def extract_prompt(question, title, text):
    return EXTRACT_TMPL.format(q=question, title=title, text=text)


def clean_extraction(s):
    s = s.strip().split("\n")[0].strip().strip('"').strip()
    return s[:120]
