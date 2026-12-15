"""Sprint 3 Phase 2 (P2): 단일 4B 통합 LoRA-RbS / TB-LoRA / MiniLM-MDR-16K 모델·GradCache 학습·스코어러.

SPRINT3_P2_SPEC.ko.md §3 규격:
- LoRALinear (r=16, alpha=32.0, dropout=0.0): enabled=False 시 base(x) 조기 반환 -> max_abs_diff == 0.0
- 상부 12블록 집중 적응 (L24: layers[12..23], L36: layers[24..35] + norm)
- DualHead (2560 -> 1024 -> 512, 독립 .clone() 버퍼)
- Split-Prefix GradCache (Pass 0 접두 캐시 -> Pass 1 Head InfoNCE -> Pass 2 micro_bs=16 상부 12블록 역전파)
- MiniLM16K (공유 1:1:1 스케줄 학습) 및 QwenLoRAScorer (TB-LoRA-prac 온라인 추출 지연 계측 포함)
"""
import gc
import math
import os
import sys
import time

S3P2_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if S3P2_CODE_DIR not in sys.path:
    sys.path.insert(0, S3P2_CODE_DIR)
if sys.path[0] != S3P2_CODE_DIR:
    sys.path.remove(S3P2_CODE_DIR)
    sys.path.insert(0, S3P2_CODE_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import env_setup as E
import s3p2_data as D

TARGET_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# ------------------------------ LoRALinear ------------------------------
class LoRALinear(nn.Module):
    """순수 PyTorch LoRA (r=16, alpha=32.0, dropout=0.0). enabled=False 시 base(x) 비트 일치 반환."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.enabled = True
        self.lora_A = nn.Linear(base_linear.in_features, self.r, bias=False, dtype=torch.float32)
        self.lora_B = nn.Linear(self.r, base_linear.out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        dt = base_out.dtype
        h_a = F.linear(x, self.lora_A.weight.to(dt))
        delta = F.linear(h_a, self.lora_B.weight.to(dt)) * self.scaling
        return base_out + delta


# ------------------------------ DualHead (S1 호환, 독립 버퍼) ------------------------------
class Tower(nn.Module):
    """2560 -> 1024 -> 512, 2층 MLP + 입력 선형 사영 잔차."""

    def __init__(self, d_in=2560, d_h=1024, d_out=512):
        super().__init__()
        self.ln = nn.LayerNorm(d_in)
        self.w1 = nn.Linear(d_in, d_h)
        self.w2 = nn.Linear(d_h, d_out)
        self.proj = nn.Linear(d_in, d_out, bias=False)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        x = self.drop(self.ln(x))
        return self.w2(self.drop(F.gelu(self.w1(x)))) + self.proj(x)


class DualHead(nn.Module):
    """비대칭 2-탑 투영 헤드. 모든 통계 버퍼를 독립 .clone()으로 등록해 앨리어싱을 원천 차단."""

    def __init__(self, mu_q, sd_q, mu_k, sd_k, seed=E.SEED, d_in=2560):
        super().__init__()
        torch.manual_seed(int(seed))
        self.qt = Tower(d_in=d_in)
        self.kt = Tower(d_in=d_in)
        self.register_buffer("mu_q", mu_q.detach().clone().float())
        self.register_buffer("sd_q", sd_q.detach().clone().float().clamp(min=1e-2))
        self.register_buffer("mu_k", mu_k.detach().clone().float())
        self.register_buffer("sd_k", sd_k.detach().clone().float().clamp(min=1e-2))

    def q_embed(self, x):
        z = (x.float() - self.mu_q) / self.sd_q.clamp(min=1e-2)
        return F.normalize(self.qt(z), dim=-1)

    def k_embed(self, x):
        z = (x.float() - self.mu_k) / self.sd_k.clamp(min=1e-2)
        return F.normalize(self.kt(z), dim=-1)


def feat_stats(x: torch.Tensor):
    x = x.float().reshape(-1, x.shape[-1])
    mu = x.mean(0).clone()
    sd = x.std(0).clamp(min=1e-2).clone()
    return mu, sd


def fn_mask(cand: torch.Tensor, pos_b: torch.Tensor, chain_b: torch.Tensor) -> torch.Tensor:
    """InfoNCE 위음성 마스크 [B, Nc]: 같은 문항 체인 타 문단 또는 타 슬롯의 동일 정답 인덱스 마스킹."""
    B = pos_b.shape[0]
    dev = cand.device
    same_chain = (cand.view(1, -1, 1) == chain_b.view(B, 1, -1)).any(-1)
    is_pos_idx = cand.view(1, -1) == pos_b.view(-1, 1)
    slot = torch.arange(cand.shape[0], device=dev).view(1, -1)
    own_slot = slot == torch.arange(B, device=dev).view(-1, 1)
    return (same_chain | is_pos_idx) & (~own_slot)


def sim_matrix(qe: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
    if ke.dim() == 3:
        return torch.einsum("bd,nmd->bnm", qe, ke).amax(-1)
    return qe @ ke.T


# ------------------------------ 단일 4B 통합 LoRA 백본 ------------------------------
def _set_submodule(root, dotted_name, new_mod):
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


class UnifiedQwenLoRA:
    """단일 상주 Qwen3-4B (BF16, sdpa) + 상부 12블록 LoRA ON/OFF 무재적재 전환 + 생성기."""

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
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.base = self.model.model
        self.target_layer = None
        self.lora_start = None
        self._lora_enabled = False
        self.qwen_query_truncation = {"queries": 0, "truncated": 0}

    def close(self):
        self.detach_lora()
        del self.model, self.base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def detach_lora(self):
        """부착된 모든 LoRALinear를 원본 nn.Linear로 복원."""
        for layer in self.base.layers:
            to_restore = []
            for name, mod in layer.named_modules():
                if isinstance(mod, LoRALinear):
                    to_restore.append((name, mod.base))
            for name, base_mod in to_restore:
                _set_submodule(layer, name, base_mod)
        self.target_layer = None
        self.lora_start = None
        self._lora_enabled = False
        self.qwen_query_truncation = {"queries": 0, "truncated": 0}

    def attach_lora(self, target_layer: int, r: int = 16, alpha: float = 32.0, seed: int = E.SEED):
        """target_layer in {24, 36}의 상부 12블록(12..23 또는 24..35) 7개 투영에 LoRA 주입."""
        if target_layer not in (24, 36):
            raise ValueError("지원하지 않는 target_layer: %s" % (target_layer,))
        self.detach_lora()
        for p in self.model.parameters():
            p.requires_grad_(False)
        torch.manual_seed(int(seed))
        lora_start = int(target_layer) - 12
        for lidx in range(lora_start, int(target_layer)):
            layer = self.base.layers[lidx]
            for name, mod in list(layer.named_modules()):
                leaf = name.split(".")[-1]
                if isinstance(mod, nn.Linear) and leaf in TARGET_PROJ_NAMES:
                    wrapped = LoRALinear(mod, r=r, alpha=alpha).to(self.device)
                    _set_submodule(layer, name, wrapped)
        self.target_layer = int(target_layer)
        self.lora_start = lora_start
        self._lora_enabled = True
        return self.lora_parameters()

    def lora_modules(self):
        return [m for m in self.base.modules() if isinstance(m, LoRALinear)]

    def lora_parameters(self):
        params = []
        for m in self.lora_modules():
            params.append(m.lora_A.weight)
            params.append(m.lora_B.weight)
        return params

    def set_lora_enabled(self, flag: bool):
        flag = bool(flag)
        for m in self.lora_modules():
            m.enabled = flag
        self._lora_enabled = flag

    def lora_state_dict(self):
        sd = {}
        for lidx in range(len(self.base.layers)):
            for name, mod in self.base.layers[lidx].named_modules():
                if isinstance(mod, LoRALinear):
                    sd[f"layers.{lidx}.{name}.lora_A.weight"] = mod.lora_A.weight.detach().cpu().clone()
                    sd[f"layers.{lidx}.{name}.lora_B.weight"] = mod.lora_B.weight.detach().cpu().clone()
        return sd

    def load_lora_state_dict(self, sd):
        cur = {f"layers.{lidx}.{name}": mod
               for lidx in range(len(self.base.layers))
               for name, mod in self.base.layers[lidx].named_modules()
               if isinstance(mod, LoRALinear)}
        for key, tensor in sd.items():
            if key.endswith(".lora_A.weight"):
                mname = key[:-len(".lora_A.weight")]
                cur[mname].lora_A.weight.data.copy_(tensor.to(self.device))
            elif key.endswith(".lora_B.weight"):
                mname = key[:-len(".lora_B.weight")]
                cur[mname].lora_B.weight.data.copy_(tensor.to(self.device))

    def save_adapter_head(self, path, head: DualHead, cfg: dict):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "cfg": dict(cfg),
            "target_layer": int(self.target_layer),
            "lora_sd": self.lora_state_dict(),
            "head_sd": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        }
        torch.save(payload, path)

    def load_adapter_head(self, path):
        ck = torch.load(path, map_location="cpu")
        tlayer = int(ck["target_layer"])
        r = int(ck["cfg"].get("r", 16))
        alpha = float(ck["cfg"].get("alpha", 32.0))
        self.attach_lora(tlayer, r=r, alpha=alpha)
        self.load_lora_state_dict(ck["lora_sd"])
        self.set_lora_enabled(True)
        d_in = int(ck["head_sd"]["mu_q"].shape[0])
        z_q = torch.zeros(d_in)
        s_q = torch.ones(d_in)
        z_k = torch.zeros(d_in)
        s_k = torch.ones(d_in)
        head = DualHead(z_q, s_q, z_k, s_k, d_in=d_in).to(self.device)
        head.load_state_dict({k: v.to(self.device) for k, v in ck["head_sd"].items()})
        head.eval()
        return head, ck["cfg"]

    def _build_masks(self, inputs_embeds, mask_dev):
        seq_len = inputs_embeds.shape[1]
        cache_pos = torch.arange(0, seq_len, device=inputs_embeds.device)
        pos_ids = cache_pos.unsqueeze(0)
        mask_kwargs = {
            "config": self.base.config,
            "input_embeds": inputs_embeds,
            "attention_mask": mask_dev,
            "cache_position": cache_pos,
            "past_key_values": None,
            "position_ids": pos_ids,
        }
        from transformers.models.qwen3.modeling_qwen3 import create_causal_mask
        mask_dict = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(self.base, "has_sliding_layers", False):
            from transformers.models.qwen3.modeling_qwen3 import create_sliding_window_causal_mask
            mask_dict["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        pos_emb = self.base.rotary_emb(inputs_embeds, pos_ids)
        return mask_dict, pos_ids, pos_emb, cache_pos

    @torch.no_grad()
    def split_forward_prefix(self, ids_dev: torch.Tensor, mask_dev: torch.Tensor, lora_start: int):
        """동결 접두(layers[0:lora_start]) 순전파. 반환 (h_pref, mask_dict, pos_ids, pos_emb, cache_pos, end_idx)."""
        inputs_embeds = self.base.embed_tokens(ids_dev)
        mask_dict, pos_ids, pos_emb, cache_pos = self._build_masks(inputs_embeds, mask_dev)
        h = inputs_embeds
        for layer in self.base.layers[:lora_start]:
            h = layer(
                h,
                attention_mask=mask_dict[layer.attention_type],
                position_ids=pos_ids,
                past_key_values=None,
                use_cache=False,
                cache_position=cache_pos,
                position_embeddings=pos_emb,
            )
        end_idx = mask_dev.sum(dim=1).long() - 1
        return h, mask_dict, pos_ids, pos_emb, cache_pos, end_idx

    def split_forward_upper(self, h_pref, mask_dict, pos_ids, pos_emb, cache_pos, end_idx,
                            lora_start: int, target_layer: int):
        """상부 12블록(layers[lora_start:target_layer] + L36일 때만 norm) 통과 후 끝 토큰 [B, 2560] 반환."""
        from torch.utils.checkpoint import checkpoint
        h = h_pref
        if torch.is_grad_enabled():
            layers = self.base.layers
            for g0 in range(lora_start, target_layer, 3):
                g1 = min(target_layer, g0 + 3)

                def _blk_fn(hidden, _s=g0, _e=g1):
                    cur = hidden
                    for idx in range(_s, _e):
                        ly = layers[idx]
                        cur = ly(
                            cur,
                            attention_mask=mask_dict[ly.attention_type],
                            position_ids=pos_ids,
                            past_key_values=None,
                            use_cache=False,
                            cache_position=cache_pos,
                            position_embeddings=pos_emb,
                        )
                    return cur

                h = checkpoint(_blk_fn, h, use_reentrant=False)
        else:
            for layer in self.base.layers[lora_start:target_layer]:
                h = layer(
                    h,
                    attention_mask=mask_dict[layer.attention_type],
                    position_ids=pos_ids,
                    past_key_values=None,
                    use_cache=False,
                    cache_position=cache_pos,
                    position_embeddings=pos_emb,
                )
        if target_layer == self.base.config.num_hidden_layers:
            h = self.base.norm(h)
        ar = torch.arange(h.shape[0], device=h.device)
        return h[ar, end_idx]

    @torch.no_grad()
    def split_forward(self, ids_dev, mask_dev, target_layer: int, lora_start: int = None, with_lora: bool = True):
        """검증·추론 겸용 단일/분할 순전파."""
        prev = self._lora_enabled
        self.set_lora_enabled(with_lora)
        try:
            ls = (int(target_layer) - 12) if lora_start is None else int(lora_start)
            hp, md, pi, pe, cp, ei = self.split_forward_prefix(ids_dev, mask_dev, ls)
            return self.split_forward_upper(hp, md, pi, pe, cp, ei, ls, int(target_layer))
        finally:
            self.set_lora_enabled(prev)

    def _pad_right(self, id_lists):
        pad_id = self.tok.pad_token_id
        B = len(id_lists)
        raw_max = max(len(x) for x in id_lists)
        # 32토큰 버킷 패딩으로 Windows WDDM 캐싱 할당자 단편화(32GiB 스파이크) 방지
        maxlen = ((raw_max + 31) // 32) * 32 if raw_max > 32 else raw_max
        ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        mask = torch.zeros((B, maxlen), dtype=torch.long)
        for r, x in enumerate(id_lists):
            L = len(x)
            ids[r, :L] = torch.tensor(x, dtype=torch.long)
            mask[r, :L] = 1
        return ids.to(self.device), mask.to(self.device)

    @torch.no_grad()
    def encode_token_lists(self, id_lists, target_layer: int, with_lora: bool = True,
                           max_bs: int = 32, max_tokens_batch: int = 12288):
        """접미사 보존 토큰 ID 목록 -> [N, 2560] fp16 CPU/numpy 또는 GPU 텐서."""
        prev = self._lora_enabled
        self.set_lora_enabled(with_lora)
        ls = max(0, int(target_layer) - 12)
        n = len(id_lists)
        order = sorted(range(n), key=lambda i: len(id_lists[i]))
        H = self.base.config.hidden_size
        out = torch.zeros((n, H), dtype=torch.float16, device=self.device)
        try:
            i = 0
            while i < n:
                j = i
                maxlen = 0
                while j < n and (j - i) < max_bs:
                    ml = max(maxlen, len(id_lists[order[j]]))
                    if ml * (j - i + 1) > max_tokens_batch and j > i:
                        break
                    maxlen = ml
                    j += 1
                batch = order[i:j]
                ids_dev, mask_dev = self._pad_right([id_lists[k] for k in batch])
                vec = self.split_forward(ids_dev, mask_dev, target_layer, lora_start=ls, with_lora=with_lora)
                out[torch.as_tensor(batch, device=self.device, dtype=torch.long)] = vec.to(torch.float16)
                del ids_dev, mask_dev, vec
                if str(self.device).startswith("cuda") and torch.cuda.memory_reserved() > (14 << 30):
                    torch.cuda.empty_cache()
                i = j
            return out
        finally:
            self.set_lora_enabled(prev)

    @torch.no_grad()
    def encode_prompts(self, items, mode: str, max_len: int, target_layer: int,
                       with_lora: bool = True, max_bs: int = 32, max_tokens_batch: int = 12288,
                       count_trunc: bool = False):
        res = D.split_prefix_encode(self.tok, mode, items, max_len=max_len)
        if count_trunc and mode in ("rbs", "tb"):
            self.qwen_query_truncation["queries"] += len(res["input_ids"])
            self.qwen_query_truncation["truncated"] += int(res["truncated"])
        return self.encode_token_lists(
            res["input_ids"], target_layer=target_layer, with_lora=with_lora,
            max_bs=max_bs, max_tokens_batch=max_tokens_batch
        )

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens: int = 256, max_bs: int = 8,
                 max_tokens_batch: int = 12000, chunk_size: int = 64, use_lora: bool = False):
        """left-padding 결정적 생성 (기본 LoRA OFF로 base 4B 무손상 독해/추출)."""
        if not prompts:
            return [], [], []
        prev_lora = self._lora_enabled
        prev_pad = self.tok.padding_side
        self.set_lora_enabled(use_lora)
        self.tok.padding_side = "left"
        try:
            outs_all, ptoks_all, secs_all = [], [], []
            for c0 in range(0, len(prompts), chunk_size):
                sub_p = prompts[c0:c0 + chunk_size]
                n = len(sub_p)
                enc = self.tok(sub_p, add_special_tokens=False)["input_ids"]
                ptoks = [len(x) for x in enc]
                order = sorted(range(n), key=lambda i: ptoks[i])
                outs = [None] * n
                secs = [0.0] * n
                i = 0
                while i < n:
                    j = i
                    maxlen = 0
                    while j < n and (j - i) < max_bs:
                        ml = max(maxlen, ptoks[order[j]])
                        if ml * (j - i + 1) > max_tokens_batch and j > i:
                            break
                        maxlen = ml
                        j += 1
                    batch = order[i:j]
                    B = len(batch)
                    ids = torch.full((B, maxlen), self.tok.pad_token_id, dtype=torch.long)
                    mask = torch.zeros((B, maxlen), dtype=torch.long)
                    for r, k in enumerate(batch):
                        L = ptoks[k]
                        ids[r, maxlen - L:] = torch.tensor(enc[k], dtype=torch.long)
                        mask[r, maxlen - L:] = 1
                    ids_dev = ids.to(self.device)
                    mask_dev = mask.to(self.device)
                    if str(self.device).startswith("cuda"):
                        torch.cuda.synchronize()
                    t0 = time.time()
                    g = self.model.generate(
                        input_ids=ids_dev,
                        attention_mask=mask_dev,
                        max_new_tokens=max_new_tokens,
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
                    dt = (time.time() - t0) / max(1, B)
                    for r, k in enumerate(batch):
                        outs[k] = self.tok.decode(g[r, maxlen:], skip_special_tokens=True)
                        secs[k] = dt
                    del g, ids, mask, ids_dev, mask_dev
                    i = j
                outs_all.extend(outs)
                ptoks_all.extend(ptoks)
                secs_all.extend(secs)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return outs_all, ptoks_all, secs_all
        finally:
            self.tok.padding_side = prev_pad
            self.set_lora_enabled(prev_lora)


# ------------------------------ Split-Prefix GradCache 학습 ------------------------------
def _pretokenize_train_16k(tok, train_data, method: str):
    """학습 코퍼스 문단(max_len=384) 및 전이 질의(rbs=1024, tb=256) 사전 접미사-보존 토크나이징."""
    corpus = train_data["corpus"]
    qs = train_data["qs"]
    trs = train_data["trs"]
    p_tok = D.encode_passages_tok(tok, corpus, max_len=384)
    if method == "rbs":
        q_items = [(qs[qi]["question"], D.gold_evidence(qs[qi], k)) for qi, k in trs]
        q_tok = D.encode_rbs_queries_tok(tok, q_items, max_len=1024)
    elif method == "tb":
        q_items = [(qs[qi]["question"], D.gold_answers(qs[qi], k)) for qi, k in trs]
        q_tok = D.encode_tb_queries_tok(tok, q_items, max_len=256)
    else:
        raise ValueError("알 수 없는 method: " + str(method))
    return q_tok["input_ids"], p_tok["input_ids"], {
        "passage_truncated": int(p_tok["truncated"]),
        "query_truncated": int(q_tok["truncated"]),
        "queries": len(q_tok["input_ids"]),
    }


def _make_micro_chunks(qwen_lora: UnifiedQwenLoRA, id_lists, lora_start: int,
                       micro_bs: int = 16, max_tokens_chunk: int = 4096):
    """길이순 micro_bs(<=16, 토큰 상한 4096) 청크로 분할해 Pass 0/1/2 동일 청크·마스크 정렬 실행."""
    n = len(id_lists)
    order = sorted(range(n), key=lambda i: len(id_lists[i]))
    chunks = []
    i = 0
    while i < n:
        j = i
        maxlen = 0
        while j < n and (j - i) < micro_bs:
            ml = max(maxlen, len(id_lists[order[j]]))
            if ml * (j - i + 1) > max_tokens_chunk and j > i:
                break
            maxlen = ml
            j += 1
        batch = order[i:j]
        ids_dev, mask_dev = qwen_lora._pad_right([id_lists[k] for k in batch])
        hp, md, pi, pe, cp, ei = qwen_lora.split_forward_prefix(ids_dev, mask_dev, lora_start)
        chunks.append({
            "idx": torch.as_tensor(batch, device=qwen_lora.device, dtype=torch.long),
            "hp": hp,
            "md": md,
            "pi": pi,
            "pe": pe,
            "cp": cp,
            "ei": ei,
        })
        del ids_dev, mask_dev
        i = j
    return chunks


def train_lora_gradcache(
    qwen_lora: UnifiedQwenLoRA,
    train_data: dict,
    neg_data: dict,
    sched_data: dict,
    method: str,
    target_layer: int,
    steps: int,
    bs: int = 64,
    micro_bs: int = 16,
    lr_lora: float = 2e-4,
    lr_head: float = 5e-4,
    tau: float = 0.05,
    ckpt_dir: str = None,
    seed: int = E.SEED,
    pretok: tuple = None,
):
    """SPEC §3.4 Split-Prefix GradCache 학습 + mid/end 체크포인트 저장."""
    assert method in ("rbs", "tb")
    assert target_layer in (24, 36)
    lora_start = int(target_layer) - 12
    dev = qwen_lora.device

    if pretok is not None:
        q_ids, p_ids = pretok[0], pretok[1]
        pretok_stats = pretok[2] if len(pretok) > 2 else {}
    else:
        q_ids, p_ids, pretok_stats = _pretokenize_train_16k(qwen_lora.tok, train_data, method)

    lora_params = qwen_lora.attach_lora(target_layer, r=16, alpha=32.0, seed=seed)
    qwen_lora.set_lora_enabled(True)
    qwen_lora.model.train()
    for p in qwen_lora.model.parameters():
        p.requires_grad_(False)
    for p in lora_params:
        p.requires_grad_(True)

    # 학습 시작 직전 홉 균형 512개(LoRA init = base 4B 상태)로 Head 버퍼 초기화
    batch_t_all = sched_data["batch_t_idx"]
    batch_neg_all = sched_data["batch_neg_idx"]
    pos_all = neg_data["pos"]
    chain_all = neg_data["chain"]

    init_t = batch_t_all[:8, :bs].reshape(-1)[:512]
    init_pos = pos_all[init_t]
    Q512 = qwen_lora.encode_token_lists([q_ids[int(t)] for t in init_t], target_layer=target_layer, with_lora=False)
    K512 = qwen_lora.encode_token_lists([p_ids[int(p)] for p in init_pos], target_layer=target_layer, with_lora=False)
    mu_q, sd_q = feat_stats(Q512)
    mu_k, sd_k = feat_stats(K512)
    del Q512, K512
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    head = DualHead(mu_q, sd_q, mu_k, sd_k, seed=seed, d_in=qwen_lora.base.config.hidden_size).to(dev)
    head.train()
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": lr_lora}, {"params": head.parameters(), "lr": lr_head}],
        weight_decay=0.01,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr_lora, lr_head], total_steps=int(steps), pct_start=0.1
    )

    mid_step = int(steps) // 2
    t0 = time.time()
    losses = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for step in range(int(steps)):
        b_t = batch_t_all[step, :bs]
        b_neg = batch_neg_all[step, :bs]
        pos_b = pos_all[b_t]
        chain_b = chain_all[b_t]
        cand = np.concatenate([pos_b, b_neg.reshape(-1)])
        uniq_cand, inv_idx = np.unique(cand, return_inverse=True)
        B = len(b_t)
        U = len(uniq_cand)

        step_ids = [q_ids[int(t)] for t in b_t] + [p_ids[int(p)] for p in uniq_cand]

        # Pass 0: 동결 접두(layers[0:lora_start]) 캐시
        chunks = _make_micro_chunks(qwen_lora, step_ids, lora_start, micro_bs=micro_bs)

        # Pass 1: 상부 12블록 no_grad 추출 -> Head InfoNCE 손실 + g_q, g_k 획득
        H_dim = qwen_lora.base.config.hidden_size
        h_all_ng = torch.zeros((B + U, H_dim), dtype=torch.bfloat16, device=dev)
        with torch.no_grad():
            for ch in chunks:
                he = qwen_lora.split_forward_upper(
                    ch["hp"], ch["md"], ch["pi"], ch["pe"], ch["cp"], ch["ei"], lora_start, target_layer
                )
                h_all_ng[ch["idx"]] = he

        h_q = h_all_ng[:B].detach().clone().requires_grad_(True)
        h_k_uniq = h_all_ng[B:].detach().clone().requires_grad_(True)
        del h_all_ng

        qe = head.q_embed(h_q)
        ke_uniq = head.k_embed(h_k_uniq)
        inv_t = torch.as_tensor(inv_idx, device=dev, dtype=torch.long)
        ke = ke_uniq[inv_t]
        logits = (qe @ ke.T) / float(tau)
        cand_t = torch.as_tensor(cand, device=dev, dtype=torch.long)
        pos_t = torch.as_tensor(pos_b, device=dev, dtype=torch.long)
        chain_t = torch.as_tensor(chain_b, device=dev, dtype=torch.long)
        mask = fn_mask(cand_t, pos_t, chain_t)
        logits = logits.masked_fill(mask, -1e4)
        loss = F.cross_entropy(logits, torch.arange(B, device=dev))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        g_all = torch.cat([h_q.grad.detach(), h_k_uniq.grad.detach()], dim=0)
        losses.append(float(loss.detach()))
        del h_q, h_k_uniq, qe, ke_uniq, ke, logits, mask, loss, inv_t, cand_t, pos_t, chain_t

        # Pass 2: 상부 12블록 micro_bs=16 역전파
        for ch in chunks:
            he = qwen_lora.split_forward_upper(
                ch["hp"], ch["md"], ch["pi"], ch["pe"], ch["cp"], ch["ei"], lora_start, target_layer
            )
            g_micro = g_all[ch["idx"]].to(he.dtype)
            torch.autograd.backward(he, grad_tensors=g_micro)
            del ch["hp"], ch["md"], ch["pi"], ch["pe"], ch["cp"], ch["ei"], he, g_micro
        del chunks, g_all

        torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
        opt.step()
        sched.step()

        if (step + 1) % 25 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        elif torch.cuda.is_available() and torch.cuda.memory_reserved() > (16 << 30):
            torch.cuda.empty_cache()

        if ckpt_dir and (step + 1) == mid_step:
            head.eval()
            qwen_lora.model.eval()
            qwen_lora.save_adapter_head(
                f"{ckpt_dir}/{method}_L{target_layer}_mid.pt",
                head,
                {"method": method, "target_layer": target_layer, "ckpt_stage": "mid",
                 "step": step + 1, "steps_total": steps, "r": 16, "alpha": 32.0,
                 "lr_lora": lr_lora, "lr_head": lr_head, "tau_train": tau},
            )
            head.train()
            qwen_lora.model.train()

    head.eval()
    qwen_lora.model.eval()
    secs = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / (2 ** 20) if torch.cuda.is_available() else 0.0
    if ckpt_dir:
        qwen_lora.save_adapter_head(
            f"{ckpt_dir}/{method}_L{target_layer}_end.pt",
            head,
            {"method": method, "target_layer": target_layer, "ckpt_stage": "end",
             "step": int(steps), "steps_total": steps, "r": 16, "alpha": 32.0,
             "lr_lora": lr_lora, "lr_head": lr_head, "tau_train": tau,
             "train_seconds": secs, "peak_allocated_mib": peak_alloc},
        )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "head": head,
        "train_seconds": secs,
        "sec_per_step": secs / max(1, int(steps)),
        "final_loss": losses[-1] if losses else 0.0,
        "mean_last20_loss": float(np.mean(losses[-20:])) if losses else 0.0,
        "peak_allocated_mib": peak_alloc,
        "pretok_stats": pretok_stats,
        "losses_head5": losses[:5],
        "losses_tail5": losses[-5:],
    }


# ------------------------------ MiniLM-MDR-16K (공유 스케줄 학습) ------------------------------
class MiniLM16K:
    """MiniLM-MDR (16.6K 학습 및 S1/S2 호환 추론)."""

    def __init__(self, device="cuda"):
        from transformers import AutoModel, PreTrainedTokenizerFast
        self.device = device
        self.tok = PreTrainedTokenizerFast(
            tokenizer_file=E.MINILM_DIR + "/tokenizer.json",
            unk_token="[UNK]", sep_token="[SEP]", pad_token="[PAD]",
            cls_token="[CLS]", mask_token="[MASK]",
        )
        self.model = AutoModel.from_pretrained(E.MINILM_DIR).to(device)
        self.trunc = {"queries": 0, "truncated": 0}

    def close(self):
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _emb(self, enc):
        enc = {k: v.to(self.device) for k, v in enc.items()}
        if str(self.device).startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = self.model(**enc).last_hidden_state
        else:
            h = self.model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        return F.normalize((h * m).sum(1).float() / m.sum(1).float().clamp(min=1e-6), dim=-1)

    def enc_docs(self, texts, max_len=320):
        enc = self.tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return self._emb(enc)

    def enc_queries(self, items, max_len=512, count=False):
        a = [q for q, _ in items]
        b = [" ".join("%s. %s" % (t, x) for t, x in ev) if ev else "" for _, ev in items]
        if count:
            full = self.tok(a, b, truncation=False)["input_ids"]
            self.trunc["queries"] += len(full)
            self.trunc["truncated"] += sum(1 for x in full if len(x) > max_len)
        enc = self.tok(a, b, padding=True, truncation="only_second", max_length=max_len, return_tensors="pt")
        return self._emb(enc)

    @torch.no_grad()
    def doc_matrix(self, paras, bs=256):
        self.model.eval()
        texts = [p["title"] + ". " + p["text"] for p in paras]
        return torch.cat([self.enc_docs(texts[i:i + bs]) for i in range(0, len(texts), bs)])

    @torch.no_grad()
    def query_matrix(self, items, bs=128, count=True):
        self.model.eval()
        return torch.cat([self.enc_queries(items[i:i + bs], count=count) for i in range(0, len(items), bs)])


def train_minilm_scheduled(ml: MiniLM16K, train_data: dict, neg_data: dict, sched_data: dict,
                           lr: float, tau: float, steps: int, bs: int = 64):
    """공유 train_schedule_16k.npz 배치로 MiniLM-MDR-16K 학습."""
    dev = ml.device
    qs = train_data["qs"]
    corpus = train_data["corpus"]
    trs = train_data["trs"]
    tq = []
    for qi, k in trs:
        q = qs[qi]
        ev = list(reversed(D.gold_evidence(q, k)))
        tq.append((q["question"], ev))
    texts = [p["title"] + ". " + p["text"] for p in corpus]

    ml.model.train()
    opt = torch.optim.AdamW(ml.model.parameters(), lr=float(lr), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(lr), total_steps=int(steps), pct_start=0.1)

    batch_t_all = sched_data["batch_t_idx"]
    batch_neg_all = sched_data["batch_neg_idx"]
    pos_all = neg_data["pos"]
    chain_all = neg_data["chain"]

    t0 = time.time()
    last = 0.0
    for step in range(int(steps)):
        b_t = batch_t_all[step, :bs]
        b_neg = batch_neg_all[step, :bs]
        pos_b = pos_all[b_t]
        chain_b = chain_all[b_t]
        cand = np.concatenate([pos_b, b_neg.reshape(-1)])
        uniq_cand, inv_idx = np.unique(cand, return_inverse=True)

        qe = ml.enc_queries([tq[int(t)] for t in b_t])
        de_uniq = ml.enc_docs([texts[int(c)] for c in uniq_cand])
        de = de_uniq[torch.as_tensor(inv_idx, device=dev, dtype=torch.long)]
        logits = (qe @ de.T) / float(tau)
        mask = fn_mask(
            torch.as_tensor(cand, device=dev, dtype=torch.long),
            torch.as_tensor(pos_b, device=dev, dtype=torch.long),
            torch.as_tensor(chain_b, device=dev, dtype=torch.long),
        )
        logits = logits.masked_fill(mask, -1e4)
        loss = F.cross_entropy(logits, torch.arange(len(b_t), device=dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        last = float(loss.detach())
    ml.model.eval()
    return time.time() - t0, last


# ------------------------------ 통합 스코어러 (beam_search_fixed_k4 호환) ------------------------------
class QwenLoRAScorer:
    """LoRA-RbS / TB-LoRA-gold / TB-LoRA-prac 공용 빔 스코어러."""

    def __init__(self, method: str, qwen_lora: UnifiedQwenLoRA, head: DualHead,
                 Demb: torch.Tensor, tau: float, target_layer: int, ctx,
                 ext_cache: dict = None):
        assert method in ("rbs", "tbg", "tbp")
        self.method = method
        self.qwen = qwen_lora
        self.head = head
        self.Demb = Demb
        self.tau = float(tau)
        self.target_layer = int(target_layer)
        self.ctx = ctx
        self.q_cache = {}
        # ext_cache가 None이면 이 스코어러 인스턴스 수명 동안만 유지(온라인 추출 시간 전액 계측)
        self.ext_cache = {} if ext_cache is None else ext_cache
        self.extract_seconds = 0.0
        self.extract_calls = 0

    def reset_run_stats(self, clear_ext_cache: bool = False):
        self.q_cache.clear()
        self.extract_seconds = 0.0
        self.extract_calls = 0
        if clear_ext_cache:
            self.ext_cache.clear()

    @torch.no_grad()
    def encode_corpus(self, paras, max_bs=32):
        feats = self.qwen.encode_prompts(
            paras, mode="passage", max_len=384,
            target_layer=self.target_layer, with_lora=True, max_bs=max_bs, count_trunc=False
        )
        out = []
        for i in range(0, feats.shape[0], 2048):
            out.append(self.head.k_embed(feats[i:i + 2048]))
        self.Demb = torch.cat(out, dim=0)
        return self.Demb

    def _extract_online(self, pairs):
        miss = list(dict.fromkeys(p for p in pairs if (self.ctx.ds, p) not in self.ext_cache))
        if miss:
            prompts = [
                D.extract_prompt(self.ctx.qs[qi]["question"], self.ctx.paras[pi]["title"], self.ctx.paras[pi]["text"])
                for qi, pi in miss
            ]
            t0 = time.time()
            outs, _pt, _sc = self.qwen.generate(
                prompts, max_new_tokens=16, max_bs=16, max_tokens_batch=12000, chunk_size=64, use_lora=False
            )
            self.extract_seconds += (time.time() - t0)
            self.extract_calls += len(miss)
            for p, o in zip(miss, outs):
                self.ext_cache[(self.ctx.ds, p)] = D.clean_extraction(o)
        return [self.ext_cache[(self.ctx.ds, p)] for p in pairs]

    @torch.no_grad()
    def _embed_items(self, items):
        keys = [(qi, tuple(path)) for qi, path in items]
        miss = [k for k in dict.fromkeys(keys) if k not in self.q_cache]
        if miss:
            q_items = []
            if self.method == "rbs":
                for qi, path in miss:
                    ev = [(self.ctx.paras[p]["title"], self.ctx.paras[p]["text"]) for p in path]
                    q_items.append((self.ctx.qs[qi]["question"], ev))
                mode, max_len = "rbs", 1024
            elif self.method == "tbg":
                for qi, path in miss:
                    steps = self.ctx.qs[qi]["steps"]
                    max_interm = max(0, len(steps) - 1)
                    ans = [steps[j]["a"] for j in range(min(len(path), max_interm))]
                    q_items.append((self.ctx.qs[qi]["question"], ans))
                mode, max_len = "tb", 256
            else:  # tbp (TB-LoRA-prac)
                pairs = [(qi, p) for qi, path in miss for p in path]
                exs = iter(self._extract_online(pairs) if pairs else [])
                for qi, path in miss:
                    ans = [next(exs) for _ in path]
                    q_items.append((self.ctx.qs[qi]["question"], ans))
                mode, max_len = "tb", 256
            feats = self.qwen.encode_prompts(
                q_items, mode=mode, max_len=max_len,
                target_layer=self.target_layer, with_lora=True, max_bs=32, count_trunc=True
            )
            qembs = self.head.q_embed(feats)
            for k, v in zip(miss, qembs):
                self.q_cache[k] = v
        return torch.stack([self.q_cache[k] for k in keys], dim=0)

    @torch.no_grad()
    def logits(self, items):
        qe = self._embed_items(items)
        return (qe @ self.Demb.T) / self.tau

    @torch.no_grad()
    def q0_cosine(self, qsel):
        qe = self._embed_items([(qi, ()) for qi in qsel])
        return (qe @ self.Demb.T).cpu().numpy()


class MiniLM16KScorer:
    """MiniLM-MDR-16K 빔 스코어러 (beam_search_fixed_k4 호환)."""

    def __init__(self, ml: MiniLM16K, Demb: torch.Tensor, tau: float, ctx):
        self.ml = ml
        self.Demb = Demb
        self.tau = float(tau)
        self.ctx = ctx
        self.cache = {}

    @torch.no_grad()
    def logits(self, items):
        keys = [(qi, tuple(path)) for qi, path in items]
        miss = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if miss:
            q_items = [
                (self.ctx.qs[qi]["question"],
                 [(self.ctx.paras[p]["title"], self.ctx.paras[p]["text"]) for p in reversed(path)])
                for qi, path in miss
            ]
            qm = self.ml.query_matrix(q_items, count=True)
            for k, v in zip(miss, qm):
                self.cache[k] = v
        qe = torch.stack([self.cache[k] for k in keys])
        return (qe @ self.Demb.T) / self.tau

    @torch.no_grad()
    def q0_cosine(self, qsel):
        keys = [(qi, ()) for qi in qsel]
        miss = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if miss:
            q_items = [(self.ctx.qs[qi]["question"], []) for qi, _ in miss]
            qm = self.ml.query_matrix(q_items, count=True)
            for k, v in zip(miss, qm):
                self.cache[k] = v
        qe = torch.stack([self.cache[k] for k in keys])
        return (qe @ self.Demb.T).cpu().numpy()
