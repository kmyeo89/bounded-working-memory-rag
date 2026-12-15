"""Sprint 4 (advisor_revision_s4) Track 2B — Phi-4-mini-3.8B 단일 백본 L21 LoRA-RbS & Split-Prefix GradCache.

SPRINT4_ADVISOR_SPEC.ko.md §2.3 및 안전핀 A2, M4, B4 준수:
- 외부 MiniLM 로드 0회 (0% 외부 신경망 검색기).
- 상대 깊이 매핑(M4): round(0.67 * num_hidden_layers) -> Phi-4-mini (32층) 에서 L21 (상부 12블록 layers[9..20]).
- Phi-4 융합 4모듈 LoRALinear (qkv_proj, o_proj, gate_up_proj, down_proj; r=16, alpha=32.0, dropout=0.0):
  enabled=False 시 base(x) 조기 반환 -> 생성 로짓 max_abs_diff == 0.0 무손상 전환.
- LongRoPE position_embeddings + create_causal_mask 정확 전달:
  LoRA B=0 초기화 상태에서 Split-Prefix L_target 은닉 텐서 vs 순정 model(..., output_hidden_states=True).hidden_states[L_target]
  max_abs_diff < 1e-5 단언 검증 훅(A2) 내장.
- Split-Prefix GradCache (Pass 0 접두 캐시 -> Pass 1 InfoNCE -> Pass 2 micro_bs 상부 12블록 체크포인트 역전파).
"""
import gc
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

import s4_env as E

PHI4_TARGET_PROJS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
QWEN3_TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PASSAGE_SUFFIX = "\nThis passage is about:"
QUERY_SUFFIX = "\nNext missing fact is about:"


def relative_target_layer(num_hidden_layers: int, depth_frac: float = 0.67) -> int:
    """M4: 백본 층 수 비례 상대 깊이 매핑 (Qwen3 36층 -> L24, Phi-4-mini 32층 -> L21)."""
    L = int(round(float(depth_frac) * int(num_hidden_layers)))
    return max(1, min(int(num_hidden_layers), L))


class LoRALinear(nn.Module):
    """순수 PyTorch LoRA (r=16, alpha=32.0). enabled=False 시 base(x) 비트 일치 조기 반환."""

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


class Tower(nn.Module):
    """d_in -> 1024 -> 512, 2층 MLP + 잔차 선형 사영 (하드 clamp 미사용)."""

    def __init__(self, d_in: int, d_h: int = 1024, d_out: int = 512):
        super().__init__()
        self.ln = nn.LayerNorm(d_in)
        self.w1 = nn.Linear(d_in, d_h)
        self.w2 = nn.Linear(d_h, d_out)
        self.proj = nn.Linear(d_in, d_out, bias=False)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.ln(x))
        return self.w2(self.drop(F.gelu(self.w1(x)))) + self.proj(x)


class DualHead(nn.Module):
    """비대칭 2-탑 투영 헤드 (독립 .clone() 통계 버퍼 등록으로 앨리어싱 원천 차단)."""

    def __init__(self, mu_q: torch.Tensor, sd_q: torch.Tensor,
                 mu_k: torch.Tensor, sd_k: torch.Tensor,
                 d_in: int, d_h: int = 1024, d_out: int = 512, seed: int = E.SEED):
        super().__init__()
        torch.manual_seed(int(seed))
        self.qt = Tower(d_in=d_in, d_h=d_h, d_out=d_out)
        self.kt = Tower(d_in=d_in, d_h=d_h, d_out=d_out)
        self.register_buffer("mu_q", mu_q.detach().clone().float())
        self.register_buffer("sd_q", sd_q.detach().clone().float().clamp(min=1e-2))
        self.register_buffer("mu_k", mu_k.detach().clone().float())
        self.register_buffer("sd_k", sd_k.detach().clone().float().clamp(min=1e-2))

    def q_embed(self, x: torch.Tensor) -> torch.Tensor:
        z = (x.float() - self.mu_q) / self.sd_q.clamp(min=1e-2)
        return F.normalize(self.qt(z), dim=-1)

    def k_embed(self, x: torch.Tensor) -> torch.Tensor:
        z = (x.float() - self.mu_k) / self.sd_k.clamp(min=1e-2)
        return F.normalize(self.kt(z), dim=-1)


def fn_mask(cand: torch.Tensor, pos_b: torch.Tensor, chain_b: torch.Tensor,
            target_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
    """InfoNCE 위음성 마스크 [B, Nc]: 동일 체인 타 문단 및 타 슬롯 동일 정답 마스킹."""
    B = pos_b.shape[0]
    dev = cand.device
    same_chain = (cand.view(1, -1, 1) == chain_b.view(B, 1, -1)).any(-1)
    is_pos_idx = cand.view(1, -1) == pos_b.view(-1, 1)
    slot = torch.arange(cand.shape[0], device=dev).view(1, -1)
    t_col = torch.arange(B, device=dev) if target_idx is None else target_idx.to(dev)
    own_slot = slot == t_col.view(-1, 1)
    return (same_chain | is_pos_idx) & (~own_slot)


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _unwrap_layer_out(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, (tuple, list)) else out


def _build_phi3_causal_mask(inner_model: nn.Module, inputs_embeds: torch.Tensor,
                            attention_mask: Optional[torch.Tensor],
                            cache_position: torch.Tensor,
                            position_ids: torch.Tensor) -> Optional[torch.Tensor]:
    """transformers 4.57.6 Phi3Model.forward 와 100% 동일한 causal/sliding_window 마스크 생성."""
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    cfg = inner_model.config
    mask_fn = create_causal_mask if getattr(cfg, "sliding_window", None) is None else create_sliding_window_causal_mask
    return mask_fn(
        config=cfg,
        input_embeds=inputs_embeds,
        attention_mask=attention_mask,
        cache_position=cache_position,
        past_key_values=None,
        position_ids=position_ids,
    )


class Phi4SplitPrefixLoRA:
    """Phi-4-mini-3.8B 상부 12블록(L21: layers[9..20]) 융합 4모듈 LoRA + Split-Prefix GradCache 래퍼."""

    def __init__(self, model: nn.Module, target_layer: Optional[int] = None,
                 num_lora_blocks: int = 12, r: int = 16, alpha: float = 32.0,
                 target_projs: Sequence[str] = PHI4_TARGET_PROJS):
        self.model = model
        self.inner = model.model if hasattr(model, "model") else model
        self.config = self.inner.config
        self.num_layers = int(self.config.num_hidden_layers)
        self.hidden_size = int(self.config.hidden_size)
        self.target_layer = (
            int(target_layer) if target_layer is not None else relative_target_layer(self.num_layers, 0.67)
        )
        assert 1 <= self.target_layer <= self.num_layers
        self.lora_start = max(0, self.target_layer - int(num_lora_blocks))
        self.target_projs = tuple(target_projs)
        self.device = next(self.model.parameters()).device

        # 전체 기본 가중치 동결 후 layers[lora_start .. target_layer-1] 의 융합 4모듈에만 LoRA 주입
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.lora_modules: List[Tuple[str, LoRALinear]] = []
        for li in range(self.lora_start, self.target_layer):
            layer = self.inner.layers[li]
            for name, mod in list(layer.named_modules()):
                parts = name.split(".")
                if any(p in ("base", "lora_A", "lora_B") for p in parts):
                    continue
                leaf = parts[-1]
                if leaf in self.target_projs:
                    if isinstance(mod, LoRALinear):
                        base_lin = mod.base
                    elif isinstance(mod, nn.Linear):
                        base_lin = mod
                    else:
                        continue
                    wrapped = LoRALinear(base_lin, r=r, alpha=alpha).to(self.device)
                    _set_submodule(layer, name, wrapped)
                    self.lora_modules.append((f"layers.{li}.{name}", wrapped))

        assert self.lora_modules, "Phi-4 대상 선형 모듈(%s)을 찾지 못함" % (self.target_projs,)
        self._lora_enabled = True

    @classmethod
    def from_pretrained(cls, model_path: str = E.MODELS_DIR + "/Phi-4-mini-instruct",
                        device: str = "cuda", target_layer: Optional[int] = None,
                        r: int = 16, alpha: float = 32.0) -> "Phi4SplitPrefixLoRA":
        from transformers import AutoModelForCausalLM
        import transformers.integrations.sdpa_attention as _sa
        _sa.use_gqa_in_sdpa = lambda attention_mask, key: False
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        model.eval()
        return cls(model, target_layer=target_layer, r=r, alpha=alpha)

    def lora_parameters(self) -> List[nn.Parameter]:
        params = []
        for _, m in self.lora_modules:
            params.extend([m.lora_A.weight, m.lora_B.weight])
        return params

    def num_trainable_lora_params(self) -> int:
        return sum(p.numel() for p in self.lora_parameters())

    def set_lora_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        self._lora_enabled = flag
        for _, m in self.lora_modules:
            m.enabled = flag

    def lora_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            f"{name}.{k}": v.detach().cpu().clone()
            for name, m in self.lora_modules
            for k, v in (("lora_A.weight", m.lora_A.weight), ("lora_B.weight", m.lora_B.weight))
        }

    def load_lora_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        for name, m in self.lora_modules:
            m.lora_A.weight.data.copy_(sd[f"{name}.lora_A.weight"].to(self.device))
            m.lora_B.weight.data.copy_(sd[f"{name}.lora_B.weight"].to(self.device))

    def _prepare_inputs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        inputs_embeds = self.inner.embed_tokens(input_ids)
        seq_len = inputs_embeds.shape[1]
        cache_position = torch.arange(0, seq_len, device=inputs_embeds.device)
        position_ids = cache_position.unsqueeze(0)
        causal_mask = _build_phi3_causal_mask(
            self.inner, inputs_embeds, attention_mask, cache_position, position_ids
        )
        position_embeddings = self.inner.rotary_emb(inputs_embeds, position_ids)
        return inputs_embeds, causal_mask, position_ids, cache_position, position_embeddings

    @torch.no_grad()
    def forward_prefix_no_grad(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, Any]:
        """Pass 0: 동결 하부 접두층(layers[0..lora_start-1])을 no_grad 로 1회 통과해 H_pref 와 LongRoPE 텐서 캐시."""
        h, causal_mask, position_ids, cache_position, pos_emb = self._prepare_inputs(input_ids, attention_mask)
        for li in range(0, self.lora_start):
            h = _unwrap_layer_out(
                self.inner.layers[li](
                    h,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    cache_position=cache_position,
                    position_embeddings=pos_emb,
                )
            )
        return {
            "h_pref": h.detach(),
            "causal_mask": causal_mask,
            "position_ids": position_ids,
            "cache_position": cache_position,
            "position_embeddings": pos_emb,
            "attention_mask": attention_mask,
        }

    def forward_suffix_from_prefix(self, pref: Dict[str, Any], with_lora: bool = True,
                                   use_checkpoint: bool = False,
                                   return_sequence: bool = False) -> torch.Tensor:
        """상부 12블록(layers[lora_start..target_layer-1]) 통과 후 마지막 유효 토큰(PromptEOL end) 풀링."""
        prev = self._lora_enabled
        self.set_lora_enabled(with_lora)
        try:
            h = pref["h_pref"]
            causal_mask = pref["causal_mask"]
            position_ids = pref["position_ids"]
            cache_position = pref["cache_position"]
            pos_emb = pref["position_embeddings"]
            cos, sin = pos_emb

            if use_checkpoint and h.requires_grad is False:
                h = h.detach().requires_grad_(True)

            if use_checkpoint:
                # 3층 단위 블록 체크포인팅
                li = self.lora_start
                while li < self.target_layer:
                    hi = min(self.target_layer, li + 3)

                    def _make_chunk(lo_i, hi_i, flag_lora):
                        def _fn(x, c_t, s_t):
                            self.set_lora_enabled(flag_lora)
                            cur = x
                            for k in range(lo_i, hi_i):
                                cur = _unwrap_layer_out(
                                    self.inner.layers[k](
                                        cur,
                                        attention_mask=causal_mask,
                                        position_ids=position_ids,
                                        use_cache=False,
                                        cache_position=cache_position,
                                        position_embeddings=(c_t, s_t),
                                    )
                                )
                            return cur
                        return _fn

                    h = cp.checkpoint(_make_chunk(li, hi, with_lora), h, cos, sin, use_reentrant=False)
                    li = hi
            else:
                for li in range(self.lora_start, self.target_layer):
                    h = _unwrap_layer_out(
                        self.inner.layers[li](
                            h,
                            attention_mask=causal_mask,
                            position_ids=position_ids,
                            use_cache=False,
                            cache_position=cache_position,
                            position_embeddings=pos_emb,
                        )
                    )

            if self.target_layer == self.num_layers:
                h = self.inner.norm(h)
            if return_sequence:
                return h

            am = pref["attention_mask"]
            last_idx = (am.long().sum(dim=1) - 1).clamp(min=0)
            batch_idx = torch.arange(h.shape[0], device=h.device)
            return h[batch_idx, last_idx]
        finally:
            self.set_lora_enabled(prev)

    def split_forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                      with_lora: bool = True, return_sequence: bool = False) -> torch.Tensor:
        pref = self.forward_prefix_no_grad(input_ids, attention_mask)
        return self.forward_suffix_from_prefix(
            pref, with_lora=with_lora, use_checkpoint=False, return_sequence=return_sequence
        )


# ------------------------------ A2 필수 단위 검증 훅 ------------------------------
@torch.no_grad()
def verify_split_prefix_equivalence(wrapper: Phi4SplitPrefixLoRA,
                                    input_ids: torch.Tensor,
                                    attention_mask: torch.Tensor,
                                    atol: float = 1e-5) -> Dict[str, float]:
    """A2 게이트 1: LoRA B=0(또는 OFF)에서 Split-Prefix L_target vs 순정 hidden_states[L_target] 일치 단언."""
    prev = wrapper._lora_enabled
    try:
        wrapper.set_lora_enabled(True)
        h_split = wrapper.split_forward(input_ids, attention_mask, with_lora=True, return_sequence=True)

        wrapper.set_lora_enabled(False)
        out_full = wrapper.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
        )
        h_ref = out_full.hidden_states[wrapper.target_layer]
        max_diff = float((h_split.float() - h_ref.float()).abs().max().item())
        assert max_diff < float(atol), (
            "A2 Split-Prefix L%d 불일치: max_abs_diff=%.3e >= %.3e" % (wrapper.target_layer, max_diff, atol)
        )
        return {"target_layer": wrapper.target_layer, "max_abs_diff": max_diff, "passed": True}
    finally:
        wrapper.set_lora_enabled(prev)


@torch.no_grad()
def verify_lora_off_lossless(wrapper: Phi4SplitPrefixLoRA,
                             input_ids: torch.Tensor,
                             attention_mask: torch.Tensor,
                             baseline_logits: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """A2 게이트 2: LoRA 가중치 비영(non-zero) 갱신 후에도 LoRA OFF 시 기저 로짓 max_abs_diff == 0.0 단언."""
    prev = wrapper._lora_enabled
    try:
        wrapper.set_lora_enabled(False)
        logits_off = wrapper.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits.float()
        if baseline_logits is None:
            # LoRA ON 과 비교 전 OFF 자체 일관성 + 비영 LoRA 시 ON != OFF 확인
            wrapper.set_lora_enabled(True)
            logits_on = wrapper.model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits.float()
            wrapper.set_lora_enabled(False)
            logits_off2 = wrapper.model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits.float()
            diff_off = float((logits_off - logits_off2).abs().max().item())
            diff_on_vs_off = float((logits_on - logits_off).abs().max().item())
            assert diff_off == 0.0, "LoRA OFF 재현 불일치: %.3e" % diff_off
            return {"max_abs_diff": diff_off, "lora_on_vs_off_diff": diff_on_vs_off, "passed": True}
        diff = float((logits_off - baseline_logits.float()).abs().max().item())
        assert diff == 0.0, "LoRA OFF 무손상 위반: max_abs_diff=%.3e != 0.0" % diff
        return {"max_abs_diff": diff, "passed": True}
    finally:
        wrapper.set_lora_enabled(prev)


# ------------------------------ Split-Prefix GradCache 1스텝 학습 ------------------------------
def train_step_gradcache(
    wrapper: Phi4SplitPrefixLoRA,
    head: DualHead,
    q_ids: torch.Tensor,
    q_mask: torch.Tensor,
    p_ids: torch.Tensor,
    p_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    chain_idx: torch.Tensor,
    cand_idx: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    tau: float = 0.05,
    micro_bs: int = 16,
    use_checkpoint: bool = True,
    target_idx: Optional[torch.Tensor] = None,
) -> float:
    """Split-Prefix GradCache 1 스텝 (Pass 0 접두 캐시 -> Pass 1 Head InfoNCE -> Pass 2 micro_bs 역전파)."""
    dev = wrapper.device
    B = q_ids.shape[0]
    N_p = p_ids.shape[0]
    prev_lora = wrapper._lora_enabled
    wrapper.set_lora_enabled(True)
    try:
        # Pass 0 & Pass 1 (no_grad): 접두 캐시 및 은닉 벡터 수집
        q_prefs, q_vecs_list = [], []
        for i in range(0, B, micro_bs):
            pf = wrapper.forward_prefix_no_grad(q_ids[i : i + micro_bs], q_mask[i : i + micro_bs])
            q_prefs.append(pf)
            with torch.no_grad():
                q_vecs_list.append(wrapper.forward_suffix_from_prefix(pf, with_lora=True, use_checkpoint=False))
        p_prefs, p_vecs_list = [], []
        for i in range(0, N_p, micro_bs):
            pf = wrapper.forward_prefix_no_grad(p_ids[i : i + micro_bs], p_mask[i : i + micro_bs])
            p_prefs.append(pf)
            with torch.no_grad():
                p_vecs_list.append(wrapper.forward_suffix_from_prefix(pf, with_lora=True, use_checkpoint=False))

        q_rep = torch.cat(q_vecs_list, dim=0).detach().requires_grad_(True)
        p_rep = torch.cat(p_vecs_list, dim=0).detach().requires_grad_(True)

        # Pass 1 Head InfoNCE 손실 및 은닉 표현 그래디언트 산출
        optimizer.zero_grad(set_to_none=True)
        qe = head.q_embed(q_rep)
        ke = head.k_embed(p_rep)
        logits = (qe @ ke.T) / float(tau)
        t_col = torch.arange(B, device=dev) if target_idx is None else target_idx.to(dev)
        mask = fn_mask(cand_idx.to(dev), pos_idx.to(dev), chain_idx.to(dev), target_idx=t_col)
        logits = logits.masked_fill(mask, -1e4)
        loss = F.cross_entropy(logits, t_col)
        loss.backward()

        grad_q = q_rep.grad.detach()
        grad_p = p_rep.grad.detach()

        # Pass 2: micro_bs 단위 상부 12블록 LoRA 역전파 (동결 접두층은 grad 미생성)
        for chunk_i, pf in enumerate(q_prefs):
            s0 = chunk_i * micro_bs
            s1 = min(B, s0 + micro_bs)
            v = wrapper.forward_suffix_from_prefix(pf, with_lora=True, use_checkpoint=use_checkpoint)
            v.backward(grad_q[s0:s1].to(v.dtype))
        for chunk_i, pf in enumerate(p_prefs):
            s0 = chunk_i * micro_bs
            s1 = min(N_p, s0 + micro_bs)
            v = wrapper.forward_suffix_from_prefix(pf, with_lora=True, use_checkpoint=use_checkpoint)
            v.backward(grad_p[s0:s1].to(v.dtype))

        optimizer.step()
        return float(loss.detach().item())
    finally:
        wrapper.set_lora_enabled(prev_lora)


def build_tiny_phi3_for_cpu_test(num_hidden_layers: int = 16, hidden_size: int = 64,
                                 seed: int = E.SEED) -> Tuple[Any, Phi4SplitPrefixLoRA]:
    """CPU 단위 테스트용 실제 LongRoPE Phi3ForCausalLM 초소형 모델 생성 (GPU 0초)."""
    from transformers import Phi3Config, Phi3ForCausalLM
    torch.manual_seed(int(seed))
    n_heads = 4
    head_dim = hidden_size // n_heads
    half_dim = head_dim // 2
    cfg = Phi3Config(
        vocab_size=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=2,
        max_position_embeddings=256,
        original_max_position_embeddings=64,
        rope_scaling={
            "type": "longrope",
            "short_factor": [1.0] * half_dim,
            "long_factor": [1.5] * half_dim,
        },
        attn_implementation="eager",
    )
    model = Phi3ForCausalLM(cfg).eval()
    target_l = relative_target_layer(num_hidden_layers, 0.67)  # 16 -> 11
    wrapper = Phi4SplitPrefixLoRA(model, target_layer=target_l, num_lora_blocks=min(12, target_l), r=4, alpha=8.0)
    return cfg, wrapper


# ------------------------------ 접미사·최근 브리지 보존 토크나이징 & 단일 백본 회수기 (Track 2B & Track 3 Zero-Shot) ------------------------------
def encode_passage_suffix_ids(tok: Any, title: str, text: str, max_len: int = 384) -> List[int]:
    suf = tok(PASSAGE_SUFFIX, add_special_tokens=False)["input_ids"]
    body = tok(f"{title}\n{text}", add_special_tokens=False)["input_ids"]
    keep = max(1, int(max_len) - len(suf))
    return list(body[:keep]) + list(suf)


def encode_rbs_query_suffix_ids(tok: Any, question: str, ev_pairs: Sequence[Tuple[str, str]],
                                max_len: int = 1024) -> List[int]:
    """정방향 시간순 ev_pairs (hop1 -> hop(k-1)) 를 최근 브리지·접미사 우선 보존 인코딩."""
    suf = tok(QUERY_SUFFIX, add_special_tokens=False)["input_ids"]
    hdr = tok("Question: " + str(question), add_special_tokens=False)["input_ids"]
    budget = int(max_len) - len(suf)
    if len(hdr) >= budget:
        return list(hdr[:budget]) + list(suf)
    ev_blocks = [
        tok(f"\nEvidence {i + 1}: {t}\n{x}", add_special_tokens=False)["input_ids"]
        for i, (t, x) in enumerate(ev_pairs)
    ]
    rem = budget - len(hdr)
    kept_rev = []
    for b in reversed(ev_blocks):
        if len(b) <= rem:
            kept_rev.append(b)
            rem -= len(b)
        else:
            if not kept_rev and rem > 0:
                kept_rev.append(b[:rem])
                rem = 0
            break
    seq = list(hdr)
    for b in reversed(kept_rev):
        seq.extend(b)
    return seq + list(suf)


def _pad_right_batch(id_lists: Sequence[Sequence[int]], pad_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(id_lists)
    raw_max = max(len(x) for x in id_lists)
    maxlen = ((raw_max + 31) // 32) * 32 if raw_max > 32 else raw_max
    ids = torch.full((B, maxlen), int(pad_id), dtype=torch.long)
    mask = torch.zeros((B, maxlen), dtype=torch.long)
    for r, x in enumerate(id_lists):
        L = len(x)
        ids[r, :L] = torch.tensor(x, dtype=torch.long)
        mask[r, :L] = 1
    return ids.to(device), mask.to(device)


class SingleBackboneRbSRetriever:
    """외부 신경망(MiniLM) 0% 단일 백본 잠재 회수기 (Phi-4-mini L21 & Qwen3-4B L24 공용).

    회수 시에만 LoRA ON -> 독해/감사 시 LoRA OFF (max_abs_diff == 0.0) 자동 복원.
    """

    def __init__(self, tok: Any, wrapper: Phi4SplitPrefixLoRA, head: DualHead,
                 paras: Sequence[Dict], bm25_index: Any,
                 tau: float = 0.05, beta_q0: float = 0.5, max_bs: int = 32):
        self.tok = tok
        self.wrapper = wrapper
        self.head = head.to(wrapper.device).eval()
        self.paras = paras
        self.bm25 = bm25_index
        self.tau = float(tau)
        self.beta_q0 = float(beta_q0)
        self.pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
        self.Demb = self.encode_corpus(paras, max_bs=max_bs)

    @torch.no_grad()
    def _encode_id_lists(self, id_lists: Sequence[Sequence[int]], is_query: bool, max_bs: int = 32) -> torch.Tensor:
        prev = self.wrapper._lora_enabled
        self.wrapper.set_lora_enabled(True)
        outs = []
        try:
            for i in range(0, len(id_lists), max_bs):
                ids_dev, mask_dev = _pad_right_batch(id_lists[i : i + max_bs], self.pad_id, self.wrapper.device)
                vec = self.wrapper.split_forward(ids_dev, mask_dev, with_lora=True, return_sequence=False)
                emb = self.head.q_embed(vec) if is_query else self.head.k_embed(vec)
                outs.append(emb.float())
                del ids_dev, mask_dev, vec
            return torch.cat(outs, dim=0)
        finally:
            self.wrapper.set_lora_enabled(prev)

    @torch.no_grad()
    def encode_corpus(self, paras: Sequence[Dict], max_bs: int = 32) -> torch.Tensor:
        id_lists = [encode_passage_suffix_ids(self.tok, str(p["title"]), str(p["text"]), max_len=384) for p in paras]
        return self._encode_id_lists(id_lists, is_query=False, max_bs=max_bs)

    @torch.no_grad()
    def query_cosine(self, question: str, ev_pairs: Sequence[Tuple[str, str]] = ()) -> np.ndarray:
        ids = encode_rbs_query_suffix_ids(self.tok, question, ev_pairs, max_len=1024)
        qe = self._encode_id_lists([ids], is_query=True, max_bs=1)[0]
        return (qe @ self.Demb.T).float().cpu().numpy()

    def hop1_hybrid_logits(self, question: str) -> np.ndarray:
        """#202 패치 2 온도 정합 Hop-1 하이브리드 로짓: L_d1 + beta_q0 * sd_d1 * clip(z(bm25), -3, +6)."""
        cos_q0 = self.query_cosine(question, [])
        L_d1 = cos_q0 / max(1e-6, self.tau)
        if self.beta_q0 <= 0.0:
            return L_d1
        sd_d1 = float(L_d1.std())
        sb = self.bm25.score(question)
        sb_std = float(sb.std())
        if sb_std <= 1e-6 or sd_d1 <= 1e-6:
            return L_d1
        z_bm = np.clip((sb - float(sb.mean())) / sb_std, -3.0, 6.0)
        return L_d1 + self.beta_q0 * sd_d1 * z_bm

    def beam_pack_wm(self, question: str, ntok_arr: Sequence[int], budget: int = 2048,
                     B: int = 4, K_hops: int = 4) -> Tuple[List[int], int]:
        """단일 백본 4홉 빔 탐색(B=4, K=4) + W<=budget 패킹."""
        L1 = self.hop1_hybrid_logits(question)
        logp1 = L1 - float(np.logaddexp.reduce(L1))
        top1 = np.argsort(-logp1, kind="mergesort")[:B]
        beams = [((int(ix),), float(logp1[ix])) for ix in top1]
        for _step in range(1, int(K_hops)):
            nxt = []
            for path, lp in beams:
                ev = [(str(self.paras[p]["title"]), str(self.paras[p]["text"])) for p in path]
                Lk = self.query_cosine(question, ev) / max(1e-6, self.tau)
                for p in path:
                    Lk[p] = -1e9
                lpk = Lk - float(np.logaddexp.reduce(Lk))
                topk = np.argsort(-lpk, kind="mergesort")[:B]
                for ix in topk:
                    if lpk[ix] > -1e8:
                        nxt.append((path + (int(ix),), lp + float(lpk[ix])))
            nxt.sort(key=lambda x: (-x[1], x[0]))
            beams = nxt[:B]

        selected, seen, used = [], set(), 0
        for path, _lp in beams:
            for p in path:
                if p in seen:
                    continue
                nt = int(ntok_arr[p])
                if used + nt > int(budget):
                    continue
                seen.add(p)
                selected.append(int(p))
                used += nt
        if used < int(budget) - 100:
            order = np.argsort(-L1, kind="mergesort")
            stop_hi = int(int(budget) * 0.94)
            for p in order:
                p = int(p)
                if p in seen:
                    continue
                nt = int(ntok_arr[p])
                if used + nt > int(budget):
                    if used >= stop_hi:
                        break
                    continue
                seen.add(p)
                selected.append(p)
                used += nt
                if used >= int(budget) - 100:
                    break
        return selected, int(used)

    def make_p4_retriever_fn(self, question: str):
        """#202 패치 1 준수: 정방향 anchor_idxs 기반 Single-4B/Phi-4 재회수 + missing_query BM25."""
        q_str = str(question)
        q0_cos = self.query_cosine(q_str, [])

        def _fn(anchor_idxs: Sequence[int], missing_query: str, dense_mode: str, valid_new):
            mq = str(missing_query or "").strip()
            if len(anchor_idxs) >= 2:
                ev_fwd = [(str(self.paras[p]["title"]), str(self.paras[p]["text"])) for p in anchor_idxs]
                ev_last = [(str(self.paras[anchor_idxs[-1]]["title"]), str(self.paras[anchor_idxs[-1]]["text"]))]
                s_anchor = np.maximum(self.query_cosine(q_str, ev_fwd), self.query_cosine(q_str, ev_last))
            elif len(anchor_idxs) == 1:
                ev1 = [(str(self.paras[anchor_idxs[0]]["title"]), str(self.paras[anchor_idxs[0]]["text"]))]
                s_anchor = self.query_cosine(q_str, ev1)
            else:
                s_anchor = q0_cos
            if dense_mode == "anchor_plus_mq" and mq:
                s_dense = np.maximum(s_anchor, self.query_cosine(mq, []))
            else:
                s_dense = s_anchor
            s_bm25 = self.bm25.score(mq if len(mq.split()) >= 2 else (q_str + " " + mq).strip())
            return s_dense, s_bm25

        return _fn


def attach_sealed_qwen3_exp3_rbs(qwen_adapter: Any) -> Tuple[Phi4SplitPrefixLoRA, DualHead, Dict[str, Any]]:
    """[R-3/R-6] 기봉인 Exp 3 Qwen3-4B L24 rbs_L24_s1500.pt + locked_exp3_config.json 읽기 전용 멱등 캐싱 로드."""
    cached = getattr(qwen_adapter, "_sealed_exp3_rbs", None)
    if cached is not None:
        wrapper, head, meta = cached
        wrapper.set_lora_enabled(False)
        return wrapper, head, meta

    cfg_p = E.resolve_archive_path(E.S3P4_WORK + "/tune/locked_exp3_config.json", must_exist=True)
    locked = E.jload(cfg_p)
    ckpt_p = E.resolve_archive_path(str(locked["ckpt_path"]), must_exist=True)
    ck = torch.load(ckpt_p, map_location="cpu")
    target_l = int(ck.get("target_layer", 24))
    wrapper = Phi4SplitPrefixLoRA(
        qwen_adapter.model, target_layer=target_l, num_lora_blocks=12,
        r=int(ck["cfg"].get("r", 16)), alpha=float(ck["cfg"].get("alpha", 32.0)),
        target_projs=QWEN3_TARGET_PROJS,
    )
    wrapper.load_lora_state_dict(ck["lora_sd"])
    wrapper.set_lora_enabled(False)  # 기본 OFF (독해 무손상)
    d_in = int(ck["head_sd"]["mu_q"].shape[0])
    head = DualHead(
        torch.zeros(d_in), torch.ones(d_in), torch.zeros(d_in), torch.ones(d_in),
        d_in=d_in, d_h=1024, d_out=512, seed=E.SEED,
    )
    head.load_state_dict(ck["head_sd"])
    head.to(wrapper.device).eval()
    meta = {
        "ckpt_path": ckpt_p,
        "target_layer": target_l,
        "best_tau": float(locked.get("best_tau", 0.05)),
        "best_beta_q0": float(locked.get("best_beta_q0", 0.5)),
    }
    qwen_adapter._sealed_exp3_rbs = (wrapper, head, meta)
    return wrapper, head, meta


def train_phi4_l21_scheduled(
    wrapper: Phi4SplitPrefixLoRA,
    tok: Any,
    train_bundle: Dict[str, Any],
    ckpt_dir: str,
    total_steps: int = 1500,
    bs: int = 64,
    micro_bs: int = 16,
    lr_lora: float = 2e-4,
    lr_head: float = 5e-4,
    tau: float = 0.05,
    save_steps: Sequence[int] = (300, 600, 900, 1200, 1500),
    resume: bool = True,
) -> Dict[str, Any]:
    """[R-2] Track 2B Phi-4-mini L21 1,500스텝 공유 train_schedule_16k.npz 재개 가능 학습."""
    os.makedirs(ckpt_dir, exist_ok=True)
    dev = wrapper.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    corpus = train_bundle["corpus"]
    trans_items = train_bundle["trans_items"]
    pos_all = train_bundle["pos_ids"]
    chain_all = train_bundle["fn_mask_ids"]
    batch_t_all = train_bundle["batch_t_idx"]
    batch_neg_all = train_bundle["batch_neg_idx"]

    d_in = wrapper.hidden_size
    head = DualHead(
        torch.zeros(d_in), torch.ones(d_in), torch.zeros(d_in), torch.ones(d_in),
        d_in=d_in, d_h=1024, d_out=512, seed=E.SEED,
    ).to(dev)
    opt = torch.optim.AdamW([
        {"params": wrapper.lora_parameters(), "lr": float(lr_lora), "weight_decay": 0.01},
        {"params": head.parameters(), "lr": float(lr_head), "weight_decay": 0.01},
    ])
    lr_sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[float(lr_lora), float(lr_head)], total_steps=int(total_steps), pct_start=0.1
    )

    state_path = os.path.join(ckpt_dir, "phi4_L21_latest_state.pt")
    start_step = 0
    losses: List[float] = []
    if resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        wrapper.load_lora_state_dict(st["lora_sd"])
        head.load_state_dict(st["head_sd"])
        opt.load_state_dict(st["opt_sd"])
        lr_sched.load_state_dict(st["sched_sd"])
        start_step = int(st["step"])
        losses = list(st.get("losses", []))
        E.log(f"[Track2B resume] step {start_step}/{total_steps} 복원", "track2b")

    # 필요 시 초기 통계(mu/sd)를 홉 균형(21:22:21) 첫 배치 batch_t_all[0, :64] 로 1회 초기화 (#307/#308)
    if start_step == 0:
        with torch.no_grad():
            b0_t = batch_t_all[0, : min(64, batch_t_all.shape[1])]
            s_q = [encode_rbs_query_suffix_ids(tok, trans_items[int(t)][0], trans_items[int(t)][1], 1024) for t in b0_t]
            s_p = [
                encode_passage_suffix_ids(tok, str(corpus[int(pos_all[int(t)])]["title"]), str(corpus[int(pos_all[int(t)])]["text"]), 384)
                for t in b0_t
            ]
            vq_list, vp_list = [], []
            for s0 in range(0, len(s_q), micro_bs):
                qi_d, qm_d = _pad_right_batch(s_q[s0 : s0 + micro_bs], pad_id, dev)
                pi_d, pm_d = _pad_right_batch(s_p[s0 : s0 + micro_bs], pad_id, dev)
                vq_list.append(wrapper.split_forward(qi_d, qm_d, with_lora=True).float())
                vp_list.append(wrapper.split_forward(pi_d, pm_d, with_lora=True).float())
            vq = torch.cat(vq_list, dim=0)
            vp = torch.cat(vp_list, dim=0)
            head.mu_q.copy_(vq.mean(0))
            head.sd_q.copy_(vq.std(0).clamp(min=1e-2))
            head.mu_k.copy_(vp.mean(0))
            head.sd_k.copy_(vp.std(0).clamp(min=1e-2))

    # 사전 토크나이징 캐시 (지연 생성)
    p_cache: Dict[int, List[int]] = {}
    q_cache: Dict[int, List[int]] = {}

    def _get_p(idx: int) -> List[int]:
        if idx not in p_cache:
            c = corpus[int(idx)]
            p_cache[idx] = encode_passage_suffix_ids(tok, str(c["title"]), str(c["text"]), 384)
        return p_cache[idx]

    def _get_q(t_idx: int) -> List[int]:
        if t_idx not in q_cache:
            q_str, ev = trans_items[int(t_idx)]
            q_cache[t_idx] = encode_rbs_query_suffix_ids(tok, q_str, ev, 1024)
        return q_cache[t_idx]

    saved_ckpts: Dict[int, str] = {}
    for s in save_steps:
        cp_p = os.path.join(ckpt_dir, f"phi4_L{wrapper.target_layer}_s{int(s)}.pt")
        if os.path.exists(cp_p):
            saved_ckpts[int(s)] = cp_p

    for step in range(start_step, int(total_steps)):
        b_t = batch_t_all[step, :bs]
        b_neg = batch_neg_all[step, :bs]
        pos_b = pos_all[b_t]
        chain_b = chain_all[b_t]
        cand = np.concatenate([pos_b, b_neg.reshape(-1)])
        uniq_cand, inv_idx = np.unique(cand, return_inverse=True)
        target_col = torch.as_tensor(inv_idx[: len(b_t)], dtype=torch.long)

        q_lists = [_get_q(int(t)) for t in b_t]
        p_lists = [_get_p(int(c)) for c in uniq_cand]
        q_ids, q_mask = _pad_right_batch(q_lists, pad_id, dev)
        p_ids, p_mask = _pad_right_batch(p_lists, pad_id, dev)

        loss = train_step_gradcache(
            wrapper, head, q_ids, q_mask, p_ids, p_mask,
            torch.as_tensor(pos_b, dtype=torch.long),
            torch.as_tensor(chain_b, dtype=torch.long),
            torch.as_tensor(uniq_cand, dtype=torch.long),
            optimizer=opt, tau=tau, micro_bs=micro_bs, use_checkpoint=True,
            target_idx=target_col,
        )
        lr_sched.step()
        losses.append(loss)

        cur_step = step + 1
        if cur_step in save_steps or cur_step == int(total_steps):
            cp_p = os.path.join(ckpt_dir, f"phi4_L{wrapper.target_layer}_s{cur_step}.pt")
            tmp_p = cp_p + ".tmp"
            torch.save({
                "target_layer": wrapper.target_layer,
                "step": cur_step,
                "r": 16,
                "alpha": 32.0,
                "lora_sd": wrapper.lora_state_dict(),
                "head_sd": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            }, tmp_p)
            os.replace(tmp_p, cp_p)
            saved_ckpts[cur_step] = cp_p
            # 롤링 재개 상태 원자적 저장
            tmp_st = state_path + ".tmp"
            torch.save({
                "step": cur_step,
                "lora_sd": wrapper.lora_state_dict(),
                "head_sd": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "opt_sd": opt.state_dict(),
                "sched_sd": lr_sched.state_dict(),
                "losses": losses,
            }, tmp_st)
            os.replace(tmp_st, state_path)
            E.log(f"[Track2B] step={cur_step}/{total_steps} loss={loss:.4f} saved={cp_p}", "track2b")

    return {"head": head, "saved_ckpts": saved_ckpts, "losses_tail": losses[-20:]}
