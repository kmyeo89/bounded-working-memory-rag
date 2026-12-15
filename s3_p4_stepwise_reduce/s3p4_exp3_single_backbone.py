"""Sprint 3 Phase 4 (Experiment 3): LoRA-RbS 1,500스텝 수렴 + 외부 MiniLM 0% 완전 단일 Qwen3-4B 통합 검증.

SPRINT3_P4_SPEC.ko.md §1.3, §2.7 및 #202/#203 5대 패치 준수:
1) Single-4B 재회수 시 P_anchor 정방향(hop1 -> hop(k-1)) 유지 (reversed 금지)
2) Hop-1 하이브리드 온도 정합 & BM25 z-score 클리핑 [-3.0, +6.0] (beta_q0=0.0 시 C0_RBS1500 비트 일치)
3) 1,500스텝 재개 가능 학습 (rbs_L24_s{300..1500}.pt + 롤링 latest_train_state.pt 원자적 저장)
4) probe_dev 2단계 순수 회수 잠금 + P3/P4 다회차 하이퍼파라미터 고정 승계 & C0_HYB/Audit1 공유
5) 외부 MiniLM 적재 0회 단언 + LoRA ON/OFF 교차 전환 max_abs_diff == 0.0 검증 + N30 색인/온라인 분리 계측
"""
import argparse
import ast
import gc
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import env_setup as E  # noqa: E402  (반드시 최우선 임포트)
import s3p2_data as D2  # noqa: E402
import s3p2_qa_metrics as M2  # noqa: E402
import s3p2_lora_qwen as Q2  # noqa: E402
import s3p3_prompts_metrics as PM  # noqa: E402
import s3p4_stepwise as P4  # noqa: E402

if E.CODE_DIR in sys.path:
    sys.path.remove(E.CODE_DIR)
sys.path.insert(0, E.CODE_DIR)

from metrics.answer import normalize_answer  # noqa: E402

EXP3_CKPT_DIR = E.WORK_D + "/ckpts_exp3"
TARGET_LAYER = 24
TRAIN_STEPS = 1500
CHECKPOINT_STEPS = (300, 600, 900, 1200, 1500)
TUNE_STEPS = (600, 900, 1200, 1500)
TUNE_TAUS = (0.03, 0.05, 0.07)
TUNE_BETAS = (0.0, 0.3, 0.5)
WM_BUDGET = 2048
WM_BUDGET_AUX = 4096
MAX_NEW_TOKENS = 256
MAX_CITED_TOKENS = 1200
MAX_ANCHOR_TOKENS = 900
R_MAX = 4
ALPHA_RERET = 0.3
K_KEEP_RERET = 4

S2_RAW_DIR = E.D_ROOT + "/working_memory_s2/final/raw"
P2_RAW_DIR = E.P2_WORK + "/raw"
P3_RAW_DIR = E.P3_WORK + "/raw"


# ------------------------------ 무결성 · VRAM · 유틸리티 ------------------------------
def assert_zero_minilm_in_module():
    """Exp 3 모듈 자체에 외부 소형 신경망 인코더 적재 경로가 0회임을 AST 정적 검증."""
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=src_path)
    forbidden = {"MiniLM16K", "MiniLM16KScorer", "load_locked_minilm", "MINILM_DIR"}
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden:
            hits.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in forbidden:
            hits.append(node.attr)
    assert not hits, "외부 소형 인코더 참조 탐지: %s" % hits


def verify_lora_off_integrity(qwen: Q2.UnifiedQwenLoRA, ref_logits_off=None, test_ids=None):
    """LoRA ON <-> OFF 교차 전환 후 기저 Qwen3-4B 출력 완전 무손상(max_abs_diff == 0.0) 검증."""
    if test_ids is None:
        enc = qwen.tok(["Verify LoRA OFF determinism."], return_tensors="pt")
        test_ids = enc["input_ids"].to(qwen.device)

    @torch.no_grad()
    def _logits(with_lora: bool):
        prev = qwen._lora_enabled
        qwen.set_lora_enabled(with_lora)
        try:
            return qwen.model(input_ids=test_ids, logits_to_keep=1).logits.float().cpu()
        finally:
            qwen.set_lora_enabled(prev)

    l_off_a = _logits(False)
    _ = _logits(True)
    l_off_b = _logits(False)
    diff_ab = float((l_off_a - l_off_b).abs().max().item())
    assert diff_ab == 0.0, "LoRA ON->OFF 전환 후 로짓 변동 발생: max_abs_diff=%g" % diff_ab
    if ref_logits_off is not None:
        diff_ref = float((l_off_a - ref_logits_off).abs().max().item())
        assert diff_ref == 0.0, "기저 모델 대비 LoRA OFF 로짓 불일치: max_abs_diff=%g" % diff_ref
        return l_off_b, max(diff_ab, diff_ref)
    return l_off_b, diff_ab


def _read_vram():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    torch.cuda.synchronize()
    return (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        float(torch.cuda.max_memory_reserved() / (1024 ** 2)),
    )


def _reset_vram():
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cleanup_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _load_jsonl_if_complete(path, expected_qids):
    if not path or not os.path.exists(path):
        return None
    try:
        recs = E.load_jsonl(path)
    except Exception:
        return None
    if len(recs) != len(expected_qids):
        return None
    if {r.get("qid") for r in recs} != set(expected_qids):
        return None
    return recs


# ------------------------------ Hop-1 온도 정합 하이브리드 & BM25/Z-score ------------------------------
def compute_hop1_hybrid_logits(rbs_q0_row, bm25_q0_row, valid_mask, tau, beta_q0):
    """#202 패치 2: L_d1 = rbs_q0 / tau; L_hyb1 = L_d1 + beta_q0 * sd_d1 * clip(z(bm25_q0[valid]), -3, +6)."""
    valid = np.asarray(valid_mask, dtype=bool)
    # PyTorch scorer.logits 와 동일한 float32 나눗셈 유지 -> beta_q0=0.0 시 100% 비트 일치 보장
    L_d1_f32 = (torch.as_tensor(rbs_q0_row, dtype=torch.float32) / float(tau)).cpu().numpy()
    L_d1 = L_d1_f32.astype(np.float64)
    if float(beta_q0) == 0.0 or not valid.any():
        return L_d1
    sd_d1 = float(np.std(L_d1[valid]))
    bm = np.asarray(bm25_q0_row, dtype=np.float64)
    bm_v = bm[valid]
    bm_sd = float(np.std(bm_v))
    if bm_sd <= 1e-6:
        return L_d1.copy()
    z_bm = np.clip((bm_v - float(np.mean(bm_v))) / bm_sd, -3.0, 6.0)
    out = L_d1.copy()
    out[valid] = out[valid] + float(beta_q0) * sd_d1 * z_bm
    return out


@torch.no_grad()
def beam_search_fixed_k4_hyb1(ctx, scorer, scale, q0_hyb_by_qi, B=4, K_hops=4, qsel=None):
    """Hop-1 (step=0)만 q0_hyb_by_qi 로짓 사용, Hop-2..4 는 순수 잠재 scorer.logits 사용."""
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    beams = {qi: [((), 0.0)] for qi in qsel}
    cm_all = ctx.cand[scale]
    dev = scorer.Demb.device if getattr(scorer, "Demb", None) is not None else torch.device("cpu")
    cm_t = torch.as_tensor(cm_all, device=dev)

    for step in range(int(K_hops)):
        act = [(qi, path, lp) for qi in qsel for path, lp in beams[qi]]
        if not act:
            break
        new = {qi: [] for qi in qsel}
        for c0 in range(0, len(act), 512):
            part = act[c0:c0 + 512]
            if step == 0:
                rows = [np.asarray(q0_hyb_by_qi[qi], dtype=np.float32) for qi, _, _ in part]
                L = torch.as_tensor(np.stack(rows, axis=0), device=dev, dtype=torch.float32)
            else:
                L = scorer.logits([(qi, path) for qi, path, _ in part]).float()
            qidx = torch.tensor([qi for qi, _, _ in part], device=L.device, dtype=torch.long)
            cm = cm_t[qidx].clone()
            for r, (_qi, path, _lp) in enumerate(part):
                if path:
                    cm[r, torch.as_tensor(path, dtype=torch.long, device=L.device)] = False
            L = L.masked_fill(~cm, -1e9)
            logp = torch.log_softmax(L, dim=1)
            tv, ti = torch.topk(logp, min(int(B), L.shape[1]), dim=1)
            tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
            cmn_any = cm.any(1).cpu().numpy()
            for r, (qi, path, lp) in enumerate(part):
                if not cmn_any[r]:
                    continue
                for v, ix in zip(tv[r], ti[r]):
                    if v <= -1e8:
                        continue
                    new[qi].append((path + (int(ix),), lp + float(v)))
        for qi, lst in new.items():
            lst.sort(key=lambda x: (-x[1], x[0]))
            beams[qi] = lst[: int(B)]
    return {qi: beams[qi] for qi in qsel}


def build_bm25_query_exp3(question, missing_query, verified_steps=None):
    mq = str(missing_query or "").strip()
    if len(D2.tokenize_bm25(mq)) >= 2:
        return mq
    vfacts = " ".join(
        str(st.get("fact", "")).strip()
        for st in (verified_steps or [])
        if isinstance(st, dict) and st.get("fact")
    ).strip()
    return (" ".join(x for x in (vfacts, str(question or "").strip(), mq) if x)).strip()


def combine_zscore_scores(s_dense, s_bm25, valid_mask, alpha):
    sd = np.asarray(s_dense, dtype=np.float64)
    sb = np.asarray(s_bm25, dtype=np.float64)
    m = np.asarray(valid_mask, dtype=bool)
    if not m.any():
        return sd
    a = float(alpha)
    if a <= 0.0:
        return sd
    md, sdd = float(sd[m].mean()), float(sd[m].std())
    mb, sdb = float(sb[m].mean()), float(sb[m].std())
    zd = (sd - md) / sdd if sdd > 1e-8 else np.zeros_like(sd)
    zb = (sb - mb) / sdb if sdb > 1e-8 else np.zeros_like(sb)
    return (1.0 - a) * zd + a * zb


@torch.no_grad()
def _rbs_cos_query(scorer: Q2.QwenLoRAScorer, q_text, ev_pairs):
    """#202 패치 1: LoRA-RbS 정방향 질의 인코딩 후 Demb 와 코사인 점수 [N] 반환."""
    feats = scorer.qwen.encode_prompts(
        [(str(q_text), list(ev_pairs))],
        mode="rbs", max_len=1024, target_layer=scorer.target_layer,
        with_lora=True, max_bs=1, count_trunc=True,
    )
    qe = scorer.head.q_embed(feats)[0]
    return (qe @ scorer.Demb.T).detach().float().cpu().numpy()


def re_retrieve_single4b(ctx, scorer: Q2.QwenLoRAScorer, qi, pool_1, cited_1_pool,
                         opened_later_pools, anchor_idxs, missing_query, q0_rbs_row,
                         mask_mode, dense_mode, passage_budget=WM_BUDGET, keep_cap=1100,
                         alpha=ALPHA_RERET, k_keep=K_KEEP_RERET, verified_steps=None,
                         dense_fn=None):
    """외부 MiniLM 없이 LoRA-RbS(정방향 P_anchor) + BM25 로 미열람 1M 재회수."""
    if mask_mode not in ("ban_all_opened", "ban_kept_and_rejected"):
        raise ValueError("알 수 없는 mask_mode: %s" % (mask_mode,))
    if dense_mode not in ("anchor_only", "anchor_plus_mq"):
        raise ValueError("알 수 없는 dense_mode: %s" % (dense_mode,))

    W = int(passage_budget)
    keep_lim = min(W, int(keep_cap))
    ntok = ctx.ntok

    if mask_mode == "ban_all_opened":
        banned = {int(x) for x in (pool_1 or [])}
    else:
        banned = {int(x) for x in (pool_1 or [])[:4]} | {int(x) for x in (cited_1_pool or [])}
    for prev_pool in (opened_later_pools or []):
        banned |= {int(x) for x in prev_pool}

    valid_new = ctx.cand["1m"][qi].copy()
    if banned:
        valid_new[list(banned)] = False

    q_text = str(ctx.qs[qi]["question"])
    mq_text = str(missing_query or "").strip()
    cos_fn = dense_fn if dense_fn is not None else (lambda qt, ev: _rbs_cos_query(scorer, qt, ev))

    # 1) s_dense: 반드시 정방향 P_anchor (hop1 -> hop(k-1)) 사용! (reversed 절대 금지)
    if len(anchor_idxs) >= 2:
        ev_fwd = [(ctx.paras[p]["title"], ctx.paras[p]["text"]) for p in anchor_idxs]
        ev_last = [(ctx.paras[anchor_idxs[-1]]["title"], ctx.paras[anchor_idxs[-1]]["text"])]
        s_fwd = cos_fn(q_text, ev_fwd)
        s_last = cos_fn(q_text, ev_last)
        s_anchor = np.maximum(s_fwd, s_last)
    elif len(anchor_idxs) == 1:
        ev1 = [(ctx.paras[anchor_idxs[0]]["title"], ctx.paras[anchor_idxs[0]]["text"])]
        s_anchor = cos_fn(q_text, ev1)
    else:
        q0_arr = np.asarray(q0_rbs_row, dtype=np.float64)
        if mq_text:
            s_qmq = cos_fn((q_text + " " + mq_text).strip(), [])
            s_anchor = np.maximum(q0_arr, s_qmq)
        else:
            s_anchor = q0_arr

    if dense_mode == "anchor_plus_mq" and mq_text:
        s_mq_only = cos_fn(mq_text, [])
        s_dense = np.maximum(s_anchor, s_mq_only)
    else:
        s_dense = s_anchor

    # 2) BM25 + z-score 결합
    bm25_q = build_bm25_query_exp3(q_text, mq_text, verified_steps=verified_steps)
    s_bm25 = ctx.bm25.score(bm25_q)
    s_comb = combine_zscore_scores(s_dense, s_bm25, valid_new, float(alpha))

    # 3) P_keep = dedup(P_anchor + pool_1[:k_keep]) <= keep_lim + 잔여 예산 신규 회수
    selected, seen, used = [], set(), 0
    k_int = max(0, int(k_keep))
    keep_cands = list(anchor_idxs or []) + (list(pool_1[:k_int]) if (k_int > 0 and pool_1) else [])
    for pi in keep_cands:
        pi = int(pi)
        if pi in seen:
            continue
        nt = int(ntok[pi])
        if used + nt > keep_lim:
            continue
        seen.add(pi)
        selected.append(pi)
        used += nt

    if used < W - 100 and bool(valid_new.any()):
        order = np.argsort(-np.where(valid_new, s_comb, -np.inf), kind="mergesort")
        stop_hi = int(W * 0.94)
        for p in order:
            p = int(p)
            if not valid_new[p]:
                break
            if p in seen:
                continue
            nt = int(ntok[p])
            if used + nt > W:
                if used >= stop_hi:
                    break
                continue
            seen.add(p)
            selected.append(p)
            used += nt
            if used >= W - 100:
                break

    return selected, int(used), int(keep_lim)


# ------------------------------ 1,500스텝 재개 가능 학습 (GradCache) ------------------------------
def _atomic_torch_save(payload, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train_rbs_1500_resumable(
    qwen: Q2.UnifiedQwenLoRA,
    train_data: dict,
    neg_data: dict,
    sched_data: dict,
    steps: int = TRAIN_STEPS,
    save_steps: tuple = CHECKPOINT_STEPS,
    ckpt_dir: str = EXP3_CKPT_DIR,
    bs: int = 64,
    micro_bs: int = 16,
    lr_lora: float = 2e-4,
    lr_head: float = 5e-4,
    tau: float = 0.05,
    seed: int = E.SEED,
    allow_rerun: bool = False,
    pretok=None,
):
    """Split-Prefix GradCache 1,500스텝 학습 + 경량 5점 저장 + 단일 롤링 latest_train_state.pt 원자적 재개."""
    os.makedirs(ckpt_dir, exist_ok=True)
    state_path = ckpt_dir + "/latest_train_state.pt"
    ckpt_paths = {int(s): "%s/rbs_L%d_s%d.pt" % (ckpt_dir, TARGET_LAYER, int(s)) for s in save_steps if int(s) <= int(steps)}
    if (not allow_rerun) and ckpt_paths and all(os.path.exists(p) for p in ckpt_paths.values()):
        E.log("[train reuse] ckpts_exp3 %s 전수 존재" % sorted(ckpt_paths.keys()), "exp3")
        return {"reused": True, "ckpt_paths": ckpt_paths, "train_seconds": 0.0}

    dev = qwen.device
    lora_start = TARGET_LAYER - 12
    if pretok is not None:
        q_ids, p_ids, pretok_stats = pretok[0], pretok[1], (pretok[2] if len(pretok) > 2 else {})
    else:
        q_ids, p_ids, pretok_stats = Q2._pretokenize_train_16k(qwen.tok, train_data, "rbs")

    lora_params = qwen.attach_lora(TARGET_LAYER, r=16, alpha=32.0, seed=seed)
    qwen.set_lora_enabled(True)
    for p in qwen.model.parameters():
        p.requires_grad_(False)
    for p in lora_params:
        p.requires_grad_(True)

    batch_t_all = sched_data["batch_t_idx"]
    batch_neg_all = sched_data["batch_neg_idx"]
    pos_all = neg_data["pos"]
    chain_all = neg_data["chain"]

    resume_ck = None
    if (not allow_rerun) and os.path.exists(state_path):
        resume_ck = torch.load(state_path, map_location="cpu")
        if int(resume_ck.get("steps_total", -1)) != int(steps):
            resume_ck = None

    if resume_ck is not None:
        qwen.load_lora_state_dict(resume_ck["lora_sd"])
        d_in = int(resume_ck["head_sd"]["mu_q"].shape[0])
        head = Q2.DualHead(
            torch.zeros(d_in), torch.ones(d_in), torch.zeros(d_in), torch.ones(d_in), seed=seed, d_in=d_in,
        ).to(dev)
        head.load_state_dict({k: v.to(dev) for k, v in resume_ck["head_sd"].items()})
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": lr_lora}, {"params": head.parameters(), "lr": lr_head}],
            weight_decay=0.01,
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[lr_lora, lr_head], total_steps=int(steps), pct_start=0.1,
        )
        opt.load_state_dict(resume_ck["opt_sd"])
        sched.load_state_dict(resume_ck["sched_sd"])
        start_step = int(resume_ck["step"])
        losses = list(resume_ck.get("losses", []))
        elapsed_prev = float(resume_ck.get("elapsed_seconds", 0.0))
        if "cpu_rng_state" in resume_ck:
            torch.set_rng_state(resume_ck["cpu_rng_state"])
        if torch.cuda.is_available() and resume_ck.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(resume_ck["cuda_rng_state"])
        if "np_rng_state" in resume_ck:
            np.random.set_state(resume_ck["np_rng_state"])
        E.log("[train resume] step=%d/%d 에서 원자적 재개" % (start_step, steps), "exp3")
    else:
        init_t = batch_t_all[:8, :bs].reshape(-1)[:512]
        init_pos = pos_all[init_t]
        Q512 = qwen.encode_token_lists([q_ids[int(t)] for t in init_t], target_layer=TARGET_LAYER, with_lora=False)
        K512 = qwen.encode_token_lists([p_ids[int(p)] for p in init_pos], target_layer=TARGET_LAYER, with_lora=False)
        mu_q, sd_q = Q2.feat_stats(Q512)
        mu_k, sd_k = Q2.feat_stats(K512)
        del Q512, K512
        _cleanup_vram()

        head = Q2.DualHead(mu_q, sd_q, mu_k, sd_k, seed=seed, d_in=qwen.base.config.hidden_size).to(dev)
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": lr_lora}, {"params": head.parameters(), "lr": lr_head}],
            weight_decay=0.01,
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[lr_lora, lr_head], total_steps=int(steps), pct_start=0.1,
        )
        start_step = 0
        losses = []
        elapsed_prev = 0.0
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    qwen.model.train()
    head.train()
    _reset_vram()
    t0 = time.time()
    save_set = {int(s) for s in save_steps if int(s) <= int(steps)}

    for step in range(start_step, int(steps)):
        b_t = batch_t_all[step, :bs]
        b_neg = batch_neg_all[step, :bs]
        pos_b = pos_all[b_t]
        chain_b = chain_all[b_t]
        cand = np.concatenate([pos_b, b_neg.reshape(-1)])
        uniq_cand, inv_idx = np.unique(cand, return_inverse=True)
        B = len(b_t)
        U = len(uniq_cand)
        step_ids = [q_ids[int(t)] for t in b_t] + [p_ids[int(p)] for p in uniq_cand]

        chunks = Q2._make_micro_chunks(qwen, step_ids, lora_start, micro_bs=micro_bs)
        H_dim = qwen.base.config.hidden_size
        h_all_ng = torch.zeros((B + U, H_dim), dtype=torch.bfloat16, device=dev)
        with torch.no_grad():
            for ch in chunks:
                he = qwen.split_forward_upper(
                    ch["hp"], ch["md"], ch["pi"], ch["pe"], ch["cp"], ch["ei"], lora_start, TARGET_LAYER,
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
        mask = Q2.fn_mask(
            torch.as_tensor(cand, device=dev, dtype=torch.long),
            torch.as_tensor(pos_b, device=dev, dtype=torch.long),
            torch.as_tensor(chain_b, device=dev, dtype=torch.long),
        )
        logits = logits.masked_fill(mask, -1e4)
        loss = F.cross_entropy(logits, torch.arange(B, device=dev))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        g_all = torch.cat([h_q.grad.detach(), h_k_uniq.grad.detach()], dim=0)
        losses.append(float(loss.detach()))
        del h_q, h_k_uniq, qe, ke_uniq, ke, logits, mask, loss, inv_t

        for ch in chunks:
            he = qwen.split_forward_upper(
                ch["hp"], ch["md"], ch["pi"], ch["pe"], ch["cp"], ch["ei"], lora_start, TARGET_LAYER,
            )
            g_micro = g_all[ch["idx"]].to(he.dtype)
            torch.autograd.backward(he, grad_tensors=g_micro)
            del ch["hp"], ch["md"], ch["pi"], ch["pe"], ch["cp"], ch["ei"], he, g_micro
        del chunks, g_all

        torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
        opt.step()
        sched.step()

        step_1 = step + 1
        if step_1 % 25 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if step_1 in save_set:
            head.eval()
            qwen.model.eval()
            qwen.save_adapter_head(
                ckpt_paths[step_1],
                head,
                {
                    "method": "rbs", "target_layer": TARGET_LAYER, "step": step_1, "steps_total": int(steps),
                    "r": 16, "alpha": 32.0, "lr_lora": lr_lora, "lr_head": lr_head, "tau_train": tau,
                    "seed": int(seed), "train_seconds_so_far": elapsed_prev + (time.time() - t0),
                    "last20_loss": float(np.mean(losses[-20:])) if losses else 0.0,
                },
            )
            head.train()
            qwen.model.train()

        if (step_1 in save_set) or (step_1 % 100 == 0) or (step_1 == int(steps)):
            _atomic_torch_save(
                {
                    "step": step_1,
                    "steps_total": int(steps),
                    "lora_sd": qwen.lora_state_dict(),
                    "head_sd": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                    "opt_sd": opt.state_dict(),
                    "sched_sd": sched.state_dict(),
                    "losses": losses,
                    "elapsed_seconds": elapsed_prev + (time.time() - t0),
                    "cpu_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                    "np_rng_state": np.random.get_state(),
                },
                state_path,
            )
            if step_1 % 100 == 0 or step_1 in save_set:
                E.log("[train] step=%d/%d loss=%.4f (%.1fs)" % (
                    step_1, steps, losses[-1], elapsed_prev + (time.time() - t0)), "exp3")

    head.eval()
    qwen.model.eval()
    qwen.set_lora_enabled(False)
    pk_alloc, pk_res = _read_vram()
    del head, opt, sched
    _cleanup_vram()
    return {
        "reused": False,
        "ckpt_paths": ckpt_paths,
        "train_seconds": elapsed_prev + (time.time() - t0),
        "final_loss": losses[-1] if losses else 0.0,
        "mean_last20_loss": float(np.mean(losses[-20:])) if losses else 0.0,
        "peak_allocated_mib": pk_alloc,
        "peak_reserved_mib": pk_res,
        "pretok_stats": pretok_stats,
    }


# ------------------------------ 회수 · QA · 감사 헬퍼 ------------------------------
@torch.no_grad()
def _compute_tf_matrices(ctx, scorer):
    tf_items = []
    for qi, k in ctx.trs:
        q = ctx.qs[qi]
        path = tuple(int(q["chain_pool"][j]) for j in range(k - 1))
        tf_items.append((qi, path))
    tf_parts = []
    for c0 in range(0, len(tf_items), 256):
        tf_parts.append(scorer.logits(tf_items[c0:c0 + 256]).float().cpu())
    S_tf = torch.cat(tf_parts, dim=0) if tf_parts else None
    q0_mat = scorer.q0_cosine(list(range(ctx.nq)))
    S_q0 = torch.from_numpy(np.stack([q0_mat[qi] for qi, _k in ctx.trs], axis=0))
    return S_tf, S_q0, q0_mat


def _eval_wm_hyb1(ctx, scorer, q0_mat, tau, beta_q0, scale="1m", qsel=None, S_tf_cos=None):
    """Hop-1 온도 정합 하이브리드(L_hyb1) 빔 전개 + pack_unified_wm + TF 지표 산출."""
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    _ = ctx.bm25
    q0_hyb_by_qi = {}
    for qi in qsel:
        bm_row = ctx.bm25.score(ctx.qs[qi]["question"])
        q0_hyb_by_qi[int(qi)] = compute_hop1_hybrid_logits(
            q0_mat[int(qi)], bm_row, ctx.cand[scale][int(qi)], tau=tau, beta_q0=beta_q0,
        )

    scorer.q_cache.clear()
    t0 = time.time()
    chains_k4 = beam_search_fixed_k4_hyb1(ctx, scorer, scale, q0_hyb_by_qi, B=4, K_hops=4, qsel=qsel)
    k4_sec = time.time() - t0
    wm = M2.eval_fixed_k4_wm(ctx, chains_k4, q0_hyb_by_qi, scale=scale, budgets=(WM_BUDGET, WM_BUDGET_AUX), qsel=qsel)

    tf_res = None
    if S_tf_cos is not None:
        S_tf_scaled = S_tf_cos.clone() / float(tau)
        for t_idx, (qi, k) in enumerate(ctx.trs):
            if int(k) == 1 and int(qi) in q0_hyb_by_qi:
                S_tf_scaled[t_idx] = torch.from_numpy(q0_hyb_by_qi[int(qi)].astype(np.float32))
        S_q0_hyb = torch.from_numpy(
            np.stack([q0_hyb_by_qi[int(qi)].astype(np.float32) for qi, _k in ctx.trs], axis=0)
        )
        tf_res = M2.eval_tf_metrics(ctx, S_tf_scaled, scale=scale, S_q0=S_q0_hyb if scale == "1m" else None)

    return {
        "fixed_k4_seconds": float(k4_sec),
        "fixed_k4_wm": wm,
        "chains_k4": chains_k4,
        "q0_hyb_by_qi": q0_hyb_by_qi,
        "tf": tf_res,
    }


def _run_c0_single4b(qwen: Q2.UnifiedQwenLoRA, ctx_h, qsel, wm2k, cond_name, ret_sec_per_q, mem_map, raw_path, allow_rerun=False):
    expected_qids = [ctx_h.qs[qi]["qid"] for qi in qsel]
    cached = None if allow_rerun else _load_jsonl_if_complete(raw_path, expected_qids)
    if cached is not None:
        return cached, M2.score_and_aggregate(cached, mem_map=mem_map, extra={"cond": cond_name, "reused": True})

    prompts, prefill_list, blocks_meta = [], [], []
    for qi in qsel:
        pool, pas_tok = wm2k[qi]
        blocks, pid2pool = M2.blocks_from_pool(ctx_h.paras, pool)
        pr, pf = M2.build_final_prompt(ctx_h.qs[qi]["question"], blocks)
        prompts.append(pr)
        prefill_list.append(pf)
        blocks_meta.append((pool, pid2pool, int(pas_tok)))

    _reset_vram()
    outs, ptoks, secs = qwen.generate(
        prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=8, max_tokens_batch=12000, chunk_size=64, use_lora=False,
    )
    pk_a, pk_r = _read_vram()
    recs = []
    for k, qi in enumerate(qsel):
        pf = prefill_list[k]
        pool, pid2pool, pas_tok = blocks_meta[k]
        ans_l, ok_l = M2.extract_lenient_a(pf, outs[k])
        ans_s, cites, _, ok_s = M2.parse_final_output(pf, outs[k])
        rec = M2.score_qa_record(
            ctx_h.qs[qi], ans_l, ans_s, cites, pid2pool, pool,
            bool(ok_s or ok_l), int(ptoks[k]), float(secs[k]),
            WM_BUDGET, pas_tok, float(ret_sec_per_q), cond_name,
        )
        recs.append(rec)
    E.write_jsonl(recs, raw_path)
    return recs, M2.score_and_aggregate(recs, mem_map=mem_map, peak_alloc_mib=pk_a, peak_res_mib=pk_r, extra={"cond": cond_name})


def _run_stage_a_audit_exp3(qwen: Q2.UnifiedQwenLoRA, ctx_h, qsel, c0_by_qid, wm2k, raw_path, allow_rerun=False):
    expected_qids = [ctx_h.qs[qi]["qid"] for qi in qsel]
    cached = None if allow_rerun else _load_jsonl_if_complete(raw_path, expected_qids)
    if cached is not None:
        return cached, {int(r["qi"]): r for r in cached}

    prompts, pfs, a_p2ps, c_pidxs_list = [], [], [], []
    for qi in qsel:
        q = ctx_h.qs[qi]
        c0_r = c0_by_qid[q["qid"]]
        pool, _ = wm2k[qi]
        _, pid2pool = M2.blocks_from_pool(ctx_h.paras, pool)
        cb, a_p2p, c_pidxs = PM.build_audit_cited_blocks(
            ctx_h.paras, pool, c0_r.get("citations", []),
            max_cited_tokens=MAX_CITED_TOKENS, pid2pool_p1=pid2pool,
        )
        pr, pf = PM.build_audit_prompt(q["question"], cb, c0_r["answer_pred"])
        prompts.append(pr)
        pfs.append(pf)
        a_p2ps.append(a_p2p)
        c_pidxs_list.append(c_pidxs)

    outs, ptoks, secs = qwen.generate(
        prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=8, max_tokens_batch=12000, chunk_size=64, use_lora=False,
    )
    recs = []
    for k, qi in enumerate(qsel):
        q = ctx_h.qs[qi]
        ans1 = str(c0_by_qid[q["qid"]]["answer_pred"])
        aud = PM.parse_audit_output(pfs[k], outs[k], a_p2ps[k], ans1, c_pidxs_list[k], q["question"])
        trig = PM.is_trigger_needed(aud, ans1)
        recs.append({
            "qid": q["qid"], "qi": int(qi), "hop": int(q["hop"]),
            "cited_pool_idxs": c_pidxs_list[k], "audit_prompt_tokens": int(ptoks[k]),
            "audit_seconds": float(secs[k]), "triggered": bool(trig), **aud,
        })
    E.write_jsonl(recs, raw_path)
    return recs, {int(r["qi"]): r for r in recs}


def _run_single4b_multiround(ctx_h, qsel, wm2k, c0_by_qid, aud1_by_qi, q0_mat, scorer, qwen, tok,
                             r_max, use_m2, mask_mode, dense_mode, cond_name, ret_sec_per_q, raw_path,
                             allow_rerun=False):
    expected_qids = [ctx_h.qs[qi]["qid"] for qi in qsel]
    cached = None if allow_rerun else _load_jsonl_if_complete(raw_path, expected_qids)
    if cached is not None:
        return {"recs": cached, "peak_alloc_mib": None, "peak_res_mib": None, "n_audit_calls": 0, "reused": True}

    _ = ctx_h.bm25
    # 정방향 P_anchor 재회수를 배치/단일 모두 지원하되, 라운드 내 캐싱으로 속도 및 결정론 확보
    dense_cache = {}

    def _cos_cached(qt, ev):
        key = (str(qt), tuple(ev))
        if key not in dense_cache:
            dense_cache[key] = _rbs_cos_query(scorer, qt, ev)
        return dense_cache[key]

    # P4.run_p4_loop 의 re_retrieve 대신 Single-4B 정방향 재회수를 호출하는 래퍼 루프
    states = {}
    for qi in qsel:
        q = ctx_h.qs[qi]
        c0_r = c0_by_qid[q["qid"]]
        pool_1, pas_tok_1 = wm2k[qi]
        _, pid2pool_1 = M2.blocks_from_pool(ctx_h.paras, pool_1)
        aud1 = aud1_by_qi[qi]
        a1 = str(c0_r["answer_pred"]).strip()
        a1_s = str(c0_r.get("answer_strict", a1)).strip()
        cites_1 = list(c0_r.get("citations", []))
        cited_1_pool = [pid2pool_1[c] for c in cites_1 if c in pid2pool_1]
        p1_ptok = int(c0_r.get("active_prompt_tokens", c0_r.get("final_prompt_tokens", 0)))
        aud1_ptok = int(aud1["audit_prompt_tokens"])
        trig = bool(aud1["triggered"])

        anchor_1 = []
        if trig:
            raw_v = list(aud1.get("verified_pool_idxs", [])) if aud1.get("json_ok", False) else list(aud1["cited_pool_idxs"])[:2]
            seen_a, used_a = set(), 0
            for pi in raw_v:
                pi = int(pi)
                if pi in seen_a or used_a + int(ctx_h.ntok[pi]) > MAX_ANCHOR_TOKENS:
                    continue
                seen_a.add(pi)
                anchor_1.append(pi)
                used_a += int(ctx_h.ntok[pi])

        states[qi] = {
            "pool_1": list(pool_1), "cited_1_pool": cited_1_pool,
            "opened_pools": [list(pool_1)], "opened_later_pools": [], "last_pool": list(pool_1),
            "triggered": trig, "active": trig, "stopped_at_round": 1,
            "closed_best": bool(aud1["chain_closed"]) if not trig else False,
            "anchor": anchor_1, "state_aud": aud1, "mq_next": str(aud1.get("missing_query", "")),
            "best": {
                "round": 1, "ans": a1, "ans_strict": a1_s, "cites": cites_1,
                "pool": list(pool_1), "pid2pool": pid2pool_1, "pas_tok": int(pas_tok_1),
                "json_ok": bool(c0_r.get("json_ok", True)),
                "vcount": len(aud1.get("verified_pool_idxs", [])), "closed": bool(aud1["chain_closed"]),
            },
            "peak_ptok": max(p1_ptok, aud1_ptok), "cum_ptok": p1_ptok + aud1_ptok,
            "cum_flops": p1_ptok ** 2 + aud1_ptok ** 2,
            "ret_sec_tot": float(c0_r.get("retrieval_seconds", ret_sec_per_q)),
            "aud_sec_tot": float(aud1["audit_seconds"]),
            "reader1_sec": float(c0_r.get("reader_seconds", 0.0)), "later_reader_sec": 0.0,
            "note_toks_by_r": {"1": 0}, "pas_toks_by_r": {"1": int(pas_tok_1)},
        }

    pk_a, pk_r, n_aud = 0.0, 0.0, 0
    for r in range(2, int(r_max) + 1):
        active_qis = [qi for qi in qsel if states[qi]["active"]]
        if not active_qis:
            break

        prompts, prefill_list, round_meta = [], [], {}
        for qi in active_qis:
            st = states[qi]
            saud = st["state_aud"]
            t_rr = time.time()
            if use_m2:
                p_bud, k_cap, _ = P4.estimate_m2_passage_budget(
                    tok, saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                    saud.get("missing_link", ""), st["mq_next"], st["anchor"],
                )
            else:
                p_bud, k_cap = WM_BUDGET, min(1100, WM_BUDGET - 850)

            pool_r, pas_tok_r, _ = re_retrieve_single4b(
                ctx_h, scorer, qi, st["pool_1"], st["cited_1_pool"], st["opened_later_pools"],
                st["anchor"], st["mq_next"], q0_mat[qi],
                mask_mode=mask_mode, dense_mode=dense_mode,
                passage_budget=p_bud, keep_cap=k_cap, alpha=ALPHA_RERET, k_keep=K_KEEP_RERET,
                verified_steps=saud.get("verified_steps"), dense_fn=_cos_cached,
            )
            rr_sec = time.time() - t_rr
            blocks_r, pid2pool_r = M2.blocks_from_pool(ctx_h.paras, pool_r)
            if use_m2:
                pr_r, pf_r, _, note_tok_r, _ = P4.remap_and_format_m2_note(
                    tok, ctx_h.qs[qi]["question"], blocks_r,
                    saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                    saud.get("missing_link", ""), st["mq_next"], pool_r, pas_tok_r,
                )
            else:
                pr_r, pf_r = P4.build_p4_reduced_prompt(ctx_h.qs[qi]["question"], blocks_r, None, use_m2=False)
                note_tok_r = 0
            prompts.append(pr_r)
            prefill_list.append(pf_r)
            round_meta[qi] = {
                "pool": pool_r, "pid2pool": pid2pool_r, "pas_tok": pas_tok_r,
                "rr_sec": rr_sec, "note_tok": note_tok_r,
            }

        outs, ptoks, secs = qwen.generate(
            prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=8, max_tokens_batch=12000, chunk_size=64, use_lora=False,
        )
        a1, r1 = _read_vram()
        pk_a, pk_r = max(pk_a, a1), max(pk_r, r1)

        reader_by_qi, aud_prompts, aud_pfs, aud_a2p, aud_cp, aud_qis, aud_flags = {}, [], [], [], [], [], {}
        for k, qi in enumerate(active_qis):
            st, rm = states[qi], round_meta[qi]
            pf = prefill_list[k]
            ans_l, ok_l = M2.extract_lenient_a(pf, outs[k])
            ans_s, cites, _, ok_s = M2.parse_final_output(pf, outs[k])
            go = {"ans": ans_l, "ans_strict": ans_s, "cites": list(cites), "json_ok": bool(ok_s or ok_l),
                  "ptok": int(ptoks[k]), "sec": float(secs[k])}
            reader_by_qi[qi] = go

            st["opened_pools"].append(list(rm["pool"]))
            st["opened_later_pools"].append(list(rm["pool"]))
            st["last_pool"] = list(rm["pool"])
            st["ret_sec_tot"] += float(rm["rr_sec"])
            st["later_reader_sec"] += float(go["sec"])
            st["peak_ptok"] = max(st["peak_ptok"], go["ptok"])
            st["cum_ptok"] += go["ptok"]
            st["cum_flops"] += go["ptok"] ** 2
            st["note_toks_by_r"][str(r)] = int(rm["note_tok"])
            st["pas_toks_by_r"][str(r)] = int(rm["pas_tok"])

            b_bad = P4._is_bad_ans(st["best"]["ans"])
            a_bad = P4._is_bad_ans(ans_l)
            same_a = (not b_bad) and (not a_bad) and (normalize_answer(ans_l) == normalize_answer(st["best"]["ans"]))
            need_prom = (not b_bad) and (not a_bad) and (not same_a)
            aud_flags[qi] = (need_prom, b_bad, a_bad)
            if (r < int(r_max)) or need_prom:
                cb, a_p2p, c_pidxs = PM.build_audit_cited_blocks(
                    ctx_h.paras, rm["pool"], cites, max_cited_tokens=MAX_CITED_TOKENS,
                    pid2pool_p1=rm["pid2pool"], extra_prefix_pool_idxs=st["anchor"],
                )
                apr, apf = PM.build_audit_prompt(ctx_h.qs[qi]["question"], cb, ans_l)
                aud_prompts.append(apr)
                aud_pfs.append(apf)
                aud_a2p.append(a_p2p)
                aud_cp.append(c_pidxs)
                aud_qis.append(qi)

        aud_by_qi_r = {}
        if aud_prompts:
            a_outs, a_ptoks, a_secs = qwen.generate(
                aud_prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=8, max_tokens_batch=12000, chunk_size=64, use_lora=False,
            )
            n_aud += len(aud_prompts)
            a2, r2 = _read_vram()
            pk_a, pk_r = max(pk_a, a2), max(pk_r, r2)
            for k, qi in enumerate(aud_qis):
                aud = PM.parse_audit_output(
                    aud_pfs[k], a_outs[k], aud_a2p[k], reader_by_qi[qi]["ans"], aud_cp[k], ctx_h.qs[qi]["question"],
                )
                aud["cited_pool_idxs"] = aud_cp[k]
                aud["audit_prompt_tokens"] = int(a_ptoks[k])
                aud["audit_seconds"] = float(a_secs[k])
                aud_by_qi_r[qi] = aud

        for qi in active_qis:
            st, rm, go = states[qi], round_meta[qi], reader_by_qi[qi]
            need_prom, b_bad, a_bad = aud_flags[qi]
            aud_r = aud_by_qi_r.get(qi)
            if aud_r is not None:
                apt = int(aud_r["audit_prompt_tokens"])
                st["aud_sec_tot"] += float(aud_r["audit_seconds"])
                st["peak_ptok"] = max(st["peak_ptok"], apt)
                st["cum_ptok"] += apt
                st["cum_flops"] += apt ** 2

            promote = False
            if b_bad and (not a_bad):
                promote = True
            elif need_prom and aud_r is not None:
                promote = bool(aud_r["chain_closed"]) or (len(aud_r.get("verified_pool_idxs", [])) > st["best"]["vcount"])

            if promote:
                st["best"] = {
                    "round": r, "ans": go["ans"], "ans_strict": go["ans_strict"], "cites": list(go["cites"]),
                    "pool": list(rm["pool"]), "pid2pool": rm["pid2pool"], "pas_tok": int(rm["pas_tok"]),
                    "json_ok": bool(go["json_ok"]),
                    "vcount": len(aud_r.get("verified_pool_idxs", [])) if aud_r is not None else st["best"]["vcount"],
                    "closed": bool(aud_r["chain_closed"]) if aud_r is not None else False,
                }
            if aud_r is not None and bool(aud_r["chain_closed"]):
                st["closed_best"] = True
                st["active"] = False
                st["stopped_at_round"] = r
            elif r == int(r_max):
                st["active"] = False
                st["stopped_at_round"] = r
            elif aud_r is not None:
                new_anc, upd = P4.select_non_shrinking_anchor(
                    aud_r, aud_r["cited_pool_idxs"], st["anchor"], ctx_h.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
                )
                st["anchor"] = new_anc
                if upd:
                    st["state_aud"] = aud_r
                    st["mq_next"] = str(aud_r.get("missing_query", st["mq_next"]))
                elif bool(aud_r.get("json_ok", False)) and str(aud_r.get("missing_query", "")).strip():
                    st["mq_next"] = str(aud_r["missing_query"]).strip()

    recs = [
        P4._score_p4_record(
            ctx_h.qs[qi], states[qi]["best"], states[qi]["opened_pools"], cond_name, r_max, use_m2,
            mask_mode, dense_mode, states[qi]["triggered"], states[qi]["stopped_at_round"],
            states[qi]["closed_best"], states[qi]["last_pool"], states[qi]["peak_ptok"], states[qi]["cum_ptok"],
            states[qi]["cum_flops"], states[qi]["ret_sec_tot"], states[qi]["aud_sec_tot"],
            states[qi]["later_reader_sec"], states[qi]["reader1_sec"],
            states[qi]["note_toks_by_r"], states[qi]["pas_toks_by_r"],
        )
        for qi in qsel
    ]
    E.write_jsonl(recs, raw_path)
    return {"recs": recs, "peak_alloc_mib": pk_a, "peak_res_mib": pk_r, "n_audit_calls": n_aud, "reused": False}


# ------------------------------ Stage: train_tune (1,500 학습 + probe_dev 2단계 잠금) ------------------------------
def stage_train_tune(args):
    assert_zero_minilm_in_module()
    lock_path = E.TUNE_DIR + "/locked_exp3_config.json"
    if (not args.allow_rerun) and os.path.exists(lock_path):
        lk = E.jload(lock_path)
        E.log("[train_tune reuse] locked_exp3_config.json 존재: step=%d tau=%.2f beta_q0=%.2f" % (
            lk["best_step"], lk["best_tau"], lk["best_beta_q0"]), "exp3")
        return lk

    t0 = time.time()
    E.log("=== Stage: train_tune (1,500스텝 학습 + probe_dev 2단계 순수 회수 잠금) ===", "exp3")
    train_data = D2.load_train_16k()
    neg_data = D2.load_negatives_16k()
    sched_data = D2.load_schedule_16k()
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    qsel = list(range(len(ctx_p.qs)))

    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    try:
        tr_res = train_rbs_1500_resumable(
            qwen, train_data, neg_data, sched_data, steps=TRAIN_STEPS,
            save_steps=CHECKPOINT_STEPS, ckpt_dir=EXP3_CKPT_DIR, allow_rerun=args.allow_rerun,
        )

        # 1단계: (step, tau_eval) 수렴 궤적 평가 (독해 0회)
        step_tau_entries = []
        ref_step300 = None
        for st_step in CHECKPOINT_STEPS:
            ckpt_p = "%s/rbs_L%d_s%d.pt" % (EXP3_CKPT_DIR, TARGET_LAYER, st_step)
            taus = (0.05,) if st_step == 300 else TUNE_TAUS
            pending = []
            for tau_ev in taus:
                tag = "exp3_rbs_s%d_tau%.2f" % (st_step, tau_ev)
                ep = E.TUNE_DIR + "/" + tag + ".json"
                if (not args.allow_rerun) and os.path.exists(ep):
                    ent = E.jload(ep)
                    if st_step == 300:
                        ref_step300 = ent
                    else:
                        step_tau_entries.append(ent)
                    continue
                pending.append((tau_ev, tag, ep))

            if pending:
                head, _ = qwen.load_adapter_head(ckpt_p)
                t_idx = time.time()
                scorer = Q2.QwenLoRAScorer("rbs", qwen, head, Demb=None, tau=0.05, target_layer=TARGET_LAYER, ctx=ctx_p)
                Demb = scorer.encode_corpus(ctx_p.paras, max_bs=32)
                idx_sec = time.time() - t_idx
                S_tf_tau1, S_q0, _q0_mat = _compute_tf_matrices(ctx_p, scorer)
                S_tf_cos = S_tf_tau1 * 0.05

                for tau_ev, tag, ep in pending:
                    scorer.tau = float(tau_ev)
                    scorer.reset_run_stats()
                    ret = M2.eval_retrieval_metrics(
                        ctx_p, scorer, scales=("1m",), S_tf=(S_tf_cos / float(tau_ev)), S_q0=S_q0,
                        run_oracle_h=True, budgets=(WM_BUDGET, WM_BUDGET_AUX), qsel=qsel, B=4, K_hops=4,
                    )
                    sc1m = ret["scales"]["1m"]
                    w2 = sc1m["fixed_k4_wm"]["budgets"]["W2048"]
                    tf = sc1m["tf"]
                    ent = {
                        "tag": tag, "step": int(st_step), "tau_eval": float(tau_ev), "ckpt": ckpt_p,
                        "lr_schedule_phase": "un_annealed_OneCycleLR_peak" if st_step == 300 else "OneCycleLR_annealing",
                        "awm_comp_34h": float(w2["3+4hop"]["awm_comp"]),
                        "awm_comp_all": float(w2["all"]["awm_comp"]),
                        "awm_rec_all": float(w2["all"]["awm_rec"]),
                        "tf_strict_r5": float(tf["all"]["strict"]["R@5"]),
                        "tf_k1_r5": float(tf.get("k1", {}).get("strict", {}).get("R@5", 0.0)),
                        "tf_k2_r5": float(tf.get("k2", {}).get("strict", {}).get("R@5", 0.0)),
                        "tf_k3_r5": float(tf.get("k3", {}).get("strict", {}).get("R@5", 0.0)),
                        "tf_k4_r5": float(tf.get("k4", {}).get("strict", {}).get("R@5", 0.0)),
                        "corpus_index_seconds": float(idx_sec),
                    }
                    E.jdump(ent, ep)
                    if st_step == 300:
                        ref_step300 = ent
                    else:
                        step_tau_entries.append(ent)
                    E.log("[tune1] %s 3+4h=%.2f%% rec=%.2f%% TF-R5=%.2f%% k1=%.2f%%" % (
                        tag, ent["awm_comp_34h"], ent["awm_rec_all"], ent["tf_strict_r5"], ent["tf_k1_r5"]), "exp3")
                del scorer, Demb, head, S_tf_tau1, S_tf_cos, S_q0
                _cleanup_vram()

        best_st = max(
            step_tau_entries,
            key=lambda x: (x["awm_comp_34h"], x["awm_rec_all"], x["tf_strict_r5"]),
        )
        best_step, best_tau = int(best_st["step"]), float(best_st["tau_eval"])

        # 2단계: (best_step, best_tau) 고정 하에서 beta_q0 in {0.0, 0.3, 0.5} 탐색
        ckpt_best = "%s/rbs_L%d_s%d.pt" % (EXP3_CKPT_DIR, TARGET_LAYER, best_step)
        head, _ = qwen.load_adapter_head(ckpt_best)
        scorer = Q2.QwenLoRAScorer("rbs", qwen, head, Demb=None, tau=best_tau, target_layer=TARGET_LAYER, ctx=ctx_p)
        scorer.encode_corpus(ctx_p.paras, max_bs=32)
        S_tf_tau1, _, q0_mat = _compute_tf_matrices(ctx_p, scorer)
        S_tf_cos = S_tf_tau1 * float(best_tau)

        beta_entries = []
        for beta in TUNE_BETAS:
            res_hyb = _eval_wm_hyb1(ctx_p, scorer, q0_mat, best_tau, beta, scale="1m", qsel=qsel, S_tf_cos=S_tf_cos)
            w2 = res_hyb["fixed_k4_wm"]["budgets"]["W2048"]
            tf = res_hyb["tf"]
            be = {
                "beta_q0": float(beta),
                "awm_comp_34h": float(w2["3+4hop"]["awm_comp"]),
                "awm_comp_all": float(w2["all"]["awm_comp"]),
                "awm_rec_all": float(w2["all"]["awm_rec"]),
                "tf_strict_r5": float(tf["all"]["strict"]["R@5"]),
                "tf_k1_r5": float(tf.get("k1", {}).get("strict", {}).get("R@5", 0.0)),
            }
            beta_entries.append(be)
            E.log("[tune2] beta_q0=%.1f 3+4h=%.2f%% rec=%.2f%% TF-R5=%.2f%% k1=%.2f%%" % (
                beta, be["awm_comp_34h"], be["awm_rec_all"], be["tf_strict_r5"], be["tf_k1_r5"]), "exp3")

        best_beta_ent = max(
            beta_entries,
            key=lambda x: (x["awm_comp_34h"], x["awm_rec_all"], x["tf_strict_r5"]),
        )
        del scorer, head, S_tf_tau1, S_tf_cos
        _cleanup_vram()
    finally:
        qwen.close()
        _cleanup_vram()

    locked = {
        "spec": "SPRINT3_P4_SPEC.ko.md §1.3 & §2.7",
        "seed": E.SEED,
        "best_step": int(best_step),
        "best_tau": float(best_tau),
        "best_beta_q0": float(best_beta_ent["beta_q0"]),
        "ckpt_path": "%s/rbs_L%d_s%d.pt" % (EXP3_CKPT_DIR, TARGET_LAYER, best_step),
        "ref_step300_tau05": ref_step300,
        "step_tau_grid": step_tau_entries,
        "beta_grid": beta_entries,
        "train_summary": {k: v for k, v in tr_res.items() if k != "ckpt_paths"},
        "wall_seconds": time.time() - t0,
    }
    E.jdump(locked, lock_path)
    E.log("=== train_tune 완료: step=%d tau=%.2f beta_q0=%.1f ===" % (
        best_step, best_tau, locked["best_beta_q0"]), "exp3")
    return locked


# ------------------------------ Stage: final (holdout_eval n=600) ------------------------------
def stage_final(args):
    assert_zero_minilm_in_module()
    done_path = E.FINAL_DIR + "/exp3_done.json"
    out_path = E.FINAL_DIR + "/exp3_single4b_summary.json"
    if (not args.allow_rerun) and os.path.exists(done_path) and os.path.exists(out_path):
        E.log("[final reuse] exp3_single4b_summary.json 존재", "exp3")
        return E.jload(out_path)

    lk3 = E.jload(E.TUNE_DIR + "/locked_exp3_config.json")
    p4_lock_path = E.TUNE_DIR + "/locked_p4_config.json"
    assert os.path.exists(p4_lock_path), "Exp 2 의 tune/locked_p4_config.json 이 선행되어야 합니다"
    lk4 = E.jload(p4_lock_path)

    best_step = int(lk3["best_step"])
    best_tau = float(lk3["best_tau"])
    best_beta = float(lk3["best_beta_q0"])
    best_mask_p4 = str(lk4["best_mask_mode"])
    best_dense_p4 = str(lk4["best_dense_mode"])

    t0 = time.time()
    E.log("=== Stage: final Exp 3 (step=%d tau=%.2f beta_q0=%.1f P4_cfg=%s/%s) ===" % (
        best_step, best_tau, best_beta, best_mask_p4, best_dense_p4), "exp3")

    ctx_h = D2.load_eval_ctx("hold", allow_holdout=True)
    q600 = ctx_h.qs
    all_idx = list(range(len(q600)))
    expected_qids = [q["qid"] for q in q600]
    mem_map = M2.load_s2_non_memorized_map()
    tok = E.get_tokenizer()
    _ = ctx_h.bm25

    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    try:
        head, _ = qwen.load_adapter_head(str(lk3["ckpt_path"]))
        _, max_diff_init = verify_lora_off_integrity(qwen)
        E.log("[final] LoRA ON/OFF 무결성 단언 통과 (max_abs_diff=%.1f)" % max_diff_init, "exp3")

        t_enc = time.time()
        scorer = Q2.QwenLoRAScorer("rbs", qwen, head, Demb=None, tau=best_tau, target_layer=TARGET_LAYER, ctx=ctx_h)
        scorer.encode_corpus(ctx_h.paras, max_bs=32)
        corpus_idx_sec = time.time() - t_enc
        S_tf_tau1, _, q0_mat = _compute_tf_matrices(ctx_h, scorer)
        S_tf_cos = S_tf_tau1 * best_tau

        # 1) 순수 C0_RBS1500 회수 (32K, 256K, 1M) & W=2048 독해
        ret_pure_1m = _eval_wm_hyb1(ctx_h, scorer, q0_mat, best_tau, 0.0, scale="1m", qsel=all_idx, S_tf_cos=S_tf_cos)
        ret_pure_aux = M2.eval_retrieval_metrics(
            ctx_h, scorer, scales=("256k", "32k"), S_tf=S_tf_tau1, S_q0=torch.from_numpy(
                np.stack([q0_mat[qi] for qi, _ in ctx_h.trs], axis=0)
            ), run_oracle_h=True, budgets=(WM_BUDGET, WM_BUDGET_AUX), qsel=all_idx, B=4, K_hops=4,
        )
        wm2k_pure = ret_pure_1m["fixed_k4_wm"]["packed_pools"]["W2048"]
        ret_sec_pure = float(ret_pure_1m["fixed_k4_seconds"]) / len(all_idx)
        E.jdump({
            "step": best_step, "tau": best_tau,
            "1m_fixed_k4_wm": ret_pure_1m["fixed_k4_wm"]["budgets"],
            "1m_tf": ret_pure_1m["tf"],
            "32k_fixed_k4_wm": ret_pure_aux["scales"]["32k"]["fixed_k4_wm"]["budgets"],
            "256k_fixed_k4_wm": ret_pure_aux["scales"]["256k"]["fixed_k4_wm"]["budgets"],
            "wm2k": {str(qi): [list(map(int, wm2k_pure[qi][0])), int(wm2k_pure[qi][1])] for qi in all_idx},
        }, E.RAW_DIR + "/ret_hold_exp3_rbs1500.json")

        c0_pure_recs, c0_pure_summ = _run_c0_single4b(
            qwen, ctx_h, all_idx, wm2k_pure, "c0_rbs1500", ret_sec_pure, mem_map,
            E.RAW_DIR + "/qa_exp3_c0_rbs1500_n600.jsonl", allow_rerun=args.allow_rerun,
        )

        # 2) Hop-1 하이브리드 C0_RBS1500_HYB (best_beta)
        ret_hyb_1m = _eval_wm_hyb1(ctx_h, scorer, q0_mat, best_tau, best_beta, scale="1m", qsel=all_idx, S_tf_cos=S_tf_cos)
        wm2k_hyb = ret_hyb_1m["fixed_k4_wm"]["packed_pools"]["W2048"]
        if best_beta == 0.0:
            assert all(wm2k_hyb[qi] == wm2k_pure[qi] for qi in all_idx), "beta_q0=0.0 비트 일치 실패"
        ret_sec_hyb = float(ret_hyb_1m["fixed_k4_seconds"]) / len(all_idx)
        E.jdump({
            "step": best_step, "tau": best_tau, "beta_q0": best_beta,
            "1m_fixed_k4_wm": ret_hyb_1m["fixed_k4_wm"]["budgets"],
            "1m_tf": ret_hyb_1m["tf"],
            "wm2k": {str(qi): [list(map(int, wm2k_hyb[qi][0])), int(wm2k_hyb[qi][1])] for qi in all_idx},
        }, E.RAW_DIR + "/ret_hold_exp3_hyb.json")

        c0_hyb_recs, c0_hyb_summ = _run_c0_single4b(
            qwen, ctx_h, all_idx, wm2k_hyb, "c0_rbs1500_hyb", ret_sec_hyb, mem_map,
            E.RAW_DIR + "/qa_exp3_c0_hyb_n600.jsonl", allow_rerun=args.allow_rerun,
        )
        c0_hyb_by_qid = {r["qid"]: r for r in c0_hyb_recs}

        # 3) 공유 Stage-A 감사 (LoRA OFF)
        _, aud1_by_qi = _run_stage_a_audit_exp3(
            qwen, ctx_h, all_idx, c0_hyb_by_qid, wm2k_hyb,
            E.RAW_DIR + "/audit_exp3_hyb_p1_n600.jsonl", allow_rerun=args.allow_rerun,
        )

        # 4) P3_SINGLE4B (R_max=2, -M2, P3 잠금 승계)
        res_p3s = _run_single4b_multiround(
            ctx_h, all_idx, wm2k_hyb, c0_hyb_by_qid, aud1_by_qi, q0_mat, scorer, qwen, tok,
            r_max=2, use_m2=False, mask_mode="ban_all_opened", dense_mode="anchor_only",
            cond_name="p3_single4b", ret_sec_per_q=ret_sec_hyb,
            raw_path=E.RAW_DIR + "/qa_exp3_p3_single4b_n600.jsonl", allow_rerun=args.allow_rerun,
        )
        p3s_summ = P4._aggregate_p4_cond(
            res_p3s["recs"], mem_map, "p3_single4b", 2, False, "ban_all_opened", "anchor_only",
            peak_alloc=res_p3s["peak_alloc_mib"], peak_res=res_p3s["peak_res_mib"],
            extra={"n_audit_calls": res_p3s["n_audit_calls"]},
        )

        # 5) P4_SINGLE4B (R_max=4, +M2, Exp 2 locked_p4_config 승계)
        res_p4s = _run_single4b_multiround(
            ctx_h, all_idx, wm2k_hyb, c0_hyb_by_qid, aud1_by_qi, q0_mat, scorer, qwen, tok,
            r_max=R_MAX, use_m2=True, mask_mode=best_mask_p4, dense_mode=best_dense_p4,
            cond_name="p4_single4b", ret_sec_per_q=ret_sec_hyb,
            raw_path=E.RAW_DIR + "/qa_exp3_p4_single4b_n600.jsonl", allow_rerun=args.allow_rerun,
        )
        p4s_summ = P4._aggregate_p4_cond(
            res_p4s["recs"], mem_map, "p4_single4b", R_MAX, True, best_mask_p4, best_dense_p4,
            peak_alloc=res_p4s["peak_alloc_mib"], peak_res=res_p4s["peak_res_mib"],
            extra={"n_audit_calls": res_p4s["n_audit_calls"]},
        )

        _, max_diff_end = verify_lora_off_integrity(qwen)
    finally:
        qwen.close()
        _cleanup_vram()

    # 외부 기준선 적재 (읽기 전용)
    refs = {
        "P2_RBS300": _load_jsonl_if_complete(P2_RAW_DIR + "/qa_lora_rbs_w2048_n600.jsonl", expected_qids),
        "S2_32K": _load_jsonl_if_complete(S2_RAW_DIR + "/full_32k_nested_32k.jsonl", expected_qids),
        "MiniLM_C0": _load_jsonl_if_complete(P2_RAW_DIR + "/qa_minilm_16k_w2048_n600.jsonl", expected_qids),
        "MiniLM_P3": _load_jsonl_if_complete(P3_RAW_DIR + "/qa_p3_reret_w2048_n600.jsonl", expected_qids),
        "Exp2_P4": _load_jsonl_if_complete(E.RAW_DIR + "/qa_p4_r4_m2_n600.jsonl", expected_qids),
        "Exp1_C3": _load_jsonl_if_complete(E.RAW_DIR + "/qa_c3_w32000_n600.jsonl", expected_qids),
    }

    cond_map = {
        "C0_RBS1500": c0_pure_recs,
        "C0_RBS1500_HYB": c0_hyb_recs,
        "P3_SINGLE4B": res_p3s["recs"],
        "P4_SINGLE4B": res_p4s["recs"],
    }
    nm_set = {qid for qid, em in mem_map.items() if em < 1.0} if mem_map else set()
    slices = {
        "overall": q600,
        "non_memorized": [q for q in q600 if q["qid"] in nm_set] if nm_set else [],
        "3+4h": [q for q in q600 if int(q["hop"]) in (3, 4)],
        "non_memorized_3+4h": [q for q in q600 if int(q["hop"]) in (3, 4) and q["qid"] in nm_set] if nm_set else [],
        "4h_C16205": [q for q in q600 if int(q["hop"]) == 4 and q["comp"] == "C16205"],
        "4h_non_C16205": [q for q in q600 if int(q["hop"]) == 4 and q["comp"] != "C16205"],
    }

    boot = {}
    compare_pairs = [
        ("C0_RBS1500_vs_P2_RBS300", c0_pure_recs, refs["P2_RBS300"]),
        ("C0_HYB_vs_C0_RBS1500", c0_hyb_recs, c0_pure_recs),
        ("P3_SINGLE4B_vs_C0_HYB", res_p3s["recs"], c0_hyb_recs),
        ("P4_SINGLE4B_vs_C0_HYB", res_p4s["recs"], c0_hyb_recs),
        ("P4_SINGLE4B_vs_P3_SINGLE4B", res_p4s["recs"], res_p3s["recs"]),
        ("P3_SINGLE4B_vs_S2_32K", res_p3s["recs"], refs["S2_32K"]),
        ("P3_SINGLE4B_vs_Exp1_C3", res_p3s["recs"], refs["Exp1_C3"]),
        ("P3_SINGLE4B_vs_MiniLM_C0", res_p3s["recs"], refs["MiniLM_C0"]),
        ("P3_SINGLE4B_vs_MiniLM_P3", res_p3s["recs"], refs["MiniLM_P3"]),
        ("P4_SINGLE4B_vs_S2_32K", res_p4s["recs"], refs["S2_32K"]),
        ("P4_SINGLE4B_vs_Exp1_C3", res_p4s["recs"], refs["Exp1_C3"]),
        ("P4_SINGLE4B_vs_MiniLM_C0", res_p4s["recs"], refs["MiniLM_C0"]),
        ("P4_SINGLE4B_vs_MiniLM_P3", res_p4s["recs"], refs["MiniLM_P3"]),
        ("P4_SINGLE4B_vs_Exp2_P4", res_p4s["recs"], refs["Exp2_P4"]),
    ]
    for pname, ra, rb in compare_pairs:
        if rb is None:
            continue
        boot[pname] = {
            sn + "_f1": M2.bootstrap_vs(ra, rb, qs, metric="f1", n_boot=10000)
            for sn, qs in slices.items() if qs
        }
        boot[pname]["overall_em"] = M2.bootstrap_vs(ra, rb, slices["overall"], metric="em", n_boot=10000)

    non_c16205 = {
        "C0_RBS1500_vs_P2_RBS300": P4.compute_4h_non_c16205_breakdown(c0_pure_recs, refs["P2_RBS300"], q600) if refs["P2_RBS300"] else None,
        "P4_SINGLE4B_vs_C0_HYB": P4.compute_4h_non_c16205_breakdown(res_p4s["recs"], c0_hyb_recs, q600),
        "P4_SINGLE4B_vs_S2_32K": P4.compute_4h_non_c16205_breakdown(res_p4s["recs"], refs["S2_32K"], q600) if refs["S2_32K"] else None,
    }

    c16205_split = {}
    for cname, crecs in {**cond_map, **{k: v for k, v in refs.items() if v is not None}}.items():
        c16205_split[cname] = {
            "4h_C16205": M2._agg_slice([r for r in crecs if int(r["hop"]) == 4 and r["comp"] == "C16205"]),
            "4h_non_C16205": M2._agg_slice([r for r in crecs if int(r["hop"]) == 4 and r["comp"] != "C16205"]),
        }

    summary = {
        "spec": "SPRINT3_P4_SPEC.ko.md §1.3 & §2.7",
        "seed": E.SEED,
        "external_minilm_loads": 0,
        "lora_off_max_abs_diff_end": float(max_diff_end),
        "corpus_index_seconds": float(corpus_idx_sec),
        "locked_exp3_config": lk3,
        "inherited_p4_config": {"mask_mode": best_mask_p4, "dense_mode": best_dense_p4},
        "retrieval_diagnostics": {
            "pure_rbs1500_1m_tf": ret_pure_1m["tf"],
            "pure_rbs1500_1m_wm": ret_pure_1m["fixed_k4_wm"]["budgets"],
            "hyb_1m_tf": ret_hyb_1m["tf"],
            "hyb_1m_wm": ret_hyb_1m["fixed_k4_wm"]["budgets"],
        },
        "conditions": {
            "C0_RBS1500": c0_pure_summ,
            "C0_RBS1500_HYB": c0_hyb_summ,
            "P3_SINGLE4B": p3s_summ,
            "P4_SINGLE4B": p4s_summ,
        },
        "c16205_split": c16205_split,
        "bootstraps": boot,
        "4h_non_C16205_diagnostics": non_c16205,
        "wall_seconds": time.time() - t0,
    }
    E.jdump(summary, out_path)
    E.jdump({"done": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, done_path)
    E.log("=== Exp 3 final 완료: C0_1500=%.2f%% HYB=%.2f%% P3_4B=%.2f%% P4_4B=%.2f%% ===" % (
        c0_pure_summ["overall"]["ans_f1"], c0_hyb_summ["overall"]["ans_f1"],
        p3s_summ["overall"]["ans_f1"], p4s_summ["overall"]["ans_f1"]), "exp3")
    return summary


# ------------------------------ Stage: latency (N_30 색인 + 온라인 분리) ------------------------------
def stage_latency(args):
    assert_zero_minilm_in_module()
    out_path = E.FINAL_DIR + "/LATENCY_EXP3_BS1_N30.json"
    if (not args.allow_rerun) and os.path.exists(out_path):
        E.log("[latency reuse] LATENCY_EXP3_BS1_N30.json 존재", "exp3")
        return E.jload(out_path)

    lk3 = E.jload(E.TUNE_DIR + "/locked_exp3_config.json")
    lk4 = E.jload(E.TUNE_DIR + "/locked_p4_config.json")
    best_tau = float(lk3["best_tau"])
    best_beta = float(lk3["best_beta_q0"])
    best_mask = str(lk4["best_mask_mode"])
    best_dense = str(lk4["best_dense_mode"])

    ctx_h = D2.load_eval_ctx("hold", allow_holdout=True)
    n30_idx = ctx_h.stratified_n30()
    qids = [ctx_h.qs[qi]["qid"] for qi in n30_idx]
    tok = E.get_tokenizer()

    t_bm = time.time()
    _ = ctx_h.bm25
    bm25_idx_sec = time.time() - t_bm

    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    try:
        head, _ = qwen.load_adapter_head(str(lk3["ckpt_path"]))
        scorer = Q2.QwenLoRAScorer("rbs", qwen, head, Demb=None, tau=best_tau, target_layer=TARGET_LAYER, ctx=ctx_h)
        _reset_vram()
        t_enc = time.time()
        scorer.encode_corpus(ctx_h.paras, max_bs=32)
        corpus_idx_sec = time.time() - t_enc
        idx_alloc, idx_res = _read_vram()

        def _stats(arr):
            a = np.asarray(arr, dtype=np.float64)
            return {
                "mean": float(a.mean()), "median": float(np.median(a)),
                "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max()),
            }

        def _run_c0_item(qi, beta_val):
            scorer.q_cache.clear()
            t0 = time.time()
            q0_row = scorer.q0_cosine([qi])[0]
            bm_row = ctx_h.bm25.score(ctx_h.qs[qi]["question"])
            q0_h = compute_hop1_hybrid_logits(q0_row, bm_row, ctx_h.cand["1m"][qi], best_tau, beta_val)
            ch = beam_search_fixed_k4_hyb1(ctx_h, scorer, "1m", {qi: q0_h}, B=4, K_hops=4, qsel=[qi])[qi]
            p1, _ = D2.pack_unified_wm(ctx_h, qi, ch, q0_h, WM_BUDGET, scale="1m")
            ret_s = time.time() - t0
            b1, p2p1 = M2.blocks_from_pool(ctx_h.paras, p1)
            pr1, pf1 = M2.build_final_prompt(ctx_h.qs[qi]["question"], b1)
            o1, _, s1 = qwen.generate(
                [pr1], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1, use_lora=False,
            )
            ans1, _ = M2.extract_lenient_a(pf1, o1[0])
            _, cites1, _, _ = M2.parse_final_output(pf1, o1[0])
            return {"q0_row": q0_row, "p1": p1, "p2p1": p2p1, "ans1": ans1, "cites1": cites1, "ret_s": ret_s, "r1_s": float(s1[0])}

        def _run_aud_item(qi, pool, cites, p2p, ans, extra_pref=None):
            cb, a_p2p, c_pidxs = PM.build_audit_cited_blocks(
                ctx_h.paras, pool, cites, max_cited_tokens=MAX_CITED_TOKENS,
                pid2pool_p1=p2p, extra_prefix_pool_idxs=extra_pref,
            )
            pr, pf = PM.build_audit_prompt(ctx_h.qs[qi]["question"], cb, ans)
            o, _, s = qwen.generate(
                [pr], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1, use_lora=False,
            )
            aud = PM.parse_audit_output(pf, o[0], a_p2p, ans, c_pidxs, ctx_h.qs[qi]["question"])
            aud["cited_pool_idxs"] = c_pidxs
            return aud, float(s[0])

        results = {}
        for cname, beta_val in (("C0_RBS1500", 0.0), ("C0_RBS1500_HYB", best_beta)):
            _reset_vram()
            tots, rets, r1s = [], [], []
            for qi in n30_idx:
                d = _run_c0_item(qi, beta_val)
                rets.append(d["ret_s"])
                r1s.append(d["r1_s"])
                tots.append(d["ret_s"] + d["r1_s"])
            a, r = _read_vram()
            results[cname] = {
                "n": len(n30_idx), "total_seconds": _stats(tots), "retrieval_seconds": _stats(rets),
                "reader1_seconds": _stats(r1s), "peak_allocated_mib": a, "peak_reserved_mib": r,
            }

        for cname, r_max, use_m2, mmode, dmode in (
            ("P3_SINGLE4B", 2, False, "ban_all_opened", "anchor_only"),
            ("P4_SINGLE4B", R_MAX, True, best_mask, best_dense),
        ):
            _reset_vram()
            tots, aud1_s, rrs, lr_s, la_s = [], [], [], [], []
            for qi in n30_idx:
                d = _run_c0_item(qi, best_beta)
                aud1, a1s = _run_aud_item(qi, d["p1"], d["cites1"], d["p2p1"], d["ans1"])
                rr, lr, la = 0.0, 0.0, 0.0
                if PM.is_trigger_needed(aud1, d["ans1"]):
                    cited_1 = [d["p2p1"][c] for c in d["cites1"] if c in d["p2p1"]]
                    opened_later, saud, mq = [], aud1, str(aud1.get("missing_query", ""))
                    anc = list(aud1.get("verified_pool_idxs", []) if aud1.get("json_ok", False) else aud1["cited_pool_idxs"][:2])
                    best_ans, best_vc = d["ans1"], len(aud1.get("verified_pool_idxs", []))
                    for r in range(2, r_max + 1):
                        tr0 = time.time()
                        p_bud, k_cap, _ = (
                            P4.estimate_m2_passage_budget(tok, saud.get("verified_steps", []), saud.get("cited_pool_idxs", []),
                                                          saud.get("missing_link", ""), mq, anc)
                            if use_m2 else (WM_BUDGET, 1100, 0)
                        )
                        pool_r, pas_r, _ = re_retrieve_single4b(
                            ctx_h, scorer, qi, d["p1"], cited_1, opened_later, anc, mq, d["q0_row"],
                            mask_mode=mmode, dense_mode=dmode, passage_budget=p_bud, keep_cap=k_cap,
                            alpha=ALPHA_RERET, k_keep=K_KEEP_RERET, verified_steps=saud.get("verified_steps"),
                        )
                        opened_later.append(pool_r)
                        br, p2pr = M2.blocks_from_pool(ctx_h.paras, pool_r)
                        if use_m2:
                            pr_r, pf_r, _, _, _ = P4.remap_and_format_m2_note(
                                tok, ctx_h.qs[qi]["question"], br, saud.get("verified_steps", []),
                                saud.get("cited_pool_idxs", []), saud.get("missing_link", ""), mq, pool_r, pas_r,
                            )
                        else:
                            pr_r, pf_r = P4.build_p4_reduced_prompt(ctx_h.qs[qi]["question"], br, None, use_m2=False)
                        rr += time.time() - tr0
                        o_r, _, s_r = qwen.generate(
                            [pr_r], max_new_tokens=MAX_NEW_TOKENS, max_bs=1, max_tokens_batch=12000, chunk_size=1, use_lora=False,
                        )
                        lr += float(s_r[0])
                        ans_r, _ = M2.extract_lenient_a(pf_r, o_r[0])
                        _, cites_r, _, _ = M2.parse_final_output(pf_r, o_r[0])
                        b_bad, a_bad = P4._is_bad_ans(best_ans), P4._is_bad_ans(ans_r)
                        same_a = (not b_bad) and (not a_bad) and (normalize_answer(ans_r) == normalize_answer(best_ans))
                        need_p = (not b_bad) and (not a_bad) and (not same_a)
                        aud_r = None
                        if (r < r_max) or need_p:
                            aud_r, a_sec = _run_aud_item(qi, pool_r, cites_r, p2pr, ans_r, extra_pref=anc)
                            la += a_sec
                        if b_bad and (not a_bad):
                            best_ans = ans_r
                            if aud_r is not None:
                                best_vc = len(aud_r.get("verified_pool_idxs", []))
                        elif need_p and aud_r is not None:
                            if bool(aud_r["chain_closed"]) or len(aud_r.get("verified_pool_idxs", [])) > best_vc:
                                best_ans, best_vc = ans_r, len(aud_r.get("verified_pool_idxs", []))
                        if aud_r is not None and bool(aud_r["chain_closed"]):
                            break
                        if r < r_max and aud_r is not None:
                            anc, upd = P4.select_non_shrinking_anchor(
                                aud_r, aud_r["cited_pool_idxs"], anc, ctx_h.ntok, max_anchor_tokens=MAX_ANCHOR_TOKENS,
                            )
                            if upd:
                                saud, mq = aud_r, str(aud_r.get("missing_query", mq))
                            elif bool(aud_r.get("json_ok", False)) and str(aud_r.get("missing_query", "")).strip():
                                mq = str(aud_r["missing_query"]).strip()
                aud1_s.append(a1s)
                rrs.append(rr)
                lr_s.append(lr)
                la_s.append(la)
                tots.append(d["ret_s"] + d["r1_s"] + a1s + rr + lr + la)
            a, r = _read_vram()
            results[cname] = {
                "n": len(n30_idx), "total_seconds": _stats(tots), "audit1_seconds": _stats(aud1_s),
                "reret_seconds": _stats(rrs), "later_reader_seconds": _stats(lr_s),
                "later_audit_seconds": _stats(la_s), "peak_allocated_mib": a, "peak_reserved_mib": r,
            }
    finally:
        qwen.close()
        _cleanup_vram()

    payload = {
        "spec": "SPRINT3_P4_SPEC.ko.md §1.3 & §2.7",
        "external_minilm_loads": 0,
        "n": len(n30_idx), "bs": 1, "max_new_tokens": MAX_NEW_TOKENS, "qids": qids,
        "offline_corpus_index": {
            "n_paragraphs": int(ctx_h.N),
            "encode_corpus_seconds": float(corpus_idx_sec),
            "bm25_index_seconds": float(bm25_idx_sec),
            "peak_allocated_mib": float(idx_alloc),
            "peak_reserved_mib": float(idx_res),
        },
        "online_conditions": results,
    }
    E.jdump(payload, out_path)
    E.log("=== latency 완료: index=%.1fs C0_HYB=%.2fs P3_4B=%.2fs P4_4B=%.2fs ===" % (
        corpus_idx_sec,
        results["C0_RBS1500_HYB"]["total_seconds"]["mean"],
        results["P3_SINGLE4B"]["total_seconds"]["mean"],
        results["P4_SINGLE4B"]["total_seconds"]["mean"],
    ), "exp3")
    return payload


# ------------------------------ Smoke (GPU 4스텝 + 2문항 + LoRA ON/OFF 단언) & CPU-Check ------------------------------
def run_smoke():
    assert_zero_minilm_in_module()
    _reset_vram()
    train_data = D2.load_train_16k()
    neg_data = D2.load_negatives_16k()
    sched_data = D2.load_schedule_16k()
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)

    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    try:
        enc_test = qwen.tok(["Smoke determinism base check."], return_tensors="pt")["input_ids"].to(qwen.device)
        with torch.no_grad():
            ref_logits = qwen.model(input_ids=enc_test, logits_to_keep=1).logits.float().cpu()

        smoke_ckpt = E.CACHE_DIR + "/smoke_exp3_ckpt"
        tr = train_rbs_1500_resumable(
            qwen, train_data, neg_data, sched_data, steps=4, save_steps=(2, 4),
            ckpt_dir=smoke_ckpt, allow_rerun=True,
        )
        head, _ = qwen.load_adapter_head(tr["ckpt_paths"][4])
        _, max_diff = verify_lora_off_integrity(qwen, ref_logits_off=ref_logits, test_ids=enc_test)

        scorer = Q2.QwenLoRAScorer("rbs", qwen, head, Demb=None, tau=0.05, target_layer=TARGET_LAYER, ctx=ctx_p)
        demb_sub = scorer.encode_corpus(ctx_p.paras[:128], max_bs=32)
        if demb_sub.shape[0] < ctx_p.N:
            full_demb = torch.zeros((ctx_p.N, demb_sub.shape[1]), dtype=demb_sub.dtype, device=demb_sub.device)
            full_demb[:demb_sub.shape[0]] = demb_sub
            scorer.Demb = full_demb
        q0_2 = scorer.q0_cosine([0, 1])
        _ = ctx_p.bm25
        q0_hyb_2 = {
            qi: compute_hop1_hybrid_logits(
                q0_2[qi], ctx_p.bm25.score(ctx_p.qs[qi]["question"]), ctx_p.cand["1m"][qi], 0.05, 0.3,
            )
            for qi in (0, 1)
        }
        _ = beam_search_fixed_k4_hyb1(ctx_p, scorer, "1m", q0_hyb_2, B=2, K_hops=2, qsel=[0, 1])
        # 단일 Qwen 인스턴스에서 LoRA ON 재회수 <-> LoRA OFF 생성 교차 검증
        p_s, u_s, _ = re_retrieve_single4b(
            ctx_p, scorer, 0, [0, 1, 2, 3, 4], [0], [], [0, 1], "test query", q0_2[0],
            mask_mode="ban_kept_and_rejected", dense_mode="anchor_plus_mq", passage_budget=1800, keep_cap=950,
        )
        blocks, _ = M2.blocks_from_pool(ctx_p.paras, p_s[:2])
        pr, _ = M2.build_final_prompt(ctx_p.qs[0]["question"], blocks)
        outs, _, _ = qwen.generate([pr], max_new_tokens=32, max_bs=1, use_lora=False)
        _, max_diff_post = verify_lora_off_integrity(qwen, ref_logits_off=ref_logits, test_ids=enc_test)
        pk_a, pk_r = _read_vram()
    finally:
        qwen.close()
        _cleanup_vram()

    E.jdump({
        "smoke_steps": 4, "max_abs_diff_base_vs_off": max(max_diff, max_diff_post),
        "peak_allocated_mib": pk_a, "peak_reserved_mib": pk_r, "reret_tokens": u_s, "gen_len": len(outs[0]),
    }, E.CACHE_DIR + "/smoke_exp3.json")
    E.log("[smoke PASS] max_abs_diff=%.1f peak_reserved=%.1f MiB" % (max(max_diff, max_diff_post), pk_r), "exp3")


def run_cpu_check():
    print("=== s3p4_exp3_single_backbone.py --cpu-check 시작 ===")
    assert E.CODE_DIR == sys.path[0], "sys.path[0] 오류: %s" % sys.path[0]
    assert E.SEED == 20261207

    # 1) 외부 MiniLM 적재 0회 정적/런타임 단언 + holdout 가드 확인
    assert_zero_minilm_in_module()
    assert "MiniLM16K" not in globals()
    blocked = False
    try:
        D2.load_eval_ctx("hold", allow_holdout=False)
    except Exception:
        blocked = True
    assert blocked, "holdout allow_holdout=False 차단 실패"
    print("[PASS 1/6] 외부 MiniLM 0% AST 단언 및 holdout 비허용 가드 확인")

    # 2) LoRA ON <-> OFF 무오염 (max_abs_diff == 0.0) CPU 단위 검증
    base_lin = torch.nn.Linear(16, 16)
    lora_lin = Q2.LoRALinear(base_lin, r=4, alpha=8.0)
    with torch.no_grad():
        lora_lin.lora_A.weight.normal_(0.0, 0.5)
        lora_lin.lora_B.weight.normal_(0.0, 0.5)
    x = torch.randn(3, 16)
    ref_y = base_lin(x)
    lora_lin.enabled = True
    y_on = lora_lin(x)
    assert float((y_on - ref_y).abs().max().item()) > 1e-3, "LoRA ON 이 출력을 바꾸지 못함"
    lora_lin.enabled = False
    y_off1 = lora_lin(x)
    lora_lin.enabled = True
    _ = lora_lin(x)
    lora_lin.enabled = False
    y_off2 = lora_lin(x)
    assert float((y_off1 - ref_y).abs().max().item()) == 0.0
    assert float((y_off2 - ref_y).abs().max().item()) == 0.0
    print("[PASS 2/6] LoRA ON->OFF->ON->OFF 교차 전환 max_abs_diff == 0.0 확인")

    # 3) Hop-1 온도 정합 하이브리드 + BM25 클리핑 + beta_q0=0.0 비트 일치 검증
    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    np_rng = np.random.RandomState(E.SEED)
    fake_demb = np_rng.randn(ctx_p.N, 8).astype(np.float32)
    fake_demb /= np.linalg.norm(fake_demb, axis=1, keepdims=True)
    fake_q0 = (np_rng.randn(3, 8).astype(np.float32) @ fake_demb.T)
    tau_t = 0.05
    # 희소 엔티티 스파이크 (+1000) 로 BM25 z-score 이상치 클리핑([-3, +6]) 테스트
    fake_bm25 = np_rng.randn(ctx_p.N).astype(np.float64)
    fake_bm25[0] = 1000.0
    fake_bm25[1] = -1000.0
    valid_m = ctx_p.cand["1m"][0]

    L_beta0 = compute_hop1_hybrid_logits(fake_q0[0], fake_bm25, valid_m, tau=tau_t, beta_q0=0.0)
    L_pure = (torch.as_tensor(fake_q0[0], dtype=torch.float32) / float(tau_t)).numpy().astype(np.float64)
    assert np.array_equal(L_beta0, L_pure), "beta_q0=0.0 비트 일치 실패"

    L_beta03 = compute_hop1_hybrid_logits(fake_q0[0], fake_bm25, valid_m, tau=tau_t, beta_q0=0.3)
    sd_d1 = float(np.std(L_pure[valid_m]))
    diff_0 = L_beta03[0] - L_pure[0]
    diff_1 = L_beta03[1] - L_pure[1]
    assert abs(diff_0 - 0.3 * sd_d1 * 6.0) < 1e-6, "상한 +6.0 클리핑 실패"
    assert abs(diff_1 - 0.3 * sd_d1 * (-3.0)) < 1e-6, "하한 -3.0 클리핑 실패"

    class _MockBeamScorer:
        def __init__(self, mat, demb, tau):
            self.mat = mat
            self.Demb = torch.from_numpy(demb)
            self.tau = tau
            self.q_cache = {}

        def logits(self, items):
            rows = []
            for qi, path in items:
                s = torch.as_tensor(self.mat[qi], dtype=torch.float32) / float(self.tau)
                if path:
                    s = s + 0.01 * torch.roll(s, shifts=len(path))
                rows.append(s)
            return torch.stack(rows, dim=0)

    msc = _MockBeamScorer(fake_q0, fake_demb, tau_t)
    qsel3 = [0, 1, 2]
    ch_pure = M2.beam_search_fixed_k4(ctx_p, msc, "1m", B=4, K_hops=4, qsel=qsel3)
    q0_hyb0 = {qi: compute_hop1_hybrid_logits(fake_q0[qi], fake_bm25, ctx_p.cand["1m"][qi], tau_t, 0.0) for qi in qsel3}
    ch_hyb0 = beam_search_fixed_k4_hyb1(ctx_p, msc, "1m", q0_hyb0, B=4, K_hops=4, qsel=qsel3)
    for qi in qsel3:
        assert ch_hyb0[qi] == ch_pure[qi], "beta_q0=0.0 빔 체인 불일치 qi=%d" % qi
        wm_p = D2.pack_unified_wm(ctx_p, qi, ch_pure[qi], L_pure if qi == 0 else q0_hyb0[qi], WM_BUDGET, scale="1m")
        wm_h = D2.pack_unified_wm(ctx_p, qi, ch_hyb0[qi], q0_hyb0[qi], WM_BUDGET, scale="1m")
        assert wm_h == wm_p, "beta_q0=0.0 WM 패킹 불일치 qi=%d" % qi
    print("[PASS 3/6] Hop-1 온도 정합 + 클리핑[-3,+6] + beta_q0=0.0 100% 비트 일치 확인")

    # 4) P_anchor 정방향(hop1 -> hop(k-1)) 순서 단언 (reversed 금지!)
    seen_evs = []

    def _mock_cos(qt, ev):
        seen_evs.append((qt, list(ev)))
        return np.zeros(ctx_p.N, dtype=np.float64)

    anc_seq = [10, 25, 42]
    re_retrieve_single4b(
        ctx_p, None, 0, [10, 25, 42, 50, 60], [10], [], anc_seq, "missing bridge",
        fake_q0[0], mask_mode="ban_kept_and_rejected", dense_mode="anchor_plus_mq",
        passage_budget=1800, keep_cap=950, dense_fn=_mock_cos,
    )
    expected_fwd = [(ctx_p.paras[p]["title"], ctx_p.paras[p]["text"]) for p in anc_seq]
    assert seen_evs[0][1] == expected_fwd, "P_anchor 가 정방향(hop1->hop(k-1))이 아님!"
    assert seen_evs[1][1] == [(ctx_p.paras[anc_seq[-1]]["title"], ctx_p.paras[anc_seq[-1]]["text"])]
    assert seen_evs[2] == ("missing bridge", []), "anchor_plus_mq mq 단독 질의 누락"

    # 회귀 테스트: DualHead(requires_grad=True) 상태에서도 _rbs_cos_query 가 예외 없이 ndarray 반환
    class _MockQwenEnc:
        def encode_prompts(self, items, mode, max_len, target_layer, with_lora, max_bs, count_trunc):
            return torch.randn(len(items), 16)

    class _MockRbsScorer:
        def __init__(self):
            self.qwen = _MockQwenEnc()
            self.head = Q2.DualHead(torch.zeros(16), torch.ones(16), torch.zeros(16), torch.ones(16), d_in=16)
            self.Demb = torch.randn(8, 512)
            self.target_layer = TARGET_LAYER

    rbs_arr = _rbs_cos_query(_MockRbsScorer(), "q", [("t", "x")])
    assert isinstance(rbs_arr, np.ndarray) and rbs_arr.shape == (8,), "회귀 실패: %r" % (type(rbs_arr),)
    print("[PASS 4/6] Single-4B 정방향 P_anchor 순서 및 anchor_plus_mq + no_grad 회귀 검증")

    # 5) 원자적 체크포인트 저장/복원 + 학습 데이터/스케줄(1500스텝) 무결성 확인
    sched = D2.load_schedule_16k()
    assert sched["batch_t_idx"].shape[0] >= TRAIN_STEPS, "train_schedule_16k.npz 스텝 < 1500"
    tmp_ck = E.CACHE_DIR + "/cpu_check_atomic_state.pt"
    _atomic_torch_save({"step": 600, "losses": [1.23, 0.98]}, tmp_ck)
    loaded_ck = torch.load(tmp_ck, map_location="cpu")
    assert loaded_ck["step"] == 600 and loaded_ck["losses"] == [1.23, 0.98]
    os.remove(tmp_ck)
    print("[PASS 5/6] train_schedule_16k 1,500스텝 크기 & 원자적 상태 저장·복원 확인")

    # 6) 본 프로세스의 GPU 미점유 확인 (타 워커 실행 중에도 자체 프로세스 무할당 단언)
    my_pid = str(os.getpid())
    assert not any(p.startswith(my_pid + ",") for p in E.gpu_compute_procs()), "본 프로세스 GPU 점유 감지"
    if torch.cuda.is_available():
        assert torch.cuda.memory_allocated() == 0 and torch.cuda.memory_reserved() == 0, "CUDA 메모리 할당 감지"
    print("[PASS 6/6] 본 프로세스 GPU 미점유 확인 완료 — S3P4_EXP3_CPU_CHECK_OK")


def _run_smoke_subprocess():
    cmd = [sys.executable, os.path.abspath(__file__), "--smoke-worker"]
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit(rc)
    procs = E.gpu_compute_procs()
    assert not procs, "GPU 프로세스 잔류 감지: %s" % procs
    E.log("[smoke] 자식 프로세스 종료 및 GPU 잔류 0 MiB 확인 완료", "exp3")


def main():
    parser = argparse.ArgumentParser(description="Sprint 3 P4 (Exp 3) LoRA-RbS 1500 + 완전 단일 Qwen3-4B")
    parser.add_argument("--cpu-check", action="store_true", help="CPU 전용 단위·무결성 검증")
    parser.add_argument("--smoke", action="store_true", help="GPU 4스텝 학습 + 2문항 + LoRA ON/OFF 검증")
    parser.add_argument("--smoke-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=["train_tune", "final", "latency", "all"], default=None, help="실행 단계")
    parser.add_argument("--allow_rerun", action="store_true", help="기존 캐시 무시 재실행")
    args = parser.parse_args()

    if args.cpu_check:
        run_cpu_check()
        return
    if args.smoke_worker:
        run_smoke()
        return
    if args.smoke:
        _run_smoke_subprocess()
        return
    if args.stage is None:
        parser.print_help()
        return

    if args.stage in ("train_tune", "all"):
        stage_train_tune(args)
    if args.stage in ("final", "all"):
        stage_final(args)
    if args.stage in ("latency", "all"):
        stage_latency(args)


if __name__ == "__main__":
    main()
