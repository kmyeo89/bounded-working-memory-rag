"""Sprint 3 Phase 2 (P2) 검증 스크립트 (CPU 단위/통합 검증 + GPU 스모크).

사용법:
  python verify_s3p2.py --cpu-only     # GPU 미사용: 누출 0, 21:22:21, 접미사/최근브리지, Head save/load, GradCache vs 풀배치 일치
  python verify_s3p2.py --gpu-smoke    # GPU 스모크: L24/L36 split_forward==0.0, 20스텝 GradCache, LoRA OFF==0.0, LOCKED_STEPS 산출
"""
import argparse
import copy
import gc
import os
import subprocess
import sys
import tempfile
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
import s3p2_lora_qwen as Q
import s3p2_qa_metrics as M
import s3p2_runner as R


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    msg = "[%s] %s" % (tag, name)
    if detail:
        msg += " | " + str(detail)
    print(msg, flush=True)
    if not ok:
        raise AssertionError(msg)


def test_env_and_holdout_guard():
    check("env_no_expandable_segments",
          "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
    check("env_setup_not_s1_shadowed",
          os.path.abspath(E.__file__).replace("\\", "/").startswith(S3P2_CODE_DIR))
    blocked = False
    try:
        D.load_eval_ctx("hold", allow_holdout=False)
    except PermissionError:
        blocked = True
    check("holdout_eval_blocked_during_dev", blocked)


def test_data_no_leak_and_schedule():
    manifest = D.build_all_data(force=False)
    lc = manifest["leak_checks"]
    check("data_build_manifest",
          manifest["train_questions"] == 16611 and manifest["train_transitions"] == 38262,
          "train_q=%d trs=%d corpus=%d" % (
              manifest["train_questions"], manifest["train_transitions"], manifest["corpus_paragraphs"]))
    check("non_neg_ok_exposure_zero", lc["non_neg_ok_exposure"] == 0,
          lc["non_neg_ok_exposure"])
    check("leak_overlap_zero",
          all(v == 0 for v in lc["connection_key_overlap"].values())
          and all(v == 0 for v in lc["component_overlap"].values())
          and lc["train_sup_in_protected"] == 0
          and lc["chain_in_hard_negatives"] == 0,
          "%s %s" % (lc["connection_key_overlap"], lc["component_overlap"]))

    td = D.load_train_16k()
    sc = D.load_schedule_16k()
    neg = td["neg"]
    b_t = sc["batch_t_idx"]
    b_neg = sc["batch_neg_idx"]
    check("schedule_shape", b_t.shape == (1500, 64) and b_neg.shape == (1500, 64, 2),
          "%s %s" % (b_t.shape, b_neg.shape))

    q_hop = neg["q_hop"]
    bad_steps = 0
    for s in range(b_t.shape[0]):
        hs = q_hop[b_t[s]]
        if int((hs == 2).sum()) != 21 or int((hs == 3).sum()) != 22 or int((hs == 4).sum()) != 21:
            bad_steps += 1
    check("schedule_21_22_21_all_steps", bad_steps == 0, "bad_steps=%d" % bad_steps)

    # neg_ok & chain 미포함 검증
    neg_ok = np.asarray([bool(p["neg_ok"]) for p in td["corpus"]], dtype=bool)
    used = np.unique(b_neg)
    check("schedule_neg_ok_only", bool(neg_ok[used].all()), "min=%s" % neg_ok[used].min())


def test_suffix_and_recent_bridge_tokenizer():
    tok = E.get_tokenizer()
    # 1) passage suffix 보존
    long_text = " ".join(["alpha beta gamma delta"] * 200)
    p_res = D.encode_passages_tok(tok, [("Title", long_text), ("Short", "tiny text")], max_len=384)
    suf_p = p_res["suffix_ids"]
    check("passage_suffix_preserved_and_len",
          len(p_res["input_ids"][0]) == 384 and p_res["input_ids"][0][-len(suf_p):] == suf_p
          and p_res["input_ids"][1][-len(suf_p):] == suf_p and p_res["truncated"] == 1,
          "len0=%d trunc=%d" % (len(p_res["input_ids"][0]), p_res["truncated"]))

    # 2) multi-hop RbS: Question + 최근 브리지(Evidence 3) 보존 + 오래된 Evidence 1 탈락 (패치 1)
    ev1 = ("OldOne", " ".join(["ancient filler token"] * 350))
    ev2 = ("MidTwo", " ".join(["middle context word"] * 220))
    ev3 = ("LatestBridge", "UNIQUE_RECENT_BRIDGE_TOKEN_99881 is crucial.")
    r_res = D.encode_rbs_queries_tok(tok, [("Who found the artifact?", [ev1, ev2, ev3])], max_len=1024)
    ids0 = r_res["input_ids"][0]
    suf_q = r_res["suffix_ids"]
    decoded = tok.decode(ids0)
    check("rbs_recent_bridge_priority",
          len(ids0) <= 1024 and ids0[-len(suf_q):] == suf_q
          and "Who found the artifact?" in decoded
          and "UNIQUE_RECENT_BRIDGE_TOKEN_99881" in decoded
          and r_res["truncated"] == 1,
          "len=%d trunc=%d" % (len(ids0), r_res["truncated"]))

    # 3) TB query: Question + 최근 Known 보존 (max_len=256)
    tb_res = D.encode_tb_queries_tok(
        tok,
        [("What city?", [" ".join(["oldans"] * 120), "RECENT_KNOWN_ENTITY_77"])],
        max_len=256,
    )
    tb_ids = tb_res["input_ids"][0]
    tb_dec = tok.decode(tb_ids)
    check("tb_recent_known_priority",
          len(tb_ids) <= 256 and tb_ids[-len(suf_q):] == suf_q
          and "What city?" in tb_dec and "RECENT_KNOWN_ENTITY_77" in tb_dec,
          "len=%d trunc=%d" % (len(tb_ids), tb_res["truncated"]))


def test_lora_linear_and_dual_head_cpu():
    torch.manual_seed(0)
    base = nn.Linear(16, 24)
    lora = Q.LoRALinear(base, r=4, alpha=8.0)
    x = torch.randn(5, 16)
    with torch.no_grad():
        lora.enabled = False
        diff_off = (lora(x) - base(x)).abs().max().item()
        check("lora_linear_off_exact_zero", diff_off == 0.0, "max_abs_diff=%.3e" % diff_off)
        lora.enabled = True
        diff_init = (lora(x) - base(x)).abs().max().item()
        check("lora_linear_zero_b_init", diff_init == 0.0, "init_diff=%.3e" % diff_init)
        lora.lora_B.weight.data.fill_(0.05)
        diff_on = (lora(x) - base(x)).abs().max().item()
        check("lora_linear_on_nonzero", diff_on > 1e-4, "on_diff=%.4f" % diff_on)
        lora.enabled = False
        diff_off2 = (lora(x) - base(x)).abs().max().item()
        check("lora_linear_toggle_back_exact_zero", diff_off2 == 0.0, "diff_off2=%.3e" % diff_off2)

    # DualHead 독립 버퍼 + 무-clamp(-8,8) 그래디언트 전파 + save/load 비트 일치
    mu_q = torch.randn(32)
    sd_q = torch.rand(32) + 0.5
    mu_k = torch.randn(32)
    sd_k = torch.rand(32) + 0.5
    head = Q.DualHead(mu_q, sd_q, mu_k, sd_k, seed=E.SEED, d_in=32)
    head.eval()
    mu_q.fill_(999.0)
    check("dual_head_independent_clone_buffers",
          float((head.mu_q - 999.0).abs().max()) > 100.0)

    # 정규화 값 |z| > 10 에서도 clamp 사멸 없이 그래디언트가 흐르는지 검증 (패치 2)
    hx = (head.mu_q + 15.0 * head.sd_q).unsqueeze(0).detach().requires_grad_(True)
    qe_far = head.q_embed(hx)
    qe_far.sum().backward()
    check("dual_head_no_hard_clamp_grad_alive",
          float(hx.grad.abs().max()) > 1e-7,
          "grad_max=%.3e" % float(hx.grad.abs().max()))

    # save / load 일치
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "head.pt")
        torch.save({"head_sd": head.state_dict()}, p)
        ck = torch.load(p, map_location="cpu")
        head2 = Q.DualHead(torch.zeros(32), torch.ones(32), torch.zeros(32), torch.ones(32), d_in=32)
        head2.load_state_dict(ck["head_sd"])
        head2.eval()
        xq = torch.randn(7, 32)
        xk = torch.randn(7, 32)
        dq = (head.q_embed(xq) - head2.q_embed(xq)).abs().max().item()
        dk = (head.k_embed(xk) - head2.k_embed(xk)).abs().max().item()
        check("dual_head_save_load_zero_diff", dq == 0.0 and dk == 0.0, "dq=%.3e dk=%.3e" % (dq, dk))


class _ToyLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn_q = nn.Linear(d, d, bias=False)
        self.attn_k = nn.Linear(d, d, bias=False)
        self.attn_v = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)

    def forward(self, h, pad_mask):
        x = self.ln1(h)
        q, k, v = self.attn_q(x), self.attn_k(x), self.attn_v(x)
        S = q.shape[1]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        causal = torch.tril(torch.ones((S, S), dtype=torch.bool, device=h.device)).unsqueeze(0)
        key_valid = pad_mask.bool().unsqueeze(1)
        scores = scores.masked_fill(~(causal & key_valid), -1e9)
        w = F.softmax(scores, dim=-1)
        h = h + self.o_proj(w @ v)
        h = h + self.down_proj(F.gelu(self.up_proj(self.ln2(h))))
        return h


import math


def test_gradcache_vs_fullbatch_toy():
    """2층 CPU 토이 트랜스포머에서 Split-Prefix GradCache vs 풀배치 역전파 그래디언트 동치성 검증 (< 1e-5)."""
    torch.manual_seed(42)
    d = 32
    vocab = 64
    pad_id = 0
    B, U = 6, 8  # micro_bs=3 으로 다수 청크 테스트

    emb = nn.Embedding(vocab, d)
    layer0 = _ToyLayer(d)
    layer1 = _ToyLayer(d)
    norm = nn.LayerNorm(d)
    for p in list(emb.parameters()) + list(layer0.parameters()) + list(layer1.parameters()) + list(norm.parameters()):
        p.requires_grad_(False)

    # 상부 블록(layer1)에만 LoRALinear 주입 (r=4, alpha=8.0)
    for attr in ("attn_q", "attn_k", "attn_v", "o_proj", "up_proj", "down_proj"):
        setattr(layer1, attr, Q.LoRALinear(getattr(layer1, attr), r=4, alpha=8.0))
        # B를 0이 아닌 값으로 초기화해야 layer1 내부 그래디언트가 0에 머물지 않음
        getattr(layer1, attr).lora_B.weight.data.normal_(0.0, 0.1)

    head_ref = Q.DualHead(torch.zeros(d), torch.ones(d), torch.zeros(d), torch.ones(d), seed=7, d_in=d)
    head_ref.eval()  # Drop(0.1) 비결정성 제거 -> 순수 미분 동치 검증
    head_gc = copy.deepcopy(head_ref)
    layer1_gc = copy.deepcopy(layer1)

    # 가변 길이 시퀀스 생성
    rs = np.random.RandomState(42)
    seqs = [rs.randint(1, vocab, size=int(rs.randint(4, 13))).tolist() for _ in range(B + U)]
    pos_b = torch.arange(B, dtype=torch.long)
    cand_t = torch.cat([pos_b, torch.tensor([6, 7, 0, 1, 2, 3], dtype=torch.long)])
    inv_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.long)
    chain_b = torch.tensor([[0, 6, -1, -1], [1, 7, -1, -1], [2, -1, -1, -1],
                            [3, -1, -1, -1], [4, -1, -1, -1], [5, -1, -1, -1]], dtype=torch.long)
    tau = 0.05

    def pad_batch(id_lists):
        ml = max(len(s) for s in id_lists)
        ids = torch.full((len(id_lists), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(id_lists), ml), dtype=torch.long)
        for r, s in enumerate(id_lists):
            ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
            msk[r, :len(s)] = 1
        return ids, msk

    # 1) Reference: Full-batch exact backprop
    ids_full, msk_full = pad_batch(seqs)
    with torch.no_grad():
        h0_full = layer0(emb(ids_full), msk_full)
    h1_full = norm(layer1(h0_full, msk_full))
    ei_full = msk_full.sum(1) - 1
    end_full = h1_full[torch.arange(B + U), ei_full]
    qe_f = head_ref.q_embed(end_full[:B])
    ke_f = head_ref.k_embed(end_full[B:])[inv_idx]
    logits_f = (qe_f @ ke_f.T) / tau
    fn_m = Q.fn_mask(cand_t, pos_b, chain_b)
    logits_f = logits_f.masked_fill(fn_m, -1e4)
    loss_ref = F.cross_entropy(logits_f, torch.arange(B))
    loss_ref.backward()

    # 2) Split-Prefix GradCache (길이 정렬 동일 micro_bs=3 청크를 Pass 0/1/2 공유)
    order = sorted(range(B + U), key=lambda i: len(seqs[i]))
    micro_bs = 3
    chunks = []
    for i in range(0, B + U, micro_bs):
        batch = order[i:i + micro_bs]
        ids_c, msk_c = pad_batch([seqs[k] for k in batch])
        with torch.no_grad():
            hp = layer0(emb(ids_c), msk_c)
        chunks.append({
            "idx": torch.tensor(batch, dtype=torch.long),
            "hp": hp,
            "msk": msk_c,
            "ei": msk_c.sum(1) - 1,
        })

    # Pass 1: no_grad upper + Head InfoNCE
    h_ng = torch.zeros((B + U, d), dtype=torch.float32)
    with torch.no_grad():
        for ch in chunks:
            h = norm(layer1_gc(ch["hp"], ch["msk"]))
            h_ng[ch["idx"]] = h[torch.arange(len(ch["idx"])), ch["ei"]]
    hq = h_ng[:B].detach().clone().requires_grad_(True)
    hk = h_ng[B:].detach().clone().requires_grad_(True)
    qe_g = head_gc.q_embed(hq)
    hk_uniq = head_gc.k_embed(hk)
    ke_g = hk_uniq[inv_idx]
    logits_g = (qe_g @ ke_g.T) / tau
    logits_g = logits_g.masked_fill(fn_m, -1e4)
    loss_gc = F.cross_entropy(logits_g, torch.arange(B))
    loss_gc.backward()
    g_all = torch.cat([hq.grad.detach(), hk.grad.detach()], dim=0)

    # Pass 2: with_grad on exact same micro chunks
    for ch in chunks:
        h = norm(layer1_gc(ch["hp"], ch["msk"]))
        he = h[torch.arange(len(ch["idx"])), ch["ei"]]
        torch.autograd.backward(he, grad_tensors=g_all[ch["idx"]])

    loss_diff = abs(float(loss_ref) - float(loss_gc))
    max_grad_diff = 0.0
    for (n1, p1), (_n2, p2) in zip(layer1.named_parameters(), layer1_gc.named_parameters()):
        if p1.requires_grad:
            gd = (p1.grad - p2.grad).abs().max().item()
            max_grad_diff = max(max_grad_diff, gd)
    for (n1, p1), (_n2, p2) in zip(head_ref.named_parameters(), head_gc.named_parameters()):
        if p1.requires_grad:
            gd = (p1.grad - p2.grad).abs().max().item()
            max_grad_diff = max(max_grad_diff, gd)
    check("gradcache_vs_fullbatch_loss_match", loss_diff < 1e-6, "loss_diff=%.3e" % loss_diff)
    check("gradcache_vs_fullbatch_grad_match", max_grad_diff < 1e-5,
          "max_abs_grad_diff=%.3e" % max_grad_diff)


def test_metrics_and_runner_cli():
    # 사전 판정 경계 테스트 (패치 4)
    a = np.array([0.8, 0.7, 0.9, 0.85, 0.75, 0.88, 0.79, 0.82])
    b = np.array([0.802, 0.701, 0.901, 0.849, 0.751, 0.879, 0.791, 0.821])
    comps = np.array(["c0", "c0", "c1", "c1", "c2", "c2", "c3", "c3"])
    d_ni = M.cluster_bootstrap_diff(a, b, comps, n_boot=200)
    check("bootstrap_non_inferior_flag", d_ni["non_inferior"] and not d_ni["superior"],
          "diff=%.3f ci=%s" % (d_ni["diff_pp"], d_ni["ci95"]))

    # s3p2_runner --help CPU 실행 검증
    py = sys.executable
    runner = S3P2_CODE_DIR + "/s3p2_runner.py"
    p = subprocess.run([py, runner, "--help"], capture_output=True, text=True)
    check("s3p2_runner_cli_help", p.returncode == 0 and "--locked_steps" in p.stdout,
          "rc=%d" % p.returncode)
    check("locked_steps_default_resolve", isinstance(R.resolve_locked_steps(None), int))


def test_tbg_fixed_k4_clue_cap():
    """2홉 문항에서 TB-LoRA-gold가 fixed_k4(path 길이 0..3) 호출 시 IndexError·최종답 누출 없이 중간 단서만 쓰는지 검증."""
    class _DummyTok:
        pass

    class _DummyHead:
        def q_embed(self, x):
            return x

    class _DummyQwen:
        def __init__(self):
            self.recorded = []
            self.tok = _DummyTok()

        def encode_prompts(self, items, **_kw):
            self.recorded.append(list(items))
            return torch.zeros((len(items), 4), dtype=torch.float32)

    class _DummyCtx:
        qs = [{"question": "Q2", "steps": [{"a": "clue0"}, {"a": "FINAL_GOLD"}]}]

    dq = _DummyQwen()
    sc = Q.QwenLoRAScorer("tbg", dq, _DummyHead(), torch.zeros((2, 4)), 0.05, 24, _DummyCtx())
    sc._embed_items([(0, ()), (0, (0,)), (0, (0, 1)), (0, (0, 1, 2))])
    got = dq.recorded[0]
    expected = [("Q2", []), ("Q2", ["clue0"]), ("Q2", ["clue0"]), ("Q2", ["clue0"])]
    check("tbg_fixed_k4_no_index_error_and_no_gold_leak", got == expected, "got=%s" % (got,))


# ------------------------------ GPU 스모크 (--gpu-smoke, 허가 시에만 실행) ------------------------------
def gpu_smoke_child():
    check("cuda_available", torch.cuda.is_available())
    D.build_all_data(force=False)
    td = D.load_train_16k()
    sc = D.load_schedule_16k()
    neg = td["neg"]
    ctx_p = D.load_eval_ctx("probe", allow_holdout=False)

    qwen = Q.UnifiedQwenLoRA(device="cuda")
    # 1) L24 / L36 split_forward == HF hidden_states[24/36]
    sample_ids = D.encode_passages_tok(qwen.tok, ctx_p.paras[:4], max_len=128)["input_ids"]
    ids_dev, mask_dev = qwen._pad_right(sample_ids)
    with torch.no_grad():
        hf_out = qwen.base(input_ids=ids_dev, attention_mask=mask_dev, output_hidden_states=True, use_cache=False)
    end_idx = mask_dev.sum(dim=1).long() - 1
    ar = torch.arange(ids_dev.shape[0], device="cuda")

    for L in (24, 36):
        qwen.attach_lora(L, r=16, alpha=32.0, seed=E.SEED)
        sp_off = qwen.split_forward(ids_dev, mask_dev, target_layer=L, with_lora=False)
        hf_vec = hf_out.hidden_states[L][ar, end_idx]
        diff = float((sp_off - hf_vec).abs().max().item())
        check("split_forward_L%d_eq_hf_hidden" % L, diff == 0.0, "max_abs_diff=%.3e" % diff)
    del hf_out, hf_vec, sp_off
    torch.cuda.empty_cache()

    # 2) GradCache 20스텝 (L36, bs=64, micro_bs=16)
    with tempfile.TemporaryDirectory() as td_ck:
        tr = Q.train_lora_gradcache(
            qwen, td, neg, sc, method="rbs", target_layer=36, steps=20,
            bs=64, micro_bs=16, lr_lora=2e-4, lr_head=5e-4, tau=0.05, ckpt_dir=td_ck, seed=E.SEED,
        )
        head = tr["head"]
        check("smoke_gradcache_20steps_vram", tr["peak_allocated_mib"] < 18000.0,
              "peak=%.1fMiB sec/step=%.2fs" % (tr["peak_allocated_mib"], tr["sec_per_step"]))
        b_norm = sum(float(m.lora_B.weight.abs().sum()) for m in qwen.lora_modules())
        check("smoke_lora_B_updated", b_norm > 0.0, "sum|B|=%.4f" % b_norm)
        loss_h = float(np.mean(tr["losses_head5"]))
        loss_t = float(np.mean(tr["losses_tail5"]))
        check("smoke_loss_decreased", loss_t < loss_h, "head5=%.3f tail5=%.3f" % (loss_h, loss_t))

        # LoRA OFF vs base 4B logits max_abs_diff == 0.0
        qwen.set_lora_enabled(False)
        with torch.no_grad():
            logits_off = qwen.model(input_ids=ids_dev, attention_mask=mask_dev, use_cache=False).logits[:, -1, :]
        qwen.detach_lora()
        with torch.no_grad():
            logits_pure = qwen.model(input_ids=ids_dev, attention_mask=mask_dev, use_cache=False).logits[:, -1, :]
        diff_base = float((logits_off - logits_pure).abs().max().item())
        check("smoke_lora_off_logits_eq_base", diff_base == 0.0, "diff=%.3e" % diff_base)
        del logits_off, logits_pure, ids_dev, mask_dev
        gc.collect()
        torch.cuda.empty_cache()

        # save -> load 추론 비트 일치
        ckpt_end = os.path.join(td_ck, "rbs_L36_end.pt")
        head_re, _ = qwen.load_adapter_head(ckpt_end)
        sc1 = Q.QwenLoRAScorer("rbs", qwen, head, None, 0.05, 36, ctx_p)
        d1 = sc1.encode_corpus(ctx_p.paras[:8], max_bs=8)
        sc2 = Q.QwenLoRAScorer("rbs", qwen, head_re, None, 0.05, 36, ctx_p)
        d2 = sc2.encode_corpus(ctx_p.paras[:8], max_bs=8)
        diff_sl = float((d1 - d2).abs().max().item())
        check("smoke_ckpt_save_load_exact", diff_sl == 0.0, "diff=%.3e" % diff_sl)

        sec_per_step = float(tr["sec_per_step"])
        locked_steps = int(min(600, max(300, round(1500.0 / max(1e-3, sec_per_step) / 50.0) * 50)))
        smoke_info = {
            "sec_per_step_L36": sec_per_step,
            "locked_steps": locked_steps,
            "peak_allocated_mib": float(tr["peak_allocated_mib"]),
            "loss_head5": loss_h,
            "loss_tail5": loss_t,
        }
        E.jdump(smoke_info, E.CACHE_DIR + "/smoke_timing.json")
        print("SMOKE_TIMING:", smoke_info, flush=True)

        # probe_dev 3문항 빔 + generate + score_qa_record
        q3 = D.select_smoke_3(ctx_p.qs)
        sc1.Demb = sc1.encode_corpus(ctx_p.paras, max_bs=32)
        ch = M.beam_search_fixed_k4(ctx_p, sc1, "1m", B=4, K_hops=4, qsel=q3)
        q0 = sc1.q0_cosine(q3)
        qwen.set_lora_enabled(False)
        for r_i, qi in enumerate(q3):
            pool, pt = D.pack_unified_wm(ctx_p, qi, ch[qi], q0[r_i], 2048, scale="1m")
            blocks, pid2pool = M.blocks_from_pool(ctx_p.paras, pool)
            pr, pf = M.build_final_prompt(ctx_p.qs[qi]["question"], blocks)
            outs, ptoks, secs = qwen.generate([pr], max_new_tokens=64, max_bs=1, chunk_size=1, use_lora=False)
            ans_l, _ = M.extract_lenient_a(pf, outs[0])
            rec = M.score_qa_record(ctx_p.qs[qi], ans_l, ans_l, [], pid2pool, pool, True, ptoks[0], secs[0], 2048, pt, 0.1, "smoke")
            check("smoke_probe_q_%d" % qi, "f1" in rec and rec["passage_tokens"] <= 2048)

    qwen.close()
    gc.collect()
    torch.cuda.empty_cache()


def run_gpu_smoke_parent():
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--gpu-smoke-child"], check=False)
    check("gpu_smoke_child_exit_zero", p.returncode == 0, "rc=%d" % p.returncode)
    procs = E.gpu_compute_procs()
    check("gpu_procs_clean_after_smoke", len(procs) == 0, "procs=%s" % (procs,))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--gpu-smoke", action="store_true")
    ap.add_argument("--gpu-smoke-child", action="store_true")
    args = ap.parse_args()

    if args.gpu_smoke_child:
        gpu_smoke_child()
        return
    if args.gpu_smoke:
        run_gpu_smoke_parent()
        return

    # 기본 또는 --cpu-only
    test_env_and_holdout_guard()
    test_data_no_leak_and_schedule()
    test_suffix_and_recent_bridge_tokenizer()
    test_lora_linear_and_dual_head_cpu()
    test_gradcache_vs_fullbatch_toy()
    test_metrics_and_runner_cli()
    test_tbg_fixed_k4_clue_cap()
    print("=== verify_s3p2 --cpu-only: ALL PASS ===", flush=True)


if __name__ == "__main__":
    main()
