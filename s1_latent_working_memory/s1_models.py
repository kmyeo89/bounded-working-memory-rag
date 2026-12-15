"""S1 모델: 비대칭 2탑 헤드(2층 + 선형 잔차 MLP), InfoNCE 학습(위음성 해시 마스킹, Multi-Seg max-sim), MiniLM-MDR."""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import env_setup as E

DEV = "cuda"


class Tower(nn.Module):
    """2560 -> 1024 -> 512, 2층 MLP + 입력 선형 사영 잔차."""

    def __init__(self, d_in=2560, d_h=1024, d_out=512):
        super().__init__()
        self.ln = nn.LayerNorm(d_in)
        self.w1 = nn.Linear(d_in, d_h)
        self.w2 = nn.Linear(d_h, d_out)
        self.proj = nn.Linear(d_in, d_out, bias=False)
        self.drop = nn.Dropout(0.1)  # 학습 시에만 활성(과적합 완화), eval()에서 비활성

    def forward(self, x):
        x = self.drop(self.ln(x))
        return self.w2(self.drop(F.gelu(self.w1(x)))) + self.proj(x)


class Head(nn.Module):
    def __init__(self, mu_q, sd_q, mu_k, sd_k, seed=E.SEED):
        super().__init__()
        torch.manual_seed(seed)  # RbS / Text-Bottleneck 헤드가 동일 초기화를 갖도록 시드 고정
        self.qt = Tower()
        self.kt = Tower()
        self.register_buffer("mu_q", mu_q)
        self.register_buffer("sd_q", sd_q)
        self.register_buffer("mu_k", mu_k)
        self.register_buffer("sd_k", sd_k)

    def q_embed(self, x):
        z = ((x.float() - self.mu_q) / self.sd_q).clamp(-8, 8)
        return F.normalize(self.qt(z), dim=-1)

    def k_embed(self, x):
        z = ((x.float() - self.mu_k) / self.sd_k).clamp(-8, 8)
        return F.normalize(self.kt(z), dim=-1)


def sim(qe, ke):
    """qe [B,D], ke [N,D] 또는 [N,M,D](M노드 max-sim) -> [B,N] 코사인 점수."""
    if ke.dim() == 3:
        return torch.einsum("bd,nmd->bnm", qe, ke).amax(-1)
    return qe @ ke.T


def feat_stats(x):
    x = x.float().reshape(-1, x.shape[-1])
    mu = x.mean(0)
    sd = x.std(0).clamp(min=1e-3)
    return mu, sd


def fn_mask(cand, pos_b, chain_b):
    """위음성 마스크 [B,Nc]: 같은 문항 체인(정답 외) 문단 + 정답과 같은 색인(=같은 정규화 해시)인 타 슬롯. 자기 정답 슬롯(b)은 유지."""
    B = pos_b.shape[0]
    dev = cand.device
    same_chain = (cand.view(1, -1, 1) == chain_b.view(B, 1, -1)).any(-1)
    is_pos_idx = cand.view(1, -1) == pos_b.view(-1, 1)
    slot = torch.arange(cand.shape[0], device=dev).view(1, -1)
    own_slot = slot == torch.arange(B, device=dev).view(-1, 1)
    return (same_chain | is_pos_idx) & (~own_slot)


def train_head(Qtr, Ktr, pos, chain, own_pad, own_cnt, bm_pad, cfg, seed=E.SEED):
    """Qtr [T,H] fp16 GPU, Ktr [N,(M,)H] fp16 GPU, pos [T], chain [T,4](-1 패딩) GPU long.
    cfg: lr, tau, steps, bs, nh(=4: 2 own + 2 bm25)."""
    T = Qtr.shape[0]
    mu_q, sd_q = feat_stats(Qtr)
    mu_k, sd_k = feat_stats(Ktr if Ktr.dim() == 2 else Ktr[:, 0])
    # 다중 노드 키는 노드별 분포가 다르므로 전 노드 통계를 사용
    if Ktr.dim() == 3:
        mu_k, sd_k = feat_stats(Ktr)
    head = Head(mu_q, sd_q, mu_k, sd_k, seed).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=0.01)
    steps, bs, tau = cfg["steps"], cfg["bs"], cfg["tau"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    t0 = time.time()
    perm = torch.randperm(T, device=DEV, generator=g)
    ptr = 0
    n_own, n_bm = cfg.get("n_own", 2), cfg.get("n_bm", 2)
    last = 0.0
    for step in range(steps):
        if ptr + bs > T:
            perm = torch.randperm(T, device=DEV, generator=g)
            ptr = 0
        b = perm[ptr:ptr + bs]
        ptr += bs
        B = b.shape[0]
        # 하드 네거티브: 자기 문항 비지지 문단 n_own + 코퍼스 BM25 상위 n_bm
        cnt = own_cnt[b]
        r = torch.rand(B, n_own, device=DEV, generator=g)
        oi = (r * cnt.clamp(min=1).unsqueeze(1)).long()
        own_sel = torch.gather(own_pad[b], 1, oi)
        own_sel = torch.where(cnt.unsqueeze(1) > 0, own_sel, torch.full_like(own_sel, -1))
        bj = torch.randint(0, bm_pad.shape[1], (B, n_bm), device=DEV, generator=g)
        bm_sel = torch.gather(bm_pad[b], 1, bj)
        negs = torch.cat([own_sel, bm_sel], 1)
        negs = torch.where(negs < 0, bm_pad[b][:, :1].expand_as(negs), negs)
        cand = torch.cat([pos[b], negs.reshape(-1)])
        qe = head.q_embed(Qtr[b])
        ke = head.k_embed(Ktr[cand])
        logits = sim(qe, ke) / tau
        # 위음성 마스킹: 같은 문항 체인(정답 외) 문단, 정답과 같은 해시(=같은 색인)인 타 슬롯
        mask = fn_mask(cand, pos[b], chain[b])
        logits = logits.masked_fill(mask, -1e4)
        loss = F.cross_entropy(logits, torch.arange(B, device=DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        last = float(loss.detach())
    head.eval()
    return head, time.time() - t0, last


@torch.no_grad()
def embed_keys(head, K, chunk=4096):
    out = []
    for i in range(0, K.shape[0], chunk):
        out.append(head.k_embed(K[i:i + chunk].to(DEV)))
    return torch.cat(out)


@torch.no_grad()
def embed_queries(head, Q, chunk=4096):
    out = []
    for i in range(0, Q.shape[0], chunk):
        out.append(head.q_embed(Q[i:i + chunk].to(DEV)))
    return torch.cat(out)


# ------------------------------ MiniLM-MDR ------------------------------
class MiniLM:
    def __init__(self):
        from transformers import AutoModel, PreTrainedTokenizerFast
        self.tok = PreTrainedTokenizerFast(tokenizer_file=E.MINILM_DIR + "/tokenizer.json", unk_token="[UNK]",
                                           sep_token="[SEP]", pad_token="[PAD]", cls_token="[CLS]",
                                           mask_token="[MASK]")
        self.model = AutoModel.from_pretrained(E.MINILM_DIR).to(DEV)
        self.trunc = {"queries": 0, "truncated": 0}

    def _emb(self, enc):
        enc = {k: v.to(DEV) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        return F.normalize((h * m).sum(1).float() / m.sum(1).float(), dim=-1)

    def enc_docs(self, texts, max_len=320, grad=False):
        enc = self.tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return self._emb(enc)

    def enc_queries(self, items, max_len=512, count=False):
        """items: [(question, [(title,text) 최근 문단 우선])]. 512 토큰 초과 시 오래된 증거부터 절단."""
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
    def query_matrix(self, items, bs=128, count=False):
        self.model.eval()
        return torch.cat([self.enc_queries(items[i:i + bs], count=count) for i in range(0, len(items), bs)])


def train_minilm(ml, tq, paras, trs, qs, hn, cfg, seed=E.SEED):
    """tq: 학습 질의 항목 목록 [(question, 최근 우선 증거)], hn: dict(pos, chain, own_pad, own_cnt, bm_pad) numpy.
    paras: 학습 코퍼스 문단 리스트. 동일 steps/bs/네거티브 구성(2 own + 2 bm25), 위음성 마스킹 동일."""
    rs = np.random.RandomState(seed)
    ml.model.train()
    params = [p for p in ml.model.parameters()]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
    steps, bs, tau = cfg["steps"], cfg["bs"], cfg["tau"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
    T = len(tq)
    pos, chain, own_pad, own_cnt, bm_pad = hn["pos"], hn["chain"], hn["own_pad"], hn["own_cnt"], hn["bm_pad"]
    texts = [p["title"] + ". " + p["text"] for p in paras]
    perm = rs.permutation(T)
    ptr = 0
    t0 = time.time()
    last = 0.0
    for step in range(steps):
        if ptr + bs > T:
            perm = rs.permutation(T)
            ptr = 0
        b = perm[ptr:ptr + bs]
        ptr += bs
        B = len(b)
        negs = []
        for i in b:
            row = []
            for _ in range(2):
                row.append(own_pad[i, rs.randint(own_cnt[i])] if own_cnt[i] > 0 else bm_pad[i, rs.randint(bm_pad.shape[1])])
            for _ in range(2):
                row.append(bm_pad[i, rs.randint(bm_pad.shape[1])])
            negs.append(row)
        negs = np.asarray(negs)
        cand = np.concatenate([pos[b], negs.reshape(-1)])
        qe = ml.enc_queries([tq[i] for i in b])
        de = ml.enc_docs([texts[c] for c in cand])
        logits = (qe @ de.T) / tau
        mask = fn_mask(torch.as_tensor(cand, device=DEV), torch.as_tensor(pos[b], device=DEV),
                       torch.as_tensor(chain[b], device=DEV))
        logits = logits.masked_fill(mask, -1e4)
        loss = F.cross_entropy(logits, torch.arange(B, device=DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        last = float(loss.detach())
    ml.model.eval()
    return time.time() - t0, last
