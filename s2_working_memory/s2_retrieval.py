"""Sprint 2 회수기(MiniLM-MDR + BM25), 오라클 H 미사용 깊이-4 빔 채움, 32K RAG 및 능동 라우팅 점수."""
import hashlib
import time

import numpy as np
import torch
import torch.nn.functional as F

import env_setup as E


class MiniLM:
    """Sprint 1에서 학습 완료된 MiniLM-MDR 인코더(읽기 전용 적재)."""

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

    @classmethod
    def from_s1_checkpoint(cls, ckpt_path=None, device="cuda"):
        ckpt_path = ckpt_path or E.S1_MINILM_CKPT
        ml = cls(device=device)
        ck = torch.load(ckpt_path, map_location="cpu")
        ml.model.load_state_dict(ck["sd"])
        ml.model.to(device).eval()
        return ml, ck["cfg"]

    def close(self):
        del self.model
        import gc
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

    @torch.no_grad()
    def enc_docs(self, texts, max_len=320):
        enc = self.tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return self._emb(enc)

    @torch.no_grad()
    def enc_queries_pairs(self, pair_texts, max_len=512, count=True):
        """pair_texts: [(text_a, text_b)]. 512 토큰 초과 시 text_b 뒤쪽부터 절단."""
        a = [x for x, _ in pair_texts]
        b = [y for _, y in pair_texts]
        if count:
            full = self.tok(a, b, truncation=False)["input_ids"]
            self.trunc["queries"] += len(full)
            self.trunc["truncated"] += sum(1 for x in full if len(x) > max_len)
        enc = self.tok(a, b, padding=True, truncation="only_second", max_length=max_len, return_tensors="pt")
        return self._emb(enc)

    @torch.no_grad()
    def enc_queries(self, items, max_len=512, count=True):
        """items: [(question, [(title, text) 최근 우선])]."""
        pairs = [(q, " ".join("%s. %s" % (t, x) for t, x in ev) if ev else "") for q, ev in items]
        return self.enc_queries_pairs(pairs, max_len=max_len, count=count)

    @torch.no_grad()
    def doc_matrix(self, paras, bs=256):
        self.model.eval()
        texts = [p["title"] + ". " + p["text"] for p in paras]
        return torch.cat([self.enc_docs(texts[i:i + bs]) for i in range(0, len(texts), bs)])

    @torch.no_grad()
    def query_matrix(self, items, bs=128, count=True):
        self.model.eval()
        return torch.cat([self.enc_queries(items[i:i + bs], count=count) for i in range(0, len(items), bs)])

    @torch.no_grad()
    def query_pair_matrix(self, pair_texts, bs=128, count=True):
        self.model.eval()
        return torch.cat([self.enc_queries_pairs(pair_texts[i:i + bs], count=count)
                          for i in range(0, len(pair_texts), bs)])


class MiniScorer:
    """MiniLM-MDR 점수기 (S1과 동일한 코사인/tau 로짓 + 잘림 집계)."""

    def __init__(self, ml, Demb, tau, ctx):
        self.ml = ml
        self.Demb = Demb
        self.tau = float(tau)
        self.ctx = ctx
        self.cache = {}

    @torch.no_grad()
    def logits(self, items):
        """items: [(qi, path_tuple)]. 반환 [len(items), N] float32 텐서."""
        ctx = self.ctx
        keys = [(qi, tuple(path)) for qi, path in items]
        miss = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if miss:
            q_items = []
            for qi, path in miss:
                ev = [(ctx.paras[p]["title"], ctx.paras[p]["text"]) for p in reversed(path)]
                q_items.append((ctx.qs[qi]["question"], ev))
            qm = self.ml.query_matrix(q_items, count=True)
            for k, v in zip(miss, qm):
                self.cache[k] = v
        qe = torch.stack([self.cache[k] for k in keys])
        return (qe @ self.Demb.T) / self.tau

    @torch.no_grad()
    def q0_cosine(self, qsel):
        """초기 질의(t=1, 증거 없음)의 전체 코퍼스 코사인 유사도 [len(qsel), N] numpy."""
        keys = [(qi, ()) for qi in qsel]
        miss = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if miss:
            q_items = [(self.ctx.qs[qi]["question"], []) for qi, _ in miss]
            qm = self.ml.query_matrix(q_items, count=True)
            for k, v in zip(miss, qm):
                self.cache[k] = v
        qe = torch.stack([self.cache[k] for k in keys])
        return (qe @ self.Demb.T).cpu().numpy()


def beam_search_fixed_k4(ctx, scorer, scale, B=4, K_hops=4, qsel=None):
    """오라클 홉 수 H를 전혀 읽지 않고 고정 깊이 K_hops=4까지 전개한 빔 탐색.

    반환: chains[qi] = [(path_len_K_hops, sum_logprob), ...] (점수 내림차순).
    """
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    beams = {qi: [((), 0.0)] for qi in qsel}
    cm_all = ctx.cand[scale]
    dev = scorer.Demb.device if hasattr(scorer, "Demb") and scorer.Demb is not None else "cpu"
    cm_t = torch.as_tensor(cm_all, device=dev)
    for _step in range(K_hops):
        act = [(qi, path, lp) for qi in qsel for path, lp in beams[qi]]
        if not act:
            break
        new = {qi: [] for qi in qsel}
        for c0 in range(0, len(act), 512):
            part = act[c0:c0 + 512]
            L = scorer.logits([(qi, path) for qi, path, _ in part]).float()
            qidx = torch.tensor([qi for qi, _, _ in part], device=L.device, dtype=torch.long)
            cm = cm_t[qidx].clone()
            for r, (_qi, path, _lp) in enumerate(part):
                if path:
                    cm[r, torch.as_tensor(path, dtype=torch.long, device=L.device)] = False
            L = L.masked_fill(~cm, -1e9)
            logp = torch.log_softmax(L, dim=1)
            tv, ti = torch.topk(logp, min(B, L.shape[1]), dim=1)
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
            beams[qi] = lst[:B]
    return {qi: beams[qi] for qi in qsel}


def beam_search_oracle_h(ctx, scorer, scale, B=4, qsel=None):
    """보조 진단 전용(probe_dev 비교용): 정답 홉 수 q['hop']에서 빔을 멈추는 S1 방식."""
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    beams = {qi: [((), 0.0)] for qi in qsel}
    max_h = max(ctx.qs[qi]["hop"] for qi in qsel) if qsel else 0
    cm_all = ctx.cand[scale]
    dev = scorer.Demb.device if hasattr(scorer, "Demb") and scorer.Demb is not None else "cpu"
    cm_t = torch.as_tensor(cm_all, device=dev)
    for step in range(max_h):
        act = [(qi, path, lp) for qi in qsel if ctx.qs[qi]["hop"] > step for path, lp in beams[qi]]
        if not act:
            break
        new = {qi: [] for qi in qsel if ctx.qs[qi]["hop"] > step}
        for c0 in range(0, len(act), 512):
            part = act[c0:c0 + 512]
            L = scorer.logits([(qi, path) for qi, path, _ in part]).float()
            qidx = torch.tensor([qi for qi, _, _ in part], device=L.device, dtype=torch.long)
            cm = cm_t[qidx].clone()
            for r, (_qi, path, _lp) in enumerate(part):
                if path:
                    cm[r, torch.as_tensor(path, dtype=torch.long, device=L.device)] = False
            L = L.masked_fill(~cm, -1e9)
            logp = torch.log_softmax(L, dim=1)
            tv, ti = torch.topk(logp, min(B, L.shape[1]), dim=1)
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
            beams[qi] = lst[:B]
    return {qi: beams[qi] for qi in qsel}


def fill_memory_k4(ctx, qi, chains_depth4, budget=2048):
    """[패치 1] 깊이-4 체인 합산 로그점수 내림차순 + 각 체인 내부 hop1->hop4 접두 순서로 <=budget 채움."""
    mem = []
    seen = set()
    used = 0
    for path, _lp in chains_depth4:
        for p in path:
            if p in seen:
                continue
            nt = int(ctx.ntok[p])
            if used + nt > budget:
                return mem
            seen.add(p)
            mem.append(int(p))
            used += nt
    return mem


def build_rag_32k_indices(ctx, qi, scale, chains_depth4, q0_sim_row, order_mode="score_desc", max_tokens=32000):
    """② rag_32k_mdr: MiniLM-MDR 빔 체인 문단 + MiniLM-MDR 상위 문단으로 30,000~32,000 토큰 구성."""
    selected = []
    seen = set()
    total = 0
    valid = ctx.cand[scale][qi]
    for path, _lp in chains_depth4:
        for p in path:
            if p in seen or not valid[p]:
                continue
            nt = int(ctx.ntok[p])
            if total + nt > max_tokens:
                continue
            seen.add(p)
            selected.append(int(p))
            total += nt
    cand_idxs = np.where(valid)[0]
    order = cand_idxs[np.argsort(-q0_sim_row[cand_idxs], kind="mergesort")]
    for p in order:
        p = int(p)
        if p in seen:
            continue
        nt = int(ctx.ntok[p])
        if total + nt > max_tokens:
            if total >= 30000:
                break
            continue
        seen.add(p)
        selected.append(p)
        total += nt
        if total >= max_tokens - 100:
            break
    if order_mode == "hash_shuffle":
        qid = ctx.qs[qi]["qid"]
        selected.sort(key=lambda pi: hashlib.sha256((qid + ctx.paras[pi]["h"]).encode("utf8")).hexdigest())
    elif order_mode != "score_desc":
        raise ValueError("알 수 없는 rag_32k_mdr 정렬 모드: " + str(order_mode))
    return selected, total


def combine_ml_bm25_scores(s_ml, s_bm, valid_mask, alpha):
    """미열람 유효 후보 집합 내 z-score 결합: z(MiniLM) + alpha * z(BM25)."""
    s_ml = np.asarray(s_ml, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if not valid.any():
        return np.full_like(s_ml, -1e9)
    vm = s_ml[valid]
    std_ml = float(vm.std())
    z_ml = (s_ml - float(vm.mean())) / (std_ml if std_ml > 1e-6 else 1.0)
    comb = z_ml
    if alpha > 0.0 and s_bm is not None:
        s_bm = np.asarray(s_bm, dtype=np.float64)
        vb = s_bm[valid]
        std_bm = float(vb.std())
        if std_bm > 1e-6:
            z_bm = (s_bm - float(vb.mean())) / std_bm
            comb = comb + float(alpha) * z_bm
    return np.where(valid, comb, -1e9)


def select_topk_unviewed(scores, k=3):
    """점수 내림차순(동점 시 낮은 인덱스 우선) 상위 k개 선택."""
    valid_cnt = int((scores > -1e8).sum())
    k = min(k, valid_cnt)
    if k <= 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.lexsort((idx, -scores[idx]))]
    return [int(i) for i in idx]


def build_active_route_query_pair(question, scratchpad, next_query, paras, pid2pool, query_mode):
    """⑤ wm_active_route (t+1) MiniLM 질의 쌍 (text_a, text_b) 및 BM25 질의 생성.

    query_mode:
      - q_scratch_facts: question + 누적 스크래치 사실 요약
      - q_next_query: question + next_query (비어 있으면 스크래치 사실 폴백)
      - q_scratch_passages: [패치 6] question + 스크래치가 현재 가리키는 Pxxxx 문단 원문(최근 우선)
    """
    facts = [item["fact"] for item in reversed(scratchpad) if item.get("fact")]
    facts_str = " ".join(facts).strip()
    nq = (next_query or "").strip()
    if query_mode == "q_scratch_facts":
        text_b = facts_str
    elif query_mode == "q_next_query":
        text_b = nq if nq else facts_str
    elif query_mode == "q_scratch_passages":
        seen = set()
        parts = []
        for item in reversed(scratchpad):
            pi = pid2pool.get(item.get("source", ""))
            if pi is None or pi in seen:
                continue
            seen.add(pi)
            p = paras[pi]
            parts.append("%s. %s" % (p["title"], p["text"]))
        text_b = " ".join(parts).strip() if parts else (nq or facts_str)
    else:
        raise ValueError("알 수 없는 active_route 질의 모드: " + str(query_mode))
    bm_query = nq if nq else (facts_str if facts_str else question)
    return (question, text_b), bm_query
