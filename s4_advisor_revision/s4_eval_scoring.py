"""Sprint 4 (advisor_revision_s4) 사후 채점·집계·검색기·데이터셋 로더 분리 모듈.

설계 원칙(G3 물리 분리):
- 추론 모듈(s4_backbone_adapter, s4_p4_gen, s4_track1_baselines, s4_phi4_lora_rbs)과
  드라이버(s4_run_track1/2/3)의 추론 경로는 오직 InferenceInput(qid, question) 만 소비하며
  오라클 키에 절대 접근하지 않는다.
- 모든 정답 채점(Answer/Support/Joint F1/EM), AWM-Comp 계측, 데이터셋/금고(G1) 로드,
  BM25 + MiniLM-16K / frozen all-MiniLM-L6-v2 검색기 및 원자적 청크 체크포인터를 이 모듈에 격리한다.
"""
import collections
import gc
import json
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import s4_env as E
import s4_stats_cr1 as ST
from metrics.answer import AnswerMetric
from metrics.support import SupportMetric

STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "was", "were", "are", "be", "been", "being", "as", "that", "this",
    "it", "its", "or", "and", "but", "not", "who", "what", "which", "where",
    "when", "why", "how", "did", "do", "does", "has", "have", "had",
})


def tokenize_bm25(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", str(text or "").lower())
    return [t for t in toks if len(t) > 1 and t not in STOPWORDS]


class BM25Index:
    """순수 NumPy Okapi BM25 (k1=1.2, b=0.75)."""

    def __init__(self, paras: Sequence[Dict], k1: float = 1.2, b: float = 0.75):
        self.n = len(paras)
        self.vocab: Dict[str, int] = {}
        post_docs: List[List[int]] = []
        post_tfs: List[List[int]] = []
        dl = np.zeros(self.n, dtype=np.float32)
        for i, p in enumerate(paras):
            toks = tokenize_bm25(str(p.get("title", "")) + " " + str(p.get("text", "")))
            dl[i] = max(1, len(toks))
            for t, c in collections.Counter(toks).items():
                j = self.vocab.get(t)
                if j is None:
                    j = len(self.vocab)
                    self.vocab[t] = j
                    post_docs.append([])
                    post_tfs.append([])
                post_docs[j].append(i)
                post_tfs[j].append(c)
        avgdl = float(dl.mean()) if self.n else 1.0
        self.post_ids = []
        self.post_w = []
        for j in range(len(post_docs)):
            ids = np.asarray(post_docs[j], dtype=np.int32)
            tf = np.asarray(post_tfs[j], dtype=np.float32)
            df = len(ids)
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            w = idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl[ids] / avgdl))
            self.post_ids.append(ids)
            self.post_w.append(w.astype(np.float32))

    def score(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for t in set(tokenize_bm25(query)):
            j = self.vocab.get(t)
            if j is not None:
                s[self.post_ids[j]] += self.post_w[j]
        return s


# ------------------------------ 공용 MiniLM 인코더 (P2-16K / frozen all-MiniLM-L6-v2) ------------------------------
class DenseMiniLMRetriever:
    """P2 잠금 MiniLM-MDR-16K (MuSiQue) 또는 순정 frozen all-MiniLM-L6-v2 (Track 3) 공용 검색기."""

    def __init__(self, model_dir: str, paras: Sequence[Dict], ckpt_path: Optional[str] = None,
                 device: str = "cuda", local_files_only: bool = True):
        from transformers import AutoModel, AutoTokenizer
        self.device = str(device)
        self.paras = paras
        self.is_mdr_trained = bool(ckpt_path is not None)
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=local_files_only).to(self.device)
        if ckpt_path:
            resolved_ckpt = E.resolve_archive_path(ckpt_path, must_exist=True)
            self.model.load_state_dict(torch.load(resolved_ckpt, map_location=self.device))
        self.model.eval()
        self.bm25 = BM25Index(paras)
        self.Demb = self._encode_corpus(paras)

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "Demb"):
            del self.Demb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _mean_pool_norm(self, enc: Dict[str, torch.Tensor]) -> torch.Tensor:
        enc = {k: v.to(self.device) for k, v in enc.items()}
        if self.device.startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = self.model(**enc).last_hidden_state
        else:
            h = self.model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        return F.normalize((h * m).sum(1).float() / m.sum(1).float().clamp(min=1e-6), dim=-1)

    @torch.no_grad()
    def _encode_corpus(self, paras: Sequence[Dict], bs: int = 256) -> torch.Tensor:
        texts = [f"{p['title']}. {p['text']}" for p in paras]
        chunks = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i : i + bs], padding=True, truncation=True, max_length=320, return_tensors="pt")
            chunks.append(self._mean_pool_norm(enc))
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], max_len: int = 256, bs: int = 128) -> torch.Tensor:
        chunks = []
        for i in range(0, len(texts), bs):
            enc = self.tok(list(texts[i : i + bs]), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            chunks.append(self._mean_pool_norm(enc))
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def encode_query_pair(self, question: str, ev_pairs: Sequence[Tuple[str, str]]) -> torch.Tensor:
        b = " ".join(f"{t}. {x}" for t, x in ev_pairs) if ev_pairs else ""
        enc = self.tok([str(question)], [b], padding=True, truncation="only_second", max_length=512, return_tensors="pt")
        return self._mean_pool_norm(enc)[0]

    def encode_query_for_retriever(self, question: str, ev_pairs: Sequence[Tuple[str, str]] = ()) -> torch.Tensor:
        """[R-4b] 학습 16K-MiniLM 은 2-세그먼트(encode_query_pair), 순정 frozen all-MiniLM-L6-v2 는 단일 시퀀스(encode_texts)."""
        if self.is_mdr_trained:
            return self.encode_query_pair(question, ev_pairs)
        if ev_pairs:
            ev_txt = " ".join(f"{t}. {x}" for t, x in ev_pairs)
            single = f"{question} {ev_txt}".strip()
        else:
            single = str(question).strip()
        return self.encode_texts([single], max_len=384)[0]

    def score_text_hybrid(self, query: str, valid_mask: np.ndarray, alpha_bm25: float = 0.3) -> np.ndarray:
        qe = self.encode_query_for_retriever(str(query), [])
        s_d = (qe @ self.Demb.T).float().cpu().numpy()
        s_b = self.bm25.score(str(query))
        valid = np.asarray(valid_mask, dtype=bool)
        if not valid.any():
            return np.full(len(s_d), -1e9, dtype=np.float64)
        vd = s_d[valid]
        zd = (s_d - float(vd.mean())) / (float(vd.std()) if float(vd.std()) > 1e-6 else 1.0)
        comb = zd
        if alpha_bm25 > 0.0:
            vb = s_b[valid]
            sb_std = float(vb.std())
            if sb_std > 1e-6:
                comb = comb + float(alpha_bm25) * ((s_b - float(vb.mean())) / sb_std)
        return np.where(valid, comb, -1e9)

    def sentence_cosine_scores(self, question: str, sentences: Sequence[str]) -> np.ndarray:
        if not sentences:
            return np.zeros(0, dtype=np.float64)
        qe = self.encode_query_for_retriever(str(question), [])
        se = self.encode_texts(sentences, max_len=192)
        return (qe @ se.T).float().cpu().numpy()

    def topk_initial_pool(self, question: str, k: int = 30, alpha_bm25: float = 0.3) -> List[int]:
        valid = np.ones(len(self.paras), dtype=bool)
        sc = self.score_text_hybrid(question, valid, alpha_bm25=alpha_bm25)
        k_eff = min(int(k), len(self.paras))
        idx = np.argpartition(-sc, k_eff - 1)[:k_eff]
        idx = idx[np.lexsort((idx, -sc[idx]))]
        return [int(i) for i in idx]

    def pack_budget_pool(self, question: str, ntok_arr: Sequence[int], budget: int,
                         alpha_bm25: float = 0.3) -> Tuple[List[int], int]:
        valid = np.ones(len(self.paras), dtype=bool)
        sc = self.score_text_hybrid(question, valid, alpha_bm25=alpha_bm25)
        order = np.argsort(-sc, kind="mergesort")
        selected, used = [], 0
        stop_hi = int(int(budget) * 0.94)
        for pi in order:
            pi = int(pi)
            nt = int(ntok_arr[pi])
            if used + nt > int(budget):
                if used >= stop_hi:
                    break
                continue
            selected.append(pi)
            used += nt
            if used >= int(budget) - 64:
                break
        return selected, int(used)

    def make_p4_retriever_fn(self, question: str) -> Callable:
        q_str = str(question)
        q0_vec = self.encode_query_for_retriever(q_str, [])
        q0_scores = (q0_vec @ self.Demb.T).float().cpu().numpy()

        def _fn(anchor_idxs: Sequence[int], missing_query: str, dense_mode: str, valid_new: np.ndarray):
            mq = str(missing_query or "").strip()
            if len(anchor_idxs) >= 2:
                ev_rev = [(self.paras[p]["title"], self.paras[p]["text"]) for p in reversed(anchor_idxs)]
                ev_last = [(self.paras[anchor_idxs[-1]]["title"], self.paras[anchor_idxs[-1]]["text"])]
                s_rev = (self.encode_query_for_retriever(q_str, ev_rev) @ self.Demb.T).float().cpu().numpy()
                s_last = (self.encode_query_for_retriever(q_str, ev_last) @ self.Demb.T).float().cpu().numpy()
                s_anchor = np.maximum(s_rev, s_last)
            elif len(anchor_idxs) == 1:
                ev1 = [(self.paras[anchor_idxs[0]]["title"], self.paras[anchor_idxs[0]]["text"])]
                s_anchor = (self.encode_query_for_retriever(q_str, ev1) @ self.Demb.T).float().cpu().numpy()
            else:
                s_anchor = q0_scores

            if dense_mode == "anchor_plus_mq" and mq:
                s_mq = (self.encode_query_for_retriever(mq, []) @ self.Demb.T).float().cpu().numpy()
                s_dense = np.maximum(s_anchor, s_mq)
            else:
                s_dense = s_anchor

            bm_q = mq if len(tokenize_bm25(mq)) >= 2 else (q_str + " " + mq).strip()
            s_bm25 = self.bm25.score(bm_q)
            return s_dense, s_bm25

        return _fn


# ------------------------------ 사후 채점 및 집계 (추론 경로와 물리 분리) ------------------------------
def extract_gold_chain(gold_row: Dict[str, Any]) -> List[int]:
    if "chain_pool" in gold_row:
        return [int(x) for x in gold_row["chain_pool"]]
    if "chain" in gold_row:
        return [int(x) for x in gold_row["chain"]]
    return []


def score_prediction_row(pred_rec: Dict[str, Any], gold_row: Dict[str, Any]) -> Dict[str, Any]:
    """추론 완료 레코드에 공식 Answer/Support/Joint/AWM 지표를 사후 부착한다."""
    gold_ans = [str(gold_row["answer"])] + [str(a) for a in gold_row.get("aliases", [])]
    am = AnswerMetric()
    am(str(pred_rec.get("answer_pred", "")), gold_ans)
    em, f1 = am.get_metric()

    gold_chain = extract_gold_chain(gold_row)
    pid2pool = pred_rec.get("pid2pool", {})
    cites = pred_rec.get("citations", [])
    pred_pool = [pid2pool.get(c, -1 - k) for k, c in enumerate(cites)]
    sm = SupportMetric()
    sm(pred_pool, gold_chain)
    sem, sf1 = sm.get_metric()
    sp = float(sm._total_precision)
    sr = float(sm._total_recall)
    jm = ST.compute_joint_metrics(em, f1, sem, sf1)

    gold_set = set(gold_chain)
    final_set = set(int(x) for x in pred_rec.get("pool_idxs", []))
    opened_set = set(int(x) for x in pred_rec.get("opened_pool_idxs", pred_rec.get("pool_idxs", [])))

    awm_hit = len(gold_set & final_set)
    awm_rec = awm_hit / max(1, len(gold_set))
    awm_comp = 1.0 if (gold_set and gold_set <= final_set) else 0.0
    op_hit = len(gold_set & opened_set)
    op_rec = op_hit / max(1, len(gold_set))
    op_comp = 1.0 if (gold_set and gold_set <= opened_set) else 0.0

    out = {k: v for k, v in pred_rec.items() if k not in ("pid2pool", "shared_pass1_cache", "shared_audit1_cache")}
    out.update({
        "qid": str(gold_row["qid"]),
        "hop": int(gold_row.get("hop", len(gold_chain))),
        "comp": str(gold_row.get("comp", gold_row["qid"])),
        "qtype": str(gold_row.get("qtype", "")),
        "em": float(em),
        "f1": float(f1),
        "sup_em": float(sem),
        "sup_f1": float(sf1),
        "sup_prec": float(sp),
        "sup_rec": float(sr),
        "joint_em": float(jm["joint_em"]),
        "joint_f1": float(jm["joint_f1"]),
        "active_wm_sup_rec": float(awm_rec),
        "active_wm_complete": float(awm_comp),
        "opened_sup_rec": float(op_rec),
        "opened_complete": float(op_comp),
    })
    return out


def _agg_slice(rs: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not rs:
        return None
    rds = [float(r.get("stopped_round", r.get("rounds_used", 1))) for r in rs]
    hist = dict(sorted(collections.Counter(int(round(x)) for x in rds).items()))
    ts = [float(r.get("total_seconds", 0.0)) for r in rs]
    return {
        "n": len(rs),
        "ans_em": float(np.mean([r["em"] for r in rs])) * 100.0,
        "ans_f1": float(np.mean([r["f1"] for r in rs])) * 100.0,
        "sup_em": float(np.mean([r["sup_em"] for r in rs])) * 100.0,
        "sup_f1": float(np.mean([r["sup_f1"] for r in rs])) * 100.0,
        "sup_rec": float(np.mean([r["sup_rec"] for r in rs])) * 100.0,
        "joint_em": float(np.mean([r["joint_em"] for r in rs])) * 100.0,
        "joint_f1": float(np.mean([r["joint_f1"] for r in rs])) * 100.0,
        "active_wm_sup_rec": float(np.mean([r["active_wm_sup_rec"] for r in rs])) * 100.0,
        "active_wm_complete": float(np.mean([r["active_wm_complete"] for r in rs])) * 100.0,
        "opened_sup_rec": float(np.mean([r["opened_sup_rec"] for r in rs])) * 100.0,
        "opened_complete": float(np.mean([r["opened_complete"] for r in rs])) * 100.0,
        "json_ok": float(np.mean([bool(r.get("json_ok", False)) for r in rs])) * 100.0,
        "parse_ok": float(np.mean([bool(r.get("parse_ok", r.get("json_ok", False))) for r in rs])) * 100.0,
        "avg_rounds": float(np.mean(rds)),
        "round_stop_hist": {str(k): int(v) for k, v in hist.items()},
        "mean_total_compute_tokens": float(np.mean([float(r.get("total_compute_tokens", 0.0)) for r in rs])),
        "mean_peak_active_prompt_tokens": float(np.mean([float(r.get("peak_active_prompt_tokens", 0.0)) for r in rs])),
        "mean_peak_theoretical_kv_mib": float(np.mean([float(r.get("peak_theoretical_kv_mib", 0.0)) for r in rs])),
        "mean_total_seconds": float(np.mean(ts)),
        "median_total_seconds": float(np.median(ts)),
        "p95_total_seconds": float(np.percentile(ts, 95)),
    }


def aggregate_scored_records(recs: Sequence[Dict[str, Any]],
                             mem_map: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "overall": _agg_slice(recs),
        "cluster_info": ST.cluster_structure([r["comp"] for r in recs]),
        "by_hop": {},
    }
    for h in (2, 3, 4):
        sub = [r for r in recs if int(r["hop"]) == h]
        if sub:
            out["by_hop"][str(h)] = _agg_slice(sub)
    sub34 = [r for r in recs if int(r["hop"]) in (3, 4)]
    if sub34:
        out["by_hop"]["3+4"] = _agg_slice(sub34)
    if mem_map:
        nm = [r for r in recs if float(mem_map.get(r["qid"], 0.0)) < 1.0]
        if nm:
            out["non_memorized"] = _agg_slice(nm)
            nm34 = [r for r in nm if int(r["hop"]) in (3, 4)]
            if nm34:
                out["non_memorized_3+4"] = _agg_slice(nm34)
    return out


# ------------------------------ 원자적 청크 체크포인터 & 데이터셋 로더 ------------------------------
class ChunkCheckpointer:
    """25~30문항 단위 JSONL 원자적 청크 저장 및 --resume 복원기."""

    def __init__(self, jsonl_path: str, expected_qids: Sequence[str], chunk_size: int = 30):
        self.path = str(jsonl_path)
        self.expected_qids = list(expected_qids)
        self.expected_set = set(self.expected_qids)
        self.chunk_size = int(chunk_size)
        self.done: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(self.path):
            for r in E.load_jsonl(self.path):
                qid = str(r.get("qid", ""))
                if qid in self.expected_set:
                    self.done[qid] = r

    def pending_indices(self) -> List[int]:
        return [i for i, qid in enumerate(self.expected_qids) if qid not in self.done]

    def save_chunk(self, chunk_recs: Sequence[Dict[str, Any]]) -> None:
        for r in chunk_recs:
            self.done[str(r["qid"])] = r
        ordered = [self.done[q] for q in self.expected_qids if q in self.done]
        E.write_jsonl(ordered, self.path)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ordered_records(self) -> List[Dict[str, Any]]:
        assert len(self.done) == len(self.expected_qids), (
            "미완결 레코드: %d / %d" % (len(self.done), len(self.expected_qids))
        )
        return [self.done[q] for q in self.expected_qids]


def load_musique_split(ds: str) -> Tuple[List[Dict], List[Dict]]:
    """읽기 전용 E: MuSiQue probe_dev / holdout_eval 로드."""
    if ds == "probe":
        qs = E.jload(E.S1_SPLITS + "/probe_dev.json")
        pool = E.jload(E.S1_SPLITS + "/probe_dev_pool.json")
    elif ds == "hold":
        qs = E.jload(E.S1_PRIVATE + "/holdout_eval.json")
        pool = E.jload(E.S1_PRIVATE + "/holdout_eval_pool.json")
    else:
        raise ValueError("지원하지 않는 MuSiQue ds: " + str(ds))
    paras = pool if isinstance(pool, list) else pool["paragraphs"]
    return qs, paras


def load_track2a_splits() -> Dict[str, Any]:
    return E.jload(E.DATA_DIR + "/s4_track2a_splits.json")


def load_track3_archive_and_split(dataset: str, split_name: str,
                                  locked_cfg_path: Optional[str] = None) -> Tuple[List[Dict], List[Dict]]:
    """Track 3 (2wiki | hotpot) 아카이브 및 분할 로드. blind_holdout 은 반드시 G1 단회 개봉 금고 경유."""
    assert dataset in ("2wiki", "hotpot")
    paras = E.jload(f"{E.DATA_DIR}/{dataset}_archive_1m.json")
    if split_name in ("tune_dev", "iter_val"):
        qs = E.jload(f"{E.DATA_DIR}/{dataset}_{split_name}.json")
    elif split_name == "blind_holdout":
        split_p = f"{E.DATA_DIR}/private/{dataset}_blind_holdout.json"
        qs = E.open_blind_holdout(split_p, str(locked_cfg_path or ""), key=f"track3_{dataset}")
    else:
        raise ValueError("지원하지 않는 split_name: " + str(split_name))
    return qs, paras


def load_s2_closed_book_mem_map() -> Dict[str, float]:
    p = E.resolve_archive_path(E.E_ROOT + "/working_memory_s2/final/raw/closed_book_none.jsonl", must_exist=False)
    if not os.path.exists(p):
        return {}
    return {str(r["qid"]): float(r["em"]) for r in E.load_jsonl(p)}


def load_sealed_mdr_ranked_pools(ds: str) -> Dict[int, List[int]]:
    """[R-4a] 기봉인 16K-MiniLM 4홉 MDR 빔 순위 풀 로드 (hold -> ret_hold_c3_minilm32k['wm32k'], probe -> ret_probe_c0['wm2k'])."""
    if ds == "hold":
        rp = E.resolve_archive_path(E.S3P4_WORK + "/raw/ret_hold_c3_minilm32k.json", must_exist=True)
        d = E.jload(rp)
        return {int(k): [int(x) for x in v[0]] for k, v in d["wm32k"].items()}
    if ds == "probe":
        rp = E.resolve_archive_path(E.P3_WORK + "/raw/ret_probe_c0.json", must_exist=True)
        d = E.jload(rp)
        return {int(k): [int(x) for x in v[0]] for k, v in d["wm2k"].items()}
    raise ValueError("지원하지 않는 ds: " + str(ds))


def repack_ranked_pool_for_backbone(ranked_idxs: Sequence[int], ntok_arr: Sequence[int],
                                    budget: int) -> Tuple[List[int], int]:
    """[R-4a] 기봉인 4홉 MDR 순위 리스트를 각 백본 자체 토크나이저 ntok_arr 로 budget 이내 직접 재패킹."""
    selected, seen, used = [], set(), 0
    W = int(budget)
    for pi in ranked_idxs:
        pi = int(pi)
        if pi in seen:
            continue
        nt = int(ntok_arr[pi])
        if used + nt > W:
            continue
        seen.add(pi)
        selected.append(pi)
        used += nt
        if used >= W - 32:
            break
    assert used <= W, f"백본별 재패킹 예산 초과: {used} > {W}"
    return selected, int(used)


def load_p2_train_16k_bundle() -> Dict[str, Any]:
    """[R-2] Track 2B Phi-4 L21 학습용 기봉인 train_16k 코퍼스·전이·네거티브·1500스텝 스케줄 로드 (E: 읽기 전용)."""
    d_dir = E.P2_WORK + "/data"
    qs = E.jload(E.resolve_archive_path(d_dir + "/train_q_16k.json", must_exist=True))
    corpus = E.jload(E.resolve_archive_path(d_dir + "/train_corpus_16k.json", must_exist=True))
    neg_z = np.load(E.resolve_archive_path(d_dir + "/train_negatives_16k.npz", must_exist=True))
    sch_z = np.load(E.resolve_archive_path(d_dir + "/train_schedule_16k.npz", must_exist=True))
    neg = {k: neg_z[k] for k in neg_z.files}
    sched = {k: sch_z[k] for k in sch_z.files}
    # 각 전이 t = (qi, k) 의 (question, [(title, text), ...]) 정방향 브리지 증거 사전 구축
    trans_items = []
    for qi, q in enumerate(qs):
        for k in range(1, int(q["hop"]) + 1):
            ev = []
            for j in range(k - 1):
                p = q["paras"][q["chain"][j]]
                ev.append((str(p["title"]), str(p["text"])))
            trans_items.append((str(q["question"]), ev))
    return {
        "qs": qs,
        "corpus": corpus,
        "trans_items": trans_items,
        "pos_ids": neg["pos"],
        "fn_mask_ids": neg["chain"],
        "batch_t_idx": sched["batch_t_idx"],
        "batch_neg_idx": sched["batch_neg_idx"],
    }
