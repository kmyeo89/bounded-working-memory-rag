"""Sprint 3 Phase 3 (P3) 인용 앵커 선정 · 미열람 1M 서고 하이브리드 누락 고리 재회수 모듈.

SPRINT3_P3_SPEC.ko.md §2 Stage C 규약 준수.
"""
import os
import sys

P3_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if P3_CODE_DIR not in sys.path:
    sys.path.insert(0, P3_CODE_DIR)
if sys.path[0] != P3_CODE_DIR:
    sys.path.remove(P3_CODE_DIR)
    sys.path.insert(0, P3_CODE_DIR)

import numpy as np
import torch

import env_setup as E
import s3p2_data as D2
import s3p2_lora_qwen as Q2
if P3_CODE_DIR in sys.path:
    sys.path.remove(P3_CODE_DIR)
sys.path.insert(0, P3_CODE_DIR)
from s2_retrieval import combine_ml_bm25_scores


def select_anchor_pool(audit_res, cited_pool_idxs, ntok, max_anchor_tokens=900):
    """SPEC §2 Stage C.1 앵커 선정 (최대 900토큰).

    - audit_res["json_ok"] == True 이면 verified_pool_idxs 사용(빈 앵커 [] 허용).
    - audit_res["json_ok"] == False 일 때만 cited_pool_idxs[:2] 폴백.
    반환: (anchor_idxs, used_tokens).
    """
    if audit_res.get("json_ok", False):
        raw = list(audit_res.get("verified_pool_idxs", []))
    else:
        raw = list(cited_pool_idxs)[:2]

    anchors = []
    seen = set()
    used = 0
    for pi in raw:
        pi = int(pi)
        if pi in seen:
            continue
        nt = int(ntok[pi])
        if used + nt > int(max_anchor_tokens):
            continue
        seen.add(pi)
        anchors.append(pi)
        used += nt
    return anchors, int(used)


def load_locked_minilm(device="cuda", paras=None):
    """P2 잠금 MiniLM-MDR-16K 체크포인트 로드 (읽기 전용).

    paras 가 주어지면 Demb 도 함께 인코딩해 (ml, Demb, tau) 를 반환하고, None 이면 (ml, None, tau) 반환.
    """
    locked_p = E.P2_WORK + "/tune/locked_p2_config.json"
    locked = E.jload(locked_p)
    ml_cfg = locked["minilm_16k"]
    ckpt_p = str(ml_cfg["ckpt"])
    tau = float(ml_cfg["tau"])

    ml = Q2.MiniLM16K(device=device)
    ml.model.load_state_dict(torch.load(ckpt_p, map_location=device))
    ml.model.eval()
    Demb = ml.doc_matrix(paras, bs=256) if paras is not None else None
    return ml, Demb, tau


@torch.no_grad()
def _dense_cosine_for_query(scorer, question, ev_pairs, Demb):
    """MiniLM16K 로 단일 (question, ev_pairs) 질의 임베딩 후 Demb 코사인 점수 [N] 반환."""
    ml = scorer.ml
    qe = ml.query_matrix([(str(question), list(ev_pairs))], bs=1, count=False)[0]
    return (qe @ Demb.T).float().cpu().numpy()


@torch.no_grad()
def beam_search_continue_from_anchors(ctx, scorer, qi, valid_new, anchor_idxs, steps=2, B=4):
    """valid_new(pool_p1 제외) 위에서 anchor_idxs 루트로부터 steps=2, B=4 빔 전개.

    반환: [(new_only_tuple, full_path_tuple, cum_logprob), ...] (cum_logprob 내림차순).
    """
    valid_arr = np.asarray(valid_new, dtype=bool)
    if not valid_arr.any():
        return []

    roots = [tuple(int(x) for x in anchor_idxs)]
    if len(anchor_idxs) >= 2:
        r_last = (int(anchor_idxs[-1]),)
        if r_last not in roots:
            roots.append(r_last)

    dev = scorer.Demb.device if hasattr(scorer, "Demb") and scorer.Demb is not None else "cpu"
    valid_t = torch.as_tensor(valid_arr, device=dev, dtype=torch.bool)
    beams = [(r, len(r), 0.0) for r in roots]

    for _st in range(int(steps)):
        if not beams:
            break
        L = scorer.logits([(qi, path) for path, _rlen, _lp in beams]).float()
        cand_mask = valid_t.unsqueeze(0).expand(len(beams), -1).clone()
        for row_i, (path, _rlen, _lp) in enumerate(beams):
            if path:
                cand_mask[row_i, torch.as_tensor(path, dtype=torch.long, device=dev)] = False
        L = L.masked_fill(~cand_mask, -1e9)
        logp = torch.log_softmax(L, dim=1)
        tv, ti = torch.topk(logp, min(int(B), L.shape[1]), dim=1)
        tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
        has_any = cand_mask.any(1).cpu().numpy()
        nxt = []
        for row_i, (path, rlen, lp) in enumerate(beams):
            if not has_any[row_i]:
                continue
            for v, ix in zip(tv[row_i], ti[row_i]):
                if v <= -1e8:
                    continue
                nxt.append((path + (int(ix),), rlen, lp + float(v)))
        nxt.sort(key=lambda x: (-x[2], x[0]))
        beams = nxt[:int(B)]

    return [(path[rlen:], path, float(lp)) for path, rlen, lp in beams]


def build_bm25_query(question, missing_query, verified_steps=None):
    """#148/#149: 1홉 고유명사 IDF 오염 방지를 위해 missing_query 단독 사용(비불용어 < 2일 때만 verified_steps+Q 폴백)."""
    mq = str(missing_query or "").strip()
    if len(D2.tokenize_bm25(mq)) >= 2:
        return mq
    vfacts = " ".join(
        str(st.get("fact", "")).strip()
        for st in (verified_steps or [])
        if isinstance(st, dict) and st.get("fact")
    ).strip()
    return (" ".join(x for x in (vfacts, str(question or "").strip(), mq) if x)).strip()


def re_retrieve_missing_link(ctx, scorer, qi, pool_p1, anchor_idxs, missing_query,
                             q0_sim_row, mode, alpha, budget=2048, verified_steps=None,
                             k_keep=0, max_keep_tokens=1100):
    """SPEC §2 Stage C.2~C.4: 앵커(+상위 k_keep 빔) 보존 + 방해 꼬리 축출 + 미열람 1M 서고 재회수 (총 토큰 <= budget).

    - 질의 조건화(s_dense, s_bm25, s_comb, beam_search_continue_from_anchors, valid_new[pool_p1]=False)는
      오직 anchor_idxs(P_anchor) 만 사용한다.
    - 작업기억 초기화(P_keep)는 dedup(list(anchor_idxs) + list(pool_p1[:k_keep])) 를 누적 <= min(W, max_keep_tokens)
      상한으로 담은 뒤, 잔여 예산을 valid_new(미열람 1M 서고) 에서 채운다.
    반환: (pool_p2, used_tokens).
    """
    if mode not in ("single_hybrid", "beam2_hybrid"):
        raise ValueError("지원하지 않는 P3 재회수 모드: %s" % (mode,))

    W = int(budget)
    keep_cap = min(W, int(max_keep_tokens))
    ntok = ctx.ntok
    valid_new = ctx.cand["1m"][qi].copy()
    if pool_p1:
        valid_new[list(set(int(x) for x in pool_p1))] = False

    q_text = str(ctx.qs[qi]["question"])
    mq_text = str(missing_query or "").strip()

    # 1) s_dense (오직 P_anchor 기반)
    if len(anchor_idxs) >= 2:
        ev_rev = [(ctx.paras[p]["title"], ctx.paras[p]["text"]) for p in reversed(anchor_idxs)]
        ev_last = [(ctx.paras[anchor_idxs[-1]]["title"], ctx.paras[anchor_idxs[-1]]["text"])]
        s_rev = _dense_cosine_for_query(scorer, q_text, ev_rev, scorer.Demb)
        s_last = _dense_cosine_for_query(scorer, q_text, ev_last, scorer.Demb)
        s_dense = np.maximum(s_rev, s_last)
    elif len(anchor_idxs) == 1:
        ev1 = [(ctx.paras[anchor_idxs[0]]["title"], ctx.paras[anchor_idxs[0]]["text"])]
        s_dense = _dense_cosine_for_query(scorer, q_text, ev1, scorer.Demb)
    else:
        q0_arr = np.asarray(q0_sim_row, dtype=np.float64)
        if mq_text:
            s_mq = _dense_cosine_for_query(scorer, (q_text + " " + mq_text).strip(), [], scorer.Demb)
            s_dense = np.maximum(q0_arr, s_mq)
        else:
            s_dense = q0_arr

    # 2) s_bm25 (#149: missing_query 단독 질의) & z-score 결합
    bm25_q = build_bm25_query(q_text, mq_text, verified_steps=verified_steps)
    s_bm25 = ctx.bm25.score(bm25_q)
    s_comb = combine_ml_bm25_scores(s_dense, s_bm25, valid_new, float(alpha))

    # 3) P_keep = dedup(P_anchor + pool_p1[:k_keep]) 보존 (<= min(W, max_keep_tokens)) 후 잔여 예산 채움
    selected = []
    seen = set()
    used = 0
    k_keep_int = max(0, int(k_keep))
    keep_cands = list(anchor_idxs) + (list(pool_p1[:k_keep_int]) if (k_keep_int > 0 and pool_p1) else [])
    for pi in keep_cands:
        pi = int(pi)
        if pi in seen:
            continue
        nt = int(ntok[pi])
        if used + nt > keep_cap:
            continue
        seen.add(pi)
        selected.append(pi)
        used += nt

    if mode == "beam2_hybrid" and used < W:
        conts = beam_search_continue_from_anchors(ctx, scorer, qi, valid_new, anchor_idxs, steps=2, B=4)
        for new_only, _full, _lp in conts:
            for p in new_only:
                p = int(p)
                if p in seen or not valid_new[p]:
                    continue
                nt = int(ntok[p])
                if used + nt > W:
                    continue
                seen.add(p)
                selected.append(p)
                used += nt

    if used < W - 100:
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

    return selected, int(used)
