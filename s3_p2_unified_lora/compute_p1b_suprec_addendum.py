"""Sprint 3 P1b SupRec 부록 CPU 재집계 (읽기 전용, 기존 P1 파일 미수정, 원문 출력 금지).

배경: working_memory_s3_p1/s3p1_runner.py:392 에서 aggregate_p1b_chains 집계 시 pid2pool={} 로 전달되어
p1b_{top1_chain,vote_majority,vote_weighted}_n600.jsonl 의 sup_rec/sup_prec/sup_f1/joint_em 이 0.0 으로 기록됐다.
본 스크립트는 p1b_chains_n600.jsonl 의 실제 체인별 pool_idxs -> P0001..P0004 매핑을 복원해
실제 sup_em, sup_f1, sup_prec, sup_rec, joint_em, opened_sup_rec 을 재집계하여
${SLPM_ARCHIVE_ROOT:-./data}/working_memory_s3_p1/P1B_SUPREC_ADDENDUM.json 에 저장한다.
"""
import math
import os
import time

import numpy as np

import env_setup as E
import s3p2_qa_metrics as M
from metrics.answer import AnswerMetric, normalize_answer
from metrics.support import SupportMetric

INVALID_ANSWERS = {"", "unknown"}


def _is_valid(ans):
    return normalize_answer(str(ans)) not in INVALID_ANSWERS and str(ans).strip().lower() != "unknown"


def _pid2pool_from_chain(pool_idxs):
    return {"P%04d" % (k + 1): int(pi) for k, pi in enumerate(pool_idxs)}


def _map_cites(cites, pid2pool):
    out = []
    for k, c in enumerate(cites):
        out.append(pid2pool.get(c, -1 - k))
    return out


def _score_sup(pred_pool_idxs, gold_chain_pool, em):
    sm = SupportMetric()
    sm(pred_pool_idxs, gold_chain_pool)
    sem, sf1 = sm.get_metric()
    sp, sr = sm._total_precision, sm._total_recall
    jem = 1.0 if (em >= 1.0 and sem >= 1.0) else 0.0
    return {"sup_em": float(sem), "sup_f1": float(sf1), "sup_prec": float(sp),
            "sup_rec": float(sr), "joint_em": float(jem)}


def _agg_slice(rows):
    if not rows:
        return None
    keys = ("em", "f1", "sup_em", "sup_f1", "sup_prec", "sup_rec", "joint_em",
            "opened_sup_rec", "opened_complete", "awm_sup_rec", "awm_complete")
    out = {"n": len(rows)}
    for k in keys:
        if k in rows[0]:
            out[k] = float(np.mean([r[k] for r in rows])) * 100.0
    return out


def _summarize(rows, mem_map):
    out = {"overall": _agg_slice(rows), "by_hop": {}}
    for h in (2, 3, 4):
        sub = [r for r in rows if r["hop"] == h]
        if sub:
            out["by_hop"][str(h)] = _agg_slice(sub)
    sub34 = [r for r in rows if r["hop"] in (3, 4)]
    if sub34:
        out["by_hop"]["3+4"] = _agg_slice(sub34)
    if mem_map:
        nm = [r for r in rows if mem_map.get(r["qid"], 0.0) < 1.0]
        if nm:
            out["non_memorized"] = _agg_slice(nm)
            nm34 = [r for r in nm if r["hop"] in (3, 4)]
            if nm34:
                out["non_memorized_3+4"] = _agg_slice(nm34)
    return out


def main():
    t0 = time.time()
    p1_raw = E.S3P1_WORK + "/raw"
    chains_path = p1_raw + "/p1b_chains_n600.jsonl"
    chain_recs = E.load_jsonl(chains_path)
    hold_qs = E.jload(E.S1_PRIVATE + "/holdout_eval.json")
    hold_pool = E.jload(E.S1_PRIVATE + "/holdout_eval_pool.json")
    paras = hold_pool if isinstance(hold_pool, list) else hold_pool["paragraphs"]
    n_pool = len(paras)
    mem_map = M.load_s2_non_memorized_map()

    q_by_qid = {q["qid"]: q for q in hold_qs}
    by_qid = {}
    for r in chain_recs:
        by_qid.setdefault(r["qid"], []).append(r)
    assert len(hold_qs) == 600 and len(by_qid) == 600 and len(chain_recs) == 2400

    # 1. 개별 체인(2,400행)의 pid2pool 복원 재검산 (저장된 sup_rec/sup_f1 과 비트 일치 검증)
    max_chain_err = 0.0
    per_rank_rows = {rk: [] for rk in range(4)}
    for r in chain_recs:
        q = q_by_qid[r["qid"]]
        pidxs = [int(x) for x in r["pool_idxs"]]
        assert all(0 <= pi < n_pool for pi in pidxs)
        p2p = _pid2pool_from_chain(pidxs)
        sc = _score_sup(_map_cites(r.get("citations", []), p2p), q["chain_pool"], float(r["em"]))
        for k in ("sup_em", "sup_f1", "sup_prec", "sup_rec", "joint_em"):
            max_chain_err = max(max_chain_err, abs(sc[k] - float(r[k])))
        per_rank_rows[int(r["chain_rank"])].append({
            "qid": r["qid"], "hop": int(r["hop"]), "em": float(r["em"]), "f1": float(r["f1"]),
            "awm_sup_rec": float(r["active_wm_sup_rec"]), "awm_complete": float(r["active_wm_complete"]),
            "opened_sup_rec": float(r["opened_sup_rec"]), "opened_complete": float(r["opened_complete"]),
            **sc,
        })
    assert max_chain_err < 1e-12, "개별 체인 SupRec 재검산 오차: %g" % max_chain_err

    # 2. 기존 p1b_{top1_chain, vote_majority, vote_weighted}_n600.jsonl 로드(읽기 전용 대조)
    stored = {}
    for mk in ("p1b_top1_chain", "p1b_vote_majority", "p1b_vote_weighted"):
        stored[mk] = {r["qid"]: r for r in E.load_jsonl("%s/%s_n600.jsonl" % (p1_raw, mk))}

    # 3. 3종 집계별 실제 pid2pool 기반 SupRec / Joint EM 재계산
    #    - winning_chain_citations: 대표 승리 체인의 citations 를 그 체인의 pid2pool 로 매핑 (s3p1_runner:392 직접 보정)
    #    - winning_group_union_citations: 승리 답에 투표한 모든 체인들의 인용 풀 색인 합집합 (보조)
    res_win = {mk: [] for mk in stored}
    res_union = {mk: [] for mk in stored}
    em_f1_mismatch = 0

    for q in hold_qs:
        qid = q["qid"]
        cs = sorted(by_qid[qid], key=lambda r: int(r["chain_rank"]))
        gold_chain = q["chain_pool"]
        gold_set = set(gold_chain)
        union_pool = sorted({int(pi) for r in cs for pi in r["pool_idxs"]})
        union_set = set(union_pool)
        op_rec = len(gold_set & union_set) / max(1, len(gold_set))
        op_comp = 1.0 if gold_set <= union_set else 0.0

        # s3p1_metrics.aggregate_p1b_chains 와 100% 동일 투표 규칙
        groups = {}
        max_lp = max(float(r["beam_logprob"]) for r in cs)
        for r in cs:
            a = str(r.get("answer_pred", "")).strip()
            if not _is_valid(a):
                continue
            key = normalize_answer(a)
            g = groups.setdefault(key, {
                "count": 0, "best_lp": -math.inf, "best_rank": 10 ** 9, "raw": a,
                "best_rec": None, "members": [], "w": 0.0,
            })
            g["count"] += 1
            g["members"].append(r)
            lp = float(r["beam_logprob"])
            rk = int(r["chain_rank"])
            if (lp, -rk) > (g["best_lp"], -g["best_rank"]):
                g["best_lp"], g["best_rank"], g["raw"], g["best_rec"] = lp, rk, a, r
            conf = r.get("confidence", None)
            conf = 0.5 if conf is None else float(conf) / 100.0
            g["w"] += math.exp(lp - max_lp) * conf

        def pick_group(score_fn):
            if not groups:
                return None
            return max(groups.values(), key=lambda g: (score_fn(g), g["best_lp"], -g["best_rank"]))

        picks = {
            "p1b_top1_chain": (cs[0], [cs[0]]),
            "p1b_vote_majority": (
                (g["best_rec"], g["members"]) if (g := pick_group(lambda x: x["count"])) is not None else (None, [])
            ),
            "p1b_vote_weighted": (
                (g["best_rec"], g["members"]) if (g := pick_group(lambda x: x["w"])) is not None else (None, [])
            ),
        }

        for mk, (win_rec, members) in picks.items():
            st = stored[mk][qid]
            ans = str(win_rec["answer_pred"]).strip() if win_rec is not None else "unknown"
            am = AnswerMetric()
            am(ans, [q["answer"]] + list(q.get("aliases", [])))
            em, f1 = am.get_metric()
            if abs(em - float(st["em"])) > 1e-9 or abs(f1 - float(st["f1"])) > 1e-9:
                em_f1_mismatch += 1

            # 대표 승리 체인 인용 매핑
            if win_rec is not None:
                p2p_win = _pid2pool_from_chain(win_rec["pool_idxs"])
                pred_win = _map_cites(win_rec.get("citations", []), p2p_win)
                awm_set = set(int(x) for x in (cs[0]["pool_idxs"] if mk == "p1b_top1_chain" else union_pool))
            else:
                pred_win = []
                awm_set = set(int(x) for x in union_pool)
            sc_win = _score_sup(pred_win, gold_chain, em)
            awm_rec = len(gold_set & awm_set) / max(1, len(gold_set))
            awm_comp = 1.0 if gold_set <= awm_set else 0.0

            res_win[mk].append({
                "qid": qid, "hop": int(q["hop"]), "em": float(em), "f1": float(f1),
                "awm_sup_rec": float(awm_rec), "awm_complete": float(awm_comp),
                "opened_sup_rec": float(op_rec), "opened_complete": float(op_comp),
                **sc_win,
            })

            # 승리 투표 그룹 전체 체인 인용 합집합 매핑
            pred_union = []
            seen_u = set()
            for mrec in members:
                p2p_m = _pid2pool_from_chain(mrec["pool_idxs"])
                for idx_mapped in _map_cites(mrec.get("citations", []), p2p_m):
                    if idx_mapped not in seen_u:
                        seen_u.add(idx_mapped)
                        pred_union.append(idx_mapped)
            sc_u = _score_sup(pred_union, gold_chain, em)
            res_union[mk].append({
                "qid": qid, "hop": int(q["hop"]), "em": float(em), "f1": float(f1),
                "awm_sup_rec": float(awm_rec), "awm_complete": float(awm_comp),
                "opened_sup_rec": float(op_rec), "opened_complete": float(op_comp),
                **sc_u,
            })

    assert em_f1_mismatch == 0, "기존 p1b_*_n600.jsonl 과 EM/F1 불일치: %d건" % em_f1_mismatch

    out = {
        "note": "Sprint 3 P1b SupRec 부록 재집계(읽기 전용, 기존 P1 파일 미수정). s3p1_runner.py:392 의 pid2pool={} 누락을 실제 승리 체인 pool_idxs->Pxxxx 매핑으로 보정.",
        "source_files_sha256": {
            "p1b_chains_n600.jsonl": E.sha256_file(chains_path),
            "p1b_top1_chain_n600.jsonl": E.sha256_file(p1_raw + "/p1b_top1_chain_n600.jsonl"),
            "p1b_vote_majority_n600.jsonl": E.sha256_file(p1_raw + "/p1b_vote_majority_n600.jsonl"),
            "p1b_vote_weighted_n600.jsonl": E.sha256_file(p1_raw + "/p1b_vote_weighted_n600.jsonl"),
        },
        "verification": {
            "n_questions": 600,
            "n_chain_rows": 2400,
            "holdout_pool_paragraphs": n_pool,
            "per_chain_sup_recompute_max_abs_err": float(max_chain_err),
            "stored_em_f1_mismatches": int(em_f1_mismatch),
        },
        "per_chain_rank": {
            "rank_%d" % rk: _summarize(per_rank_rows[rk], mem_map) for rk in range(4)
        },
        "winning_chain_citations": {
            mk: _summarize(res_win[mk], mem_map) for mk in ("p1b_top1_chain", "p1b_vote_majority", "p1b_vote_weighted")
        },
        "winning_group_union_citations": {
            mk: _summarize(res_union[mk], mem_map) for mk in ("p1b_top1_chain", "p1b_vote_majority", "p1b_vote_weighted")
        },
        "seconds": round(time.time() - t0, 3),
    }
    out_path = E.S3P1_WORK + "/P1B_SUPREC_ADDENDUM.json"
    E.jdump(out, out_path)
    out_sha = E.sha256_file(out_path)
    summary_print = {
        "out_path": out_path,
        "sha256": out_sha,
        "verification": out["verification"],
        "winning_chain_overall": {
            mk: {k: round(v, 2) for k, v in out["winning_chain_citations"][mk]["overall"].items() if k != "n"}
            for mk in ("p1b_top1_chain", "p1b_vote_majority", "p1b_vote_weighted")
        },
        "winning_group_union_overall": {
            mk: {k: round(v, 2) for k, v in out["winning_group_union_citations"][mk]["overall"].items() if k != "n"}
            for mk in ("p1b_vote_majority", "p1b_vote_weighted")
        },
    }
    import json
    print(json.dumps(summary_print, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
