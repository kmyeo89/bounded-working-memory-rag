"""풀링 코퍼스 문단 그래프 간선 구성 (SPRINT1_SPEC §5-3).

비누출 원칙: 이 모듈은 오직 (제목, 본문) 문자열 목록만 입력으로 받는다. 문항 소속, 정답 여부, 지지 라벨,
문단 묶음 정보에는 접근하지 않는다 (verify_s0_s1.py가 소스 텍스트에서 금지 식별자를 검사한다).

간선: (1) 문단 A 본문에 문단 B 제목(괄호 설명어 제거·정규화)이 나타나면 A-B,
      (2) 정규화 제목이 같은 문단끼리 연결. 무방향 인접 목록(CSR)으로 저장한다.
제외: 코퍼스 문단의 1% 이상에 등장하는 허브 제목, 1토큰 일반어(불용어·길이<3) 제목.
"""
import re

import numpy as np

from env_setup import norm_text
from bm25 import STOPWORDS

_PAREN = re.compile(r"\s*\([^)]*\)")


def clean_title(title):
    return norm_text(_PAREN.sub("", title))


def build_edges(titles, texts, hub_frac=0.01, max_group=20):
    n = len(titles)
    ctitles = [clean_title(t) for t in titles]
    title_map = {}
    for i, ct in enumerate(ctitles):
        if ct:
            title_map.setdefault(ct, []).append(i)
    lens = sorted({len(ct.split()) for ct in title_map})
    mention_docs = {}
    for a in range(n):
        toks = norm_text(texts[a]).split()
        seen = set()
        for L in lens:
            for s in range(0, len(toks) - L + 1):
                ph = " ".join(toks[s:s + L])
                if ph in title_map and ph not in seen:
                    seen.add(ph)
        for ph in seen:
            mention_docs.setdefault(ph, []).append(a)
    hub_cut = max(2, int(hub_frac * n))
    excluded_hub = 0
    excluded_generic = 0
    edges = set()
    for ph, docs in mention_docs.items():
        toks = ph.split()
        if len(toks) == 1 and (toks[0] in STOPWORDS or len(toks[0]) < 3):
            excluded_generic += 1
            continue
        if len(docs) > hub_cut:
            excluded_hub += 1
            continue
        targets = title_map[ph][:max_group]
        for a in docs:
            for b in targets:
                if a != b:
                    edges.add((min(a, b), max(a, b)))
    same_title_pairs = 0
    for ph, grp in title_map.items():
        g = grp[:max_group]
        for x in range(len(g)):
            for y in range(x + 1, len(g)):
                edges.add((g[x], g[y]))
                same_title_pairs += 1
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    indptr = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        indptr[i + 1] = indptr[i] + len(adj[i])
    indices = np.zeros(indptr[-1], dtype=np.int32)
    for i in range(n):
        indices[indptr[i]:indptr[i + 1]] = sorted(adj[i])
    stats = {
        "nodes": n, "undirected_edges": len(edges), "hub_titles_excluded": excluded_hub,
        "generic_titles_excluded": excluded_generic, "same_title_pairs": same_title_pairs,
        "mean_degree": float(2 * len(edges) / max(1, n)),
        "nodes_with_edge": int((np.diff(indptr) > 0).sum()),
    }
    return indptr, indices, stats


def neighbors_of(indptr, indices, nodes):
    out = set()
    for a in nodes:
        out.update(indices[indptr[a]:indptr[a + 1]].tolist())
    out.difference_update(nodes)
    return out
