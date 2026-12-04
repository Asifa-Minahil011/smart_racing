"""Kruskal's minimum spanning tree (Act 4 backbone). Owner: Person B.

Used on an UNDIRECTED candidate road set. The candidate graph must be
connected; otherwise the result is a minimum spanning forest, which this
function reports through `connected=False` instead of pretending it is a tree.
"""
from dataclasses import dataclass

from src.counters import notify


class UnionFind:
    """Disjoint sets with path compression and union by size.
    find/union: amortised O(alpha(n)) (practically constant)."""

    def __init__(self, items):
        self.parent = {x: x for x in items}
        self.size = {x: 1 for x in items}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:           # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


@dataclass
class MSTResult:
    edges: list          # chosen (u, v, weight), in the order they were added
    total: float
    connected: bool      # True: a spanning TREE (V-1 edges); False: a forest
    examined: int        # candidate edges looked at
    rejected: int        # edges skipped because they would close a cycle


def kruskal(vertices, candidates, counters=None, observer=None):
    """Kruskal's algorithm.

    vertices   : iterable of hashable vertex ids
    candidates : iterable of (u, v, weight) UNDIRECTED edges, weight >= 0

    Sort the candidates by (weight, min(u,v), max(u,v)) so ties are
    deterministic, then add each edge that joins two different components.
    Correctness: the cut property - the lightest edge crossing any cut that
    respects the chosen edges belongs to some MST.
    Time O(E log E) for the sort + O(E alpha(V)) for union-find; space O(V+E).
    """
    vertices = list(vertices)
    uf = UnionFind(vertices)
    ordered = sorted(((w, min(u, v), max(u, v)) for u, v, w in candidates))
    chosen, total, rejected = [], 0.0, 0
    for w, u, v in ordered:
        if w < 0:
            raise ValueError("edge weights must be non-negative")
        if counters:
            counters.edges_examined += 1
        if uf.union(u, v):
            chosen.append((u, v, w))
            total += w
            notify(observer, "mst_add", u=u, v=v, weight=w)
        else:
            rejected += 1
            notify(observer, "mst_reject", u=u, v=v, weight=w)
    connected = len(chosen) == max(0, len(vertices) - 1)
    return MSTResult(chosen, total, connected, len(ordered), rejected)
