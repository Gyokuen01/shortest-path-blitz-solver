"""Shortest Path Blitz solver: grouped Dijkstra with early stop.

Reads the single case file from /input/<id>.in and writes one answer per
query to /output/<id>.out. (When /input is absent, the case is read from
standard input and the answers go to standard output, so the solver can
also be exercised locally without the grading sandbox.)

Input format: N M Q, then M lines "u v w" (directed edge u -> v of
non-negative integer weight w), then Q lines "s t" (query). Nodes are
numbered 0..N-1. For each query the answer is the least total weight of
a directed path from s to t, or -1 when t is unreachable from s.

Speed is the whole game here, so the solver:

* parses all integers at once with map(int, bytes.split()),
* packs each edge into a single int (weight << 15 | target) so the
  adjacency lists hold plain ints instead of tuples,
* groups queries by source and runs Dijkstra once per distinct source,
  de-duplicating repeated (source, target) pairs,
* stops each search the moment every target asked from that source is
  settled, instead of exploring the whole reachable set,
* reuses one distance array across sources with a per-source stamp, so
  a run with hundreds of sources never pays to clear N entries per
  source, and binds the heap operations to locals for the hot loop,
* answers s == t as 0 without searching, and takes a shortcut when the
  graph has no edges at all.

Python 3.13, standard library only.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62
MASK15 = (1 << 15) - 1


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    n, m, q = nums[0], nums[1], nums[2]
    pos = 3

    # Adjacency: adj[u] is a list of packed edges (w << 15) | v.
    # Nodes are numbered 0..N-1, so N < 2**15 and the packing is exact.
    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = nums[pos]
        v = nums[pos + 1]
        w = nums[pos + 2]
        pos += 3
        adj[u].append((w << 15) | v)

    # Group queries by source; within a source, by target, keeping the
    # list of answer positions for each distinct (source, target) pair.
    by_source = {}
    for i in range(q):
        s = nums[pos]
        t = nums[pos + 1]
        pos += 2
        targets = by_source.get(s)
        if targets is None:
            by_source[s] = {t: [i]}
        else:
            slots = targets.get(t)
            if slots is None:
                targets[t] = [i]
            else:
                slots.append(i)

    ans = [-1] * q

    if m == 0:
        # No edges: only s == t is reachable, at distance 0.
        for s, targets in by_source.items():
            slots = targets.get(s)
            if slots is not None:
                for i in slots:
                    ans[i] = 0
        return "\n".join(map(str, ans)) + "\n"

    pop = heappop
    push = heappush
    dist = [INF] * n
    seen = [0] * n
    mark = 0
    for s, targets in by_source.items():
        slots = targets.pop(s, None)
        if slots is not None:
            for i in slots:
                ans[i] = 0
            if not targets:
                continue
        mark += 1
        seen[s] = mark
        dist[s] = 0
        heap = [(0, s)]
        remaining = len(targets)
        while heap:
            d, u = pop(heap)
            if seen[u] != mark or d != dist[u]:
                continue
            slots = targets.pop(u, None)
            if slots is not None:
                for i in slots:
                    ans[i] = d
                remaining -= 1
                if remaining == 0:
                    break
            for e in adj[u]:
                v = e & MASK15
                nd = d + (e >> 15)
                if seen[v] != mark:
                    seen[v] = mark
                    dist[v] = nd
                    push(heap, (nd, v))
                elif nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))

    return "\n".join(map(str, ans)) + "\n"


def main():
    in_path = None
    out_path = None
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    if names:
        name = names[0]
        in_path = os.path.join("/input", name)
        stem = name[:-3] if name.endswith(".in") else os.path.splitext(name)[0]
        out_path = os.path.join("/output", stem + ".out")
        with open(in_path, "rb") as f:
            data = f.read()
    else:
        data = sys.stdin.buffer.read()
    text = solve(data)
    if out_path is not None:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w", encoding="ascii") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
