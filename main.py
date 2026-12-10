# Shortest Path Blitz: single-source shortest paths, fastest solver wins.
#
# Reads one case from /input/<id>.in, writes answers to /output/<id>.out.
# Python 3.13, standard library only.
#
# Strategy
#   * Queries grouped by source in one pass; duplicate (s, t) pairs
#     answered once.
#   * Edges packed into single ints (weight << 15 | neighbour, N < 2**15)
#     and heap entries packed the same way (distance << 15 | node), so
#     neither adjacency nor heap ever allocates tuples.
#   * Per source: a full Dijkstra run when the source asks for many
#     targets (no per-pop target check), otherwise an early-stop run
#     that ends when its last target settles.
#   * Few distinct pairs on a large graph: bidirectional Dijkstra per
#     pair, which explores a fraction of the one-way search.
#   * Tiny integer weights: circular-bucket Dial (bucket count
#     max_w + 1; queued distances always lie within max_w of the
#     distance being settled), jumping over empty distance ranges.
#   * If distinct targets are far fewer than distinct sources, the
#     search runs on the reversed graph from each target instead.
#   * Distances in a fresh list per source when sources are few, else
#     one reusable list reset via the touched nodes.
#   * Exact Python ints everywhere (answers pass 2**53).

import gc
import os
import sys
from heapq import heappop, heappush

INF = 1 << 62
MASK = 32767


def find_io():
    """Return (input_path, output_path) for this run.

    The harness mounts the case at /input and the answers at /output, and
    also stands each mount in for itself in the environment
    (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR): in a container those are
    /input and /output; on the process driver they are the host dirs.
    Reading the variables first works on both drivers.
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    ins = [n for n in names if n.endswith(".in")]
    if ins:
        stem = ins[0][:-3]
        return os.path.join(in_dir, ins[0]), os.path.join(out_dir, stem + ".out")
    return None, None


def main():
    gc.disable()
    inpath, outpath = find_io()
    if inpath is None:
        data = sys.stdin.buffer.read()
    else:
        with open(inpath, "rb") as f:
            data = f.read()
    nums = list(map(int, data.split()))
    if not nums:
        if outpath is not None:
            open(outpath, "w").close()
        return
    n, m, q = nums[0], nums[1], nums[2]
    base = 3
    us = nums[base:base + 3 * m:3]
    vs = nums[base + 1:base + 3 * m:3]
    ws = nums[base + 2:base + 3 * m:3]
    max_w = max(ws) if ws else 0
    base = 3 + 3 * m
    ss = nums[base:base + 2 * q:2]
    ts = nums[base + 1:base + 2 * q:2]
    del nums, data

    # ---- group queries by source, deduplicate (s, t) pairs ----
    by_src = {}
    for qi, (s, t) in enumerate(zip(ss, ts)):
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [qi]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [qi]
            else:
                lst.append(qi)
    pairs = sum(len(d) for d in by_src.values())
    ans = [-1] * q
    if m == 0:
        for s, targets in by_src.items():
            lst = targets.get(s)
            if lst is not None:
                for qi in lst:
                    ans[qi] = 0
        write_out(ans, outpath)
        return
    push = heappush
    pop = heappop

    # ---- few pairs on a large graph: bidirectional per pair ----
    if pairs <= 64 and n >= 3000:
        adj = [[] for _ in range(n)]
        radj = [[] for _ in range(n)]
        for u, v, w in zip(us, vs, ws):
            adj[u].append((w << 15) | v)
            radj[v].append((w << 15) | u)
        df = [INF] * n
        db = [INF] * n
        for s, targets in by_src.items():
            for t, lst in targets.items():
                if s == t:
                    d = 0
                else:
                    tf = [s]
                    tb = [t]
                    df[s] = 0
                    db[t] = 0
                    hf = [s]
                    hb = [t]
                    mu = INF
                    while hf and hb:
                        if (hf[0] >> 15) <= (hb[0] >> 15):
                            x = pop(hf)
                            du = x >> 15
                            u = x & 32767
                            if du != df[u]:
                                continue
                            if du + (hb[0] >> 15) >= mu:
                                break
                            other = db[u]
                            if other != INF and du + other < mu:
                                mu = du + other
                            for e in adj[u]:
                                nd = du + (e >> 15)
                                v = e & 32767
                                old = df[v]
                                if nd < old:
                                    df[v] = nd
                                    push(hf, (nd << 15) | v)
                                    if old == INF:
                                        tf.append(v)
                                    other = db[v]
                                    if other != INF and nd + other < mu:
                                        mu = nd + other
                        else:
                            x = pop(hb)
                            du = x >> 15
                            u = x & 32767
                            if du != db[u]:
                                continue
                            if du + (hf[0] >> 15) >= mu:
                                break
                            other = df[u]
                            if other != INF and du + other < mu:
                                mu = du + other
                            for e in radj[u]:
                                nd = du + (e >> 15)
                                v = e & 32767
                                old = db[v]
                                if nd < old:
                                    db[v] = nd
                                    push(hb, (nd << 15) | v)
                                    if old == INF:
                                        tb.append(v)
                                    other = df[v]
                                    if other != INF and nd + other < mu:
                                        mu = nd + other
                    d = -1 if mu == INF else mu
                    for v in tf:
                        df[v] = INF
                    for v in tb:
                        db[v] = INF
                for qi in lst:
                    ans[qi] = d
        write_out(ans, outpath)
        return

    # ---- direction: search from the rarer endpoint kind ----
    reverse = False
    if len(by_src) > 64:
        distinct_t = set()
        for d in by_src.values():
            distinct_t.update(d)
        if len(distinct_t) * 2 < len(by_src):
            reverse = True
    if reverse:
        by_tgt = {}
        for s, targets in by_src.items():
            for t, lst in targets.items():
                d = by_tgt.get(t)
                if d is None:
                    by_tgt[t] = {s: lst}
                else:
                    d[s] = lst
        by_src = by_tgt
        us, vs = vs, us

    # ---- packed adjacency ----
    adj = [[] for _ in range(n)]
    for u, v, w in zip(us, vs, ws):
        adj[u].append((w << 15) | v)
    del us, vs, ws, ss, ts

    fresh = len(by_src) * n <= 2_000_000
    dist = [INF] * n
    touched = []

    if max_w <= 1024:
        # ---- circular-bucket Dial ----
        size = max_w + 1
        buckets = [[] for _ in range(size)]
        for s, tg in by_src.items():
            rem = len(tg)
            dist[s] = 0
            touched.append(s)
            buckets[0].append(s)
            bheap = [0]
            while bheap:
                curd = pop(bheap)
                b = buckets[curd % size]
                while b:
                    u = b.pop()
                    if dist[u] != curd:
                        continue
                    lst = tg.get(u)
                    if lst is not None:
                        for qi in lst:
                            ans[qi] = curd
                        del tg[u]
                        rem -= 1
                        if rem == 0:
                            break
                    for e in adj[u]:
                        nd = curd + (e >> 15)
                        v = e & 32767
                        old = dist[v]
                        if nd < old:
                            dist[v] = nd
                            if old == INF:
                                touched.append(v)
                            nb = buckets[nd % size]
                            if not nb:
                                push(bheap, nd)
                            nb.append(v)
                if rem == 0:
                    for bb in buckets:
                        del bb[:]
                    break
            for v in touched:
                dist[v] = INF
            del touched[:]
        write_out(ans, outpath)
        return

    # ---- delta-stepping for bounded weights, many-target sources ----
    if max_w <= 4_000_000:
        kshift = 10 if max_w <= 30000 else 12
        for s, targets in by_src.items():
            if len(targets) * 8 <= n:
                continue
            dist = [INF] * n
            dist[s] = 0
            buckets = {0: [s]}
            bheap = [0]
            while bheap:
                bi = pop(bheap)
                b = buckets.get(bi)
                if not b:
                    continue
                while b:
                    u = b.pop()
                    du = dist[u]
                    if du >> kshift != bi:
                        continue
                    for e in adj[u]:
                        nd = du + (e >> 15)
                        v = e & 32767
                        if nd < dist[v]:
                            dist[v] = nd
                            nb_i = nd >> kshift
                            nb = buckets.get(nb_i)
                            if nb is None:
                                buckets[nb_i] = [v]
                                push(bheap, nb_i)
                            else:
                                nb.append(v)
            for t, lst in targets.items():
                d = dist[t]
                if d != INF:
                    for qi in lst:
                        ans[qi] = d
            targets.clear()
        by_src = {s: t for s, t in by_src.items() if t}
        if not by_src:
            write_out(ans, outpath)
            return

    # ---- packed-heap Dijkstra, full or early-stop per source ----
    for s, targets in by_src.items():
        if fresh:
            dist = [INF] * n
        dist[s] = 0
        heap = [s]
        if len(targets) * 8 > n or len(by_src) > 64:
            if not fresh:
                touched.append(s)
            while heap:
                x = pop(heap)
                du = x >> 15
                u = x & 32767
                if du != dist[u]:
                    continue
                for e in adj[u]:
                    nd = du + (e >> 15)
                    v = e & 32767
                    old = dist[v]
                    if nd < old:
                        dist[v] = nd
                        if not fresh and old == INF:
                            touched.append(v)
                        push(heap, (nd << 15) | v)
            for t, lst in targets.items():
                d = dist[t]
                if d != INF:
                    for qi in lst:
                        ans[qi] = d
            if not fresh:
                for v in touched:
                    dist[v] = INF
                del touched[:]
        else:
            tg = targets
            rem = len(tg)
            if not fresh:
                touched.append(s)
            while heap:
                x = pop(heap)
                du = x >> 15
                u = x & 32767
                if du != dist[u]:
                    continue
                lst = tg.get(u)
                if lst is not None:
                    for qi in lst:
                        ans[qi] = du
                    del tg[u]
                    rem -= 1
                    if rem == 0:
                        break
                for e in adj[u]:
                    nd = du + (e >> 15)
                    v = e & 32767
                    old = dist[v]
                    if nd < old:
                        dist[v] = nd
                        if not fresh and old == INF:
                            touched.append(v)
                        push(heap, (nd << 15) | v)
            if not fresh:
                for v in touched:
                    dist[v] = INF
                del touched[:]
    write_out(ans, outpath)


def write_out(ans, outpath):
    out = "\n".join(map(str, ans)) + "\n"
    if outpath is None:
        sys.stdout.write(out)
        return
    parent = os.path.dirname(outpath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(outpath, "w") as f:
        f.write(out)


if __name__ == "__main__":
    main()
