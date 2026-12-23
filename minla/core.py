"""Exact small-scale laboratory for minimum linear arrangement (MinLA).

Reconstruction from the abstract of arXiv:2612.36378 (Janfaza & Qaempanah,
submitted 22 Dec 2026): weighted static MinLA, offline dynamic MinLA with
Kendall / Spearman footrule movement prices, and tournament arrangement
rounded with QuickSort.  The authors' O(sqrt(log n)) and
O(sqrt(log n) log* n) algorithms, the signed Min UnCut reduction and the
proof of the Pelsmajer-Schaefer-Stefankovic conjecture are NOT reproduced
here; every object below is rebuilt explicitly and measured exactly at
small scale with the standard library only.

Conventions
-----------
* A weighted graph is a symmetric matrix ``w`` (list of lists of int or
  Fraction), zero diagonal, nonnegative entries.
* An ordering is a permutation of ``range(n)``; its cost is
  ``sum_{i<j} w[i][j] * |pos[i] - pos[j]|``.
* A tournament instance is a matrix ``a`` where ``a[i][j]`` is the weight
  preferring ``i`` before ``j``; the cost of an ordering is the total
  weight of violated preferences, ``sum_{i before j} a[j][i]``.
"""

from fractions import Fraction
from itertools import permutations
import math
import random


# --------------------------------------------------------------------------
# basic objects
# --------------------------------------------------------------------------

def validate_graph(w):
    n = len(w)
    for i in range(n):
        if len(w[i]) != n:
            raise ValueError("matrix must be square")
        if w[i][i] != 0:
            raise ValueError("diagonal must be zero")
        for j in range(n):
            if w[i][j] < 0:
                raise ValueError("weights must be nonnegative")
            if w[i][j] != w[j][i]:
                raise ValueError("graph matrix must be symmetric")
    return n


def arrangement_cost(w, order):
    n = len(w)
    pos = [0] * n
    for p, v in enumerate(order):
        pos[v] = p
    total = 0
    for i in range(n):
        wi = w[i]
        for j in range(i + 1, n):
            if wi[j]:
                total += wi[j] * abs(pos[i] - pos[j])
    return total


def cut_weight(w, mask):
    """Total weight of edges with exactly one endpoint in ``mask``."""
    n = len(w)
    total = 0
    for i in range(n):
        if mask >> i & 1:
            wi = w[i]
            for j in range(n):
                if not (mask >> j & 1):
                    total += wi[j]
    return total


def all_cuts(w):
    n = len(w)
    return [cut_weight(w, mask) for mask in range(1 << n)]


def cost_via_cuts(w, order):
    """Cost = sum of cut weights of the proper nonempty prefixes."""
    cuts = all_cuts(w)
    mask = 0
    total = 0
    for v in order[:-1]:
        mask |= 1 << v
        total += cuts[mask]
    return total


# --------------------------------------------------------------------------
# exact solvers and lower bounds
# --------------------------------------------------------------------------

def exact_optimum(w):
    """Subset DP over prefixes: dp[S] = min sum of prefix cuts inside S.

    O(n 2^n) transitions after O(n 2^n) cut precomputation.  Returns
    (cost, order).  Ties broken by smallest vertex index, deterministically.
    """
    n = validate_graph(w)
    if n == 0:
        return 0, []
    cuts = all_cuts(w)
    full = (1 << n) - 1
    INF = None
    dp = [INF] * (1 << n)
    parent = [-1] * (1 << n)
    dp[0] = 0
    for mask in range(1 << n):
        if dp[mask] is None:
            continue
        for v in range(n):
            if mask >> v & 1:
                continue
            new = mask | (1 << v)
            add = cuts[new] if new != full else 0
            cand = dp[mask] + add
            if dp[new] is None or cand < dp[new]:
                dp[new] = cand
                parent[new] = v
    order = []
    mask = full
    while mask:
        v = parent[mask]
        order.append(v)
        mask ^= 1 << v
    order.reverse()
    return dp[full], order


def brute_optimum(w):
    """Independent oracle: enumerate all permutations."""
    n = validate_graph(w)
    best = None
    best_order = None
    for order in permutations(range(n)):
        c = arrangement_cost(w, order)
        if best is None or c < best:
            best = c
            best_order = list(order)
    return best, best_order


def count_optima(w):
    """Number of optimal orderings, by subset DP counting."""
    n = validate_graph(w)
    if n == 0:
        return 1
    cuts = all_cuts(w)
    full = (1 << n) - 1
    dp = [None] * (1 << n)
    cnt = [0] * (1 << n)
    dp[0] = 0
    cnt[0] = 1
    for mask in range(1 << n):
        if dp[mask] is None:
            continue
        for v in range(n):
            if mask >> v & 1:
                continue
            new = mask | (1 << v)
            add = cuts[new] if new != full else 0
            cand = dp[mask] + add
            if dp[new] is None or cand < dp[new]:
                dp[new] = cand
                cnt[new] = cnt[mask]
            elif cand == dp[new]:
                cnt[new] += cnt[mask]
    return cnt[full]


def edge_weight_lb(w):
    """Every edge has length at least 1."""
    n = len(w)
    return sum((w[i][j] for i in range(n) for j in range(i + 1, n)), 0)


def cut_profile_lb(w):
    """Sum over k of the minimum cut of a k-subset.

    Each prefix of size k in any ordering contributes its cut, so the sum
    of per-size minima lower-bounds the optimum.  This is the strongest
    bound that only looks at one prefix size at a time.
    """
    n = validate_graph(w)
    cuts = all_cuts(w)
    best = {}
    for mask in range(1 << n):
        k = bin(mask).count("1")
        if 0 < k < n and (k not in best or cuts[mask] < best[k]):
            best[k] = cuts[mask]
    return sum(best.values(), 0), best


def random_order_expected_cost(w):
    """Exact expected cost of a uniform random ordering.

    E|pos[i]-pos[j]| = (n+1)/3 for i != j.
    """
    n = len(w)
    if n < 2:
        return 0
    return edge_weight_lb(w) * Fraction(n + 1, 3)


# --------------------------------------------------------------------------
# heuristics for static MinLA
# --------------------------------------------------------------------------

def weighted_degrees(w):
    return [sum(row, 0) for row in w]


def degree_order(w):
    deg = weighted_degrees(w)
    return sorted(range(len(w)), key=lambda v: (-deg[v], v))


def bfs_order(w, start=None):
    n = len(w)
    deg = weighted_degrees(w)
    if start is None:
        start = max(range(n), key=lambda v: (deg[v], -v))
    seen = [False] * n
    order = []
    queue = [start]
    seen[start] = True
    while queue:
        v = queue.pop(0)
        order.append(v)
        nbrs = [u for u in range(n) if w[v][u] and not seen[u]]
        nbrs.sort(key=lambda u: (-w[v][u], u))
        for u in nbrs:
            seen[u] = True
            queue.append(u)
    for v in range(n):  # disconnected remainder, by degree
        if not seen[v]:
            order.append(v)
    return order


def greedy_insertion(w):
    """Insert vertices in decreasing degree order at their best position."""
    order = []
    for v in degree_order(w):
        best_pos, best_cost = 0, None
        for p in range(len(order) + 1):
            cand = order[:p] + [v] + order[p:]
            # partial cost: only edges inside cand count so far
            c = _induced_cost(w, cand)
            if best_cost is None or c < best_cost:
                best_cost, best_pos = c, p
        order.insert(best_pos, v)
    return order


def _induced_cost(w, order):
    pos = {v: p for p, v in enumerate(order)}
    total = 0
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            if w[i][j]:
                total += w[i][j] * abs(pos[i] - pos[j])
    return total


def relocate_local_search(w, order, max_rounds=100):
    """Best-improvement single-vertex relocation until local optimum."""
    order = list(order)
    best = arrangement_cost(w, order)
    for _ in range(max_rounds):
        improved = False
        for i in range(len(order)):
            v = order[i]
            rest = order[:i] + order[i + 1:]
            for p in range(len(rest) + 1):
                if p == i:
                    continue
                cand = rest[:p] + [v] + rest[p:]
                c = arrangement_cost(w, cand)
                if c < best:
                    best, order, improved = c, cand, True
        if not improved:
            break
    return order


def adjacent_swap_local_search(w, order, max_rounds=1000):
    order = list(order)
    best = arrangement_cost(w, order)
    for _ in range(max_rounds):
        improved = False
        for i in range(len(order) - 1):
            cand = list(order)
            cand[i], cand[i + 1] = cand[i + 1], cand[i]
            c = arrangement_cost(w, cand)
            if c < best:
                best, order, improved = c, cand, True
        if not improved:
            break
    return order


def jacobi_eigen(matrix, sweeps=100):
    """Eigen-decomposition of a symmetric float matrix by cyclic Jacobi.

    Returns (eigenvalues, eigenvectors) with eigenvectors as columns:
    ``vectors[k]`` is the unit eigenvector for ``eigenvalues[k]``.
    """
    n = len(matrix)
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n)
                            for j in range(n) if i != j))
        if off < 1e-12:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p]) \
                    if a[p][p] != a[q][q] else math.pi / 4
                # choose rotation annihilating a[p][q]
                tau = (a[q][q] - a[p][p]) / (2 * a[p][q])
                t = math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1 + tau * tau))
                c = 1.0 / math.sqrt(1 + t * t)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    values = [a[i][i] for i in range(n)]
    vectors = [[v[row][k] for row in range(n)] for k in range(n)]
    return values, vectors


def spectral_order(w):
    """Sort by the Fiedler vector (second-smallest Laplacian eigenvector)."""
    n = len(w)
    deg = weighted_degrees(w)
    lap = [[(float(deg[i]) if i == j else -float(w[i][j]))
            for j in range(n)] for i in range(n)]
    values, vectors = jacobi_eigen(lap)
    idx = sorted(range(n), key=lambda k: values[k])
    if n < 2:
        return list(range(n))
    fiedler = vectors[idx[1]]
    return sorted(range(n), key=lambda v: (fiedler[v], v))


def multi_start(w, seeds=range(8)):
    """Best of degree/BFS/spectral/greedy-insertion + relocation, plus
    seeded random restarts polished by relocation."""
    starts = [degree_order(w), bfs_order(w), spectral_order(w),
              greedy_insertion(w)]
    best_order, best_cost = None, None
    for s in starts:
        cand = relocate_local_search(w, s)
        c = arrangement_cost(w, cand)
        if best_cost is None or c < best_cost:
            best_cost, best_order = c, cand
    n = len(w)
    for seed in seeds:
        rng = random.Random(1000 + seed)
        cand = list(range(n))
        rng.shuffle(cand)
        cand = relocate_local_search(w, cand)
        c = arrangement_cost(w, cand)
        if c < best_cost:
            best_cost, best_order = c, cand
    return best_order


# --------------------------------------------------------------------------
# tournament arrangement
# --------------------------------------------------------------------------

def tournament_cost(a, order):
    total = 0
    for x, i in enumerate(order):
        for j in order[x + 1:]:
            total += a[j][i]
    return total


def tournament_exact(a):
    """Subset DP: placing v after set S violates sum_{u in S} a[v][u]."""
    n = len(a)
    full = (1 << n) - 1
    dp = [None] * (1 << n)
    parent = [-1] * (1 << n)
    dp[0] = 0
    for mask in range(1 << n):
        if dp[mask] is None:
            continue
        for v in range(n):
            if mask >> v & 1:
                continue
            add = sum((a[v][u] for u in range(n) if mask >> u & 1),
                      0)
            new = mask | (1 << v)
            cand = dp[mask] + add
            if dp[new] is None or cand < dp[new]:
                dp[new] = cand
                parent[new] = v
    order = []
    mask = full
    while mask:
        v = parent[mask]
        order.append(v)
        mask ^= 1 << v
    order.reverse()
    return dp[full], order


def tournament_brute(a):
    best, best_order = None, None
    for order in permutations(range(len(a))):
        c = tournament_cost(a, order)
        if best is None or c < best:
            best, best_order = c, list(order)
    return best, best_order


def tournament_scores(a):
    n = len(a)
    return [sum((a[i][j] - a[j][i] for j in range(n)), 0)
            for i in range(n)]


def score_order(a):
    s = tournament_scores(a)
    return sorted(range(len(a)), key=lambda v: (-s[v], v))


def quicksort_order(a, pivot="score", rng=None):
    """QuickSort rounding: pivot p, vertices preferring to precede p go
    left, the rest right, recurse.  ``pivot`` in {score, first, random}."""
    def rec(vertices):
        if len(vertices) <= 1:
            return list(vertices)
        if pivot == "score":
            s = tournament_scores(a)
            p = max(vertices, key=lambda v: (s[v], -v))
        elif pivot == "first":
            p = vertices[0]
        elif pivot == "random":
            p = rng.choice(vertices)
        else:
            raise ValueError(pivot)
        left = [v for v in vertices if v != p and a[v][p] > a[p][v]]
        right = [v for v in vertices if v != p and a[v][p] <= a[p][v]]
        return rec(left) + [p] + rec(right)
    return rec(list(range(len(a))))


def tournament_relocate(a, order, max_rounds=100):
    order = list(order)
    best = tournament_cost(a, order)
    for _ in range(max_rounds):
        improved = False
        for i in range(len(order)):
            v = order[i]
            rest = order[:i] + order[i + 1:]
            for p in range(len(rest) + 1):
                if p == i:
                    continue
                cand = rest[:p] + [v] + rest[p:]
                c = tournament_cost(a, cand)
                if c < best:
                    best, order, improved = c, cand, True
        if not improved:
            break
    return order


def tournament_random_expected(a):
    n = len(a)
    total = sum((a[i][j] for i in range(n) for j in range(n)), 0)
    return total / 2


# --------------------------------------------------------------------------
# distances between orderings and the dynamic problem
# --------------------------------------------------------------------------

def kendall_distance(order_a, order_b):
    """Minimum number of adjacent swaps turning one order into the other."""
    n = len(order_a)
    pos_b = [0] * n
    for p, v in enumerate(order_b):
        pos_b[v] = p
    seq = [pos_b[v] for v in order_a]
    inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            if seq[i] > seq[j]:
                inv += 1
    return inv


def spearman_distance(order_a, order_b):
    n = len(order_a)
    pos_a = [0] * n
    pos_b = [0] * n
    for p, v in enumerate(order_a):
        pos_a[v] = p
    for p, v in enumerate(order_b):
        pos_b[v] = p
    return sum(abs(pos_a[v] - pos_b[v]) for v in range(n))


DISTANCES = {"kendall": kendall_distance, "spearman": spearman_distance}


def _kendall_transform(dp, perms, perm_index, price):
    """min_i dp[i] + price * kendall(perms[i], perms[j]) for every j.

    Kendall distance is the graph distance on the permutahedron (adjacent
    swaps), so the transform is a multi-source Dijkstra run seeded with
    every previous order at distance dp[i], each carrying its source
    label.  Exact, and O(n! * n log n!) instead of O((n!)^2).
    """
    import heapq
    dist = list(dp)
    label = list(range(len(perms)))
    heap = [(dist[i], i) for i in range(len(perms))]
    heapq.heapify(heap)
    done = [False] * len(perms)
    while heap:
        d, i = heapq.heappop(heap)
        if done[i] or d != dist[i]:
            continue
        done[i] = True
        p = perms[i]
        for k in range(len(p) - 1):
            q = list(p)
            q[k], q[k + 1] = q[k + 1], q[k]
            j = perm_index[tuple(q)]
            nd = d + price
            if nd < dist[j]:
                dist[j] = nd
                label[j] = label[i]
                heapq.heappush(heap, (nd, j))
    return dist, label


_SPEARMAN_TRANS_CACHE = {}


def _spearman_transitions(n, perms):
    if n not in _SPEARMAN_TRANS_CACHE:
        positions = []
        for perm in perms:
            pos = [0] * n
            for p, v in enumerate(perm):
                pos[v] = p
            positions.append(tuple(pos))
        _SPEARMAN_TRANS_CACHE[n] = [
            [sum(abs(positions[i][v] - positions[j][v]) for v in range(n))
             for j in range(len(perms))]
            for i in range(len(perms))]
    return _SPEARMAN_TRANS_CACHE[n]


def dynamic_exact(snapshots, price, metric="kendall", start=None):
    """Exact offline dynamic optimum by DP over all permutations.

    Total = sum_t cost_t(order_t) + price * sum_t dist(order_{t-1}, order_t).
    With ``start`` given, the move from the prescribed start order into
    the first snapshot is also charged; otherwise the start is free.
    Kendall transitions use the permutahedron Dijkstra transform
    (feasible to n = 8); Spearman transitions are O((n!)^2) per layer
    (feasible to n = 7).  ``dynamic_exact_bruteforce`` is the naive
    oracle both are checked against.
    """
    if not snapshots:
        return 0, []
    n = len(snapshots[0])
    perms = list(permutations(range(n)))
    perm_index = {p: i for i, p in enumerate(perms)}
    dist = DISTANCES[metric]
    snap_cost = [[arrangement_cost(w, p) for p in perms] for w in snapshots]
    price = Fraction(price)
    # scale to integers when possible: Fraction arithmetic in the
    # O((n!)^2) Spearman layers is an order of magnitude slower
    scale = 1
    if all(isinstance(c, int) for row in snap_cost for c in row):
        scale = price.denominator
        if scale != 1:
            snap_cost = [[c * scale for c in row] for row in snap_cost]
        price = int(price * scale)
    if start is None:
        dp = list(snap_cost[0])
    else:
        dp = [snap_cost[0][j] + price * dist(start, perms[j])
              for j in range(len(perms))]
    trans = None
    if metric != "kendall" and len(snapshots) > 1:
        trans = _spearman_transitions(n, perms)
    parents = []
    for t in range(1, len(snapshots)):
        if metric == "kendall":
            base, par = _kendall_transform(dp, perms, perm_index, price)
        else:
            base, par = [], []
            for j in range(len(perms)):
                best, best_i = None, -1
                for i in range(len(perms)):
                    cand = dp[i] + price * trans[i][j]
                    if best is None or cand < best:
                        best, best_i = cand, i
                base.append(best)
                par.append(best_i)
        dp = [base[j] + snap_cost[t][j] for j in range(len(perms))]
        parents.append(par)
    j = min(range(len(perms)), key=lambda k: dp[k])
    total = Fraction(dp[j], scale) if scale != 1 else dp[j]
    chosen = [j]
    for par in reversed(parents):
        j = par[j]
        chosen.append(j)
    chosen.reverse()
    return total, [list(perms[k]) for k in chosen]


def dynamic_exact_bruteforce(snapshots, price, metric="kendall", start=None):
    """Naive oracle: enumerate every tuple of per-snapshot orders."""
    if not snapshots:
        return 0, []
    n = len(snapshots[0])
    perms = list(permutations(range(n)))
    best, best_orders = None, None

    def rec(t, orders):
        nonlocal best, best_orders
        if t == len(snapshots):
            total = dynamic_total(snapshots, orders, price, metric, start)
            if best is None or total < best:
                best, best_orders = total, [list(o) for o in orders]
            return
        for p in perms:
            orders.append(p)
            rec(t + 1, orders)
            orders.pop()

    rec(0, [])
    return best, best_orders


def dynamic_total(snapshots, orders, price, metric="kendall", start=None):
    dist = DISTANCES[metric]
    total = sum((arrangement_cost(w, o) for w, o in zip(snapshots, orders)),
                0)
    prev = start
    for o in orders:
        if prev is not None:
            total += Fraction(price) * dist(prev, o)
        prev = o
    return total


def dynamic_static(snapshots, price, metric="kendall", start=None):
    """One single order for every snapshot, chosen exactly (n <= 8)."""
    n = len(snapshots[0])
    dist = DISTANCES[metric]
    best, best_order = None, None
    for perm in permutations(range(n)):
        c = sum((arrangement_cost(w, perm) for w in snapshots), 0)
        if start is not None:
            c += Fraction(price) * dist(start, perm)
        if best is None or c < best:
            best, best_order = c, list(perm)
    return best, [list(best_order) for _ in snapshots]


def dynamic_independent(snapshots, price, metric="kendall", start=None):
    """Optimise each snapshot alone, pay whatever movement results."""
    orders = [exact_optimum(w)[1] for w in snapshots]
    return dynamic_total(snapshots, orders, price, metric, start), orders


def dynamic_greedy(snapshots, price, metric="kendall", start=None):
    """Myopic: each snapshot minimises its own cost + move from previous."""
    n = len(snapshots[0])
    dist = DISTANCES[metric]
    orders = []
    prev = start
    for w in snapshots:
        best, best_order = None, None
        for perm in permutations(range(n)):
            c = arrangement_cost(w, perm)
            if prev is not None:
                c += Fraction(price) * dist(prev, perm)
            if best is None or c < best:
                best, best_order = c, list(perm)
        orders.append(best_order)
        prev = best_order
    return dynamic_total(snapshots, orders, price, metric, start), orders


# --------------------------------------------------------------------------
# graph families and generators
# --------------------------------------------------------------------------

def empty_graph(n):
    return [[0] * n for _ in range(n)]


def graph_from_edges(n, edges):
    w = empty_graph(n)
    for i, j, weight in edges:
        w[i][j] += weight
        w[j][i] += weight
    return w


def path_graph(n):
    return graph_from_edges(n, [(i, i + 1, 1) for i in range(n - 1)])


def cycle_graph(n):
    return graph_from_edges(n, [(i, (i + 1) % n, 1) for i in range(n)])


def star_graph(n):
    return graph_from_edges(n, [(0, i, 1) for i in range(1, n)])


def complete_graph(n):
    return graph_from_edges(n, [(i, j, 1) for i in range(n)
                                for j in range(i + 1, n)])


def complete_bipartite(a, b):
    return graph_from_edges(a + b, [(i, a + j, 1) for i in range(a)
                                    for j in range(b)])


def grid_graph(rows, cols):
    edges = []
    for r in range(rows):
        for c in range(cols):
            v = r * cols + c
            if c + 1 < cols:
                edges.append((v, v + 1, 1))
            if r + 1 < rows:
                edges.append((v, v + cols, 1))
    return graph_from_edges(rows * cols, edges)


def hypercube(d):
    n = 1 << d
    edges = []
    for v in range(n):
        for k in range(d):
            u = v ^ (1 << k)
            if v < u:
                edges.append((v, u, 1))
    return graph_from_edges(n, edges)


def binary_tree(n):
    return graph_from_edges(n, [((i - 1) // 2, i, 1) for i in range(1, n)])


def petersen_graph():
    edges = [(i, (i + 1) % 5, 1) for i in range(5)]
    edges += [(5 + i, 5 + (i + 2) % 5, 1) for i in range(5)]
    edges += [(i, 5 + i, 1) for i in range(5)]
    return graph_from_edges(10, edges)


def random_graph(n, p, seed, weighted=False, wmax=5):
    rng = random.Random(seed)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                edges.append((i, j, rng.randint(1, wmax) if weighted else 1))
    return graph_from_edges(n, edges)


def planted_line_graph(n, seed, decay=0.55, noise=0.15):
    """Latent order 0..n-1; edge weight decays with latent distance.

    Returns (graph, latent_order) with vertices relabelled by a shuffle,
    so the planted order is not the identity.
    """
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)          # perm[position] = vertex label
    w = empty_graph(n)
    for x in range(n):
        for y in range(x + 1, n):
            base = decay ** (y - x - 1)
            weight = Fraction(round(100 * base *
                                    (1 + rng.uniform(-noise, noise))), 100)
            if weight > 0:
                i, j = perm[x], perm[y]
                w[i][j] = w[j][i] = weight
    return w, perm


def random_tournament(n, seed, wmax=1):
    """Complete preference matrix: a[i][j] + a[j][i] = wmax-ish split."""
    rng = random.Random(seed)
    a = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            x = rng.randint(0, wmax)
            a[i][j] = Fraction(x)
            a[j][i] = Fraction(wmax - x)
    return a


def planted_tournament(n, seed, flip=0.2):
    """Latent order 0..n-1; each pair prefers the latent direction with
    probability 1-flip.  Vertices are relabelled by a shuffle."""
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    a = [[0] * n for _ in range(n)]
    for x in range(n):
        for y in range(x + 1, n):
            i, j = perm[x], perm[y]
            if rng.random() < flip:
                a[j][i] = Fraction(1)
            else:
                a[i][j] = Fraction(1)
    return a, perm
