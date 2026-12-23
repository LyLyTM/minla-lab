"""Benchmark tables for minla-lab.  Run: python3 -m benchmarks.bench"""

import random
import statistics
import time
from fractions import Fraction

from minla.core import (
    DISTANCES, adjacent_swap_local_search, arrangement_cost, bfs_order,
    binary_tree, complete_bipartite, complete_graph, count_optima,
    cut_profile_lb, cycle_graph, degree_order, dynamic_exact,
    dynamic_greedy, dynamic_independent, dynamic_static, edge_weight_lb,
    exact_optimum, graph_from_edges, greedy_insertion, grid_graph,
    hypercube, kendall_distance, multi_start, path_graph, petersen_graph,
    planted_line_graph, planted_tournament, quicksort_order, random_graph,
    random_order_expected_cost, random_tournament, relocate_local_search,
    score_order, spectral_order, star_graph, tournament_cost,
    tournament_exact, tournament_random_expected, tournament_relocate,
)


def mean_max(xs):
    return f"{statistics.mean(xs):.3f}/{max(xs):.3f}"


def table1_families():
    print("== 1. Exact optima and cut-profile lower bound on families ==")
    fams = [("path8", path_graph(8)), ("cycle9", cycle_graph(9)),
            ("star9", star_graph(9)), ("K8", complete_graph(8)),
            ("K4,4", complete_bipartite(4, 4)), ("grid3x4", grid_graph(3, 4)),
            ("Q4", hypercube(4)), ("petersen", petersen_graph()),
            ("btree7", binary_tree(7)), ("btree15", binary_tree(15))]
    for name, w in fams:
        opt, _ = exact_optimum(w)
        lb, _ = cut_profile_lb(w)
        print(f"{name:9s} OPT={opt:5d} cutLB={lb:5d} OPT/LB={float(opt/lb):.4f} "
              f"edgeLB={edge_weight_lb(w):4d} #opt={count_optima(w)} "
              f"E[random]={float(random_order_expected_cost(w)):.1f}")


def table2_cut_lb_random():
    print("\n== 2. Cut-profile LB tightness on random graphs (OPT/LB) ==")
    for n, p, weighted in [(10, 0.2, False), (12, 0.3, False),
                           (12, 0.6, False), (12, 0.3, True),
                           (14, 0.15, False)]:
        ratios, edge_ratios = [], []
        for seed in range(15):
            w = random_graph(n, p, 500 + seed, weighted=weighted)
            opt, _ = exact_optimum(w)
            lb, _ = cut_profile_lb(w)
            ratios.append(float(opt / lb))
            edge_ratios.append(float(opt / edge_weight_lb(w)))
        print(f"n={n} p={p} weighted={weighted}: cutLB mean/max "
              f"{mean_max(ratios)}  edgeLB mean {statistics.mean(edge_ratios):.2f}")


def table3_heuristics():
    print("\n== 3. Heuristic ratios vs exact OPT (mean/max) ==")
    for n, p, weighted in [(12, 0.15, False), (12, 0.3, False),
                           (12, 0.5, True), (14, 0.3, False)]:
        ratios = {k: [] for k in ("degree", "bfs", "greedyIns", "spectral",
                                  "relocate", "adjSwap", "multi")}
        for seed in range(12):
            w = random_graph(n, p, 100 + seed, weighted=weighted)
            opt, _ = exact_optimum(w)
            orders = {"degree": degree_order(w), "bfs": bfs_order(w),
                      "greedyIns": greedy_insertion(w),
                      "spectral": spectral_order(w)}
            orders["relocate"] = relocate_local_search(w, orders["greedyIns"])
            orders["adjSwap"] = adjacent_swap_local_search(
                w, orders["greedyIns"])
            orders["multi"] = multi_start(w, seeds=range(4))
            for k, o in orders.items():
                ratios[k].append(float(arrangement_cost(w, o) / opt))
        print(f"n={n} p={p} weighted={weighted}: " +
              "  ".join(f"{k} {mean_max(v)}" for k, v in ratios.items()))


def table4_planted_line():
    print("\n== 4. Planted-line recovery (multi-start) ==")
    for n in (10, 14):
        for decay in (0.4, 0.7):
            ratios, dists = [], []
            for seed in range(10):
                w, planted = planted_line_graph(n, seed, decay=decay)
                opt, _ = exact_optimum(w)
                o = multi_start(w, seeds=range(4))
                ratios.append(float(arrangement_cost(w, o) / opt))
                dists.append(min(kendall_distance(o, planted),
                                 kendall_distance(o, planted[::-1])))
            print(f"n={n} decay={decay}: ratio mean/max {mean_max(ratios)} "
                  f"Kendall-to-planted mean {statistics.mean(dists):.1f} "
                  f"max {max(dists)}")


def table5_tournament():
    print("\n== 5. Tournament arrangement ratios vs exact OPT (mean/max) ==")
    for n, wmax in [(9, 1), (11, 1), (11, 4)]:
        ratios = {k: [] for k in ("score", "qsScore", "qsFirst",
                                  "qsRandBest10", "score+reloc", "E[random]")}
        for seed in range(15):
            a = random_tournament(n, 200 + seed, wmax=wmax)
            opt, _ = tournament_exact(a)
            rng = random.Random(seed)
            orders = {"score": score_order(a),
                      "qsScore": quicksort_order(a, "score"),
                      "qsFirst": quicksort_order(a, "first"),
                      "qsRandBest10": min(
                          (quicksort_order(a, "random", rng)
                           for _ in range(10)),
                          key=lambda o: tournament_cost(a, o))}
            orders["score+reloc"] = tournament_relocate(a, orders["score"])
            for k, o in orders.items():
                ratios[k].append(float(tournament_cost(a, o) / opt))
            ratios["E[random]"].append(
                float(tournament_random_expected(a) / opt))
        print(f"n={n} wmax={wmax}: " +
              "  ".join(f"{k} {mean_max(v)}" for k, v in ratios.items()))


def table6_planted_tournament():
    print("\n== 6. Planted tournament recovery: Kendall distance to latent "
          "order (mean, n=11) ==")
    for flip in (0.1, 0.25, 0.4):
        dists = {k: [] for k in ("score", "qsScore", "qsFirst", "exact")}
        for seed in range(15):
            a, planted = planted_tournament(11, 300 + seed, flip=flip)
            dists["score"].append(kendall_distance(score_order(a), planted))
            dists["qsScore"].append(
                kendall_distance(quicksort_order(a, "score"), planted))
            dists["qsFirst"].append(
                kendall_distance(quicksort_order(a, "first"), planted))
            dists["exact"].append(
                kendall_distance(tournament_exact(a)[1], planted))
        print(f"flip={flip}: " + "  ".join(
            f"{k} {statistics.mean(v):.1f}" for k, v in dists.items()))


def rotating_snapshots(n=6, T=7):
    snaps = []
    for t in range(T):
        order = [(i + t) % n for i in range(n)]
        snaps.append(graph_from_edges(
            n, [(order[i], order[i + 1], 1) for i in range(n - 1)]))
    return snaps


def table7_dynamic_scenarios():
    print("\n== 7. Dynamic exact vs strategies: alternating path/star "
          "(n=6,T=6) and rotating path (n=6,T=7) ==")
    scenarios = [("alternate",
                  [path_graph(6) if t % 2 == 0 else star_graph(6)
                   for t in range(6)]),
                 ("rotating", rotating_snapshots())]
    for name, snaps in scenarios:
        indep_sum = sum(exact_optimum(w)[0] for w in snaps)
        print(f"{name}: sum of independent optima = {indep_sum}")
        for metric in ("kendall", "spearman"):
            for price in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2),
                          Fraction(1), Fraction(2)):
                tot, orders = dynamic_exact(snaps, price, metric)
                st, _ = dynamic_static(snaps, price, metric)
                ind, _ = dynamic_independent(snaps, price, metric)
                gr, _ = dynamic_greedy(snaps, price, metric)
                moves = sum(DISTANCES[metric](orders[i], orders[i + 1])
                            for i in range(len(orders) - 1))
                print(f"  {metric:8s} price={float(price):4.2f} "
                      f"exact={float(tot):7.2f} static={float(st):7.2f} "
                      f"indep={float(ind):7.2f} greedy={float(gr):7.2f} "
                      f"moves={moves}")


def table8_dynamic_random():
    print("\n== 8. Dynamic random snapshots (n=6,T=6): strategy/exact "
          "mean/max, and charged-start premium ==")
    for metric in ("kendall", "spearman"):
        for price in (Fraction(1, 10), Fraction(1, 2), Fraction(1),
                      Fraction(3)):
            agg = {k: [] for k in ("static", "indep", "greedy")}
            for seed in range(8):
                snaps = [random_graph(6, 0.4, 900 + seed * 10 + t)
                         for t in range(6)]
                exact, _ = dynamic_exact(snaps, price, metric)
                for k, fn in (("static", dynamic_static),
                              ("indep", dynamic_independent),
                              ("greedy", dynamic_greedy)):
                    agg[k].append(float(fn(snaps, price, metric)[0] / exact))
            print(f"{metric:8s} price={float(price):4.2f}: " + "  ".join(
                f"{k} {mean_max(v)}" for k, v in agg.items()))
    for price in (Fraction(1, 2), Fraction(2)):
        diffs = []
        for seed in range(8):
            snaps = [random_graph(6, 0.4, 1100 + seed * 10 + t)
                     for t in range(5)]
            free, _ = dynamic_exact(snaps, price, "kendall")
            charged, _ = dynamic_exact(snaps, price, "kendall",
                                       start=list(range(6)))
            diffs.append(float(charged - free))
        print(f"charged-start premium price={float(price)}: "
              f"mean {statistics.mean(diffs):.2f} max {max(diffs):.2f}")


if __name__ == "__main__":
    start = time.time()
    table1_families()
    table2_cut_lb_random()
    table3_heuristics()
    table4_planted_line()
    table5_tournament()
    table6_planted_tournament()
    table7_dynamic_scenarios()
    table8_dynamic_random()
    print(f"\ntotal {time.time() - start:.1f}s")
