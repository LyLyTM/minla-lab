import random
import unittest
from fractions import Fraction
from itertools import permutations

from minla.core import (
    adjacent_swap_local_search, arrangement_cost, bfs_order,
    binary_tree, brute_optimum, complete_bipartite, complete_graph,
    cost_via_cuts, count_optima, cut_profile_lb, cycle_graph,
    degree_order, dynamic_exact, dynamic_exact_bruteforce, dynamic_greedy,
    dynamic_independent, dynamic_static, dynamic_total, edge_weight_lb,
    exact_optimum, greedy_insertion, grid_graph, hypercube,
    jacobi_eigen, kendall_distance, multi_start, path_graph,
    petersen_graph, planted_line_graph, planted_tournament, quicksort_order,
    random_graph, random_order_expected_cost, random_tournament,
    relocate_local_search, score_order, spearman_distance, spectral_order,
    star_graph, tournament_brute, tournament_cost, tournament_exact,
    tournament_random_expected, tournament_relocate,
)


class TestStaticExact(unittest.TestCase):
    def test_known_families(self):
        cases = [
            (path_graph(6), 5),
            (cycle_graph(7), 12),          # floor(n^2/4) for odd cycle
            (star_graph(7), 12),           # centre middle: 3+2+1+1+2+3
            (complete_graph(6), 35),       # sum_{d} d*(6-d) = 35
            (complete_bipartite(3, 3), 19),
            (grid_graph(3, 3), 24),
            (hypercube(3), 28),
        ]
        for w, expected in cases:
            opt, order = exact_optimum(w)
            self.assertEqual(opt, brute_optimum(w)[0])
            self.assertEqual(arrangement_cost(w, order), opt)
            self.assertEqual(opt, expected)

    def test_dp_matches_brute_random(self):
        for seed in range(8):
            w = random_graph(8, 0.4, seed, weighted=True)
            self.assertEqual(exact_optimum(w)[0], brute_optimum(w)[0])

    def test_cost_via_cuts_identity(self):
        w = random_graph(9, 0.35, 42, weighted=True)
        rng = random.Random(1)
        for _ in range(20):
            order = list(range(9))
            rng.shuffle(order)
            self.assertEqual(cost_via_cuts(w, order),
                             arrangement_cost(w, order))

    def test_lower_bounds_valid(self):
        for seed in range(10):
            w = random_graph(10, 0.3, 100 + seed, weighted=(seed % 2 == 0))
            opt = exact_optimum(w)[0]
            self.assertLessEqual(edge_weight_lb(w), opt)
            lb, profile = cut_profile_lb(w)
            self.assertLessEqual(lb, opt)
            self.assertEqual(sorted(profile), list(range(1, 10)))

    def test_cut_profile_tight_on_path_and_complete(self):
        for w in (path_graph(8), complete_graph(7)):
            self.assertEqual(cut_profile_lb(w)[0], exact_optimum(w)[0])

    def test_random_order_expected(self):
        # complete graph: every pair contributes (n+1)/3
        n = 7
        self.assertEqual(random_order_expected_cost(complete_graph(n)),
                         Fraction(n * (n - 1), 2) * Fraction(n + 1, 3))
        w = random_graph(8, 0.5, 7, weighted=True)
        total = sum(arrangement_cost(w, p) for p in permutations(range(8)))
        import math
        self.assertEqual(total / math.factorial(8),
                         random_order_expected_cost(w))

    def test_count_optima(self):
        self.assertEqual(count_optima(path_graph(6)), 2)      # fwd / rev
        self.assertEqual(count_optima(complete_graph(5)), 120)
        self.assertEqual(count_optima(star_graph(5)), 24)     # centre fixed
        w = random_graph(7, 0.4, 3)
        opt = exact_optimum(w)[0]
        brute = sum(1 for p in permutations(range(7))
                    if arrangement_cost(w, p) == opt)
        self.assertEqual(count_optima(w), brute)

    def test_petersen(self):
        w = petersen_graph()
        opt, order = exact_optimum(w)
        self.assertEqual(arrangement_cost(w, order), opt)
        self.assertGreaterEqual(opt, cut_profile_lb(w)[0])


class TestHeuristics(unittest.TestCase):
    def test_heuristics_are_permutations_and_bounded(self):
        w = random_graph(11, 0.3, 5, weighted=True)
        opt = exact_optimum(w)[0]
        for order in (degree_order(w), bfs_order(w), greedy_insertion(w),
                      spectral_order(w), multi_start(w, seeds=range(2))):
            self.assertEqual(sorted(order), list(range(11)))
            self.assertGreaterEqual(arrangement_cost(w, order), opt)

    def test_local_search_never_worsens(self):
        w = random_graph(10, 0.35, 9)
        start = greedy_insertion(w)
        for improved in (relocate_local_search(w, start),
                         adjacent_swap_local_search(w, start)):
            self.assertLessEqual(arrangement_cost(w, improved),
                                 arrangement_cost(w, start))

    def test_relocate_local_optimum_certificate(self):
        w = random_graph(9, 0.4, 11)
        order = relocate_local_search(w, degree_order(w))
        best = arrangement_cost(w, order)
        for i in range(9):
            rest = order[:i] + order[i + 1:]
            for p in range(9):
                cand = rest[:p] + [order[i]] + rest[p:]
                self.assertGreaterEqual(arrangement_cost(w, cand), best)

    def test_jacobi_eigen(self):
        values, vectors = jacobi_eigen([[2.0, 1.0], [1.0, 2.0]])
        self.assertAlmostEqual(min(values), 1.0, places=9)
        self.assertAlmostEqual(max(values), 3.0, places=9)
        # path Laplacian eigenvalues 2-2cos(k pi/n)
        import math
        n = 6
        w = path_graph(n)
        lap = [[(float(sum(w[i])) if i == j else -float(w[i][j]))
                for j in range(n)] for i in range(n)]
        values, _ = jacobi_eigen(lap)
        expected = sorted(2 - 2 * math.cos(k * math.pi / n) for k in range(n))
        for got, want in zip(sorted(values), expected):
            self.assertAlmostEqual(got, want, places=8)

    def test_spectral_recovers_path(self):
        w = path_graph(9)
        order = spectral_order(w)
        self.assertEqual(arrangement_cost(w, order), exact_optimum(w)[0])

    def test_planted_line_recovery(self):
        w, planted = planted_line_graph(10, 3, decay=0.4)
        order = multi_start(w, seeds=range(3))
        dist = min(kendall_distance(order, planted),
                   kendall_distance(order, planted[::-1]))
        self.assertLessEqual(dist, 3)


class TestTournament(unittest.TestCase):
    def test_exact_matches_brute(self):
        for seed in range(6):
            a = random_tournament(8, seed, wmax=3)
            self.assertEqual(tournament_exact(a)[0], tournament_brute(a)[0])
            opt, order = tournament_exact(a)
            self.assertEqual(tournament_cost(a, order), opt)

    def test_transitive_tournament_zero(self):
        a, planted = planted_tournament(9, 1, flip=0.0)
        opt, order = tournament_exact(a)
        self.assertEqual(opt, 0)
        self.assertEqual(order, planted)
        self.assertEqual(quicksort_order(a, "score"), planted)
        self.assertEqual(score_order(a), planted)

    def test_random_expected_is_half_total(self):
        a = random_tournament(7, 4, wmax=2)
        import math
        total = sum(tournament_cost(a, p) for p in permutations(range(7)))
        self.assertEqual(total / math.factorial(7),
                         tournament_random_expected(a))

    def test_quicksort_and_score_bounded_below_by_opt(self):
        rng = random.Random(0)
        for seed in range(8):
            a = random_tournament(9, 50 + seed, wmax=1)
            opt = tournament_exact(a)[0]
            for order in (score_order(a), quicksort_order(a, "score"),
                          quicksort_order(a, "first"),
                          quicksort_order(a, "random", rng),
                          tournament_relocate(a, score_order(a))):
                self.assertEqual(sorted(order), list(range(9)))
                self.assertGreaterEqual(tournament_cost(a, order), opt)


class TestDistancesAndDynamic(unittest.TestCase):
    def test_diaconis_graham_bounds(self):
        perms = list(permutations(range(6)))
        for a in perms[::29]:
            for b in perms[::41]:
                k = kendall_distance(a, b)
                f = spearman_distance(a, b)
                self.assertLessEqual(k, f)
                self.assertLessEqual(f, 2 * k)
                self.assertEqual(f % 2, 0)

    def test_distance_values(self):
        self.assertEqual(kendall_distance([0, 1, 2, 3], [3, 2, 1, 0]), 6)
        self.assertEqual(spearman_distance([0, 1, 2, 3], [3, 2, 1, 0]), 8)
        self.assertEqual(kendall_distance([0, 1, 2], [0, 1, 2]), 0)

    def snapshots(self):
        return [path_graph(6), star_graph(6), cycle_graph(6)]

    def test_dynamic_exact_matches_bruteforce(self):
        for snaps in ([path_graph(5), star_graph(5)],
                      [path_graph(4), star_graph(4), cycle_graph(4)]):
            n = len(snaps[0])
            for metric in ("kendall", "spearman"):
                for price in (Fraction(0), Fraction(1, 3), Fraction(2)):
                    exact = dynamic_exact(snaps, price, metric)[0]
                    brute = dynamic_exact_bruteforce(snaps, price, metric)[0]
                    self.assertEqual(exact, brute)
                    charged = dynamic_exact(snaps, price, metric,
                                            start=list(range(n)))[0]
                    brute_charged = dynamic_exact_bruteforce(
                        snaps, price, metric, start=list(range(n)))[0]
                    self.assertEqual(charged, brute_charged)
                    self.assertGreaterEqual(charged, exact)

    def test_dynamic_orders_achieve_total(self):
        snaps = self.snapshots()
        total, orders = dynamic_exact(snaps, Fraction(1, 2), "kendall")
        self.assertEqual(dynamic_total(snaps, orders, Fraction(1, 2),
                                       "kendall"), total)

    def test_dynamic_price_extremes(self):
        snaps = self.snapshots()
        # price 0: sum of independent optima
        total0, _ = dynamic_exact(snaps, 0, "kendall")
        self.assertEqual(total0,
                         sum(exact_optimum(w)[0] for w in snaps))
        # huge price: one static order for all snapshots
        total_big, orders = dynamic_exact(snaps, 10 ** 6, "kendall")
        static_total, _ = dynamic_static(snaps, 10 ** 6, "kendall")
        self.assertEqual(total_big, static_total)
        self.assertTrue(all(o == orders[0] for o in orders))

    def test_dynamic_strategies_not_better_than_exact(self):
        snaps = [random_graph(6, 0.4, s) for s in range(4)]
        for metric in ("kendall", "spearman"):
            exact = dynamic_exact(snaps, Fraction(1, 2), metric)[0]
            for strategy in (dynamic_static, dynamic_independent,
                             dynamic_greedy):
                self.assertGreaterEqual(
                    strategy(snaps, Fraction(1, 2), metric)[0], exact)

    def test_dynamic_monotone_in_price(self):
        snaps = self.snapshots()
        totals = [dynamic_exact(snaps, p, "kendall")[0]
                  for p in (0, Fraction(1, 10), Fraction(1, 2), 1, 3, 10)]
        self.assertEqual(totals, sorted(totals))


if __name__ == "__main__":
    unittest.main()
