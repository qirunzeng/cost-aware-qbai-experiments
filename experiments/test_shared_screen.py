import unittest

from quantum_bai import Budget, BudgetExhausted, Ledger
from shared_screen import IntervalChain, SharedScreenSimulator


class ThresholdFixture(SharedScreenSimulator):
    def shrink(self, arms, rank, interval, error, budget):
        budget.charge("strong", 1)
        low, high = interval
        return low, low + .6 * (high - low)

    def _estimate_block(self, block, lower, precision, error, budget):
        budget.charge("strong", 1)
        return 1 if 0 in block else 0


class SharedScreenTests(unittest.TestCase):
    def setUp(self):
        self.arms = tuple(range(8))
        self.means = [.99, .70, .42, .40, .10, .08, .05, .04]

    def test_shared_interval_ignores_interleaved_filter_cost(self):
        model = ThresholdFixture(self.means, 52)
        budget = Budget(Ledger(2), 1000)
        chain = IntervalChain(model, self.arms, .01, budget, 10)
        self.assertEqual(chain.lower_at(.25), 0)
        self.assertEqual(chain.spent, 6)
        budget.charge("strong", 30)
        self.assertEqual(chain.lower_at(.125), 0)
        self.assertEqual(chain.spent, 10)
        self.assertIsNone(chain.lower_at(.0625))
        self.assertEqual(chain.lower_at(.25), 0)
        self.assertEqual(chain.spent, 10)

    def test_timeout_does_not_publish_partial_layer(self):
        model = ThresholdFixture(self.means, 52)
        budget = Budget(Ledger(2), 1000)
        self.assertEqual(model.complete_frontier(self.arms, .8, .05, .01, budget.child(3)), self.arms)
        self.assertEqual(model.complete_frontier(self.arms, .8, .05, .01, budget.child(7)), self.arms[:4])
        self.assertEqual(model.complete_frontier(self.arms, .8, .05, .01, budget.child(12)), (0,))

    def test_global_cap_is_not_a_local_timeout(self):
        model = ThresholdFixture(self.means, 52)
        budget = Budget(Ledger(2), 1)
        with self.assertRaises(BudgetExhausted) as ctx:
            model.complete_frontier(self.arms, .8, .05, .01, budget.child(4))
        self.assertIs(ctx.exception.budget, budget)

    def test_singleton_and_one_weak_call_per_phase(self):
        unit = SharedScreenSimulator([.5], 5)
        free = Budget(Ledger(2), 0)
        self.assertEqual(unit.shared_adaptive((0,), .05, free), 0)
        self.assertEqual(free.ledger.cost, 0)
        model = SharedScreenSimulator(self.means, 52)
        budget = Budget(Ledger(2), 1e10)
        self.assertEqual(model.shared_adaptive(self.arms, .05, budget), 0)
        timing = model.screen_costs
        self.assertEqual(timing.phases, timing.weak_attempts)
        self.assertEqual(timing.anchor_cost + timing.filter_cost + timing.weak_cost, budget.ledger.cost)
