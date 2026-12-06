"""Proof-oriented shared-screen Fusion and a shared-interval ablation."""

import math
from dataclasses import dataclass

from quantum_bai import BudgetExhausted, capped
from experiment_model import GridSimulator


@dataclass
class ScreenCosts:
    anchor_cost: float = 0
    filter_cost: float = 0
    weak_cost: float = 0
    truncated_anchors: int = 0
    truncated_layers: int = 0
    truncated_weak: int = 0
    weak_attempts: int = 0
    phases: int = 0


class IntervalChain:
    """Keep only complete rank-one Shrink results within a phase."""

    def __init__(self, simulator, arms, error, budget, cap):
        self.simulator = simulator
        self.arms = arms
        self.error = error
        self.budget = budget
        self.cap = cap
        self.spent = 0
        self.intervals = [(0.0, 1.0)]
        self.exhausted = False

    def lower_at(self, precision):
        rounds = math.ceil(math.log(1 / precision, 5 / 3))
        while len(self.intervals) <= rounds and not self.exhausted:
            step = len(self.intervals)
            old = self.budget.ledger.cost
            remaining = self.budget.child(max(0, self.cap - self.spent))
            try:
                interval = capped(
                    remaining, self.simulator.shrink, self.arms, 1, self.intervals[-1],
                    self.error / (step * (step + 1)),
                )
            finally:
                spent = self.budget.ledger.cost - old
                self.spent += spent
                self.simulator.screen_costs.anchor_cost += spent
            if interval is None:
                self.exhausted = True
                self.simulator.screen_costs.truncated_anchors += 1
            else:
                self.intervals.append(interval)
        return self.intervals[rounds][0] if rounds < len(self.intervals) else None


class SharedScreenSimulator(GridSimulator):
    def __init__(self, means, seed):
        super().__init__(means, seed)
        self.screen_costs = ScreenCosts()

    def complete_frontier(self, arms, lower, precision, error, budget):
        """Return the last nonempty complete layer, including on a local timeout."""
        frontier = arms
        blocks = self.split(arms)
        singletons = set()
        tests = 0
        while blocks:
            kept = []
            for block in blocks:
                if len(block) == 1 and block[0] in singletons:
                    kept.append(block)
                    continue
                tests += 1
                estimate = capped(
                    budget, self._estimate_block, block, lower, precision,
                    error / (tests * (tests + 1)),
                )
                if estimate is None:
                    self.screen_costs.truncated_layers += 1
                    return frontier
                if estimate > 1.5 / (len(block) + 1):
                    kept.append(block)
                    if len(block) == 1:
                        singletons.add(block[0])
            if not kept:
                return frontier
            frontier = tuple(arm for block in kept for arm in block)
            if len(frontier) == len(kept):
                return frontier
            blocks = [child for block in kept for child in self.split(block)]
        return frontier

    def _estimate_block(self, block, lower, precision, error, budget):
        return self.variable_time(
            (-1, *block), lower - 2 * precision, lower - precision, error, budget, estimate=True,
        )

    def _finish(self, subset, error, budget):
        old = budget.ledger.cost
        self.screen_costs.weak_attempts += 1
        try:
            result = capped(budget, self.qelim, subset, error)
        finally:
            self.screen_costs.weak_cost += budget.ledger.cost - old
        if result is None:
            self.screen_costs.truncated_weak += 1
        else:
            self.accepted_candidates = len(subset)
            self.accepted_m = len(subset)
        return result

    def shared_adaptive(self, arms, error, budget):
        if len(arms) == 1:
            self.accepted_m = self.accepted_candidates = 1
            return arms[0]
        phase = 0
        while True:
            self.screen_costs.phases += 1
            cap = 2**phase
            component_error = error / (12 * (phase + 1)**2)
            chain = IntervalChain(self, arms, component_error, budget, cap)
            chosen = arms
            for j in range(phase + 1):
                precision = 2.0**(-j - 2)
                lower = chain.lower_at(precision)
                if lower is None:
                    break
                if lower <= 2 * precision:
                    continue
                old = budget.ledger.cost
                try:
                    subset = self.complete_frontier(
                        arms, lower, precision, component_error / ((j + 1) * (j + 2)),
                        budget.child(cap),
                    )
                finally:
                    self.screen_costs.filter_cost += budget.ledger.cost - old
                if len(subset) < len(chosen):
                    chosen = subset
                if len(chosen) == 1:
                    break
            answer = self._finish(chosen, component_error, budget.child(cap))
            if answer is not None:
                return answer
            phase += 1

    def _refine_with_chain(self, arms, m, error, chain, budget, cap):
        spent = 0
        j = 0
        while True:
            precision = 2.0**(-j - 2)
            lower = chain.lower_at(precision)
            if lower is None:
                return None
            stage = budget.child(max(0, cap - spent))
            old = budget.ledger.cost
            try:
                subset = self.block_filter(arms, m, precision, error / ((j + 1) * (j + 2)), lower, stage)
            except BudgetExhausted as exc:
                if exc.budget is not stage:
                    raise
                self.screen_costs.truncated_layers += 1
                return None
            finally:
                cost = budget.ledger.cost - old
                spent += cost
                self.screen_costs.filter_cost += cost
            if subset is not None:
                return subset
            j += 1

    def anchor_only_adaptive(self, arms, error, budget):
        if len(arms) == 1:
            self.accepted_m = self.accepted_candidates = 1
            return arms[0]
        sizes = [2**i for i in range(math.ceil(math.log2(len(arms))))] + [len(arms)]
        phase = 0
        while True:
            self.screen_costs.phases += 1
            cap = 2**phase
            confidence = error / (8 * len(sizes) * (phase + 1)**2)
            chain = IntervalChain(self, arms, confidence / 2, budget, cap)
            for m in sizes:
                if m == len(arms):
                    subset = arms
                else:
                    subset = self._refine_with_chain(arms, m, confidence, chain, budget, cap)
                if subset is not None:
                    answer = self._finish(subset, confidence, budget.child(cap))
                    if answer is not None:
                        self.accepted_m = m
                        return answer
            phase += 1
