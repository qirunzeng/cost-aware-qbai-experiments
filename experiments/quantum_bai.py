"""Budgets and shared query primitives for Q-Elim, BestArm, and the Fusion ablations."""

from dataclasses import dataclass
import math
import statistics


PI = math.pi
AE_SUCCESS = 8 / PI**2


@dataclass
class Ledger:
    price: float
    weak: int = 0
    strong: int = 0

    @property
    def cost(self):
        return self.weak + self.price * self.strong


class BudgetExhausted(Exception):
    def __init__(self, budget):
        self.budget = budget


class Budget:
    def __init__(self, ledger, limit, parent=None):
        self.ledger = ledger
        self.limit = limit
        self.parent = parent
        self.start = ledger.cost

    def child(self, limit):
        return Budget(self.ledger, limit, parent=self)

    def charge(self, kind, calls, *, check_only=False):
        price = 1 if kind == "weak" else self.ledger.price
        scope = self
        paid = calls
        exhausted = None
        while scope is not None:
            left = scope.limit - (self.ledger.cost - scope.start)
            slack = 4 * math.ulp(max(scope.limit, self.ledger.cost, 1))
            affordable = max(0, math.floor((left + slack) / price))
            if affordable < calls and affordable <= paid:
                paid, exhausted = affordable, scope
            scope = scope.parent
        if not check_only or exhausted is not None:
            setattr(self.ledger, kind, getattr(self.ledger, kind) + paid)
        if exhausted is not None:
            raise BudgetExhausted(exhausted)


def capped(budget, algorithm, *args):
    try:
        return algorithm(*args, budget)
    except BudgetExhausted as error:
        if error.budget is not budget:
            raise
        return None


def power_of_two(value):
    return 1 << max(1, math.ceil(math.log2(value)))


def repetitions(error):
    # Chernoff's bound for a majority of independent QPE measurements.
    bound = 2 * math.sqrt(AE_SUCCESS * (1 - AE_SUCCESS))
    count = math.ceil(math.log(error) / math.log(bound))
    return count | 1


def phase_probability(size, phase, outcome):
    distance = math.remainder(size * phase - outcome, size)
    if abs(distance) < 1e-12:
        return 1.0
    return (math.sin(PI * distance) / (size * math.sin(PI * distance / size)))**2


def phase_sample(size, phase, rng):
    """Sample the QPE Dirichlet kernel without allocating its size outcomes."""
    if phase == 0 or phase == 0.5:
        return round(size * phase)
    center = round(size * phase)
    while True:
        magnitude = int(1 / (1 - rng.random())) - 1
        offset = magnitude if rng.getrandbits(1) else -magnitude
        if not -size // 2 <= offset < size // 2:
            continue
        proposal = 0.5 / ((magnitude + 1) * (magnitude + 2))
        if magnitude == 0:
            proposal *= 2
        value = (center + offset) % size
        # For |offset| >= 1 the kernel is at most 1/[4(|offset|-1/2)^2].
        if rng.random() * 12 * proposal < phase_probability(size, phase, value):
            return value


def estimate_angle(proba, size, error, prep, kind, rng, budget):
    count = repetitions(error)
    budget.charge(kind, count * (2 * size - 1) * prep)
    phase = math.asin(math.sqrt(proba)) / PI
    # Folding the phase makes the two Grover eigenphases give the same law.
    outcomes = [phase_sample(size, phase, rng) for _ in range(count)]
    return PI * statistics.median(min(y, size - y) for y in outcomes) / size


class Simulator:
    def __init__(self, means, rng):
        self.means = means
        self.rng = rng
        self.accepted_m = None
        self.accepted_candidates = None

    def qelim_round(self, arms, size, confidence, kind, budget):
        return [
            math.sin(estimate_angle(
                self.means[i], size, confidence, 1, kind, self.rng, budget
            ))**2
            for i in arms
        ]

    def qelim(self, arms, error, budget, *, kind="weak"):
        arms = list(arms)
        phase = 1
        while len(arms) > 1:
            precision = 2.0**-phase
            size = power_of_two(PI / precision)
            confidence = error * precision / len(arms)
            estimates = self.qelim_round(arms, size, confidence, kind, budget)
            cutoff = max(estimates) - 2 * precision
            arms = [arm for arm, estimate in zip(arms, estimates) if estimate > cutoff]
            phase += 1
        return arms[0]

    def variable_time(self, arms, low, high, error, budget, *, estimate):
        raise NotImplementedError

    def shrink(self, arms, rank, interval, error, budget):
        a, b = interval
        step = (b - a) / 5
        augmented = (-1, *arms)
        r1 = self.variable_time(
            augmented, a + step, a + 3 * step, error / 2, budget, estimate=True
        )
        r2 = self.variable_time(
            augmented, a + 2 * step, a + 4 * step, error / 2, budget, estimate=True
        )
        cutoff = (rank + 0.5) / len(augmented)
        offset = int(r1 > cutoff) + int(r2 > cutoff)
        return a + offset * step, a + (offset + 3) * step

    def best_arm(self, arms, error, budget):
        arms = tuple(arms)
        if len(arms) == 1:
            return arms[0]
        first = second = (0.0, 1.0)
        trial_error = error / 16
        while first[0] - second[1] < 2 * (first[1] - first[0]):
            first = self.shrink(arms, 1, first, trial_error, budget)
            second = self.shrink(arms, 2, second, trial_error, budget)
            trial_error /= 2
        return self.variable_time(
            arms, second[1], first[0], error / 2, budget, estimate=False
        )

    @staticmethod
    def split(arms):
        if len(arms) == 1:
            return [arms]
        middle = len(arms) // 2
        return [arms[:middle], arms[middle:]]

    def block_elim(self, arms, m, precision, error, budget):
        if len(arms) <= m:
            return arms
        interval = (0.0, 1.0)
        rounds = math.ceil(math.log(1 / precision, 5 / 3))
        for step in range(1, rounds + 1):
            interval = self.shrink(arms, 1, interval, error / (2 * step * (step + 1)), budget)
        lower = interval[0]
        return self.block_filter(arms, m, precision, error, lower, budget)

    def block_filter(self, arms, m, precision, error, lower, budget):
        if lower <= 2 * precision:
            return None
        blocks = self.split(arms)
        depth = math.ceil(math.log2(len(arms)))
        test_error = error / (4 * m * (1 + depth))
        for _ in range(depth):
            kept = []
            for block in blocks:
                ratio = self.variable_time(
                    (-1, *block), lower - 2 * precision, lower - precision,
                    test_error, budget, estimate=True
                )
                if ratio > 1.5 / (len(block) + 1):
                    kept.append(block)
            if not kept or len(kept) > m:
                return None
            labels = tuple(arm for block in kept for arm in block)
            if len(labels) <= m:
                return labels
            blocks = [child for block in kept for child in self.split(block)]
        return None

    def refine(self, arms, m, error, budget):
        attempt = 0
        while True:
            subset = self.block_elim(
                arms, m, 2.0**(-attempt - 2), error / ((attempt + 1) * (attempt + 2)), budget
            )
            if subset is not None:
                return subset
            attempt += 1

    def adaptive(self, arms, error, budget):
        depth = math.ceil(math.log2(len(arms)))
        candidates = [2**i for i in range(depth)] + [len(arms)]
        phase = 0
        while True:
            cap = 2**phase
            confidence = error / (8 * len(candidates) * (phase + 1)**2)
            for m in candidates:
                subset = capped(budget.child(cap), self.refine, arms, m, confidence)
                if subset is not None:
                    answer = capped(budget.child(cap), self.qelim, subset, confidence)
                    if answer is not None:
                        self.accepted_m = m
                        self.accepted_candidates = len(subset)
                        return answer
            phase += 1
