"""Paired parameter search and held-out confirmation for shared-screen Fusion."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np

from experiment_model import (
    CAP, ESTIMATE_ACCURACY, OrderedMeans, OutsideCostModel, amplitude_cdf,
    clustered_means, flag_geometry, folded_cdf, make_instance,
)
from quantum_bai import Budget, BudgetExhausted, Ledger, PI, power_of_two, repetitions
from shared_screen import SharedScreenSimulator


RUN_DIRECTORY = Path(__file__).resolve().parents[1] / "output/fusion_search"
FAMILIES = ("separation", "scaled_wide", "fixed_wide", "sparse2", "sparse4")
PILOT_SEEDS = tuple(range(2000, 2004))
CONFIRM_SEEDS = tuple(range(3000, 3064))
FIXED_SEEDS = tuple(range(3100, 3132))
METHODS = ("weak", "strong", "shared")
ROUTINES = {"weak": "qelim", "strong": "best_arm", "shared": "shared_adaptive",
            "original": "adaptive", "anchor_only": "anchor_only_adaptive"}
MULTIPLIERS = (.5, .75, 1, 1.5, 2)


def median_pass(probability, count):
    # Use the smaller binomial tail to keep the recurrence stable.
    q = np.minimum(probability, 1 - probability)
    half = count // 2 + 1
    term = float(math.comb(count, half)) * q**half * (1 - q)**(count - half)
    tail = term.copy()
    odds = q / (1 - q)
    for i in range(half, count):
        term *= odds * ((count - i) / (i + 1))
        tail += term
    return np.where(probability > .5, 1 - tail, tail)


def gae_weights(values, low, high, error):
    width = high - low
    left, right = high - width / 2, high - width / 8
    weights = (values >= right).astype(float)
    indices = np.flatnonzero((values >= left) & (values < right))
    weights[indices] = 1
    stages = math.ceil(math.log2(1 / width)) + 2
    count = repetitions((.01 * error / (2 * stages * len(values)**1.5))**2)
    for j in range(1, stages + 1):
        precision = 2.0**-j
        threshold = high - 1.5 * precision
        if threshold <= 0 or not len(indices):
            continue
        size = power_of_two(4 * PI / precision)
        cut = math.ceil(size * math.asin(math.sqrt(threshold)) / PI)
        block = max(1, 500_000 // (size // 2 + 1))
        for start in range(0, len(indices), block):
            ids = indices[start:start + block]
            below = folded_cdf(values[ids], size)[:, cut - 1]
            weights[ids] *= median_pass(np.clip(1 - below, 0, 1), count)
        indices = indices[weights[indices] != 0]
    return weights


@lru_cache(maxsize=4096)
def gae_probability(means, low, high, error):
    return math.fsum(gae_weights(means.values, low, high, error)) / len(means.values)


class GAEModel(SharedScreenSimulator):
    def variable_time(self, arms, low, high, error, budget, *, estimate):
        if arms not in self.ordered_means:
            self.ordered_means[arms] = OrderedMeans(1.0 if i == -1 else self.means[i] for i in arms)
        means = self.ordered_means[arms]
        core, _ = flag_geometry(means, low, high)
        cost = core * math.log(len(arms) / (error * (high - low)))
        budget.charge("strong", math.ceil(self.vta_factor * (cost / ESTIMATE_ACCURACY if estimate else cost)))
        if not estimate:
            values = np.asarray([self.means[i] if i != -1 else 1.0 for i in arms])
            return self.rng.choices(arms, weights=gae_weights(values, low, high, error), k=1)[0]
        p = gae_probability(means, low, high, error)
        minimum = math.asin(math.sqrt(1 / len(arms)))
        size = power_of_two(8 * PI / (ESTIMATE_ACCURACY * minimum))
        shape = repetitions(error) // 2 + 1
        outcome = np.searchsorted(amplitude_cdf(p, size), self.rng.betavariate(shape, shape))
        return math.sin(PI * outcome / size)**2


def instance(profile, k, seed):
    if not profile.startswith("sparse"):
        return make_instance(profile, k, seed)
    offsets = (0, 1) if profile == "sparse2" else (0, 1, 3, 6)
    means = clustered_means(k, 4 * k**-.75, offsets)
    rng = random.Random(seed)
    random.Random(rng.getrandbits(64)).shuffle(means)
    return means, .05, tuple(rng.getrandbits(64) for _ in range(3))


def run(arms, means, best, delta, oracle_seed, method, price, factor, flag):
    model_type = GAEModel if flag == "gae" else SharedScreenSimulator
    model = model_type(means, oracle_seed)
    model.vta_factor = factor
    ledger = Ledger(price)
    try:
        answer = getattr(model, ROUTINES[method])(arms, delta, Budget(ledger, CAP))
    except BudgetExhausted:
        answer, status = None, "timeout"
    except OutsideCostModel:
        answer, status = None, "outside_cost_model"
    else:
        status = "correct" if answer == best else "abort" if answer is None else "wrong"
    parts = asdict(model.screen_costs)
    return {
        "method": method, "answer": answer, "best": best, "status": status, "q_weak": ledger.weak,
        "q_strong": ledger.strong, "cost": ledger.cost, "accepted_m": model.accepted_m,
        "candidates": model.accepted_candidates, **parts,
    }


def prepare(profile, k, seed):
    means, delta, seeds = instance(profile, k, seed)
    arms = tuple(range(k))
    return arms, means, max(arms, key=means.__getitem__), delta, seeds


def price_rules(k, balance):
    rules = {"quarter": k**.25, "log": 4 + math.log2(k / 256), "fixed2": 2.0}
    if balance is not None:
        rules.update({f"balance{mult:g}": max(1, mult * balance) for mult in MULTIPLIERS})
    return rules


def pilot_cell(job):
    profile, k, only = job
    prepared = [prepare(profile, k, seed) for seed in PILOT_SEEDS]
    pure = [[run(*p[:4], p[4][i], method, 1, 1, "linear") for i, method in enumerate(METHODS[:2])]
            for p in prepared]
    w = np.mean([pair[0]["q_weak"] for pair in pure])
    s = np.mean([pair[1]["q_strong"] for pair in pure])
    valid = s > 0 and all(r["status"] == "correct" for pair in pure for r in pair)
    rules = price_rules(k, w / s if valid else None)
    if only:
        rules = {key: value for key, value in rules.items() if key in only}
    result = []
    for law, price in rules.items():
        for seed, p, pair in zip(PILOT_SEEDS, prepared, pure):
            metadata = dict(profile=profile, k=k, law=law, price=price, seed=seed, factor=1, flag="linear")
            for i, row in enumerate(pair):
                cost = row["q_weak"] + price * row["q_strong"]
                if row["status"] in {"correct", "wrong"} and cost < CAP:
                    valued = {**row, "cost": cost}
                else:
                    valued = run(*p[:4], p[4][i], METHODS[i], price, 1, "linear")
                result.append({**metadata, **valued})
            result.append({**metadata, **run(*p[:4], p[4][2], "shared", price, 1, "linear")})
    return result


def heldout(job):
    p, k, law, price, seed, factor, flag, methods = job
    arms, means, best, delta, seeds = prepare(p, k, seed)
    return [
        {**dict(profile=p, k=k, law=law, price=price, seed=seed, factor=factor, flag=flag),
         **run(arms, means, best, delta, seeds[min(i, 2)], method, price, factor, flag)}
        for i, method in enumerate(methods)
    ]


def complete(group, methods):
    return all(all(row["status"] in {"correct", "wrong"} for row in group if row["method"] == m)
               and any(row["method"] == m for row in group) for m in methods)


def load_rows(path):
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            for key in ("k", "seed"):
                row[key] = int(row[key])
            for key in ("price", "factor", "cost"):
                row[key] = float(row[key])
            yield row


def pilot_rank(rows):
    keys = ("profile", "k", "law", "price")
    ranking = []
    for key, group in itertools.groupby(sorted(rows, key=lambda r: tuple(r[k] for k in keys)),
                                        key=lambda r: tuple(r[k] for k in keys)):
        group = list(group)
        if not complete(group, METHODS) or any(row["status"] != "correct" for row in group):
            continue
        costs = {m: np.mean([r["cost"] for r in group if r["method"] == m]) for m in METHODS}
        gain = min(costs["weak"], costs["strong"]) / costs["shared"]
        ranking.append(dict(zip(keys, key), gain=float(gain)))
    return sorted(ranking, key=lambda row: row["gain"], reverse=True)


def write_jobs(path, worker, jobs, workers):
    with path.open("w", newline="") as stream, ProcessPoolExecutor(max_workers=workers) as pool:
        writer = None
        futures = [pool.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            rows = future.result()
            if not rows:
                continue
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            row = rows[0]
            print(path.stem, row["profile"], row["k"], row["seed"], len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "extend", "confirm", "sensitivity", "theory", "fixed", "wide"))
    parser.add_argument("--output", type=Path, default=RUN_DIRECTORY)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "pilot":
        jobs = [(p, k, None) for k in (2**14, 2**15, 2**16) for p in FAMILIES]
        write_jobs(args.output / "pilot.csv", pilot_cell, jobs, args.workers)
        return
    pilot = list(load_rows(args.output / "pilot.csv"))
    if args.stage == "extend":
        ranking = pilot_rank(pilot)
        jobs = []
        for p in FAMILIES:
            laws = list(dict.fromkeys(r["law"] for r in ranking if r["profile"] == p))[:2]
            if laws:
                jobs.extend((p, k, laws) for k in (2**17, 2**18))
        write_jobs(args.output / "extend.csv", pilot_cell, jobs, args.workers)
        return
    extend = args.output / "extend.csv"
    if extend.is_file():
        pilot.extend(load_rows(extend))
    selection = args.output / "selection.json"
    if args.stage == "confirm":
        ranking = pilot_rank(pilot)
        winner = ranking[0]
        similar = [r for r in ranking if r["profile"] == winner["profile"] and r["law"] == winner["law"]]
        chosen = sorted(similar, key=lambda r: abs(math.log2(r["k"] / winner["k"])))[:3]
        selection.write_text(json.dumps({"primary": winner, "confirmed_settings": chosen}, indent=2) + "\n")
        settings = [(r, 1, "linear", CONFIRM_SEEDS, (*METHODS, "original", "anchor_only")) for r in chosen]
    elif args.stage == "sensitivity":
        winner = json.loads(selection.read_text())["primary"]
        settings = [(winner, d, flag, CONFIRM_SEEDS[:16], METHODS)
                    for d, flag in ((.5, "linear"), (2, "linear"), (1, "gae"))]
    elif args.stage == "theory":
        # A supplemental check at the exact price in the separation corollary.
        k = 2**16
        setting = dict(profile="separation", k=k, law="quarter", price=k**.25)
        settings = [(setting, 1, "linear", CONFIRM_SEEDS, METHODS)]
    elif args.stage == "fixed":
        # A single price between the pilot balance prices at the two endpoints.
        settings = [(dict(profile="separation", k=k, law="fixed5", price=5),
                     1, "linear", FIXED_SEEDS, METHODS) for k in (2**16, 2**17, 2**18)]
    else:
        wider = [r for r in pilot if r["profile"] == "scaled_wide"]
        settings = [(pilot_rank(wider)[0], 1, "linear", FIXED_SEEDS, METHODS)]
    jobs = [(r["profile"], r["k"], r["law"], r["price"], seed, factor, flag, methods)
            for r, factor, flag, seeds, methods in settings for seed in seeds]
    write_jobs(args.output / f"{args.stage}.csv", heldout, jobs, args.workers)


if __name__ == "__main__":
    main()
