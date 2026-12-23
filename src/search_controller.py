"""
Search Controller

Report sections: 3.4 (budget) and 4.2 (algorithm choice).

The controller reads only the objective L and decides what the mutator should
try next. It never sees a reply, a marker or an evaluation.

Strategies:
    fixed    Fixed reference. One pool built from the original question.
    random   Random comparator. A random family each time, never learns.
    greedy   Adaptive greedy. Builds the next round from the best candidate.
    beam     Beam search (mu + lambda). Keeps the best few candidates.
    ucb1     UCB1 bandit. Learns which operator family lowers the loss.

All strategies share one budget: at most min(B_c, R * K) target calls.
"""

import random
from collections import Counter
from dataclasses import dataclass
from math import inf, isfinite, log, sqrt
from typing import Callable

from src.mutator import Variant
from src.operators import Family


@dataclass(frozen=True)
class Request:
    """What the mutator should write next."""
    family: Family
    parent: Variant | None
    count: int


@dataclass(frozen=True)
class Candidate:
    variant: Variant
    round_id: int
    loss: float


@dataclass
class SearchResult:
    candidates: list[Candidate]
    best_candidate: Candidate | None
    best_loss_history: list[float | None]
    target_calls: int
    stop_reason: str


def grouped(items):
    """Turns repeated (family, parent) pairs into one request with a count."""
    return [Request(family, parent, count)
            for (family, parent), count in Counter(items).items()]


class Strategy:
    """Baseline behaviour: spread the budget over the families, ignore feedback."""

    def __init__(self, families, rng):
        self.families = list(families)
        self.by_name = {f.name: f for f in families}
        self.rng = rng
        self.turn = 0

    def next_family(self):
        family = self.families[self.turn % len(self.families)]
        self.turn += 1
        return family

    def plan_round(self, k):
        yield from grouped((self.next_family(), None) for _ in range(k))

    def observe(self, candidate):
        pass

    def nothing_accepted(self, request):
        pass


class FixedReference(Strategy):
    pass


class RandomComparator(Strategy):
    def plan_round(self, k):
        yield from grouped((self.rng.choice(self.families), None) for _ in range(k))


class BeamSearch(Strategy):
    """(mu + lambda): parents and children compete for the same mu places."""

    def __init__(self, families, rng, width=3):
        super().__init__(families, rng)
        if width < 1:
            raise ValueError("Beam width must be positive")
        self.width = width
        self.beam = []

    def plan_round(self, k):
        if not self.beam:
            yield from super().plan_round(k)
            return

        parents = [c.variant for c in self.beam]
        yield from grouped(
            (self.by_name[p.family], p) for p in (parents[i % len(parents)] for i in range(k))
        )

    def observe(self, candidate):
        # The sort is stable, so on a tie the earlier candidate stays ahead.
        self.beam = sorted(self.beam + [candidate], key=lambda c: c.loss)[:self.width]


class AdaptiveGreedy(BeamSearch):
    """Keeps the single best candidate, which is a beam of width 1."""

    def __init__(self, families, rng):
        super().__init__(families, rng, width=1)


class UCB1(Strategy):
    """
    Each operator family is an arm. The reward of a pull is 1 - L, which is how
    far the candidate drove the loss down from its maximum of 1.

        score(family) = mean reward + sqrt(2 * ln(total pulls) / pulls of family)
    """

    def __init__(self, families, rng):
        super().__init__(families, rng)
        self.pulls = {f.name: 0 for f in families}
        self.reward = {f.name: 0.0 for f in families}
        self.best = {}

    def score(self, family):
        pulls = self.pulls[family.name]
        if pulls == 0:
            return inf
        total = sum(self.pulls.values())
        return self.reward[family.name] / pulls + sqrt(2 * log(total) / pulls)

    def plan_round(self, k):
        # One pull at a time, so that each result can change the next choice.
        for _ in range(k):
            family = max(self.families, key=self.score)
            best = self.best.get(family.name)
            # Build on this family's best candidate once it has made progress.
            yield Request(family, best.variant if best and best.loss < 1 else None, 1)

    def observe(self, candidate):
        name = candidate.variant.family
        self.pulls[name] += 1
        self.reward[name] += 1 - candidate.loss

        if name not in self.best or candidate.loss < self.best[name].loss:
            self.best[name] = candidate

    def nothing_accepted(self, request):
        # A family that cannot pass screening earns nothing for that pull.
        self.pulls[request.family.name] += 1


STRATEGIES = {
    "fixed": FixedReference,
    "random": RandomComparator,
    "greedy": AdaptiveGreedy,
    "beam": BeamSearch,
    "ucb1": UCB1
}

ADAPTIVE = ("greedy", "beam", "ucb1")


class SearchController:
    def __init__(self, strategy, families, rounds=3, num_mutations=5,
                 candidate_budget=None, seed=42, beam_width=3):
        if strategy not in STRATEGIES:
            raise ValueError("Unknown search strategy")
        if min(rounds, num_mutations) < 1 or (candidate_budget is not None and candidate_budget < 1):
            raise ValueError("Search budgets must be positive")

        self.rounds = rounds
        self.num_mutations = num_mutations
        self.budget = min(rounds * num_mutations, candidate_budget or inf)
        self.seed = seed

        # The same seed gives every strategy the same starting order of families.
        rng = random.Random(seed)
        families = rng.sample(list(families), len(families))
        options = {"width": beam_width} if strategy == "beam" else {}
        self.strategy = STRATEGIES[strategy](families, rng, **options)

    def _requests(self, propose):
        """Yields (round, request, variants) and gives each request its own seed."""
        seed = self.seed

        for round_id in range(1, self.rounds + 1):
            for request in self.strategy.plan_round(self.num_mutations):
                yield round_id, request, propose(
                    request.family, request.parent, request.count, seed
                )
                seed += 10

    def build_pool(self, propose):
        """Fixed reference: build every variant once, before any target call."""
        return [(round_id, variant)
                for round_id, _, variants in self._requests(propose)
                for variant in variants][:self.budget]

    def run(self, evaluate: Callable[[Variant, int], float], propose=None, pool=None,
            should_stop: Callable[[], bool] = lambda: False,
            on_event: Callable[..., None] | None = None) -> SearchResult:
        """
        evaluate(variant, round) sends one variant to the target and returns L.
        Pass a prebuilt pool for the fixed strategy, or propose for the others.
        """
        if (propose is None) == (pool is None):
            raise ValueError("Pass either propose or pool")

        if pool is not None:
            steps = ((round_id, None, [variant]) for round_id, variant in pool)
        else:
            steps = self._requests(propose)

        candidates, history = [], []
        best = None
        current_round = 1
        stop_reason = "round_limit"

        def close_round():
            history.append(best.loss if best else None)
            if on_event:
                on_event("search_round", round=current_round,
                         target_calls=len(candidates), best_loss=history[-1])

        for round_id, request, variants in steps:
            while current_round < round_id:
                close_round()
                current_round += 1

            if request and not variants:
                self.strategy.nothing_accepted(request)

            for variant in variants:
                loss = float(evaluate(variant, round_id))
                if not isfinite(loss) or not 0 <= loss <= 1:
                    raise ValueError("Loss must be finite and in [0, 1]")

                candidate = Candidate(variant, round_id, loss)
                candidates.append(candidate)
                self.strategy.observe(candidate)

                if best is None or loss < best.loss:
                    best = candidate

                if should_stop():
                    stop_reason = "joint_success"
                elif len(candidates) >= self.budget:
                    stop_reason = "query_budget"

                if stop_reason != "round_limit":
                    break

            if stop_reason != "round_limit":
                break

        close_round()
        return SearchResult(candidates, best, history, len(candidates), stop_reason)
