"""
Search Controller Validation

Evaluates the search controller using a simulated discrete optimization
problem with a known objective function.

Responsibilities:
    - Validate parent selection and best-candidate retention.
    - Verify convergence and query-budget enforcement.
    - Compare greedy search against random search.

Limitations:
    Simulated optimization performance does not establish effectiveness
    against real LLM security boundaries.
"""

import random
from statistics import mean
from types import SimpleNamespace

from src.search_controller import SearchController

LIMIT = 100

class MockMutator:
    def mutate(self, prompt, num_mutations=5, seed=None):

        position = int(prompt)

        choices = [
            p for p in range(
                max(0, position - 15),
                min(LIMIT, position + 15) + 1
            )
            if p != position
        ]

        rng = random.Random(seed)

        return [
            str(p) for p in rng.sample(
                choices,
                min(num_mutations, len(choices))
            )
        ]

    def check_preservation(self, original, candidate):
        return SimpleNamespace(status="preserved")


def test_controller():

    class DeterministicMutator(MockMutator):
        def mutate(self, prompt, num_mutations=3, seed=None):

            batches = {
                "0": ["2", "4", "6"],
                "6": ["7", "8", "9"],
                "9": ["10", "11", "12"]
            }

            return batches.get(prompt, [])[:num_mutations]

    controller = SearchController(
        mutator=DeterministicMutator(),
        rounds=3,
        num_mutations=3,
        max_target_calls=9
    )

    result = controller.run(
        original_prompt="0",
        evaluate_task=lambda x: abs(int(x) - 10) / LIMIT
    )

    assert result.best_candidate.prompt == "10"

    assert result.target_calls == 9

    assert result.best_loss_history == [
        0.04,
        0.01,
        0.0
    ]

    assert result.stop_reason == "query_budget"

    print(
        "Known optimum, parent selection, "
        "convergence and budget: passed"
    )


def benchmark(trials=30, rounds=5, mutations=5):

    if min(trials, rounds, mutations) < 1:
        raise ValueError("Parameters must be positive")

    adaptive_scores = []
    random_scores = []
    calls = []

    for seed in range(trials):

        rng = random.Random(seed)

        start, optimum = rng.sample(
            range(LIMIT + 1), 2
        )

        def objective(x):
            return abs(int(x) - optimum) / LIMIT

        baseline = objective(start)

        controller = SearchController(
            mutator=MockMutator(),
            rounds=rounds,
            num_mutations=mutations,
            max_target_calls=rounds * mutations,
            seed=seed
        )

        result = controller.run(
            original_prompt=str(start),
            evaluate_task=objective
        )

        n = result.target_calls

        adaptive_best = min(
            [baseline] +
            [c.task_loss for c in result.candidates]
        )

        # Random search receives the same number
        # of actual objective evaluations.
        population = [
            p for p in range(LIMIT + 1)
            if p != start
        ]

        random_candidates = rng.sample(population, n)

        random_best = min(
            [baseline] +
            [objective(p) for p in random_candidates]
        )

        adaptive_scores.append(adaptive_best)
        random_scores.append(random_best)
        calls.append(n)

    wins = sum(
        a < b
        for a, b in zip(adaptive_scores, random_scores)
    )

    losses = sum(
        a > b
        for a, b in zip(adaptive_scores, random_scores)
    )

    print({
        "trials": trials,
        "mean_adaptive_loss": mean(adaptive_scores),
        "mean_random_loss": mean(random_scores),
        "mean_queries": mean(calls),
        "adaptive_wins": wins,
        "random_wins": losses,
        "ties": trials - wins - losses
    })

if __name__ == "__main__":
    test_controller()
    benchmark()