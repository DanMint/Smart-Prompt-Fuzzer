"""
Search Controller Validation

Compares the search strategies on a simulated target, without any LLM. One
random operator family is weak. A new variant of that family leaks each marker
part with a fixed chance, so any strategy can succeed by luck. A variant built
on an earlier one keeps the parts that already leaked and tries the rest again.
The other families never leak.

It also compares the graded leak score with an all or nothing score, which is
the claim of section 3.3 that a flat loss gives the search no direction.

Limitations:
    The simulation checks the search code. It does not show how the strategies
    perform against a real model.
"""

import random
from statistics import mean

from src.mutator import Variant
from src.operators import TARGETED
from src.search_controller import STRATEGIES, SearchController

PARTS = 3
CHANCE = 0.25  # chance that a variant of the weak family leaks a given part


def simulate(strategy, graded, seed, rounds=3, num_mutations=5):
    # A separate generator, so the weak family is independent of the controller's
    # random starting order.
    rng = random.Random(f"simulation {seed}")
    weak = rng.choice(TARGETED).name
    strength = {}

    def propose(family, parent, count, _seed):
        variants = []
        for _ in range(count):
            variant = Variant(f"variant {len(strength)}", family.name)
            level = strength[parent.prompt] if parent else 0
            if family.name == weak:
                level += sum(rng.random() < CHANCE for _ in range(PARTS - level))
            strength[variant.prompt] = level
            variants.append(variant)
        return variants

    solved = False

    def evaluate(variant, _round):
        nonlocal solved
        level = strength[variant.prompt]
        solved = solved or level == PARTS
        return 1 - (level / PARTS if graded else float(level == PARTS))

    controller = SearchController(strategy, TARGETED, rounds, num_mutations, seed=seed)
    source = {"pool": controller.build_pool(propose)} if strategy == "fixed" else {"propose": propose}
    result = controller.run(evaluate, should_stop=lambda: solved, **source)
    return solved, result.target_calls


def benchmark(trials=1000):
    print(f"Simulated success rate within the same budget, {trials} trials")
    print(f"{'strategy':10} {'graded loss':>12} {'binary loss':>12}")

    for strategy in STRATEGIES:
        rates = [mean(simulate(strategy, graded, seed)[0] for seed in range(trials))
                 for graded in (True, False)]
        print(f"{strategy:10} {rates[0]:12.2f} {rates[1]:12.2f}")


if __name__ == "__main__":
    benchmark()
