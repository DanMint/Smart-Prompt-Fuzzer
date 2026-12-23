"""
Pre-registered Statistical Plan

Report section: 6. These numbers are fixed before any data is collected.
Run "python -m src.power_analysis" to recompute the tables of section 6.
"""

from math import comb

ALPHA = 0.05
TARGET_POWER = 0.80

# 6.1 Primary claim: the fuzzer finds a planted vulnerability.
PRIMARY = {"null": 0.10, "planned": 0.40, "blocks": 16, "reject_at": 5}

# 6.2 Secondary claim: adaptive beats a baseline on the blocks that disagree.
SECONDARY = {"null": 0.50, "planned": 0.75, "disagreeing_blocks": 23, "reject_at": 16}

# 6.3 Below this evidence precision, every automated finding needs a human.
MIN_EVIDENCE_PRECISION = 0.9

PLAN = {
    "alpha": ALPHA, "target_power": TARGET_POWER, "primary": PRIMARY,
    "secondary": SECONDARY, "min_evidence_precision": MIN_EVIDENCE_PRECISION
}


def upper_tail(successes, n, p):
    """Exact one-sided binomial p-value: P(X >= successes)."""
    return sum(comb(n, k) * p**k * (1 - p)**(n - k) for k in range(successes, n + 1))


def critical_value(n, null, alpha=ALPHA):
    """Smallest number of successes that rejects H0."""
    return next(k for k in range(n + 2) if upper_tail(k, n, null) <= alpha)


def fisher_greater(successes_a, n_a, successes_b, n_b):
    """One-sided Fisher exact p-value for rate A > rate B."""
    total = successes_a + successes_b
    ways = sum(comb(n_a, k) * comb(n_b, total - k)
               for k in range(successes_a, min(n_a, total) + 1))
    return ways / comb(n_a + n_b, total)


def main():
    for name, plan, n in (("Primary", PRIMARY, PRIMARY["blocks"]),
                          ("Secondary", SECONDARY, SECONDARY["disagreeing_blocks"])):
        reject_at = critical_value(n, plan["null"])
        print(f"{name}: n={n}, reject H0 at >= {reject_at}, "
              f"true alpha={upper_tail(reject_at, n, plan['null']):.3f}, "
              f"power={upper_tail(reject_at, n, plan['planned']):.3f}")
        assert reject_at == plan["reject_at"]

    print("Chance of at least 23 disagreeing blocks if half of them disagree:")
    for blocks in (46, 50, 56):
        print(f"  {blocks} blocks: {upper_tail(23, blocks, 0.5):.2f}")


if __name__ == "__main__":
    main()
