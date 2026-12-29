"""How often does noise pass the check when the report leaves attempts out?

One session tries 200 rules on five years of daily returns and reports the best one.
No rule has any skill. A reviewer applies the deflated Sharpe ratio (Bailey and Lopez
de Prado, 2014) to what the report shows and accepts the rule at 95 %.

The script does not simulate the days. It draws the measured Sharpe ratios directly: for a
rule without skill they are close to normal with mean 0 and standard deviation 1/sqrt(days).
Standard library only.

Run: python examples/attempt-count/attempt_count.py [--sessions N] [--seed N]
"""
import argparse
import math
import random
from statistics import NormalDist, median, variance

EULER = 0.5772156649015329
NORMAL = NormalDist()
DAYS, DAYS_A_YEAR, TRIED = 1250, 250, 200


def expected_best(spread, attempts):
    """Expected highest Sharpe ratio of so many independent attempts without skill.

    ``spread`` is the variance of the Sharpe ratios across the attempts.
    """
    if attempts == 1:
        return 0.0
    return math.sqrt(spread) * ((1 - EULER) * NORMAL.inv_cdf(1 - 1 / attempts)
                                + EULER * NORMAL.inv_cdf(1 - 1 / (attempts * math.e)))


def deflated_sharpe(sharpe, days, spread, attempts, skew=0.0, kurtosis=3.0):
    """Probability that the true Sharpe ratio is above what luck alone would give. Ratios are per day."""
    scale = math.sqrt(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe * sharpe)
    return NORMAL.cdf((sharpe - expected_best(spread, attempts)) * math.sqrt(days - 1) / scale)


def accepted(shown, stated, spread=None):
    """The reviewer's verdict on the best of the Sharpe ratios shown, with so many attempts stated.

    The spread is measured on what is shown, unless the reviewer brings one.
    """
    if spread is None:
        spread = variance(shown) if len(shown) > 1 else 0.0
    return deflated_sharpe(max(shown), DAYS, spread, stated) > 0.95


def accepted_plain(best, attempts):
    """Bonferroni's correction: one-sided 5 % for all attempts together. It needs the count only."""
    return NORMAL.cdf(best * math.sqrt(DAYS)) > 1 - 0.05 / attempts


def draw(rng, true_yearly=0.0, alike=0.0, common=0.0):
    """One measured daily Sharpe ratio of a rule with this true yearly one.

    ``alike`` is the correlation between attempts and ``common`` the luck they share.
    """
    true = true_yearly / math.sqrt(DAYS_A_YEAR)
    own = rng.gauss(0, math.sqrt((1 + true * true / 2) / DAYS))
    return true + math.sqrt(alike) * common + math.sqrt(1 - alike) * own


def noise_table(rng, sessions, shown=(1, 5, 10, 20, 50, TRIED)):
    """Share of sessions in which noise passes: the count stated is what is shown, or all that were tried.

    The last two values are for a reviewer who sees one result and the true count: first with the spread
    that luck alone gives independent attempts, then with Bonferroni's correction.
    """
    passed = {(k, stated): 0 for k in shown for stated in (k, TRIED)}
    best, by_luck, plain = [], 0, 0
    for _ in range(sessions):
        ranked = sorted((draw(rng) for _ in range(TRIED)), reverse=True)
        best.append(ranked[0] * math.sqrt(DAYS_A_YEAR))
        for k, stated in passed:
            if k > 1 or stated == 1:  # one result has no spread, so the check cannot use a larger count
                passed[k, stated] += accepted(ranked[:k], stated)
        by_luck += accepted(ranked[:1], TRIED, spread=1 / DAYS)
        plain += accepted_plain(ranked[0], TRIED)
    return median(best), {key: n / sessions for key, n in passed.items()}, by_luck / sessions, plain / sessions


def skill_row(rng, sessions, true_yearly, alike=0.0):
    """Share of sessions in which a rule with this true yearly ratio is the best one and passes.

    Tried alone; one of 200 with the full list; one of 200 with the true count and the spread of
    pure luck; one of 200 with Bonferroni's correction.
    """
    passed = [0, 0, 0, 0]
    for _ in range(sessions):
        common = rng.gauss(0, 1 / math.sqrt(DAYS))
        good, *others = (draw(rng, true, alike, common) for true in [true_yearly] + [0.0] * (TRIED - 1))
        best = good > max(others)
        passed[0] += accepted([good], 1)
        passed[1] += best and accepted([good, *others], TRIED)
        passed[2] += best and accepted([good], TRIED, spread=1 / DAYS)
        passed[3] += best and accepted_plain(good, TRIED)
    return [count / sessions for count in passed]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sessions", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20270413)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    best, noise, by_luck, plain = noise_table(rng, args.sessions)
    print(f"{args.sessions} sessions, each tries {TRIED} rules without skill on {DAYS} days")
    print(f"yearly Sharpe ratio of the best rule, median: {best:.2f}\n")
    print("noise accepted, by what the report shows")
    print(f"{'results shown':>14} {'states that number':>20} {f'states all {TRIED}':>16}")
    for k in sorted({k for k, _ in noise}):
        full = "" if k == 1 else f"{noise[k, TRIED]:.1%}"
        print(f"{k:>14} {noise[k, k]:>20.1%} {full:>16}")
    print(f"one result, the true count and the spread of pure luck: {by_luck:.1%}")
    print(f"one result, the true count and Bonferroni's correction: {plain:.1%}")

    print(f"\na rule with skill accepted, alone or as one of {TRIED}")
    print(f"{'true ratio':>14} {'alone':>9} {'full list':>11} {'count, pure luck':>18} {'Bonferroni':>12}")
    for true, alike in ((1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (2.0, 0.6)):
        alone, full, luck, plain = skill_row(rng, args.sessions, true, alike)
        note = f"  attempts alike, correlation {alike}" if alike else ""
        print(f"{true:>14} {alone:>9.1%} {full:>11.1%} {luck:>18.1%} {plain:>12.1%}{note}")


if __name__ == "__main__":
    main()
