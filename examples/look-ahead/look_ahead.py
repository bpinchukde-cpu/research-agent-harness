"""Which look-ahead mistakes do two small tests find, and how good does a mistake look?

A feature is a function that takes a list of numbers, one per day, and returns one number
per day. A missing day is math.nan. The feature looks ahead if the number for a day changes
when only later days change. Needs Python 3.10 or newer and nothing else.

Run: python examples/look-ahead/look_ahead.py [--series N] [--seed N]
"""
import argparse
import math
import random
from itertools import pairwise

DAYS = 1000
MISSING = math.nan


# The two tests. This part is all you need for your own code.

def same(a, b):
    return a == b or math.isclose(a, b, rel_tol=1e-9) or (a != a and b != b)


def noise(data, days, rng):
    low, high = min(x for x in data if x == x), max(x for x in data if x == x)
    size = 10 * max(high - low, abs(high), 1)
    values = (low / 10, high * 10) if low > 0 else (low - size, high + size)
    return [rng.choice(values) for _ in range(days)]


def looks_ahead(feature, data, cuts=None):
    data, rng = list(data), random.Random(0)
    full = feature(list(data))
    for cut in cuts or range(1, len(data)):
        past = data[:cut]
        later = noise(data, len(data) - cut, rng)
        for test, changed in (("cut", past), ("noise", past + later)):
            pairs = zip(full[:cut], feature(changed)[:cut], strict=True)
            for day, (a, b) in enumerate(pairs):
                if not same(a, b):
                    return f"{test} after day {cut - 1}: day {day} was {a}, now {b}"


# Features that use only the past.

def mean_of_last_three(x):
    return [MISSING] * 2 + [sum(x[i - 2:i + 1]) / 3 for i in range(2, len(x))]


def highest_so_far(x):
    out, high = [], -math.inf
    for value in x:
        high = max(high, value)
        out.append(high)
    return out


def last_known_value(x):
    out = list(x)
    for i in range(1, len(out)):
        if out[i] != out[i]:
            out[i] = out[i - 1]
    return out


PAST_ONLY = {
    "average of the last three days": mean_of_last_three,
    "highest value so far": highest_so_far,
    "gap filled with the last known value": last_known_value,
}


# Features that look ahead.

def centred_mean(x):
    """The same as pandas rolling(3, center=True).mean()."""
    if len(x) < 3:
        return [MISSING] * len(x)
    return [MISSING] + [sum(x[i - 1:i + 2]) / 3 for i in range(1, len(x) - 1)] + [MISSING]


def scaled_by_all_days(x):
    mean = sum(x) / len(x)
    spread = math.sqrt(sum((value - mean) ** 2 for value in x) / len(x))
    return [(value - mean) / spread if spread else 0.0 for value in x]


def distance_to_the_highest(x):
    high = max(x)
    return [value - high for value in x]


def share_of_the_period(x):
    return [i / len(x) for i in range(len(x))]


def straight_line_through_gaps(x):
    """The same as pandas interpolate(): a gap is filled between the value before and the value after it."""
    out = list(x)
    known = [i for i, value in enumerate(x) if value == value]
    for left, right in pairwise(known):
        for i in range(left + 1, right):
            out[i] = x[left] + (x[right] - x[left]) * (i - left) / (right - left)
    for i in range(known[-1] + 1, len(x)) if known else ():
        out[i] = x[known[-1]]
    return out


LOOKS_AHEAD = {
    "centred average of three days": centred_mean,
    "scaled by the average of all days": scaled_by_all_days,
    "distance to the highest value of all days": distance_to_the_highest,
    "day number as a share of the period": share_of_the_period,
    "gap filled with a straight line": straight_line_through_gaps,
}


# The experiments.

def random_line(rng, days=DAYS):
    """A line that goes up or down by a random step each day. Nothing about the next step can be known."""
    value, out = 0.0, []
    for _ in range(days):
        value += rng.gauss(0, 1)
        out.append(value)
    return out


def with_gaps(x, gaps):
    return [MISSING if i in gaps else value for i, value in enumerate(x)]


def notices(feature, data, test, rng):
    """At how many of all possible cut points does this one test notice something?"""
    full, found = feature(list(data)), 0
    for cut in range(1, len(data)):
        changed = data[:cut]
        if test == "noise":
            changed += noise(data, len(data) - cut, rng)
        found += any(not same(a, b) for a, b in zip(full, feature(changed)[:cut]))
    return found


def chance_to_find(places, cuts, days=DAYS):
    """Chance that random cut points include at least one of the places where a mistake shows."""
    return 1 - math.comb(days - 1 - places, cuts) / math.comb(days - 1, cuts)


def right_guesses(guess_up, series, rng):
    """How often a guess about the next day is right on random lines. Without any knowledge it is 50 %."""
    right = total = 0
    for _ in range(series):
        x = random_line(rng)
        for i, up in enumerate(guess_up(x)[:-1]):
            if up is not None:
                right += up == (x[i + 1] > x[i])
                total += 1
    return right / total


def above(line, x):
    """Guess "up" when the line is above today's value."""
    return [None if a != a else a > b for a, b in zip(line, x)]


GUESSES = {
    "average of the last three days": lambda x: above(mean_of_last_three(x), x),
    "centred average of three days": lambda x: above(centred_mean(x), x),
    "scaled by the average of all days": lambda x: [value < 0 for value in scaled_by_all_days(x)],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--series", type=int, default=1000, help="random lines for the guesses (default 1000)")
    parser.add_argument("--seed", type=int, default=20270316)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    print(f"Guessing the next day on {args.series} random lines of {DAYS} days, right in:")
    for name, guess in GUESSES.items():
        print(f"  {name:<44}{right_guesses(guess, args.series, rng):7.1%}")

    data = random_line(rng)
    gaps = sorted(rng.sample(range(1, DAYS - 1), 3))
    print(f"\nOne random line. Highest value on day {data.index(max(data))}, gaps on days {gaps}.")
    print(f"Cut points of {DAYS - 1} where a test notices the feature:")
    print(f"  {'':<44}{'cut':>7}{'noise':>7}")
    for name, feature in (PAST_ONLY | LOOKS_AHEAD).items():
        x = with_gaps(data, gaps) if name.startswith("gap") else data
        print(f"  {name:<44}{notices(feature, x, 'cut', rng):7}{notices(feature, x, 'noise', rng):7}")

    print("\nChance that random cut points find a mistake that shows at 3 of them:")
    for cuts in (20, 100, 300, DAYS - 1):
        print(f"  {cuts:>4} cut points: {chance_to_find(3, cuts):.1%}")


if __name__ == "__main__":
    main()
