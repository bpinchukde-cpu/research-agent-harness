# Does a feature know the future?

A feature gets one number per day and returns one number per day. It looks ahead
if the number for a day changes when only later days change. `looks_ahead` in
`look_ahead.py` tests this in two ways:

- **cut:** calculate the feature again without the later days;
- **noise:** calculate it again with noise in place of the later days.

In both cases the earlier results must stay the same.

```
python examples/look-ahead/look_ahead.py
```

It needs Python 3.10 or newer, nothing else, and runs in a few seconds.

## Why it matters

The next step of a random line cannot be known, so a guess is right in half of
the cases. With the default seed:

| The guess uses | Right |
|---|---|
| the average of the last three days | 50.0 % |
| the average of yesterday, today and tomorrow | 75.0 % |
| today's value scaled by the average of all days | 51.3 % |

## Why there are two tests

One random line of 1,000 days has 999 possible cut points. This is the number of
cut points at which a test sees the mistake:

| Feature | cut | noise |
|---|---|---|
| centred average of three days | 998 | 998 |
| scaled by the average of all days | 999 | 999 |
| distance to the highest value of all days | 265 | 998 |
| day number as a share of the period | 998 | 0 |
| three gaps filled with a straight line | 3 | 3 |

Three features that use only the past pass at all 999.

The last row is the reason why `looks_ahead` tries every cut point unless you
name some. The mistake shows only next to the gaps. 20 random cut points find it
with a chance of 5.9 %, 300 with 65.8 %.

The time grows with the square of the length: about a quarter of a second for
1,000 days and about four seconds for 4,000. For a slow feature, pass your own
`cuts` and put them next to gaps, holidays and the ends of months.

## Use it with pandas

For one column:

```python
def feature(values):
    return my_feature(pd.Series(values)).tolist()

assert not looks_ahead(feature, prices.tolist())
```

The results must be numbers. A missing one is `nan`, not `None`.

## What it cannot see

- **Data that does not go through the function.** If the table was scaled before
  the test, or the function reads the full table on its own, both tests pass.
  Test the whole way from the raw numbers to the feature.
- **When a number became known.** If the file holds a corrected figure under the
  old date, the feature can be right and the result still wrong.
- **A setting that was chosen because it worked best on all the data.**

A pass means that these cut points found nothing. It is not a proof.

Other projects do more: [peekproof](https://github.com/Thesimpleex/peekproof) has
both tests and a linter, and
[causality-probe](https://github.com/test201807/causality-probe) runs known
mistakes first, to show that the test can find them. Freqtrade users have the command
[lookahead-analysis](https://www.freqtrade.io/en/stable/lookahead-analysis/).

The harness itself does not look for this mistake. It repeats a run and compares
the outputs, and a run that looks ahead repeats just as well.
