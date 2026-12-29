# How many attempts were there?

A session tries 200 rules on noise and reports the best one. A reviewer applies
the deflated Sharpe ratio (Bailey and López de Prado, 2014) to what the report
shows. The script counts how often the noise passes at 95 %.

```
python examples/attempt-count/attempt_count.py
```

It needs the standard library only and runs in under a minute. With the default
seed, noise is accepted in:

| Results shown | The report states that number | The report states all 200 |
|---|---|---|
| 1 | 100.0 % | |
| 5 | 100.0 % | 87.4 % |
| 10 | 99.5 % | 73.3 % |
| 20 | 91.9 % | 42.9 % |
| 50 | 42.1 % | 17.8 % |
| 200 | 0.1 % | 0.1 % |

The correction needs two things: how many attempts there were, and how widely
their results spread. The best ten lie close together, so a true count does not
repair a report that shows only them.

A reviewer who sees one result and the true count has two ways out:

- the spread that luck alone gives independent attempts: noise accepted in 0.1 %;
- Bonferroni's correction, which needs the count only: 4.7 %.

The last table of the output shows the price. A rule with skill has to be the
best one and to pass:

| True yearly Sharpe ratio | Tried alone | One of 200, full list | One of 200, Bonferroni |
|---|---|---|---|
| 1 | 71.6 % | 1.1 % | 10.6 % |
| 2 | 99.8 % | 46.1 % | 83.4 % |
| 3 | 100.0 % | 98.6 % | 99.9 % |

## What it leaves out

- The attempts are independent, except in the last line of the output. Real
  attempts often resemble each other, and then 200 of them count for less than
  200. With a correlation of 0.6 the full list accepts the rule with a ratio
  of 2 in 80.9 %.
- The script draws each measured Sharpe ratio directly. It does not simulate the
  days.
- The returns are normal and have no memory.
- Nothing here is a strategy or market data.

The harness itself does not judge statistics. It keeps the list of attempts
that a check like this one needs.
