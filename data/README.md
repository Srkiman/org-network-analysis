# Data

## krackhardt_ties.csv

One row for every ordered pair of the 21 managers (21 × 20 = 420 rows).

| Column | Meaning |
|---|---|
| `ego` | The manager who answered |
| `alter` | The colleague the answer is about |
| `advice` | 1 if ego goes to alter for advice |
| `friendship` | 1 if ego considers alter a friend |
| `reports_to` | 1 if ego reports to alter |

Totals: 190 advice ties, 102 friendship ties, 20 reporting ties.

## krackhardt_attributes.csv

| Column | Meaning |
|---|---|
| `id` | Manager id (1–21), matches `ego` / `alter` |
| `age` | Age in years |
| `tenure` | Years in the firm |
| `level` | 1 = CEO, 2 = vice president, 3 = manager |
| `dept` | Department (0 = CEO, 1–4) |

## Source and licence

Krackhardt, D. (1987). Cognitive social structures. *Social Networks*, 9(2), 109–134.

Converted with `scripts/prepare_data.py` from `kracknets.rda` in the `NetData` R package (Nowak, Westwood, Messing & McFarland, licence GPL-2), mirrored at <https://github.com/cran/NetData>. The package ported the data from UCINET.
