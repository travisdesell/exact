#!/usr/bin/env python3
"""Compare the configs of an ablation folder (quick + quick_extra: 20 configs on wind).

    python3 scripts/ablation/compare_quick.py OUT_ROOT [--min-reps 5]

Measure: final best validation MSE (Best Val. MSE in the last fitness_log.csv row of a finished
run), the same measure as ablation.py's distance rule. Lower is better.

Prints, for every config with finished runs: n, median, mean, min, max and rank by median. Then,
within each question's group of configs, every pair: medians, A12 = P(first lower than second)
(ties count half; >= 0.64 is a medium effect, >= 0.71 large), the two-sided exact Mann-Whitney p,
and the Holm-adjusted p over every pair printed. Writes summary.csv and pairs.csv into
OUT_ROOT/compare_quick/.
"""
import argparse
import csv
import itertools
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation  # noqa: E402

# Question -> configs compared pairwise within it (names without the _borrow_off suffix).
GROUPS = [
    ("Island ladder (N = 45, K = 1..15)", ["isl_1x45", "isl_3x15", "isl_5x9", "isl_9x5", "isl_15x3"]),
    ("K = 3: islands against SOM", ["isl_3x15", "som_1x3_raw"]),
    ("K = 4: SOM against cellular", ["som_2x2_scaled", "som_2x2_raw", "cel_2x2"]),
    ("K = 9: every family", ["isl_9x5", "som_3x3_scaled", "som_3x3_raw", "som_3x3_inclusion",
                             "map_3x3c5", "cel_3x3"]),
    ("K = 16: SOM against cellular", ["som_4x4_scaled", "som_4x4_raw", "cel_4x4"]),
    ("K = 45: one genome per niche", ["map_9x5", "som_5x9_raw", "cel_5x9"]),
    ("SOM ladder, scaled (K = 4, 9, 16)", ["som_2x2_scaled", "som_3x3_scaled", "som_4x4_scaled"]),
    ("SOM ladder, raw (K = 3, 4, 9, 16, 45)", ["som_1x3_raw", "som_2x2_raw", "som_3x3_raw", "som_4x4_raw",
                                                "som_5x9_raw"]),
    ("Cellular ladder (K = 4, 9, 16, 45)", ["cel_2x2", "cel_3x3", "cel_4x4", "cel_5x9"]),
    ("MAP-Elites: 45 cells of 1 against 9 cells of 5", ["map_9x5", "map_3x3c5"]),
]


def short(config):
    return config.replace("_borrow_off", "")


def mann_whitney_exact(a, b):
    """Two-sided exact p of the U statistic (ties counted as 1/2), by enumerating every split."""
    def u(x, y):
        return sum(1.0 if xi > yi else 0.5 if xi == yi else 0.0 for xi in x for yi in y)
    pooled = a + b
    observed = abs(u(a, b) - len(a) * len(b) / 2)
    count = total = 0
    for idx in itertools.combinations(range(len(pooled)), len(a)):
        x = [pooled[i] for i in idx]
        y = [pooled[i] for i in range(len(pooled)) if i not in idx]
        total += 1
        count += abs(u(x, y) - len(a) * len(b) / 2) >= observed - 1e-12
    return count / total


def a12_lower(x, y):
    return sum(1.0 if xi < yi else 0.5 if xi == yi else 0.0 for xi in x for yi in y) / (len(x) * len(y))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def effect_word(a):
    d = abs(a - 0.5)
    return "large" if d >= 0.21 else "medium" if d >= 0.14 else "small" if d >= 0.06 else "negl."


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_root")
    p.add_argument("--min-reps", type=int, default=5, help="warn about configs with fewer finished runs")
    args = p.parse_args()
    root = os.path.abspath(os.path.expanduser(args.out_root))

    with open(os.path.join(root, "index.csv"), newline="") as f:
        index = list(csv.DictReader(f))
    values, factors = {}, {}
    for row in index:
        mse = ablation.final_best_mse(os.path.join(root, row["folder"]))
        name = short(row["config"])
        factors[name] = row
        if mse is not None:
            values.setdefault(name, []).append(mse)

    out = os.path.join(root, "compare_quick")
    os.makedirs(out, exist_ok=True)

    ranked = sorted(values, key=lambda c: statistics.median(values[c]))
    print(f"Final best validation MSE, {len(ranked)} configs (lower is better)\n")
    print(f"{'rank':>4} {'config':20} {'fam':4} {'K':>3} {'cap':>5} {'n':>2} {'median':>9} {'mean':>9} "
          f"{'min':>9} {'max':>9}")
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "config", "family", "K", "capacity", "N", "n", "median", "mean", "min", "max"])
        for rank, c in enumerate(ranked, 1):
            v, fac = values[c], factors[c]
            row = [rank, c, fac["family"], fac["K"], fac["capacity"], fac["N"], len(v), statistics.median(v),
                   statistics.mean(v), min(v), max(v)]
            w.writerow(row)
            print(f"{rank:4} {c:20} {fac['family']:4} {fac['K']:>3} {fac['capacity']:>5} {len(v):2} "
                  f"{row[7]:9.6f} {row[8]:9.6f} {row[9]:9.6f} {row[10]:9.6f}")
    short_n = [c for c in factors if len(values.get(c, [])) < args.min_reps]
    if short_n:
        print(f"\nfewer than {args.min_reps} finished runs: {', '.join(sorted(short_n))}")

    pairs = []
    for group, configs in GROUPS:
        present = [c for c in configs if c in values]
        for a, b in itertools.combinations(present, 2):
            x, y = values[a], values[b]
            pairs.append(dict(group=group, a=a, b=b, median_a=statistics.median(x), median_b=statistics.median(y),
                              a12=a12_lower(x, y), p=mann_whitney_exact(x, y)))
    for pair, adj in zip(pairs, holm([q["p"] for q in pairs])):
        pair["p_holm"] = adj

    with open(os.path.join(out, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]) if pairs else ["group"])
        w.writeheader()
        w.writerows(pairs)

    print(f"\nPairs within each question ({len(pairs)} in all). A12 = P(A lower than B); "
          f"p exact Mann-Whitney, Holm over all {len(pairs)} pairs")
    for group, _ in GROUPS:
        rows = [q for q in pairs if q["group"] == group]
        if not rows:
            continue
        print(f"\n{group}")
        for q in rows:
            print(f"  {q['a']:18} {q['median_a']:.6f}  vs  {q['b']:18} {q['median_b']:.6f}   "
                  f"A12 {q['a12']:.2f} ({effect_word(q['a12'])})  p {q['p']:.3f}  Holm {q['p_holm']:.3f}")
    print(f"\nwritten: {out}/summary.csv, {out}/pairs.csv")


if __name__ == "__main__":
    main()
