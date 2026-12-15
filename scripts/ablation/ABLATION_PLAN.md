# Speciation ablation: islands, MAP-Elites, SOM, number of niches, SOM distance

Written 14 Dec 2026, branch `diana/topologies` at `381c8b2d`. Runner: `scripts/ablation/ablation.py` (`run_ablation.sh` is a wrapper for old launch lines).
Session log (decisions and changes): `scripts/ablation/SESSION_LOG.md`.
Experiment IDs (E1, E4, E6, E8, E9) and hypotheses (H1–H5, S6) refer to `SOMtoy/docs/EXPERIMENTS.md`
and `SOMtoy/docs/HYPOTHESES.md`.

An ablation study removes or swaps one component of a system at a time, holding everything else
fixed. The difference in results is then credited to that component. Here the system is EXAMM, and
the component is the speciation strategy and its parts:

| Factor | Levels | What it isolates |
|---|---|---|
| Strategy | islands, MAP-Elites, SOM (and steady state as "no speciation") | How niches are formed and who mates with whom |
| Number of niches K, at fixed population N = 45 | islands 1, 3, 5, 9, 15; SOM 4, 9, 16, 45 (and 1, 2 in the ideal tier) | Diversity (many small niches) against exploitation (few large ones) |
| SOM distance | `scaled` (node i's weights scaled by 1/n_i, no global μ), `raw`, `inclusion`; `mixed_raw` and `mixed_scaled` once built | What "similar genomes" means to the map |
| SOM empty-slot borrowing (G20, S3) | on, off. Off by default (`f42dd27f`), chosen by the best genome in the borrowing comparison (see "Borrowing comparison and default"); on is a design arm, and both levels must run in the ideal tier or as future work | Whether stranded capacity in empty units, rather than the map itself, drives the SOM's results |

Three tiers follow. Each tier's configurations contain the previous tier's, with the same run
names. So the quick runs become the first 5 replicates of the sufficient tier in the same folder,
and the runner skips them.

## Settings shared by every tier

- **Population N = 45 in every arm.** This matches E1 and the baselines already run
  (`SOMtoy/runs/baselines_2026-12-13`). Only K varies. Islands use K × (45/K). The SOM uses
  `--som_population_size 45`, which splits 45 over its K units. MAP-Elites uses 9 × 5 cells of
  one elite.
- **45 is capacity, not the living population.** Islands fill every slot. SOM units and
  MAP-Elites cells can stay empty, so their living population can be smaller (G20, see Known
  issues). Report the living population per arm next to every result: `Living` and
  `Occupied_Units` in `som_map_log.csv` (a row every 100 inserts), `Occupied_Cells` in
  `map_elites_genome_log.csv`. Without that, the SOM K ladder mixes "more units" with "fewer
  living genomes". Borrowing (G20) is meant to keep SOM `Living` near 45; report it either way,
  and `Borrowed_Slots` once that column exists.
- **Centre point K = 9.** At K = 9, islands 9×5, SOM 3×3 and MAP-Elites (45 cells, or 3×3 cells
  of 5 in the ideal tier) differ only in how niches form and mate. Every ladder passes through
  this point.
- **Budget = returned (evaluated) genomes.** The island strategy counts its 45 untrained fill
  copies toward `--max_genomes`, so island arms get 45 more (as in `run_e1.sh`). Compare all
  runs at equal returned genomes (`bias_metrics.py --returned`), or on the Total BP Epochs
  column.
- **Fixed settings:** 5 epochs (`--bp_iterations 5`), `--num_mutations 2`, node types `simple
  UGRNN MGU GRU delta LSTM`, 4 threads per run, 2 runs at a time. These match the baselines.
  Thread count changes the asynchronous dynamics, so keep it fixed across every arm.
- **Seeds.** EXAMM's evolution stream takes `--seed`, and the SOM's prototype stream takes
  `--som_seed`. Without them each comes from the clock (with different salts, so the two are
  unrelated). Every run writes the seeds it used, and where they came from, to `seeds.csv` in its
  output directory, whatever the log level. Passing them back repeats the operator sequence of
  the fill phase exactly. After that, the order in which threads return genomes differs from run
  to run, and each genome's weight initialisation still has its own clock seed
  (`rnn/rnn_genome.cxx:136`), so a whole run is still not reproducible. The runner sets both
  `--seed` and `--som_seed` to the replicate number, so replicate r of every arm starts from the
  same EXAMM seed and SOM replicates do not share one initial map. Reused baselines
  (`--reuse-from`) predate `--seed` and are clock-seeded; their `seeds.csv` is missing.
- **Metrics and tests** (as in HYPOTHESES.md):
  - Primary: best validation MSE at the end, and at half the budget.
  - Also: anytime curves (best MSE against returned genomes and against wallclock), size of the
    best genome, and overhead (`overhead_summary.csv`).
  - SOM arms also report QE and TE (`som_map_log.csv`).
  - Test: two-sided Mann–Whitney U per dataset, Holm-corrected, with Vargha–Delaney A12 and a
    bootstrap 95% interval.
- **"Settled" check.** A run has settled if the median best MSE improves by under 5% over the
  last quarter of the budget. Report any arm that fails this as pre-convergence. From the
  baselines:
  - Wind is near a plateau at 2,000 genomes. Islands improve 1–4% from 1,500 to 2,000. Steady
    state improves 4–10%.
  - Coal is not settled at 2,000. Several runs improve 10–30% from 1,500 to 2,000.

## Does the number of islands matter?

Yes, and it should be varied rather than fixed at one value.

- At a fixed total population, K trades the size of each island against how many separate
  searches run. Small islands lose diversity fast, and large ones behave like one population.
  Whitley, Rana and Heckendorn set up exactly this trade (N_island = N_total / M). Their
  abstract ties the island model's advantage to properties of the problem (separability)
  ([Whitley et al. 1998](https://neo.lcc.uma.es/Articles/WRH98.pdf); only the first page was
  read). If the benefit depends on the problem, the best K probably does too. That is an
  inference, not their result, and it is the reason to measure K here rather than assume it.
- Migration interval and size also change island-model behaviour
  ([Skolicki & De Jong, GECCO 2005](https://doi.org/10.1145/1068009.1068219)). EXAMM has no
  migration knob: inter-island crossover (rate 0.10) plays that role.
- EXAMM's own work mostly fixes the island count (the repository scripts use 10 × 10 and
  5 × 10). The repopulation paper in the README studies extinction and repopulation settings.
  I could not open its PDF to confirm whether it also varies the island count.
- Consequence: "SOM against islands" at one K confounds the strategy with the K chosen.
- The fair comparison is the two **ladders** on one K axis at the same N. Compare the curves,
  and compare the best point of each ladder (each family at its own best K). The quick tier
  runs islands at K ∈ {1, 3, 9, 15} for this reason.

## Tier 1: ideal (the full study, cluster scale)

This is the E4 + E6 + E8 + E9 programme in one design.

- **Datasets:** coal, wind, aviation (`2019_ngafid_transfer`); the proprietary series later.
  The runner covers coal and wind; aviation needs a `dataset_flags` entry.
- **Replicates:** 30. E9's power analysis gives 84% power for A12 = 0.71 at α = 0.05.
- **Budgets:** 10,000 returned genomes (B1), plus equal wallclock (B2,
  `--max_wallclock_seconds`) set from the median B1 time of islands 9×5.
- **Configurations:** 34 per dataset (31 before the borrowing arms), run with `ablation.py ideal`.
  - Steady state, plus islands at K ∈ {3, 5, 9, 15}.
  - Cellular EA (islands of one genome) at every SOM grid: `cel_1x2`, `cel_2x2`, `cel_3x3`,
    `cel_4x4`, `cel_5x9` (see "Cellular arms" below).
  - Islands 9×5 with extinction and repopulation (the stronger island baseline).
  - MAP-Elites 9×5 cells of 1, and 3×3 cells of 5.
  - SOM at K ∈ {2, 4, 9, 16, 45} × {raw, inclusion, scaled}. Add `mixed_raw` and
    `mixed_scaled` when built.
  - SOM design ablations at the centre (E7): `--som_sticky`, `--som_partner best`,
    `--som_no_wraparound`, and borrowing on (S3; off is the default).
  - Borrowing on also at K = 16 and K = 45, where stranding is worst. **Both borrowing levels
    must run here** (or, if the ideal tier is not run, as future work): the 14 Dec comparison
    was too small to settle S3.
- **Also in the ideal study, not in the runner:**
  - Natural against padded evaluation time (E10, `--pad_evaluation_ms`).
  - Island ring and torus topologies (E8; these need code).
  - K = 1 SOM against steady state as a correctness check (E0).
  - Operator-rate ablation (added 15 Dec): sweep the intra/inter crossover split, the same
    for the SOM, islands and cellular. Every other tier pins one set of rates for all three,
    so the SOM's effect is measured alone. Needs code: a rate override on `OperatorRates`.
- **Size:** 2,040 runs for two datasets at B1 (34 configurations with the three borrowing arms; 1,860 without). That is on the order of 10⁴ core-hours (an
  estimate, extrapolated from 2,000-genome runs). It needs the cluster.

## Tier 2: sufficient (the paper-grade minimum)

This tier is one factor at a time around the centre, plus the one interaction likely to matter:
K × distance.

- **Why K × distance:** the distance decides what a unit means, and its effect should grow with
  the number of units. At K = 1 the distance does not matter at all.
- **What is assumed rather than tested:**
  - The SOM design knobs stay at their defaults, except borrowing (below).
  - Repopulation is tested only at 9×5.
  - Distance at K = 45 is assumed to behave like K = 16.
  - Strategy × dataset is assumed small enough to read from two datasets.
- **Datasets:** wind (2,000 genomes) and coal (`GENOMES_COAL=5000`, since coal is not settled at
  2,000).
- **Replicates:** 10. Two-sided Mann–Whitney U can reach p ≈ 10⁻⁵ at 10 against 10, so Holm
  correction across about 15 comparisons is still passable.
- **Configurations (21 per dataset):**
  - Steady state, plus islands at K ∈ {3, 5, 9, 15}.
  - Islands 9×5 with repopulation. The worst island is erased every 150 evaluations while at
    least 150 remain, so about 12 times in a 2,000-genome run.
  - MAP-Elites 9×5.
  - SOM {2×2, 3×3, 4×4} × {scaled, raw, inclusion}.
  - SOM 5×9 scaled (K = N).
  - Borrowing on at 3×3 and 5×9 scaled (S3: with against without borrowing,
    at the centre and at K = N, where every empty unit is a lost genome).
  - Cellular EA at the same four grids: `cel_2x2`, `cel_3x3`, `cel_4x4`, `cel_5x9`.
- **Size:** 460 runs (23 configurations; 420 before the two borrowing arms).
  - Wind: about 145 new runs after the quick tier, at about 1,700 s each with 2 at a time.
    That is about 34 h on this Mac.
  - Coal at 5,000 genomes: an estimated 13,000 s per run, unmeasured. That is about 300 h
    locally, so run coal on the cluster.
  - Coal at 2,000 genomes would take about 110 h locally, but would be reported as
    pre-convergence.

## Minimal: the paper's design (chosen 14 Dec, runs on this Mac)

The user's own cut, which replaces the sufficient tier for the paper. It is a separate tier
(`minimal` in `ablation.py`, outside the quick ⊂ sufficient ⊂ ideal chain, so it does not
take part in the nesting check).

- **Dataset and budget:** wind, 2,000 returned genomes, 5 epochs.
- **Replicates:** 10.
- **Population:** N = 45 in every arm.
- **Run settings:** 4 threads × 2 runs at a time, as the baselines and the pilot. The
  sanitizer-free binary (`build_noasan`) is copied into the output folder.
- **No reuse:** baselines are not reused, so every run is fresh.
- **Plain EXAMM:** every run passes `--is_sweet 0 --is_harada_selection 0 --weight_initialize
  xavier` (`PURE_EXAMM` in `ablation.py`). These are EXAMM's defaults: no selection-bias
  mitigation, and the default random weight initialisation. SWEET, Harada and a synchronous start
  are kept out of every knob comparison and tested afterwards, on the best settings only (see
  "Future work: evaluation-time-bias mitigations on the best settings"). The sufficient and ideal
  tiers pin the same flags; quick does not (its batch was already running) but uses the same
  defaults. `run_minimal.sh` refuses to launch if any command lacks `--is_sweet 0
  --is_harada_selection 0`.

| Stage | Config | Question |
|---|---|---|
| 1 | `isl_3x15`, `isl_5x9`, `isl_9x5` | Island ladder at K = 3, 5, 9 |
| 1 | `map_9x5`, `map_3x3c5` | MAP-Elites: 45 cells of 1 against 9 cells of 5 |
| 1 | `cel_5x9` | Cellular EA at N = 45 (45 islands of 1; the user's "cel 45×1": islands are fully connected, so the shape does not matter yet) |
| 1 | `som_1x3_{scaled,raw,inclusion}` | Distance at K = 3 (15 genomes per unit on average), against `isl_3x15` |
| 2 | `som_3x3_<best>`, `som_5x9_<best>` | SOM at K = 9 (against `isl_9x5`, `map_3x3c5`) and K = 45 (against `map_9x5`, `cel_5x9`) |

- **Size:** 11 configurations × 10 replicates = 110 runs.
- **Borrowing:** every SOM arm passes `--som_borrow on|off` explicitly, and the level appears in
  the name (e.g. `som_1x3_scaled_borrow_off`). The comparison of 14 Dec chose `off` (see
  "Borrowing comparison and default").
- **Distance rule for stage 2** (`choose_distance`, fixed before any run):
  - The 1×3 distance with the lowest median final best validation MSE (last
    `fitness_log.csv` row) wins.
  - It replaces `scaled` only if its A12 against `scaled` is at least 0.64 (a medium effect).
  - A distance with fewer than 5 finished runs takes no part.
  - The choice and its numbers go to `distance_choice.txt`, and a restart reuses them.
  - Caveat: the distance effect should grow with K, so at K = 3 the three distances may be
    indistinguishable. In that case `scaled` stays.
- **Not covered:** coal, K × distance (the distance is chosen at K = 3 only), steady state,
  islands 15×3, repopulation, and borrowing as a design arm.
- **Time:** not measured. As a rough guide, island arms took about 1,500 s with the sanitizer,
  and SOM 3×3 took about 1,600 s per 900 genomes in the pilot. That gives roughly a day and a
  half at 2 runs at a time.
- **Before launch, decide the pinned operator rates first** (deferred by the user on 15 Dec):
  EXAMM's 0.20 / 0.10 or the majority's 0.225 / 0.075. See "Still to do before the paper"
  below. Then rebuild `build_noasan`.
- **Launch:** `scripts/ablation/run_minimal.sh on|off`.
  - It waits until no other `examm_mt` has run for two checks 60 s apart.
  - It keeps the Mac awake.
  - It writes to `SOMtoy/runs/minimal_wind_g2000/` and logs to `minimal_wind_g2000.log` next to
    that folder.
  - Running the same command again resumes the batch. A second runner on the same folder is
    refused (`runner.pid`).
  - A distance fallback (too few finished runs) is used for that execution only and is never
    written to `distance_choice.txt`.

**Still to do before the paper (15 Dec):**

- [ ] **Pin one set of operator rates for the SOM, islands and cellular (15 Dec).** The SOM's
  own crossover split (0.70 / 0.225 / 0.075) was a second variable besides the niching
  structure. Pinning the rates isolates the SOM's effect. The rate sweep moves to the ideal tier.
  Which rates to pin is decided by a majority vote over the runs already done, and the runs in
  the minority are requeued.
  - [x] Code: `OperatorRates` in `common/process_arguments.cxx` is the one definition, used by
    the island, NEAT and SOM builders (0.70 / 0.20 / 0.10, and 0.70 / 0.30 / 0 for a single
    niche). MAP-Elites takes its default mutation rate from it. The SOM's own split is removed.
    Binaries built before this, including the frozen copies in the run folders, still run the
    SOM at 0.225 / 0.075, so rebuild `build_noasan` before relaunching.
  - [x] Census of every run in `SOMtoy/runs` (configured rates, realized shares from the genome
    logs; mutation / intra / inter):

    | Configured rates | Runs | Configs |
    |---|---|---|
    | 0.70 / 0.225 / 0.075 | 65 | SOM: quick 9 configs × 5, G20 pilot 4 × 5 |
    | 0.70 / 0 / 0.30 | 34 | cellular 4 × 5, MAP-Elites 2 × 5, E1 MAP-Elites 4 |
    | 0.70 / 0.20 / 0.10 | 25 | islands K > 1: quick 4 × 5, 13 Dec baselines 5 |
    | 0.70 / 0.30 / 0 | 16 | one niche: steady state and Harada |
    | crashed | 5 | 13 Dec `cea` baselines (before the cellular fix) |

    - Only islands and SOMs with K > 1 can use both kinds of crossover, so only they can differ.
      One niche, one genome per niche and MAP-Elites force 0.30 into one kind of crossover under
      either choice.
    - `som_5x9` (45 units of 1) realized 0.70 / 0 / 0.30: every crossover goes inter, as
      cellular. Its draws are the same under either rate set, so it needs no rerun.
    - So the vote is 60 SOM runs at 0.225 / 0.075 against 25 island runs at 0.20 / 0.10.
  - [ ] Decide the rates (user). Majority by count: 0.225 / 0.075. Then rerun the 25 island runs
    at those rates (needs a rate override in `OperatorRates`). EXAMM's defaults: 0.20 / 0.10.
    Then rerun the 60 SOM runs (quick 8 configs × 5 = 40, G20 pilot 20).
  - [ ] Requeue the minority runs, and rebuild the tables and comparisons that used them
    (`compare_quick`, `quick_tables`, the borrowing default, the distance choice).
  - The minimal tier has not been launched, so it only needs the chosen rates before launch.
  - Still open: should the SOM partner rule also follow the islands (`--som_partner best`, the
    best genome of the other niche) instead of today's random partner?

## Tier 3: quick (finishes in 16 hours on this Mac)

This is the smallest design that still answers all three questions, by effect size, on one
dataset.

- **Dataset:** wind. It is 2.7 times cheaper per genome than coal (about 1,650 s against about
  4,500 s per 2,000-genome run), and it is near a plateau at 2,000 genomes.
- **Budget:** 2,000 returned genomes, 5 epochs, 4 threads × 2 runs at a time.
- **Replicates:** 5.

| Config | Question it answers |
|---|---|
| `isl_1x45` (steady state, 1 × 45) | K = 1 reference for both ladders |
| `isl_3x15`, `isl_9x5`, `isl_15x3` | Island ladder: does the number of islands matter? |
| `map_9x5` | MAP-Elites against islands and SOM at N = 45 |
| `som_3x3_scaled` | SOM centre: against `isl_9x5` at the same K and N |
| `som_2x2_scaled`, `som_4x4_scaled` | SOM ladder: number of units |
| `som_3x3_raw`, `som_3x3_inclusion` | Distance metric at the centre |
| `cel_2x2`, `cel_3x3`, `cel_4x4` | Cellular EA at the SOM's K: one genome per cell, no learned placement |

Every SOM arm here uses borrowing off, the default chosen by the comparison. The quick tier has no
borrowing arm of its own: the comparison answered that question first, and the sufficient and ideal
tiers test both levels.

**Extension (14 Dec, `quick_extra` in `ablation.py`):** the 65 runs above finished at 16:29 but
lacked arms the user needed. Five more configs, N = 45 in each, 5 replicates, in the same folder
(`ablation_2026-12-14`) with the same frozen binary and `--borrow off`. This extends quick and is
not the minimal tier, which is not launched.

| Config | Question it answers |
|---|---|
| `isl_5x9` | Island ladder at K = 5 |
| `map_3x3c5` | MAP-Elites with 9 cells of 5, against `map_9x5` (45 cells of 1) |
| `som_1x3_raw` | SOM at K = 3 (15 genomes per unit on average), raw distance, against `isl_3x15` |
| `som_5x9_raw` | SOM at K = 45 (one genome per unit on average), raw distance, against `map_9x5` and `cel_5x9` |
| `cel_5x9` | Cellular EA at N = 45 (the user's "cel 45×1": 45 islands of 1, fully connected) |

- 25 runs, launched 17:51. With 2 at a time and about 1,000–1,300 s per run, that is roughly 4 h.
- These runs pin `--is_sweet 0 --is_harada_selection 0 --weight_initialize xavier`. The first 65
  runs did not pass these flags, but they are EXAMM's defaults (checked in `process_arguments.cxx`
  and `weight_rules.cxx`), so every run in the folder uses the same settings.
- `index.csv` now keeps the rows of earlier batches in the same folder (`write_index` merges by
  folder name), so it lists all 90 runs.
- Added 14 Dec, 22:19: `som_2x2_raw` and `som_4x4_raw` (5 reps each, 10 runs). With them, the raw SOM
  ladder covers K = 3, 4, 9, 16, 45, and scaled and raw can be compared at K = 4, 9 and 16. That
  makes 20 configurations and 100 runs in the folder.
- Added 15 Dec, 08:00: three MAP-Elites grids, 5 reps each (15 runs), same binary and folder:
  `map_45x1` (45 bins on hidden nodes, one on depth), `map_1x45` (one bin on hidden nodes, 45 on
  depth) and `map_3x5c3` (15 cells of 3). Hidden nodes are integers, so 45 bins over [0, 18] can
  fill at most 19 cells: `map_45x1` holds at most 19 genomes, not 45. Depth is an average and
  reached 42 of 45 bins in the `map_9x5` runs.
- Added 15 Dec, 08:05: seven SOM arms, 5 reps each (35 runs), borrowing off: `som_2x2_inclusion`,
  `som_4x4_inclusion`, `som_5x9_scaled`, `som_5x9_inclusion`, and the 9x5 grid at all three
  distances. Every distance is now run at K = 4, 9, 16 and 45. 30 configurations and 150 runs in
  the folder.
- Added 15 Dec, 08:07: `map_5x9` (5 reps), `map_9x5` transposed (5 bins on hidden nodes, 9 on
  depth). It runs first; the 08:01 batch was stopped (two runs 5 minutes in, re-run) and its 50
  runs start when `map_5x9` ends. 31 configurations and 155 runs in the folder.

- **Size:** 13 configurations × 5 replicates = 65 runs (90 with the extension).
  - The runner reuses a baseline only if it returned the requested number of genomes (±10), so
    coal baselines at 2,000 are not reused for a 5,000-genome coal budget.
  - 4 runs are reused from the baselines: `isl_1x45` r1–r2 (baseline `ss`) and `isl_9x5` r1–r2 (baseline `islands`). `wind_ss_r3` was
    interrupted and runs again.
  - 61 new runs × about 1,700 s ÷ 2 at a time ≈ 14 h.
  - If the SOM and MAP-Elites arms run 30% slower than islands, that becomes about 16 h, which
    is the limit. The cellular arms are the easiest to move: run the other ten first and the
    cellular ones afterwards with `--only '^cel_'`, or drop `cel_4x4` if time is short.
- **Limit:** with 5 against 5, the smallest possible two-sided Mann–Whitney p is 0.008. After
  Holm correction over 9 comparisons, nothing can reach p < 0.05. This tier therefore reports A12
  with bootstrap intervals and anytime curves, which show direction and size, not significance.
  The sufficient tier's 10 replicates are what make the tests meaningful.
- **What it cannot show:** K × distance (distance is tested only at K = 9), coal, and anything
  past 2,000 genomes.

## Runner and folder names

`scripts/ablation/ablation.py` holds the whole study in one file:

- **Datasets:** the `DATASETS` dictionary.
- **Config families:** one builder each, `isl`, `cel`, `som` and `map_elites`.
- **Tiers:** the `TIERS` dictionary holds each tier's factor levels as lists, expanded by loops.

One execution builds and runs every run of a tier. The script refuses to start if a tier is
missing a config from the tier before it.

Each run gets its own folder, named by one formula (`run_folder`):

```
<dataset>_<config>_r<rep>_g<max_genomes>        e.g. wind_som_3x3_scaled_r1_g2000
```

| Family | Config name | Meaning |
|---|---|---|
| islands | `isl_<K>x<S>[_<tag>]` | K islands of S genomes. `isl_1x45` is steady state, `isl_9x5_repop` adds repopulation |
| cellular | `cel_<W>x<H>` | W·H islands of one genome, matched to the SOM grid of the same name |
| SOM | `som_<W>x<H>_<distance>[_<extra flags>]` | W×H units sharing N = 45. For example `som_3x3_scaled_sticky` |
| MAP-Elites | `map_<Bx>x<By>[c<C>]` | Bx×By bins, with cells of C elites |

- **`max_genomes`** is the `--max_genomes` EXAMM is given: the budget, plus K for island and
  cellular arms, which count their untrained fill copies. Islands at 2,000 are therefore `_g2045`.
- **`rep`** is also EXAMM's `--seed` and the SOM's `--som_seed`.
- **`index.csv`** in the output folder lists every run's folder with its factors (family, K,
  capacity, N, grid, distance, variant), so analysis can join on it instead of parsing names.

**Changing datasets and budgets:**
- To swap datasets, use `--datasets wind coal`.
- To add a dataset, add an entry to `DATASETS`.
- Budgets per dataset: `--genomes 2000 --genomes-for coal=5000`.

**Other options:** `--reps`, `--epochs`, `--threads`, `--slots`, `--examm`, `--reuse-from`,
`--only REGEX`, `--dry-run`, `--list` (see `python3 scripts/ablation/ablation.py --help`).

## Running it

Make sure `examm_mt` matches the checked-out code (it was rebuilt at `381c8b2d` on 14 Dec; this is
a no-op if nothing changed since):

```bash
cd ~/Desktop/d2s2/exact/build && make -j8 examm_mt
```

Quick tier (about 11–13 h). This keeps the Mac awake, survives closing the terminal, and logs to
`runs/ablation_2026-12-14.log`:

```bash
cd ~/Desktop/d2s2/exact && caffeinate -i nohup python3 scripts/ablation/ablation.py quick ~/Desktop/dsci650/HPC/som-neuroevolution/SOMtoy/runs/ablation_2026-12-14 --reuse-from ~/Desktop/dsci650/HPC/som-neuroevolution/SOMtoy/runs/baselines_2026-12-13 > ~/Desktop/dsci650/HPC/som-neuroevolution/SOMtoy/runs/ablation_2026-12-14.log 2>&1 &
```

Watch progress:

```bash
tail -f ~/Desktop/dsci650/HPC/som-neuroevolution/SOMtoy/runs/ablation_2026-12-14.log
```

Extend the same folder to the sufficient tier later. Wind needs no extra flags; coal needs the
larger budget:

```bash
cd ~/Desktop/d2s2/exact && caffeinate -i nohup python3 scripts/ablation/ablation.py sufficient ~/Desktop/dsci650/HPC/som-neuroevolution/SOMtoy/runs/ablation_2026-12-14 --reuse-from ~/Desktop/dsci650/HPC/som-neuroevolution/SOMtoy/runs/baselines_2026-12-13 --genomes-for coal=5000 >> ~/Desktop/dsci650/HPC/som-neuroevolution/SOMtoy/runs/ablation_2026-12-14.log 2>&1 &
```

To print every command line of a tier without running anything, add `--dry-run`; `--list` prints the tier's configs and their factors. The quick
tier's 65 command lines, as launched on 14 Dec (frozen `_binary`, SOM arms with `--borrow off`,
no reuse), are in `scripts/ablation/commands_quick.txt`. Each run also writes its
own command line to `command.txt` in its folder, and the batch writes `manifest.txt` (commit,
binary and settings).

**Faster binary (optional).** [CMakeLists.txt](../../CMakeLists.txt) builds with
`-fsanitize=address`. A build without it ran the same 300-genome islands 9×5 wind run in 94 s
against 121 s (one sample, about 22% faster). Using it would leave room for more replicates in
16 h. Two costs:
- The reused baselines were run with the sanitizer build, so their wallclock and overhead are
  not comparable. Drop `--reuse-from` and run every quick-tier run fresh if you switch.
- A sanitizer-free build stops catching memory errors like the CEA one below.

To build it next to the normal build without editing `CMakeLists.txt` (a compiler wrapper adds
`-fno-sanitize=address` after the project's flags):

```bash
mkdir -p ~/Desktop/d2s2/exact/build_noasan && cd ~/Desktop/d2s2/exact/build_noasan && printf '#!/bin/sh\nexec /usr/bin/c++ "$@" -fno-sanitize=address\n' > cxx_noasan.sh && chmod +x cxx_noasan.sh && CXX=$PWD/cxx_noasan.sh cmake .. && make -j8 examm_mt
```

Then add `--examm ~/Desktop/d2s2/exact/build_noasan/multithreaded/examm_mt` to the launch command,
and leave out `--reuse-from`.

## Known issues before running

- **Stranded SOM capacity (G20): fix built (`ad21902f`, `--som_borrow on|off`), off by default
  (`f42dd27f`).** Without borrowing, at N = 45 on wind, `som_3x3_scaled` kept 20–35 of 45 genomes
  alive and `som_4x4_scaled` 20–28 (final populations of the comparison below). With it, every run
  kept 45, but the best genome was slightly worse. SOM arms pass `--som_borrow off` explicitly.
- **CEA (islands of 1) crash: fixed in commit `9324e128`.** It was a
  heap-buffer-overflow in `Island::copy_two_random_genomes`: intra-island crossover on an island
  holding one genome. Now:
  - islands of one genome use mutation 0.70 and inter-island crossover 0.30;
  - one island of one genome is mutation only;
  - `generate_for_filled_island` redirects any intra-island draw on a one-genome island;
  - the four two-parent helpers handle one genome (the Harada one used to loop forever).

  The `cel_*` arms need a binary built from a tree that includes the fix. The CEA arm of the
  13 Dec baselines aborted on the old binary and is not reused.
- **The mixed distances are not built.** `mixed_raw` and `mixed_scaled`
  (`SOMtoy/docs/handoff-som-distance.md`) are needed for the ideal tier's distance factor. The
  sufficient and quick tiers use the three distances that exist.
- **Contention.** Timings assume nothing else runs on the 10 cores. The earlier baseline batch
  ran 2 × 4 threads; the same here keeps timings comparable.

## Borrowing comparison and default

**What was built (`ad21902f`, `--som_borrow on|off`).** Empty-slot borrowing (G20, hypothesis S3)
uses one global pool, not lending between lattice neighbours:

- Each unit keeps up to its own capacity N/K of its own genomes.
- The free slots, N minus the genomes kept in their own units, go to the genomes that do not fit
  their own unit, fittest first, whichever unit they are in.
- Genomes stay in their BMU unit; only capacity moves. Living never exceeds N.
- A genome arriving at an under-full unit reclaims a slot: the worst borrowed genome anywhere is
  dropped (genome log reason `kept_reclaimed`).
- Ties go to the lower unit index, so the rule draws no random numbers (G12 still holds).
- Logs: `Borrowed_Slots` and `Window_Reclaims` in the map log; `som_population_log.csv` lists
  every living genome at each map-health row.

**Comparison (14 Dec, 02:59–05:35).** Run by `compare_borrow.py`; results in
`SOMtoy/runs/g20_borrow_2026-12-14/results.csv`.

- Arms: `som_3x3_scaled` and `som_4x4_scaled`, with and without borrowing; nothing else differed.
- Wind, 1,000 genomes, 5 epochs, 4 threads, 2 runs at a time, 5 seeds (`--seed` = `--som_seed`
  = 1–5): 20 runs, on the ASan build of `ad21902f` (copied from `build/`; the quick tier
  uses a no-ASan build of the same commit).
- Rule, fixed before the runs: keep the option with the better final population, measured by the
  median validation MSE of the genomes alive at the end (last snapshot of
  `som_population_log.csv`), by the mean A12 over the two grids.

| grid | measure | off: mean (median) | on: mean (median) | A12 | p |
|---|---|---|---|---|---|
| 3×3 | median MSE of final population | 0.00493 (0.00439) | 0.00406 (0.00407) | 0.88 | 0.056 |
| 3×3 | best MSE | 0.00344 (0.00341) | 0.00357 (0.00351) | 0.36 | 0.55 |
| 3×3 | living | 29.6 (30) | 45 (45) | 0.00 | 0.008 |
| 4×4 | median MSE of final population | 0.00519 (0.00518) | 0.00432 (0.00443) | 0.88 | 0.056 |
| 4×4 | best MSE | 0.00345 (0.00337) | 0.00374 (0.00365) | 0.16 | 0.095 |
| 4×4 | living | 25.6 (27) | 45 (45) | 0.00 | 0.008 |

A12 is P(off > on), so above 0.5 favours borrowing for MSE; p is the exact two-sided
Mann–Whitney U (5 against 5, so the smallest possible p is 0.008).

Best genome of each setting (best validation MSE over the run; in every run the best genome was
still alive at the end):

| grid | borrowing | best of 5 runs (seed) | mean of the 5 bests | seeds where off beat on |
|---|---|---|---|---|
| 3×3 | off | 0.003175 (5) | 0.003438 | 3 of 5 |
| 3×3 | on | 0.003209 (3) | 0.003568 | |
| 4×4 | off | 0.003279 (2) | 0.003446 | 4 of 5 |
| 4×4 | on | 0.003473 (2) | 0.003740 | |

**Decision: borrowing off by default** (`f42dd27f`).

- The rule fixed before the runs used the median MSE of the final population, and on it borrowing
  won (A12 = 0.88 on both grids, p = 0.056), so `9187c5c3` first made it the default.
- The user then chose the best genome as the measure that counts, which is also the study's
  headline measure (`choose_distance` uses it). On it borrowing was slightly worse: mean A12 =
  0.26 over the two grids, favouring off. So the default went back to off.
- Neither result is significant with 5 runs a side. A likely reason for the split: with
  borrowing, 45 genomes share the evaluation budget instead of 20–35, so the best line gets fewer.
- **Both levels must be run in the ideal tier, or as future work if it is not run.** The
  sufficient and ideal tiers plan borrowing-on arms (3×3 and 5×9; ideal also K = 16), but
  `ablation.py` does not have them yet: its `--borrow on|off` sets one level for every SOM arm
  of a batch. Run them at full budget and 10 replicates, with best MSE as the measure.

**Still to do:**

- Add `--som_borrow on` as the design arm to `ablation.py`: in the ideal tier's `som_design`, at
  K = 16 and 45, and at 3×3 and 5×9 in the sufficient tier.
- The quick tier runs its SOM arms with `--borrow off` (queued 14 Dec behind the non-SOM arms;
  first queued with `--borrow on`, then changed before any SOM run started).

## Cellular arms

`cel_WxH` is W·H islands of one genome each (`--number_islands W·H --island_size 1`), named
after the SOM grid it matches.

- **Fill:** every cell starts from its own randomly initialised seed genome, as EXAMM islands
  always do (`generate_for_initializing_island`: an empty island gets a fresh copy of the seed
  genome with random weights; it takes genomes from other islands only through repopulation).
  The island strategy counts each cell's untrained fill copy toward `--max_genomes`, so the arm
  gets K more genomes.
- **Operators:** mutation 0.70 and inter-island crossover 0.30 (a random genome of the cell
  with the best genome of another cell). There is no intra-island crossover.
- **Population:** N = K, not 45. A cell arm matches a SOM arm at equal K, not at equal N. Only
  `cel_5x9` is the N = 45 cellular EA, and the endpoint of the island ladder (45 × 1).
- **Shape:** islands are fully connected today, so 3×3 and 9×1 would behave the same. The W×H
  shape matters once island topologies exist (`--topology torus W H`, task T2 in
  `TOPOLOGY_TASKS.md`). It is then a true cellular EA and the fixed-placement twin of SOM W×H.

## Future work: evaluation-time-bias mitigations on the best settings

Decided 14 Dec:
- **Everything else first, in plain EXAMM.** Every island, MAP-Elites, SOM and cellular
  comparison runs without SWEET, without Harada selection, and without a synchronous start.
- **Then a small mitigation ablation.** Once those comparisons show the best island setting and
  the best SOM setting, add each mitigation to them:
  - none;
  - Harada (`--is_harada_selection 1 --harada_selection_ratio R`);
  - SWEET (`--is_sweet 1`);
  - Harada + SWEET;
  - **ideal tier only:** a synchronous start (below), alone and with the others.
- **The measure:** how each changes the final population: best and median validation MSE,
  living population and genome size.
- **Where it runs:** SWEET and Harada in the later "good enough for the paper" (sufficient)
  runs; the synchronous start at the same level, in the ideal tier. Only at the best parameters,
  not crossed with K, distance or borrowing.

**Runs that exist (14 Dec):** only Harada, islands 9×5, from the 13 Dec baselines (wind 2,
coal 3; `SOMtoy/runs/baselines_2026-12-13/*_harada_r*`). There are no SWEET and no Harada + SWEET
runs, so the three-way comparison cannot be made yet.

### Synchronous start: not in `examm_mt` or `examm_mpi`

What was asked for is a synchronous start:
- train and evaluate the whole random initial population of every island first;
- breed nothing until it has all come back;
- then run asynchronously.

On this branch no strategy does this. Each starts breeding before the first population is
evaluated:
- **Islands** (`generate_genome`, `generate_for_initializing_island`):
  - An empty island gets the seed genome with random weights.
  - Every genome generated while an island initialises is also inserted at once as an untrained
    copy (fitness = max). These are the K × S fill copies counted toward `--max_genomes`.
  - So an island is "full" after S generated genomes. It then breeds from untrained copies and
    from whichever genomes came back first.
  - `--start_filled` fills islands with mutated seed copies at construction. It is also untrained,
    and also not a wait.
- **SOM** (`is_filling`, `generate_for_filling`):
  - It generates `fill_size` random-weight seed mutations.
  - It then breeds from whatever is evaluated by then: it keeps filling only while no genome
    lives. Nothing untrained is inserted (G5).
- **MAP-Elites** (`generate_child`):
  - It hands out seed genomes only while the archive is empty.
  - After that, it uses mutation only for the first `--me_initial_population` genomes, drawn from
    the evaluated ones.

**J. Karns's `--synchronous`** (commit `68752460`, Feb 2024, message spelled `--sychronous`)
is not this either:
- It is in `mpi/examm_mpi.cxx` only, on branches `dnas`, `josh/simulated-annealing` and
  `aidan/brown-EEPS-DATA-1720-prj`. It is not on `main` or `diana/topologies`.
- It makes the whole MPI run generational: every round waits for all workers, then hands out a
  batch of one genome per worker. It never switches to asynchronous.
- Its first round is the worker count, not every island's initial population. The island fill
  (untrained copies inserted at once) still runs underneath it.
- `examm_mpi.cxx` on this branch has no synchronous mode at all; its `master()` is asynchronous,
  like `examm_mt`.
- `--weight_initialize random` is plain uniform random weights (the default is Xavier, also
  random). It has nothing to do with synchronisation.

**To build (future work, before the ideal tier's mitigation ablation):** a `--synchronous_start`
flag, off by default so plain EXAMM is unchanged, in both drivers:
- **Initial population:** every slot of the first population: K × S for islands, N for the SOM,
  the archive's first genomes for MAP-Elites. Each is the seed with random weights, mutated as
  in today's fill.
- **No untrained copies:** while syncing, no untrained copies are inserted, so islands breed
  only from evaluated genomes.
- **Barrier:** workers get initial genomes until all are handed out. Then the master waits until
  every one has been evaluated and inserted.
- **Then asynchronous:** the normal asynchronous loop takes over (`master()` in `examm_mpi`, the
  worker loop in `examm_mt`).
- **Starting point:** Karns's `master_sync` wait-for-all loop can be reused for the barrier in
  `examm_mpi`. `examm_mt` needs a condition variable on the master mutex.
- **Logging:** log the barrier's wall time. Idle workers during the barrier are the cost of the
  mitigation.
- **Budget:** the initial genomes count toward the budget as evaluated genomes, so returned
  genomes stay comparable.

## Future work: mating topologies

Not in any tier. A mating topology is a graph over the niches: an inter-niche crossover takes
its second parent only from a neighbour of the target niche. It is Part B of
`experimental_design.tex`, specified in `TOPOLOGY_TASKS.md`. No arm in this plan sets a topology
flag, so every run here uses the strategies' current partner rules.

- **SOM (task T3): built, not merged.** It is commit `e9ed4154` on branch
  `claude/t3-som-topology-cc92ef`.
  - `--som_mating_topology <spec...>` takes any `NicheTopology` spec: `ring`, `torus 3 3`,
    `fully_connected`, `none`, `random min max`, and so on.
  - Its default is `lattice <som_width> <som_height> <som_mating_radius> wrap|bounded`, which is
    today's rule.
  - `--topology_fallback widen|intra|mutation` sets what happens when no neighbour is occupied.
    The SOM default is `widen`, today's rule.
  - With pinned weight seeds, default runs match the current code row for row in
    `som_genome_log.csv`. So the SOM arms in this plan are unaffected if the branch is merged.
  - It adds two columns at the end of `som_genome_log.csv`: `Partner_Hops` and `Fallback`.
- **Islands (task T2):** `--topology`, `--topology_seed` and `--topology_fallback`. In progress.
- **Matching knobs for an islands-vs-SOM topology comparison.** These flags already exist; they
  are listed here because only that comparison needs them.
  - The operator rates match without a flag since 15 Dec: the SOM uses EXAMM's 0.70 / 0.20 /
    0.10, as the islands.
  - `--som_partner best` takes the best genome of the partner unit, the island partner rule.
    The SOM default takes a random genome of the pool.
- **Fallback:** topology arms would set `--topology_fallback intra` for both strategies.
  `widen` reproduces today's runs, but it silently undoes any restriction the graph imposes.
- **Before a topology arm counts:**
  - merge T2 and T3 into `diana/topologies`, and rebuild;
  - report the fallback counts per run. In `som_genome_log.csv`, `Fallback = mutation` also
    counts intra draws on one-genome units, so it overcounts fallbacks per inter draw on sparse
    maps.

## Future work: the 1×1 CEA (one island of one genome)

Not in any tier yet. `cel_1x1` = `--number_islands 1 --island_size 1`: a population of one
genome, so there is no partner for crossover anywhere and every child is a mutation of the
current genome. The child replaces it only if it is better, which makes this a (1+1)-style
hill climber over network structure.

- **Why it is interesting:** it is the K = 1, N = 1 corner of the K ladder. It shows how much of
  any arm's result comes from population and crossover at all, against mutation alone.
- **Asynchrony:** with 4 workers, 4 children of the same genome are evaluated at once, and
  whichever finishes first and is better wins. So it should show evaluation-time bias in its
  plainest form.
- **Status:** it runs. A 40-genome wind smoke run (14 Dec) logged rates "mutation 1.00,
  inter-island crossover 0.00", produced no crossovers and had no sanitizer errors. To add it,
  add `(1, 1)` to the ideal tier's `cellular=` list in `ablation.py` (its budget gets +1 for the fill copy).

## Future work: early start for many small islands

Not used in any tier. `--seed_islands F` (default 0 = off) gives a fresh seed genome only to the
first F empty islands. Every other empty island is filled with an offspring of genomes already
on other islands: a mutated copy (probability 0.70), or a crossover of a random genome of one
island with the best genome of another.

- **Idea:** with many small islands (e.g. 45 cells), evolution starts after F genomes instead of
  after one seed per island.
- **Caveat:** EXAMM never waits for training. The first offspring therefore usually descend from
  the seeds' untrained fill copies (random weights), not from trained genomes.
- **Status:** one 200-genome wind smoke run with F = 4 (4 seeds, 41 islands filled from others,
  no errors). It changes the traditional EXAMM fill, so test it as its own factor (F ∈ {1, 4,
  K}) before using it.

## Sources

- Whitley, Rana, Heckendorn (1998), *The Island Model Genetic Algorithm: On Separability,
  Population Size and Convergence*: https://neo.lcc.uma.es/Articles/WRH98.pdf (first page read).
- Skolicki, De Jong (2005), *The influence of migration sizes and intervals on island models*,
  GECCO 2005, pp. 1295–1302: https://doi.org/10.1145/1068009.1068219 (citation only; findings as
  summarised by later papers, not read).
- Lyu et al. (2021), *Improving Distributed Neuroevolution Using Island Extinction and
  Repopulation*, EvoStar: https://www.se.rit.edu/~travis/papers/2021_EvoStar_Repopulation.pdf
  (PDF could not be read).
