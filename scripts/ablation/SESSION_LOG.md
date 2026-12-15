# Session log: ablation runner and naming

Decisions, checks and changes made while setting up the ablation study, newest first. The study
design itself is in `ABLATION_PLAN.md` and `experimental_design.tex`; this file records *why* the
runner and names look the way they do. Dates are 2026.

## 14 Dec: `--seed` in the docs

- `ablation.py` already passed `--seed <rep>` (added by another session, logged below). Every
  live quick-tier run's `seeds.csv` shows `examm,<rep>,--seed`, `isl_1x45` and `isl_9x5`
  included: the tier launched without `--reuse-from`, so no clock-seeded baseline is mixed in.
- Docs brought in line: ABLATION_PLAN.md (Seeds, `rep`) and experimental_design.tex (Seeds;
  "Clock seeds" caveat → "Partial seeding": thread order and weight initialisation still vary).
  Reused baselines would be clock-seeded; the plan says so.
- `commands_quick.txt` regenerated as the two batches actually launched: 65 lines, all with
  `--seed`, frozen binary, SOM arms `_borrow_off` (were `_borrow_on` until the default went back to off).

## 14 Dec: borrowing off by default (after a turn on); the quick tier launched

- **G20 as built** (`ad21902f`): one global pool of free slots, not lending between neighbours
  (the user's choice). Details in ABLATION_PLAN.md, "Borrowing comparison and default".
- **Comparison** (`compare_borrow.py`, `SOMtoy/runs/g20_borrow_2026-12-14`): `som_3x3_scaled`
  and `som_4x4_scaled`, borrowing on and off, 5 seeds, 1,000 genomes, ASan build of `ad21902f`. The user's rule: keep the
  option with the better final population.
  - Median MSE of the final population: A12 = 0.88 for borrowing on both grids, p = 0.056 each.
  - Living: 45 of 45 with borrowing, 20–35 without.
  - Best MSE: slightly worse with borrowing (A12 0.36 and 0.16), not significant.
  - Borrowing on by default from `9187c5c3`. The G13 test now accepts `kept_reclaimed`.
  - **Reversed:** looking at the table, the user chose the best genome as what counts (best of
    5 runs: 3×3 0.003175 off against 0.003209 on; 4×4 0.003279 against 0.003473). Borrowing is
    off by default again from `f42dd27f`. Both levels are to run in the ideal tier, or as
    future work.
- **`--seed rep`.** The runner now passes EXAMM's `--seed` as well as `--som_seed`; before, EXAMM's
  own stream was clock-seeded and runs could not be repeated.
- **Frozen binary.** `build_frozen.sh COMMIT DEST` builds `examm_mt` from `git archive` of a commit,
  without ASan (about 22% faster), outside the shared checkout that other sessions edit. The quick
  tier uses `ablation_2026-12-14/_binary` built from `ad21902f` (borrowing off by default there, so
  the SOM arms pass `--som_borrow` explicitly).
- **Quick tier** (user's choice over `minimal`), in `SOMtoy/runs/ablation_2026-12-14`:
  - the 40 island, MAP-Elites and cellular runs started at 05:35 (`queue_after.sh`, which waited
    for the comparison's `results.csv` and saves the runner and repo state in `launch_*`);
  - the 25 SOM runs (`--borrow off`; first queued with `on`, changed before any started) start when that runner exits, in the same folder, so the
    index lists all 65.

## 14 Dec: plain EXAMM pinned; mitigations deferred; no synchronous start in examm_mt

- **Pinned:** `PURE_EXAMM` (`--is_sweet 0 --is_harada_selection 0 --weight_initialize xavier`,
  EXAMM's defaults) is now on every command of the minimal, sufficient and ideal tiers (110, 420
  and 1,860 commands).
  - quick is not pinned: its batch was running, and its SOM arms are launched later from a copy
    of `ablation.py`. It uses the same defaults.
  - `run_minimal.sh` dry-runs the batch and refuses to launch if any command lacks
    `--is_sweet 0 --is_harada_selection 0`. Tested: it passed the real commands and refused one
    with `--is_sweet 1`.
- **Harada / SWEET / both:** only 5 Harada runs exist (islands 9×5; wind 2, coal 3, 13 Dec
  baselines). There are no SWEET and no combined runs, so no comparison was made.
- **Synchronous start** (evaluate the whole random initial population, then go asynchronous):
  not implemented in `examm_mt`.
  - Islands insert untrained fill copies and breed from them at once.
  - The SOM breeds once anything has been evaluated.
  - MAP-Elites seeds only while its archive is empty.
  - J. Karns's `--synchronous` (`68752460`) is a fully generational mode in `examm_mpi.cxx` only,
    on other branches. `--weight_initialize random` is plain uniform random weights.
- **Recorded as future work:** the synchronous start is a mitigation of evaluation-time bias,
  tested at the same level as Harada and SWEET (ideal tier) on the best settings. See
  ABLATION_PLAN.md, "Future work: evaluation-time-bias mitigations on the best settings".

## 14 Dec: the paper's minimal design (tier `minimal`)

- **The user cut the design:** wind at 2,000 genomes, N = 45 in every arm, with these arms:
  - islands 3×15, 5×9, 9×5;
  - MAP-Elites 9×5 and 3×3c5;
  - the cellular EA of 45 (`cel_5x9`);
  - SOM 1×3 at all three distances;
  - SOM 3×3 and 5×9 at the winning distance.

  Ten replicates, 110 runs. The plan is in ABLATION_PLAN.md, "Minimal: the paper's design".
- **A separate tier.** It drops arms of quick and adds `som_1x3`, which no other tier has, so it
  sits outside the nesting chain (`STANDALONE_TIERS`).
- **Two stages in one execution.** After stage 1 is queued, the runner waits for the 1×3 SOM runs
  only, applies `choose_distance`, and runs 3×3 and 5×9 at that distance. The rule:
  - the lowest median final best MSE wins;
  - it must reach A12 ≥ 0.64 against `scaled` to replace it;
  - each distance needs at least 5 finished runs to take part.

  Tested on fake run folders: a clear winner, a near-tie (keeps `scaled`), a restart that rereads
  the file, and partial results.
- **`--borrow on|off`** adds `--som_borrow` to every SOM arm and to its name. A standalone tier
  without it leaves the SOM arms out. **`--distance`** overrides the stage-2 choice.
  **`--wait-for-idle`** waits until no other `examm_mt` runs.
- **Choices made with the user:**
  - 4 threads × 2 runs: they did not take 2 × 5 or 1 × 10, so the dynamics stay comparable to
    the baselines.
  - The sanitizer-free build.
  - The borrowing level is decided after the running G20 pilot.
- **The machine:** an Apple M5 with 4 performance and 6 efficiency cores and 32 GB, so 2 × 4
  threads already uses efficiency cores.
- **Launcher:** `run_minimal.sh on|off [OUT_ROOT]`. It copies the binary into OUT_ROOT and starts
  the runner with nohup; caffeinate watches the runner's PID.
  - The default OUT_ROOT is the fixed `SOMtoy/runs/minimal_wind_g2000`, so a resume on another
    day finds the batch.
  - `runner.pid` refuses a second runner in the same folder (tested).
  - `--wait-for-idle` needs two idle `pgrep` checks in a row. It was tested outside the sandbox
    while the pilot ran: the runner waited, and `kill` stopped it.
  - The sandbox hides other processes, so the launcher must be run from a normal terminal.
- **Borrowing at 1×3 and 5×9 under the sanitizer build** (wind, 300 genomes, 1 epoch,
  2 threads, borrowing on, one run each): no sanitizer errors. `Living` was 45 at every map-log
  row on both grids.
  - 1×3: 3 of 3 units occupied, 0–1 borrowed slots.
  - 5×9: only 15–19 of 45 units occupied, 26–30 borrowed slots, and up to 9 genomes (0.2 of 45)
    in one unit of capacity 1.

  The built rule has no per-unit cap. The planned "at most twice its share" is not in the code.
  So at K = N, borrowing keeps the population but concentrates it in a few units.
- **Smoke test** (sanitizer-free build, 20 genomes, 1 epoch, 1 thread): all 11 configs and both
  stages finished. The stage-2 choice was made while `cel_5x9` still ran.
- quick, sufficient and ideal still list the same configs as before.

## 14 Dec: one Python runner, `ablation.py`

- **The runner is now `scripts/ablation/ablation.py`.** It contains:
  - the `DATASETS` dictionary,
  - one builder per config family (`isl`, `cel`, `som`, `map_elites`),
  - a `TIERS` dictionary of factor levels, expanded by loops,
  - the folder formula in `run_folder`.

  One execution builds and runs every run of a tier. It refuses to start if a tier is missing a
  config from the tier before it.
- **Checked:** for every tier (wind and coal, 2 replicates, coal at 5,000 genomes), its dry-run
  commands match the old bash runner's exactly, compared after collapsing spaces and sorting
  lines. The only difference is the `cel_` names.
- **A real 20-genome run of two configs worked:** both finished, `index.csv` and
  `manifest.txt` were written, and a restart skipped both runs.
- **`run_ablation.sh` is now a wrapper.** It turns the old environment variables (`REPS`,
  `DATASETS`, `GENOMES`, `GENOMES_COAL`, `EPOCHS`, `THREADS`, `SLOTS`, `EXAMM_MT`, `REUSE_FROM`,
  `ONLY`, `DRY_RUN`) into flags and runs `ablation.py`. Its dry-run output also matches the old
  runner for all three tiers.
- **New output:** `index.csv` in the output folder, one row per run with its factors (family,
  K, capacity, N, grid, distance, variant), for joining in analysis.
- **Messages:** the dry run prints commands on stdout and messages on stderr, so
  `--dry-run > commands_quick.txt` captures only the commands.
- **Docs updated:** `ABLATION_PLAN.md` (new section "Runner and folder names", launch lines),
  `experimental_design.tex` (folder formula, launch lines; PDF recompiled), `TOPOLOGY_TASKS.md`
  (T9 points at `ablation.py`), and `commands_quick.txt` (regenerated, 61 lines).
- **Seeds:** commit `443756c4` (another session) added `--seed` for EXAMM and a clock-seeded SOM
  by default. The runner still passes only `--som_seed <rep>`. It does not pass `--seed` yet,
  so EXAMM's own generator is still clock-seeded.

## 14 Dec: config names start with their family

| Family | Name | Was |
|---|---|---|
| islands | `isl_<K>x<S>[_<tag>]` | `ss` became `isl_1x45` |
| cellular | `cel_<W>x<H>` | `cell_<W>x<H>` |
| SOM | `som_<W>x<H>_<distance>[_<extra flags>]` | unchanged |
| MAP-Elites | `map_<Bx>x<By>[c<C>]` | `me_9x5` and `me_3x3c5` |

- **Reuse still works:** reuse of the 13 Dec baselines is by baseline arm name, so `isl_1x45`
  reuses `ss` and `isl_9x5` reuses `islands`. The baseline folders keep their old names.
- **Cellular arms** (added by another session): W·H islands of one genome, matched to the SOM
  grid of the same name. Their population is N = K; `cel_5x9` is the N = 45 cellular EA. They
  need the islands-of-one crash fix, which was uncommitted at the time.

## 14 Dec: folder names carry the budget

```
<dataset>_<config>_r<rep>_g<max_genomes>        e.g. wind_som_3x3_scaled_r1_g2000
```

- **Why `max_genomes`:** the user chose it, the value EXAMM is given. It is known before the run
  starts, unlike the number of genomes returned.
- **Island and cellular arms** add K because the island strategy counts its untrained fill
  copies toward `--max_genomes`. Islands at 2,000 are `_g2045`, `cel_3x3` is `_g2009`.
- **Rejected:** naming by the genomes actually returned. The folder would have to be renamed
  after each run, and replicates would get different suffixes (1,998 to 2,003).

## 14 Dec: runner fixes

- **Dry run created reuse links.** `DRY_RUN=1` deleted folders and made symlinks for reused
  baselines. Now a dry run only prints.
- **Reuse ignored the budget.** A coal baseline at 2,000 genomes would have been linked into a
  5,000-genome tier. A baseline is now reused only if it returned within 10 of the budget.
- **μ = 1 had two names.** The ideal tier named the default μ run
  `som_3x3_scaled_node_block_weight_1`, while the quick and sufficient tiers called the same run
  `som_3x3_scaled`. Same names across tiers are what let a later tier skip finished runs in the
  same folder, so μ = 1 now uses the plain name.

  The ideal tier no longer sweeps μ; another session removed it, and the bash and Python
  runners agree on that.
- **`ONLY` / `--only` filter** on config names, for running a subset such as the threads ladder.

## What μ is (μ_i since 14 Dec)

There is no global μ any more: `--som_node_block_weight` was removed in `ff558d96`. Under
`--som_distance scaled`,

  distance = (node-block distance) + (edge-block distance)

and node i's squared weight differences are scaled by μ_i = 1 / n_i, n_i being that node's own
weight count, so a 9–11-weight gated node counts the same as a 1-weight simple node. `raw` and
`inclusion` never used μ. The definition is in `examm/som_vector_space.hxx`. The map log still
records `Mean_Node_Distance` and `Mean_Edge_Distance`; its `Node_Block_Weight` column is gone.
Hypothesis S6's clause about μ = 1 against a balancing μ no longer applies.

## Checks and measurements behind the plan (13–14 Dec)

**Smoke tests.** All of these finished without error:
- every config of every tier at 30 genomes on wind,
- one coal SOM run,
- at 60 genomes: SWEET, SWEET + Harada, SOM 1×1 and SOM 9×5.

The SWEET runs did not show that its code path was actually exercised at that size.

**Repopulation.** At 250 genomes no extinction happened, because extinction fires only while at
least 150 genomes remain in the budget. At 400 genomes it fired.

**Island fill copies.** The island strategy counts 45 untrained fill copies toward
`--max_genomes`. A budget of 2,045 returns about 2,000 genomes.

**Wallclock** (13 Dec baselines, 2,000 genomes, 4 threads × 2 runs at once):

| Arm | Wind | Coal |
|---|---|---|
| steady state | about 1,760 s | 4,300–4,600 s |
| islands | about 1,560 s | 4,400–4,700 s |
| Harada | 2,840 s | 6,160 s |

**Convergence by 2,000 genomes.** Wind islands improve 1–4% between 1,500 and 2,000 genomes, so
wind is close to a plateau. Coal still improves 10–30%.

**AddressSanitizer build.** It is about 22% slower: islands 9×5, wind, 300 genomes took 121 s
against 94 s without it (one sample).

**Crash.** Islands of one genome crash with a heap overflow in `Island::copy_two_random_genomes`.
Another session is fixing it.

**Statistics.** With 5 against 5 runs, nothing can pass the Holm-corrected Mann–Whitney test
(the smallest possible p is 0.008). The quick tier therefore reports effect sizes; 10
replicates are needed for tests.
