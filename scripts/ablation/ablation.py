#!/usr/bin/env python3
"""Speciation ablation runner: islands, cellular EA, SOM and MAP-Elites, the number of niches K,
and the SOM distance. One execution builds and runs every experiment of a tier.

    python3 scripts/ablation/ablation.py TIER OUT_ROOT [options]
    python3 scripts/ablation/ablation.py TIER --list          # the tier's configs and factors

TIER is quick, sufficient or ideal (see TIERS). Each tier contains the previous one under the same
names, so a later tier run into the same OUT_ROOT skips what is already finished.

Folder names (one folder per run, see run_folder):

    <dataset>_<config>_r<rep>_g<max_genomes>        e.g. wind_som_3x3_scaled_r1_g2000

    config       family prefix + its parameters (see the builders below)
                   isl_<K>x<S>[_<tag>]   K islands of S genomes          (isl_1x45 = steady state)
                   cel_<W>x<H>           cellular EA, W*H islands of 1
                   som_<W>x<H>_<dist>[_<extra flags>]   SOM grid and distance
                   map_<Bx>x<By>[c<C>]  MAP-Elites bins (cells of C elites)
    rep          replicate number, 1..REPS (also --seed, and the SOM's --som_seed)
    max_genomes  the --max_genomes EXAMM is given: the budget, plus K for island and cellular arms
                 (the island strategy counts its K untrained fill copies toward --max_genomes)

To add a dataset, add an entry to DATASETS; to add an arm, add it to a tier in TIERS with one of
the builders. Every run's factors are written to OUT_ROOT/index.csv, so analysis can join on the
folder name instead of parsing it.

A run whose folder holds overhead_summary.csv is finished and skipped, so the script can be
restarted. Runs are queued replicate-first, so a batch stopped early still has every config at the
same replicate count. Plan and reasoning: scripts/ablation/ABLATION_PLAN.md.
"""
import argparse
import csv
import datetime
import glob
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
N = 45  # total population in every arm at equal N (cellular arms have N = K; see cel)


# --------------------------------------------------------------------------------------------
# Folder names
# --------------------------------------------------------------------------------------------

def run_folder(dataset, config, rep, max_genomes):
    """The folder of one run: <dataset>_<config>_r<rep>_g<max_genomes>."""
    return f"{dataset}_{config.name}_r{rep}_g{max_genomes}"


def baseline_folder(dataset, baseline, rep):
    """A run_baselines.sh folder (SOMtoy/analysis): <dataset>_<arm>_r<rep>."""
    return f"{dataset}_{baseline}_r{rep}"


# --------------------------------------------------------------------------------------------
# Datasets: swap or add here. Globs are relative to dir and sorted like ls (byte order).
# --------------------------------------------------------------------------------------------

@dataclass
class Dataset:
    dir: str
    train: list
    valid: list
    inputs: list
    outputs: list
    time_offset: int = 1
    extra: list = field(default_factory=list)

    def files(self, patterns):
        found = set()
        for pattern in patterns:
            found.update(glob.glob(os.path.join(REPO, self.dir, pattern)))
        if not found:
            sys.exit(f"no files match {patterns} in {self.dir}")
        return sorted(found)

    def flags(self):
        return (["--training_filenames"] + self.files(self.train)
                + ["--validation_filenames"] + self.files(self.valid)
                + ["--time_offset", str(self.time_offset), "--input_parameter_names"] + self.inputs
                + ["--output_parameter_names"] + self.outputs + self.extra)


DATASETS = {
    "coal": Dataset(
        dir="datasets/2018_coal",
        train=["burner_[0-9].csv"],
        valid=["burner_1[0-1].csv"],
        inputs="Conditioner_Inlet_Temp Conditioner_Outlet_Temp Coal_Feeder_Rate Primary_Air_Flow "
               "Primary_Air_Split System_Secondary_Air_Flow_Total Secondary_Air_Flow Secondary_Air_Split "
               "Tertiary_Air_Split Total_Comb_Air_Flow Supp_Fuel_Flow Main_Flm_Int".split(),
        outputs=["Main_Flm_Int"],
    ),
    "wind": Dataset(
        dir="datasets/2020_wind_engine",
        train=["turbine_R80711_2017-2020_[1-9].csv", "turbine_R80711_2017-2020_1[0-9].csv",
               "turbine_R80711_2017-2020_2[0-4].csv"],
        valid=["turbine_R80711_2017-2020_2[5-9].csv", "turbine_R80711_2017-2020_3[0-1].csv"],
        inputs="Ba_avg Rt_avg DCs_avg Cm_avg P_avg S_avg Cosphi_avg Db1t_avg Db2t_avg Dst_avg Gb1t_avg "
               "Gb2t_avg Git_avg Gost_avg Ya_avg Yt_avg Ws_avg Wa_avg Ot_avg Nf_avg Nu_avg Rbt_avg".split(),
        outputs=["P_avg"],
        extra=["--normalize", "min_max"],
    ),
}

# Flags every run gets (after the strategy flags).
COMMON_FLAGS = ["--num_mutations", "2", "--possible_node_types", "simple", "UGRNN", "MGU", "GRU", "delta", "LSTM"]
LOG_FLAGS = ["--std_message_level", "WARNING", "--file_message_level", "WARNING"]


# --------------------------------------------------------------------------------------------
# Configs: one builder per family. The name is the formula; the flags are what EXAMM gets.
# --------------------------------------------------------------------------------------------

@dataclass
class Config:
    name: str
    flags: list
    budget_extra: int        # added to the budget to give --max_genomes
    factors: dict            # written to index.csv
    baseline: str = None     # run_baselines.sh arm this config may reuse (REUSE_FROM)
    per_rep_flags: object = None  # rep -> extra flags (the SOM seed)


def isl(k, size, tag=None, extra=(), baseline=None):
    """K islands of `size` genomes (N = K * size). isl_1x45 is steady state."""
    return Config(
        name=f"isl_{k}x{size}" + (f"_{tag}" if tag else ""),
        flags=["--number_islands", str(k), "--island_size", str(size)] + list(extra),
        budget_extra=k * size,
        factors=dict(family="isl", K=k, capacity=size, N=k * size, variant=tag or ""),
        baseline=baseline,
    )


def cel(w, h):
    """Cellular EA: W x H islands of one genome, matched to the SOM grid of the same name (K = W*H).

    With islands of one genome there is no intra-island crossover (mutation 0.70, inter-island
    crossover 0.30). The population is N = K, not 45: cel_5x9 is the N = 45 cellular EA. Islands
    are fully connected for now; the W x H shape matters once topologies exist (torus W H).
    """
    k = w * h
    return Config(
        name=f"cel_{w}x{h}",
        flags=["--number_islands", str(k), "--island_size", "1"],
        budget_extra=k,
        factors=dict(family="cel", K=k, capacity=1, N=k, grid=f"{w}x{h}"),
    )


def som(w, h, dist, *extra):
    """SOM of W x H units sharing N = 45 genomes, with --som_distance `dist`.

    Extra flags are appended and named in the config: `som(3, 3, "scaled", "--som_sticky")` is
    som_3x3_scaled_sticky. The SOM seed is the replicate number.
    """
    extra = list(extra)
    tag = "_" + "_".join(x.replace("--som_", "") for x in extra) if extra else ""
    return Config(
        name=f"som_{w}x{h}_{dist}{tag}",
        flags=["--number_islands", "9", "--island_size", "5", "--speciation_method", "som",
               "--som_width", str(w), "--som_height", str(h), "--som_population_size", str(N),
               "--som_distance", dist, "--som_viz_interval", "0"] + extra,
        budget_extra=0,
        factors=dict(family="som", K=w * h, capacity=round(N / (w * h), 2), N=N, grid=f"{w}x{h}",
                     distance=dist, variant=" ".join(extra)),
        per_rep_flags=lambda rep: ["--som_seed", str(rep)],
    )


def map_elites(bx, by, cell_size=None):
    """MAP-Elites on (hidden nodes, recurrent depth): Bx x By bins over [0, 18] x [0, 10]."""
    return Config(
        name=f"map_{bx}x{by}" + (f"c{cell_size}" if cell_size else ""),
        flags=["--number_islands", "9", "--island_size", "5", "--speciation_method", "map_elites",
               "--me_descriptors", "hidden_nodes", "recurrent_depth", "--me_bins", str(bx), str(by),
               "--me_min", "0", "0", "--me_max", "18", "10"]
              + (["--me_cell_size", str(cell_size)] if cell_size else []),
        budget_extra=0,
        factors=dict(family="map", K=bx * by, capacity=cell_size or 1, N=bx * by * (cell_size or 1),
                     grid=f"{bx}x{by}"),
    )


# Island extinction and repopulation (scripts/repopulation/island_repopulation.sh settings).
REPOP = ["--extinction_event_generation_number", "150", "--islands_to_exterminate", "1",
         "--island_ranking_method", "EraseWorst", "--repopulation_method", "bestGenome", "--repeat_extinction"]


# --------------------------------------------------------------------------------------------
# Tiers: the factor levels of each tier. Each tier must contain the previous one (checked).
# --------------------------------------------------------------------------------------------

DISTANCES = ["scaled", "raw", "inclusion"]

# Plain EXAMM: no selection-bias mitigation (SWEET, Harada off) and EXAMM's default weight
# initialisation (Xavier). These are the defaults already; a tier that lists them in `fixed_flags`
# passes them explicitly, so every run's command.txt shows them. Every tier pins them except quick,
# whose batch was already running when this was added (14 Dec); its runs use the same defaults.
# SWEET and Harada are tested later, on the best island / SOM settings only (ABLATION_PLAN.md,
# "Future work: evaluation-time-bias mitigations on the best settings").
PURE_EXAMM = ["--is_sweet", "0", "--is_harada_selection", "0", "--weight_initialize", "xavier"]

TIERS = {
    # Strategy at N = 45 (isl_9x5 and som_3x3 at K = 9; map_9x5 is 45 cells of 1), the K ladders
    # for islands and SOM (isl_1x45 is K = 1 for both), the distance at the centre K, and the
    # cellular EA at the SOM grids.
    "quick": dict(
        reps=5, datasets=["wind"],
        islands=[(1, 45), (3, 15), (9, 5), (15, 3)],
        island_variants=[],
        map_elites=[(9, 5, None)],
        som=[((3, 3), "scaled"), ((2, 2), "scaled"), ((4, 4), "scaled"),
             ((3, 3), "raw"), ((3, 3), "inclusion")],
        som_design=[],
        cellular=[(2, 2), (3, 3), (4, 4)],
    ),
    # Adds the K x distance interaction (3 x 3), the K = N end of the SOM ladder, a fifth island
    # count, and island repopulation as the stronger island baseline.
    "sufficient": dict(
        reps=10, datasets=["wind", "coal"],
        islands=[(1, 45), (3, 15), (5, 9), (9, 5), (15, 3)],
        island_variants=["repop"],
        map_elites=[(9, 5, None)],
        som=[((w, h), d) for d in DISTANCES for (w, h) in [(2, 2), (3, 3), (4, 4)]] + [((5, 9), "scaled")],
        som_design=[],
        cellular=[(2, 2), (3, 3), (4, 4), (5, 9)],
        fixed_flags=PURE_EXAMM,
    ),
    # Full ladders, every distance at every K, MAP-Elites at two cell sizes, the SOM design
    # ablations (E7) at the centre, and the cellular EA at every SOM grid (cel_5x9 = 45 islands of
    # 1). Add mixed_raw / mixed_scaled to DISTANCES once built.
    "ideal": dict(
        reps=30, datasets=["wind", "coal"],
        islands=[(1, 45), (3, 15), (5, 9), (9, 5), (15, 3)],
        island_variants=["repop"],
        map_elites=[(9, 5, None), (3, 3, 5)],
        som=[(g, d) for g in [(1, 2), (2, 2), (3, 3), (4, 4), (5, 9)] for d in DISTANCES],
        som_design=["--som_sticky", "--som_partner best", "--som_no_wraparound"],
        cellular=[(1, 2), (2, 2), (3, 3), (4, 4), (5, 9)],
        fixed_flags=PURE_EXAMM,
    ),
}
TIER_ORDER = ["quick", "sufficient", "ideal"]

# Tiers outside the nesting chain (check_nesting skips them). A tier may run some SOM grids in a
# second stage, at the distance that won among its `som` arms on the grid `distance_from`
# (see choose_distance): `som_staged` lists those grids.
STANDALONE_TIERS = {
    # The paper's minimal design (chosen 14 Dec): wind only, N = 45 in every arm.
    #   Islands at K = 3, 5, 9; MAP-Elites 45 cells of 1 and 9 cells of 5; the cellular EA at
    #   N = 45 (45 islands of 1). Stage 1 also runs the SOM 1x3 (K = 3, 15 genomes per unit on
    #   average) at each distance, against isl_3x15. Stage 2 runs SOM 3x3 and 5x9 at the winning
    #   distance.
    "minimal": dict(
        reps=10, datasets=["wind"],
        islands=[(3, 15), (5, 9), (9, 5)],
        island_variants=[],
        map_elites=[(9, 5, None), (3, 3, 5)],
        som=[((1, 3), d) for d in DISTANCES],
        som_design=[],
        cellular=[(5, 9)],
        distance_from=(1, 3),
        som_staged=[(3, 3), (5, 9)],
        fixed_flags=PURE_EXAMM,
    ),
    # Extends the quick tier (chosen 14 Dec) with the arms it did not run, at quick's 5 replicates
    # and into the quick tier's folder, N = 45 in every arm: islands 5x9, MAP-Elites 9 cells of 5,
    # SOM 1x3 (K = 3, 15 genomes per unit on average) and 5x9 (45 units of 1), both at the raw
    # distance, and the cellular EA at N = 45 (the user's "cel 45x1"; islands are fully connected,
    # so it is cel_5x9). Run it with --borrow off, as the quick SOM arms. Not the minimal tier.
    # SOM 2x2 and 4x4 at the raw distance were added on 14 Dec, after the first 25 runs, so the raw
    # SOM ladder covers K = 3, 4, 9, 16, 45 and the distance can be compared at K = 4 and 16 too.
    # MAP-Elites grids added 15 Dec: 45x1 (45 bins on hidden nodes, one on depth; hidden nodes are
    # integers, so at most 19 of the 45 cells can fill), 1x45 (one bin on hidden nodes, 45 on depth),
    # 3x5c3 (15 cells of 3, N = 45) and 5x9 (map_9x5 transposed: 5 bins on hidden nodes, 9 on
    # depth). SOM arms added 15 Dec: inclusion at 2x2 and 4x4, 5x9 at scaled and inclusion, and the
    # 9x5 grid (45 units, wider than tall) at all three distances, so every distance is run at
    # K = 4, 9, 16 and 45.
    "quick_extra": dict(
        reps=5, datasets=["wind"],
        islands=[(5, 9)],
        island_variants=[],
        map_elites=[(3, 3, 5), (45, 1, None), (1, 45, None), (3, 5, 3), (5, 9, None)],
        som=[((1, 3), "raw"), ((5, 9), "raw"), ((2, 2), "raw"), ((4, 4), "raw"),
             ((4, 4), "inclusion"), ((2, 2), "inclusion"), ((5, 9), "scaled"), ((5, 9), "inclusion"),
             ((9, 5), "raw"), ((9, 5), "scaled"), ((9, 5), "inclusion")],
        som_design=[],
        cellular=[(5, 9)],
        fixed_flags=PURE_EXAMM,
    ),
}
TIERS.update(STANDALONE_TIERS)
BASELINES = {"isl_1x45": "ss", "isl_9x5": "islands"}  # configs a run_baselines.sh folder can stand in for


def tier_configs(tier, borrow=None):
    """The tier's first-stage configs. `borrow` (on / off) adds --som_borrow to every SOM arm."""
    t = TIERS[tier]
    b = ["--som_borrow", borrow] if borrow else []
    configs = [isl(k, s, baseline=BASELINES.get(f"isl_{k}x{s}")) for k, s in t["islands"]]
    if "repop" in t["island_variants"]:
        configs.append(isl(9, 5, tag="repop", extra=REPOP))
    configs += [map_elites(bx, by, c) for bx, by, c in t["map_elites"]]
    configs += [som(w, h, d, *b) for (w, h), d in t["som"]]
    configs += [som(3, 3, "scaled", *flag.split(), *b) for flag in t["som_design"]]
    configs += [cel(w, h) for w, h in t["cellular"]]
    return [with_fixed_flags(c, tier) for c in configs]


def with_fixed_flags(config, tier):
    """The config with the tier's fixed_flags appended (they do not change its name)."""
    config.flags = config.flags + TIERS[tier].get("fixed_flags", [])
    return config


def staged_configs(tier, distance, borrow=None):
    """The tier's second-stage SOM arms, at the distance chosen in the first stage."""
    b = ["--som_borrow", borrow] if borrow else []
    return [with_fixed_flags(som(w, h, distance, *b), tier) for w, h in TIERS[tier].get("som_staged", [])]


# --------------------------------------------------------------------------------------------
# Distance choice between the stages
# --------------------------------------------------------------------------------------------

DEFAULT_DISTANCE = "scaled"
A12_MEDIUM = 0.64  # Vargha-Delaney: A12 >= 0.64 is at least a medium effect
MIN_FINISHED = 5   # a distance with fewer finished runs takes no part in the choice


def final_best_mse(folder):
    """Best Val. MSE in the last row of fitness_log.csv, or None if the run did not finish."""
    if not os.path.isfile(os.path.join(folder, "overhead_summary.csv")):
        return None
    try:
        with open(os.path.join(folder, "fitness_log.csv")) as f:
            rows = list(csv.reader(f))
        col = [h.strip() for h in rows[0]].index("Best Val. MSE")
        return float(rows[-1][col])
    except (OSError, ValueError, IndexError):
        return None


def a12_lower(x, y):
    """P(a value of x is lower than one of y), ties counting half: x beats y when this is high."""
    wins = sum((a < b) + 0.5 * (a == b) for a in x for b in y)
    return wins / (len(x) * len(y))


def choose_distance(source_runs, out_root):
    """The distance the second stage uses, decided once from the first stage's SOM arms.

    Rule (fixed before any run): the distance with the lowest median final best validation MSE
    wins, but it replaces the default (scaled) only if its A12 against scaled is at least 0.64
    (a medium effect). Otherwise scaled stays. A distance with fewer than 5 finished runs takes no
    part; if scaled is one of those, scaled is used for this execution only and nothing is
    written. A choice made by the rule goes to OUT_ROOT/distance_choice.txt with its numbers, and a
    restart reads that file instead of deciding again.
    """
    path = os.path.join(out_root, "distance_choice.txt")
    if os.path.isfile(path):
        with open(path) as f:
            return f.readline().strip().partition("=")[2]
    mse = {}
    for run in source_runs:
        d = run.config.factors["distance"]
        value = final_best_mse(run.folder(out_root))
        if value is not None:
            mse.setdefault(d, []).append(value)
    finished = {d: len(v) for d, v in mse.items()}
    mse = {d: v for d, v in mse.items() if len(v) >= MIN_FINISHED}
    if DEFAULT_DISTANCE not in mse or len(mse) < 2:
        log(f"distance choice: too few finished runs (need {MIN_FINISHED} per distance: {finished}), "
            f"using {DEFAULT_DISTANCE} for this execution only (nothing written; a later restart decides)")
        return DEFAULT_DISTANCE
    else:
        best = min(mse, key=lambda d: statistics.median(mse[d]))
        effect = a12_lower(mse[best], mse[DEFAULT_DISTANCE])
        choice = best if best == DEFAULT_DISTANCE or effect >= A12_MEDIUM else DEFAULT_DISTANCE
        lines = [f"{d:10} n={len(v):2} median={statistics.median(v):.6g} "
                 f"A12_vs_{DEFAULT_DISTANCE}={a12_lower(v, mse[DEFAULT_DISTANCE]):.2f}"
                 for d, v in sorted(mse.items())]
        lines.append(f"lowest median: {best}; A12 against {DEFAULT_DISTANCE} = {effect:.2f} "
                     f"(needs >= {A12_MEDIUM} to replace {DEFAULT_DISTANCE})")
    with open(path, "w") as f:
        f.write(f"distance={choice}\n" + "".join(line + "\n" for line in lines)
                + f"decided {datetime.datetime.now():%Y-%m-%d %H:%M:%S} from final Best Val. MSE "
                  "(last fitness_log.csv row)\n")
    for line in lines:
        log(f"distance choice: {line}")
    log(f"distance choice: {choice} (written to {path})")
    return choice


def check_nesting():
    for smaller, larger in zip(TIER_ORDER, TIER_ORDER[1:]):
        missing = {c.name for c in tier_configs(smaller)} - {c.name for c in tier_configs(larger)}
        if missing:
            sys.exit(f"tier {larger} lacks {sorted(missing)} from {smaller}")


# --------------------------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------------------------

@dataclass
class Run:
    dataset: str
    config: Config
    rep: int
    budget: int

    @property
    def max_genomes(self):
        return self.budget + self.config.budget_extra

    def folder(self, out_root):
        return os.path.join(out_root, run_folder(self.dataset, self.config, self.rep, self.max_genomes))

    def command(self, args, out):
        flags = list(self.config.flags)
        if self.config.per_rep_flags:
            flags += self.config.per_rep_flags(self.rep)
        flags += ["--seed", str(self.rep)]  # EXAMM's evolution stream; otherwise clock-seeded
        return ([args.examm, "--number_threads", str(args.threads)] + DATASETS[self.dataset].flags() + flags
                + ["--max_genomes", str(self.max_genomes), "--bp_iterations", str(args.epochs)]
                + COMMON_FLAGS + ["--output_directory", out] + LOG_FLAGS)


def log(msg):
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}", file=sys.stderr, flush=True)


def returned_genomes(folder):
    """Genomes a finished run returned (first column of the last overhead_summary.csv row)."""
    try:
        with open(os.path.join(folder, "overhead_summary.csv")) as f:
            return int(f.read().strip().splitlines()[-1].split(",")[0])
    except (OSError, ValueError, IndexError):
        return None


def reuse_source(run, args):
    """A baseline folder that can stand in for this run: same dataset and rep, returned within 10."""
    if not args.reuse_from or not run.config.baseline:
        return None, None
    src = os.path.join(args.reuse_from, baseline_folder(run.dataset, run.config.baseline, run.rep))
    returned = returned_genomes(src)
    if returned is not None and abs(returned - run.budget) <= 10:
        return src, returned
    return None, None


def write_index(runs, out_root):
    """Write the runs' factors to index.csv, keeping the rows of other batches in the same folder."""
    keys = ["family", "K", "capacity", "N", "grid", "distance", "variant"]
    header = ["folder", "dataset", "config", "rep", "budget", "max_genomes"] + keys
    path = os.path.join(out_root, "index.csv")
    ours = {os.path.basename(r.folder(out_root)) for r in runs}
    kept = []
    if os.path.isfile(path):
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        if rows and rows[0] == header:
            kept = [row for row in rows[1:] if row and row[0] not in ours]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(kept)
        for r in runs:
            w.writerow([os.path.basename(r.folder(out_root)), r.dataset, r.config.name, r.rep, r.budget,
                        r.max_genomes] + [r.config.factors.get(k, "") for k in keys])


def write_manifest(args, configs, out_root):
    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO).stdout.strip()
        except OSError:
            return "?"
    modified = " (tracked files modified)" if sh("git", "status", "--porcelain", "--untracked-files=no") else ""
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(args.examm)) if os.path.exists(args.examm) else "?"
    with open(os.path.join(out_root, "manifest.txt"), "a") as f:
        f.write(f"tier={args.tier} reps={args.reps} datasets={args.datasets} budgets={args.budgets} "
                f"epochs={args.epochs} threads={args.threads} slots={args.slots} configs={len(configs)}\n"
                f"command: {' '.join(sys.argv)}\n"
                f"exact commit: {sh('git', 'rev-parse', '--short', 'HEAD')}{modified}\n"
                f"examm: {args.examm} ({mtime})\nreuse_from: {args.reuse_from or 'none'}\n"
                f"started: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")


def print_list(tier, configs, args, staged=()):
    print(f"# {tier}: {len(configs) + len(staged)} configs x {args.reps} reps x {args.datasets}"
          f" = {(len(configs) + len(staged)) * args.reps * len(args.datasets)} runs")
    print(f"{'config':40} {'family':6} {'K':>3} {'cap':>5} {'N':>3} {'+budget':>7}  variant")
    for c in list(configs) + list(staged):
        f = c.factors
        print(f"{c.name:40} {f['family']:6} {f['K']:>3} {f['capacity']:>5} {f['N']:>3} {c.budget_extra:>7}  "
              f"{f.get('distance', '')} {f.get('variant', '')}".rstrip())
    if staged:
        print(f"# stage 2: the last {len(staged)} configs run at the distance chosen among the stage-1 "
              f"SOM arms on the {'x'.join(map(str, TIERS[tier]['distance_from']))} grid "
              f"(shown here as {staged[0].factors['distance']})")


def take_lock(out_root):
    """Refuse to start if another runner works in out_root (it would delete runs in progress)."""
    path = os.path.join(out_root, "runner.pid")
    try:
        with open(path) as f:
            other = int(f.read().strip())
    except (OSError, ValueError):
        other = None  # no lock
    if other and other != os.getpid():
        try:
            os.kill(other, 0)
            alive = True
        except ProcessLookupError:
            alive = False  # its runner is gone
        except PermissionError:
            alive = True
        if alive:
            sys.exit(f"another process (pid {other}) holds {path}: a runner is working in this folder. "
                     f"Stop it first, or remove the file if that pid is not a runner")
    with open(path, "w") as f:
        f.write(f"{os.getpid()}\n")


def examm_running():
    """PIDs of examm_mt processes already running on this machine (any batch)."""
    found = subprocess.run(["pgrep", "-x", "examm_mt"], capture_output=True, text=True).stdout.split()
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tier", choices=TIER_ORDER + list(STANDALONE_TIERS))
    p.add_argument("out_root", nargs="?", help="results folder (one sub-folder per run)")
    p.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), help="default: the tier's")
    p.add_argument("--reps", type=int, help="replicates per config and dataset (default: the tier's)")
    p.add_argument("--genomes", type=int, default=2000, help="returned-genome budget per run (default 2000)")
    p.add_argument("--genomes-for", nargs="+", default=[], metavar="DATASET=N",
                   help="per-dataset budget, e.g. coal=5000")
    p.add_argument("--epochs", type=int, default=5, help="backprop epochs per genome (default 5)")
    p.add_argument("--threads", type=int, default=4, help="worker threads per run (default 4)")
    p.add_argument("--slots", type=int, default=2, help="runs at the same time (threads x slots <= cores)")
    p.add_argument("--examm", default=os.path.join(REPO, "build", "multithreaded", "examm_mt"))
    p.add_argument("--borrow", choices=["on", "off"],
                   help="pass --som_borrow on|off to every SOM arm (named ..._borrow_on / _borrow_off). "
                        "Required to run the SOM arms of a standalone tier; without it they are left out")
    p.add_argument("--distance", choices=DISTANCES,
                   help="stage-2 distance; overrides the choice made from stage 1 (distance_choice.txt)")
    p.add_argument("--wait-for-idle", action="store_true",
                   help="before starting, wait until no other examm_mt process runs on this machine")
    p.add_argument("--reuse-from", help="a run_baselines.sh folder whose ss / islands runs stand in "
                                        "for isl_1x45 / isl_9x5 (same dataset and rep, returned within 10)")
    p.add_argument("--only", help="regex on config names: run only the matching configs")
    p.add_argument("--dry-run", action="store_true", help="print the commands (stdout) and run nothing")
    p.add_argument("--list", action="store_true", help="print the tier's configs and factors and exit")
    args = p.parse_args()

    check_nesting()
    args.reps = args.reps or TIERS[args.tier]["reps"]
    args.datasets = args.datasets or TIERS[args.tier]["datasets"]
    args.budgets = {d: args.genomes for d in args.datasets}
    for item in args.genomes_for:
        d, _, n = item.partition("=")
        if d not in DATASETS or not n.isdigit():
            p.error(f"--genomes-for expects DATASET=N, got {item}")
        args.budgets[d] = int(n)

    standalone = args.tier in STANDALONE_TIERS
    configs = tier_configs(args.tier, args.borrow)
    staged_distance = args.distance or DEFAULT_DISTANCE  # placeholder until stage 1 decides
    staged = staged_configs(args.tier, staged_distance, args.borrow)
    if standalone and not args.borrow and not args.list:
        dropped = [c.name for c in configs + staged if c.factors["family"] == "som"]
        if dropped:
            log(f"no --borrow given: leaving out the SOM arms {dropped}")
        configs = [c for c in configs if c.factors["family"] != "som"]
        staged = []
    if args.only:
        configs = [c for c in configs if re.search(args.only, c.name)]
        staged = [c for c in staged if re.search(args.only, c.name)]
        if not configs and not staged:
            p.error(f"no configs match --only {args.only}")
    if args.list:
        print_list(args.tier, configs, args, staged)
        return
    if not args.out_root:
        p.error("OUT_ROOT is required (unless --list)")
    out_root = os.path.abspath(os.path.expanduser(args.out_root))

    def make_runs(cfgs):
        return [Run(d, c, rep, args.budgets[d]) for rep in range(1, args.reps + 1) for d in args.datasets
                for c in cfgs]
    runs = make_runs(configs)
    grid_from = TIERS[args.tier].get("distance_from")
    source_runs = [r for r in runs if r.config.factors["family"] == "som"
                   and r.config.factors["grid"] == f"{grid_from[0]}x{grid_from[1]}"] if grid_from else []
    source_names = {r.config.name for r in source_runs}

    if not args.dry_run:
        if not os.access(args.examm, os.X_OK):
            sys.exit(f"no examm_mt at {args.examm} (build first)")
        os.makedirs(out_root, exist_ok=True)
        take_lock(out_root)
        write_manifest(args, configs + staged, out_root)
        write_index(runs, out_root)
        log(f"{args.tier}: {len(configs)} configs (+{len(staged)} in stage 2) x {args.reps} reps x "
            f"{args.datasets}, {args.threads} threads x {args.slots} slots")
        if args.wait_for_idle:
            # Two idle checks 60 s apart, so the gap between two runs of another batch is not taken
            # for the end of that batch.
            waited, idle = 0, 0
            while idle < 2:
                pids = examm_running()
                idle = 0 if pids else idle + 1
                if pids and waited % 600 == 0:
                    log(f"waiting: examm_mt already running (pids {' '.join(pids)})")
                if idle < 2:
                    time.sleep(60 if not pids else 30)
                    waited += 60 if not pids else 30
            log(f"machine idle (waited {waited // 60} min); starting")

    running = []  # (process, run, folder, start time, stdout file)

    def stop(signum, frame):
        for proc, *_ in running:
            proc.terminate()
        log(f"stopped by signal {signum}; unfinished runs are re-run on restart")
        sys.exit(1)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def reap(until):
        """Collect finished runs until `until()` is true."""
        while True:
            for item in list(running):
                proc, run, folder, started, out_file = item
                if proc.poll() is None:
                    continue
                out_file.close()
                running.remove(item)
                tag = f"{run.dataset} {run.config.name} r{run.rep}"
                if proc.returncode == 0:
                    log(f"done  {tag} ({int(time.time() - started)} s)")
                else:
                    log(f"FAIL  {tag} (see {folder}/stdout.txt)")
            if until():
                return
            time.sleep(5)

    def execute(queue):
        for run in queue:
            folder = run.folder(out_root)
            tag = f"{run.dataset} {run.config.name} r{run.rep}"
            if os.path.isfile(os.path.join(folder, "overhead_summary.csv")):
                log(f"skip  {tag} (done)")
                continue
            src, returned = reuse_source(run, args)
            if src:
                if not args.dry_run:
                    if os.path.islink(folder) or os.path.exists(folder):
                        subprocess.run(["rm", "-rf", folder], check=True)
                    os.symlink(src, folder)
                log(f"reuse {tag} <- {src} ({returned} returned)")
                continue
            cmd = run.command(args, folder)
            if args.dry_run:
                print(" ".join(cmd))
                continue
            reap(lambda: len(running) < args.slots)
            subprocess.run(["rm", "-rf", folder], check=True)
            os.makedirs(folder)
            with open(os.path.join(folder, "command.txt"), "w") as f:
                f.write(" ".join(cmd) + "\n")
            log(f"start {tag}")
            out_file = open(os.path.join(folder, "stdout.txt"), "w")
            running.append((subprocess.Popen(cmd, stdout=out_file, stderr=subprocess.STDOUT), run, folder,
                            time.time(), out_file))

    execute(runs)

    if staged:
        if args.dry_run:
            if not args.distance:
                log(f"stage 2 is shown at {staged_distance}; the real batch decides after the "
                    f"{len(source_runs)} stage-1 SOM runs on {'x'.join(map(str, grid_from))} finish")
            distance = staged_distance
        else:
            log(f"stage 1 queued; waiting for its {len(source_names)} SOM configs on "
                f"{'x'.join(map(str, grid_from))} to finish before choosing the distance")
            reap(lambda: not any(r.config.name in source_names for _, r, *_ in running))
            distance = args.distance or choose_distance(source_runs, out_root)
        stage2 = make_runs(staged_configs(args.tier, distance, args.borrow))
        if args.only:
            stage2 = [r for r in stage2 if re.search(args.only, r.config.name)]
        if not args.dry_run:
            write_index(runs + stage2, out_root)
        execute(stage2)

    reap(lambda: not running)
    if not args.dry_run:
        log("all runs finished")


if __name__ == "__main__":
    main()
