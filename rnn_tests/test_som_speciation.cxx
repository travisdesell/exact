#include <algorithm>
#include <cmath>
#include <string>
using std::string;
#include <vector>
using std::vector;

#include <functional>
using std::function;

#include <random>
using std::minstd_rand0;
using std::uniform_real_distribution;

#include "common/arguments.hxx"
#include "common/log.hxx"
#include "examm/examm.hxx"
#include "examm/island_speciation_strategy.hxx"
#include "examm/som_speciation_strategy.hxx"
#include "rnn/generate_nn.hxx"
#include "rnn/genome_property.hxx"
#include "rnn/rnn_genome.hxx"
#include "weights/weight_rules.hxx"

#include <fstream>
#include <sstream>

static int32_t g_pass = 0;
static int32_t g_fail = 0;

// Sets fitness without training (friend of RNN_Genome), so units fill and evict in tests. The
// current weights become the "best" ones, as after training (Island loads them for a new best).
struct SomGenomeTestAccess {
    static void set_fitness(RNN_Genome* g, double fitness) {
        g->best_validation_mse = fitness;
        g->best_validation_mae = fitness;
        vector<double> weights;
        g->get_weights(weights);
        g->set_best_parameters(weights);
    }
};

static vector<vector<string>> read_csv(const string& path) {
    vector<vector<string>> rows;
    std::ifstream in(path);
    string line;
    while (std::getline(in, line)) {
        vector<string> row;
        std::stringstream ss(line);
        string cell;
        while (std::getline(ss, cell, ',')) {
            row.push_back(cell);
        }
        if (!line.empty() && line.back() == ',') {
            row.push_back("");
        }
        rows.push_back(row);
    }
    return rows;
}

static void check(bool condition, const string& label) {
    if (condition) {
        Log::info("PASS: %s\n", label.c_str());
        g_pass++;
    } else {
        Log::error("FAIL: %s\n", label.c_str());
        g_fail++;
    }
}

static bool same_units(const vector<SomUnit>& a, const vector<SomUnit>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].node_vector != b[i].node_vector || a[i].edge_vector != b[i].edge_vector) {
            return false;
        }
    }
    return true;
}

static SomSpeciationStrategy* make_initialized_strategy(RNN_Genome* seed, double noise, uint32_t som_seed) {
    vector<string> types = {"simple"};
    SomSpeciationStrategy* s = new SomSpeciationStrategy(
        3, 3, 2, 0.7, 0.2, 0.1, seed, 1, /*alpha*/ 0.1, /*sigma*/ 1.0, 0.0, 0.0, 50, types
    );
    s->set_prototype_initialization(noise, som_seed);
    function<void(int32_t, RNN_Genome*)> no_mutate = [](int32_t, RNN_Genome*) {};
    s->initialize_population(no_mutate);
    return s;
}

// G6: prototypes start at the seed encoding plus noise from a SOM-only stream.
static void test_prototype_initialization(RNN_Genome* seed) {
    Log::info("\n========== G6: prototype initialisation ==========\n");
    SomSpeciationStrategy* exact_seed = make_initialized_strategy(seed, 0.0, 7);
    SomSpeciationStrategy* a = make_initialized_strategy(seed, 0.1, 7);
    SomSpeciationStrategy* b = make_initialized_strategy(seed, 0.1, 7);
    SomSpeciationStrategy* c = make_initialized_strategy(seed, 0.1, 8);

    const vector<SomUnit>& base = exact_seed->get_units();
    const vector<SomUnit>& ua = a->get_units();
    check(!base[0].node_vector.empty() && !base[0].edge_vector.empty(), "prototypes are sized to the seed catalogue");

    bool zero_noise_all_seed = true;
    for (const SomUnit& u : base) {
        if (u.node_vector != base[0].node_vector || u.edge_vector != base[0].edge_vector) {
            zero_noise_all_seed = false;
        }
    }
    bool seed_not_zero = false;
    for (double w : base[0].edge_vector) {
        if (w != 0.0) {
            seed_not_zero = true;
        }
    }
    check(zero_noise_all_seed && seed_not_zero, "with noise 0 every prototype equals the (non-zero) seed encoding");

    bool distinct = true;
    for (size_t i = 0; i < ua.size(); i++) {
        for (size_t j = i + 1; j < ua.size(); j++) {
            if (ua[i].node_vector == ua[j].node_vector && ua[i].edge_vector == ua[j].edge_vector) {
                distinct = false;
            }
        }
    }
    check(distinct, "noisy prototypes are pairwise distinct, so BMU search has no ties");

    double max_dev = 0.0;
    for (size_t u = 0; u < ua.size(); u++) {
        for (size_t w = 0; w < ua[u].node_vector.size(); w++) {
            max_dev = std::max(max_dev, std::fabs(ua[u].node_vector[w] - base[0].node_vector[w]));
        }
        for (size_t w = 0; w < ua[u].edge_vector.size(); w++) {
            max_dev = std::max(max_dev, std::fabs(ua[u].edge_vector[w] - base[0].edge_vector[w]));
        }
    }
    Log::info("max |prototype - seed encoding| = %f\n", max_dev);
    check(max_dev > 0.0 && max_dev <= 0.1, "every prototype entry is within +-0.1 of the seed encoding");

    check(same_units(b->get_units(), ua), "same som_seed gives identical prototypes");
    check(!same_units(c->get_units(), ua), "a different som_seed gives different prototypes");

    delete exact_seed;
    delete a;
    delete b;
    delete c;
}

// G4 and G5: fill from the seed without inserting anything, then breed only from occupied units.
static void test_fill_and_round_robin(RNN_Genome* seed) {
    Log::info("\n========== G4/G5: fill phase and round robin over occupied units ==========\n");
    vector<string> types = {"simple"};
    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);

    // 3x3 units, niche size 2: the fill phase is 18 genomes.
    SomSpeciationStrategy* s = new SomSpeciationStrategy(3, 3, 2, 0.7, 0.2, 0.1, seed, 1, 0.1, 1.0, 0.0, 0.0, 50, types);
    EXAMM* examm = new EXAMM(
        2, 9, 1000, 0, s, weight_rules, genome_property, "", "all_best_genomes", false, false, 0, 0, 0, 0, 0.0, 0, 1, "fixed in test"
    );
    examm->set_possible_node_types(types);

    minstd_rand0 generator(123);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    function<void(int32_t, RNN_Genome*)> mutate_fn = [examm](int32_t n, RNN_Genome* g) { examm->mutate(n, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_fn = [examm](RNN_Genome* x, RNN_Genome* y) {
        return examm->crossover(x, y);
    };

    auto living = [s]() {
        int32_t n = 0;
        for (int32_t u = 0; u < s->get_number_units(); u++) {
            n += s->get_unit_size(u);
        }
        return n;
    };

    vector<RNN_Genome*> fill;
    bool all_fill_group = true;
    for (int32_t i = 0; i < 18; i++) {
        RNN_Genome* g = s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
        if (g->get_group_id() != -1) {
            all_fill_group = false;
        }
        fill.push_back(g);
    }
    check(all_fill_group, "fill-phase children carry group id -1");
    check(s->get_evaluated_genomes() == 0, "G5: generating 18 children inserts nothing (evaluated_genomes stays 0)");
    check(living() == 0, "G5: no unevaluated copy enters any unit");

    RNN_Genome* extra = s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
    check(extra->get_group_id() == -1, "with nothing evaluated yet, generation keeps filling from the seed");
    delete extra;

    // "Evaluate" three fill children: insert them as the master would.
    s->insert_genome(fill[0]);
    s->insert_genome(fill[7]);
    s->insert_genome(fill[13]);
    check(s->get_evaluated_genomes() == 3, "evaluated_genomes counts only the three real inserts");

    vector<int32_t> occupied;
    for (int32_t u = 0; u < s->get_number_units(); u++) {
        if (s->get_unit_size(u) > 0) {
            occupied.push_back(u);
        }
    }
    Log::info("occupied units after 3 inserts: %d\n", (int32_t) occupied.size());
    check(!occupied.empty(), "inserted genomes landed in at least one unit");

    bool only_occupied = true;
    vector<int32_t> seen(s->get_number_units(), 0);
    int32_t living_before = living();
    for (int32_t i = 0; i < 3 * s->get_number_units(); i++) {
        RNN_Genome* g = s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
        int32_t unit = g->get_group_id();
        if (unit < 0 || s->get_unit_size(unit) == 0) {
            only_occupied = false;
        } else {
            seen[unit]++;
        }
        delete g;
    }
    check(only_occupied, "G4: after the fill phase every child is bred for an occupied unit");
    bool all_visited = true;
    for (int32_t u : occupied) {
        if (seen[u] == 0) {
            all_visited = false;
        }
    }
    check(all_visited, "G4: round robin visits every occupied unit");
    check(living() == living_before && s->get_evaluated_genomes() == 3, "G5: generating after the fill phase inserts nothing");

    for (RNN_Genome* g : fill) {
        delete g;
    }
    delete examm;
}

// G7 and G2: torus distances and the widening mating pool, without genomes.
static void test_lattice_and_mating_pool() {
    Log::info("\n========== G7/G2: torus distances and mating pool ==========\n");
    typedef SomSpeciationStrategy S;
    check(S::lattice_manhattan(0, 2, 3, 3, true) == 1, "3x3 torus: (0,0)-(0,2) Manhattan is 1 (wraps)");
    check(S::lattice_manhattan(0, 2, 3, 3, false) == 2, "3x3 bounded: (0,0)-(0,2) Manhattan is 2");
    check(S::lattice_manhattan(0, 8, 3, 3, true) == 2, "3x3 torus: (0,0)-(2,2) Manhattan is 2");
    check(S::lattice_manhattan(0, 8, 3, 3, false) == 4, "3x3 bounded: (0,0)-(2,2) Manhattan is 4");
    check(std::fabs(S::lattice_euclidean(0, 8, 3, 3, true) - std::sqrt(2.0)) < 1e-12, "3x3 torus: (0,0)-(2,2) Euclidean is sqrt(2)");

    vector<int32_t> sizes(16, 0);  // 4x4
    int32_t used = 0;
    sizes[1] = 2;
    sizes[10] = 1;
    vector<int32_t> pool = S::mating_pool_units(0, 1, sizes, 4, 4, true, &used);
    check(pool == vector<int32_t>({1}) && used == 1, "radius 1 finds the occupied neighbour only");

    sizes[1] = 0;
    pool = S::mating_pool_units(0, 1, sizes, 4, 4, true, &used);
    check(pool == vector<int32_t>({10}) && used == 4, "empty neighbourhood widens r until a unit is occupied (r = 4)");

    sizes.assign(16, 0);
    sizes[3] = 1;
    pool = S::mating_pool_units(0, 1, sizes, 4, 4, true, &used);
    check(pool == vector<int32_t>({3}) && used == 1, "torus: unit (0,3) is a radius-1 neighbour of (0,0)");
    pool = S::mating_pool_units(0, 1, sizes, 4, 4, false, &used);
    check(pool == vector<int32_t>({3}) && used == 3, "bounded grid: the same unit needs r = 3");

    sizes.assign(16, 0);
    sizes[0] = 5;
    pool = S::mating_pool_units(0, 1, sizes, 4, 4, true, &used);
    check(pool.empty() && used == -1, "the target unit itself is never in its own pool");

    sizes.assign(16, 0);
    sizes[1] = 1;
    sizes[5] = 1;
    sizes[10] = 1;
    pool = S::mating_pool_units(0, 2, sizes, 4, 4, true, &used);
    check(pool == vector<int32_t>({1, 5}) && used == 2, "radius 2 takes every occupied unit within 2, no further");
}

// T3: the topology pool on the default lattice equals the pre-T3 radius loop (mating_pool_units),
// pool and widening, over random occupancy, every target, r = 1..diameter, torus and bounded.
static void test_topology_pool_matches_radius_loop() {
    Log::info("\n========== T3: topology pool == pre-T3 mating pool on the default lattice ==========\n");
    typedef SomSpeciationStrategy S;
    const int32_t shapes[][2] = {{1, 2}, {2, 1}, {2, 2}, {3, 3}, {4, 4}, {3, 5}, {5, 3}, {4, 2}, {1, 5}, {5, 9}};
    minstd_rand0 mask_generator(2026);
    int64_t compared = 0, mismatched = 0, widened_cases = 0, empty_cases = 0;
    int64_t beyond_diameter = 0, beyond_mismatched = 0;
    for (const auto& shape : shapes) {
        int32_t w = shape[0], h = shape[1], k = w * h;
        for (int32_t wrap = 0; wrap <= 1; wrap++) {
            int32_t diameter = wrap ? (h / 2 + w / 2) : (h - 1 + w - 1);
            for (int32_t r = 1; r <= diameter + 2; r++) {
                vector<string> spec = {"lattice", std::to_string(w), std::to_string(h), std::to_string(r),
                                       wrap ? "wrap" : "bounded"};
                NicheTopology topology = NicheTopology::build_or_throw(spec, k);
                for (int32_t trial = 0; trial < 40; trial++) {
                    // Occupancy from very sparse to full.
                    double density = (trial % 8 + 1) / 8.0;
                    vector<int32_t> sizes(k, 0);
                    for (int32_t u = 0; u < k; u++) {
                        sizes[u] = (mask_generator() % 1000) < density * 1000 ? 1 + (int32_t) (mask_generator() % 3) : 0;
                    }
                    for (int32_t target = 0; target < k; target++) {
                        bool widened = false;
                        vector<int32_t> pool = S::topology_pool_units(topology, target, sizes, true, &widened, NULL);
                        if (r > diameter) {
                            // Deliberate change: every occupied other unit, where the loop gave none.
                            vector<int32_t> all;
                            for (int32_t u = 0; u < k; u++) {
                                if (u != target && sizes[u] > 0) {
                                    all.push_back(u);
                                }
                            }
                            beyond_diameter++;
                            beyond_mismatched += (pool != all || widened) ? 1 : 0;
                            continue;
                        }
                        int32_t used = 0;
                        vector<int32_t> old_pool = S::mating_pool_units(target, r, sizes, w, h, wrap == 1, &used);
                        compared++;
                        bool same = pool == old_pool && widened == (used > r);
                        if (!same) {
                            mismatched++;
                            if (mismatched <= 3) {
                                Log::error(
                                    "mismatch: %dx%d %s r=%d target %d: new %zu units (widened %d), old %zu (used r %d)\n",
                                    w, h, wrap ? "wrap" : "bounded", r, target, pool.size(), widened ? 1 : 0,
                                    old_pool.size(), used
                                );
                            }
                        }
                        widened_cases += widened ? 1 : 0;
                        empty_cases += pool.empty() ? 1 : 0;
                    }
                }
            }
        }
    }
    Log::info(
        "compared %ld pools (%ld widened, %ld empty), %ld mismatched; %ld pools with r > diameter\n", (long) compared,
        (long) widened_cases, (long) empty_cases, (long) mismatched, (long) beyond_diameter
    );
    check(compared > 0 && widened_cases > 0 && empty_cases > 0, "precondition: oracle covers widened and empty pools");
    check(mismatched == 0, "T3: lattice topology pool and widening equal mating_pool_units for r <= diameter");
    check(beyond_mismatched == 0, "T3: r > diameter gives every other occupied unit, without widening");
}

// T3: neighbours, widening by hops, hop distances, and the none / torus topologies on 3x3.
static void test_topology_pool_specs() {
    Log::info("\n========== T3: mating pools on other topologies ==========\n");
    typedef SomSpeciationStrategy S;
    NicheTopology ring = NicheTopology::build_or_throw({"ring"}, 9);
    NicheTopology none = NicheTopology::build_or_throw({"none"}, 9);
    NicheTopology full = NicheTopology::build_or_throw({"fully_connected"}, 9);
    NicheTopology star = NicheTopology::build_or_throw({"star"}, 9);
    vector<int32_t> sizes(9, 0);
    bool widened = true;
    vector<int32_t> hops;

    sizes[1] = 2;
    sizes[4] = 1;
    sizes[8] = 1;
    vector<int32_t> pool = S::topology_pool_units(ring, 0, sizes, true, &widened, &hops);
    check(pool == vector<int32_t>({1, 8}) && !widened, "ring: pool is the occupied ring neighbours 1 and 8");
    check(hops.size() == 9 && hops[0] == 0 && hops[1] == 1 && hops[4] == 4 && hops[5] == 4, "ring: hop distances from 0");

    sizes.assign(9, 0);
    sizes[3] = 1;
    sizes[7] = 1;
    pool = S::topology_pool_units(ring, 0, sizes, false, &widened, NULL);
    check(pool.empty() && !widened, "ring without widening: no occupied neighbour, empty pool");
    pool = S::topology_pool_units(ring, 0, sizes, true, &widened, NULL);
    check(pool == vector<int32_t>({7}) && widened, "ring with widening: hop 2 reaches unit 7 before unit 3 (hop 3)");

    pool = S::topology_pool_units(none, 0, sizes, true, &widened, &hops);
    check(pool.empty() && !widened, "none: no partner even with widening");
    check(hops[3] == -1 && hops[0] == 0, "none: every other unit is unreachable");

    pool = S::topology_pool_units(full, 0, sizes, false, &widened, NULL);
    check(pool == vector<int32_t>({3, 7}) && !widened, "fully_connected: every occupied unit");

    // star: a leaf reaches the other leaves in 2 hops through the hub.
    sizes.assign(9, 0);
    sizes[5] = 1;
    pool = S::topology_pool_units(star, 2, sizes, true, &widened, &hops);
    check(pool == vector<int32_t>({5}) && widened && hops[5] == 2, "star: leaf to leaf widens to 2 hops via the hub");

    // torus 3 3 is lattice 3 3 1 wrap (x rows of y columns vs width first; square here).
    NicheTopology torus = NicheTopology::build_or_throw({"torus", "3", "3"}, 9);
    NicheTopology lattice = NicheTopology::build_or_throw({"lattice", "3", "3", "1", "wrap"}, 9);
    minstd_rand0 mask_generator(7);
    bool same = true;
    for (int32_t trial = 0; trial < 200; trial++) {
        for (int32_t u = 0; u < 9; u++) {
            sizes[u] = (int32_t) (mask_generator() % 3 == 0);
        }
        for (int32_t t = 0; t < 9; t++) {
            bool wa = false, wb = false;
            same = same && S::topology_pool_units(torus, t, sizes, true, &wa, NULL) ==
                               S::topology_pool_units(lattice, t, sizes, true, &wb, NULL) &&
                   wa == wb;
        }
    }
    check(same, "torus 3 3 gives the same pools as lattice 3 3 1 wrap, widening included");

    check(
        S::topology_fallback_name(SOM_FALLBACK_WIDEN) == string("widen") &&
            S::topology_fallback_name(SOM_FALLBACK_INTRA) == string("intra") &&
            S::topology_fallback_name(SOM_FALLBACK_MUTATION) == string("mutation"),
        "fallback names"
    );
    SomTopologyFallback parsed = SOM_FALLBACK_WIDEN;
    check(S::parse_topology_fallback("intra", parsed) && parsed == SOM_FALLBACK_INTRA, "parse --topology_fallback intra");
    check(!S::parse_topology_fallback("widened", parsed), "parse rejects an unknown fallback");
}

// T3: a run on a topology with a fallback. Same set-up as test_parent_selection (2x2, units not full).
static void test_topology_fallback_run(
    RNN_Genome* seed, const vector<string>& spec, SomTopologyFallback fallback, const string& label
) {
    Log::info("\n========== T3: topology %s, fallback %s ==========\n", label.c_str(),
              SomSpeciationStrategy::topology_fallback_name(fallback));
    vector<string> types = {"simple"};
    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);

    const int32_t niche_size = 20;
    SomSpeciationStrategy* s =
        new SomSpeciationStrategy(2, 2, niche_size, 0.5, 0.25, 0.25, seed, 1, 0.1, 1.0, 0.0, 0.0, 50, types);
    s->set_mating_topology(spec);
    s->set_parent_selection(1, SOM_PARTNER_RANDOM, true);  // must not replace the explicit topology
    s->set_topology_fallback(fallback);
    check(s->get_mating_topology().name() == NicheTopology::build_or_throw(spec, 4).name(),
          label + ": set_parent_selection keeps the explicit topology");
    EXAMM* examm = new EXAMM(
        niche_size, 4, 1000, 0, s, weight_rules, genome_property, "", "all_best_genomes", false, false, 0, 0, 0, 0,
        0.0, 0, 1, "fixed in test"
    );
    examm->set_possible_node_types(types);

    minstd_rand0 generator(321);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    function<void(int32_t, RNN_Genome*)> mutate_fn = [examm](int32_t n, RNN_Genome* g) { examm->mutate(n, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_fn = [examm](RNN_Genome* x, RNN_Genome* y) {
        return examm->crossover(x, y);
    };
    vector<RNN_Genome*> fill;
    for (int32_t i = 0; i < 4 * niche_size; i++) {
        fill.push_back(s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn));
    }
    auto count_occupied = [s]() {
        int32_t n = 0;
        for (int32_t u = 0; u < s->get_number_units(); u++) {
            n += s->get_unit_size(u) > 0 ? 1 : 0;
        }
        return n;
    };
    int32_t inserted = 0;
    while (inserted < (int32_t) fill.size() && (inserted < 8 || count_occupied() < 2) && inserted < niche_size) {
        RNN_Genome* g = fill[inserted];
        vector<double> weights(g->get_number_weights(), inserted % 2 == 0 ? 3.0 : -3.0);
        g->set_weights(weights);
        s->insert_genome(g);
        inserted++;
    }
    check(count_occupied() >= 2, label + ": precondition: at least two units are occupied");

    const int32_t children = 100;
    for (int32_t i = 0; i < children; i++) {
        delete s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
    }
    int32_t m = s->get_count_mutation(), ia = s->get_count_intra_crossover(), ie = s->get_count_inter_crossover();
    int32_t np = s->get_count_no_partner(), wd = s->get_count_pool_widened(), fi = s->get_count_fallback_intra();
    Log::info(
        "%s: mutation %d, intra %d (fallback %d), inter %d, no-partner mutations %d, widened pools %d\n",
        label.c_str(), m, ia, fi, ie, np, wd
    );
    check(m + ia + ie == children, label + ": operator counts add up");
    bool no_edges = spec[0] == "none";
    if (fallback != SOM_FALLBACK_WIDEN) {
        check(wd == 0, label + ": count_pool_widened is 0 without the widen fallback");
    }
    if (fallback != SOM_FALLBACK_INTRA) {
        check(fi == 0, label + ": no intra fallbacks without the intra fallback");
    }
    if (no_edges) {
        check(ie == 0, label + ": no inter-unit crossover on the empty topology");
        check(wd == 0, label + ": nothing to widen into on the empty topology");
        if (fallback == SOM_FALLBACK_INTRA) {
            check(fi > 0, label + ": inter draws fall back to intra-unit crossover");
        } else {
            check(np > 0, label + ": inter draws fall back to mutation");
        }
    } else {
        check(ie > 0, label + ": inter-unit crossover finds partners");
    }
    for (RNN_Genome* g : fill) {
        delete g;
    }
    delete examm;
}

// T3: --som_mating_radius above the diameter keeps the pre-T3 empty pool for the implicit default
// (2x2 torus, diameter 2, radius 5); the explicit lattice with the same radius pools every unit.
static void test_radius_beyond_diameter(RNN_Genome* seed, bool explicit_lattice) {
    string label = explicit_lattice ? "explicit lattice 2 2 5 wrap" : "implicit default, radius 5";
    Log::info("\n========== T3: radius above the diameter, %s ==========\n", label.c_str());
    vector<string> types = {"simple"};
    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);
    const int32_t niche_size = 20;
    SomSpeciationStrategy* s =
        new SomSpeciationStrategy(2, 2, niche_size, 0.5, 0.25, 0.25, seed, 1, 0.1, 1.0, 0.0, 0.0, 50, types);
    s->set_parent_selection(5, SOM_PARTNER_RANDOM, true);
    if (explicit_lattice) {
        s->set_mating_topology({"lattice", "2", "2", "5", "wrap"});
    }
    EXAMM* examm = new EXAMM(
        niche_size, 4, 1000, 0, s, weight_rules, genome_property, "", "all_best_genomes", false, false, 0, 0, 0, 0,
        0.0, 0, 1, "fixed in test"
    );
    examm->set_possible_node_types(types);
    minstd_rand0 generator(321);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    function<void(int32_t, RNN_Genome*)> mutate_fn = [examm](int32_t n, RNN_Genome* g) { examm->mutate(n, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_fn = [examm](RNN_Genome* x, RNN_Genome* y) {
        return examm->crossover(x, y);
    };
    vector<RNN_Genome*> fill;
    for (int32_t i = 0; i < 4 * niche_size; i++) {
        fill.push_back(s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn));
    }
    int32_t occupied = 0;
    for (int32_t inserted = 0; inserted < niche_size && (inserted < 8 || occupied < 2); inserted++) {
        RNN_Genome* g = fill[inserted];
        vector<double> weights(g->get_number_weights(), inserted % 2 == 0 ? 3.0 : -3.0);
        g->set_weights(weights);
        s->insert_genome(g);
        occupied = 0;
        for (int32_t u = 0; u < s->get_number_units(); u++) {
            occupied += s->get_unit_size(u) > 0 ? 1 : 0;
        }
    }
    check(occupied >= 2, label + ": precondition: at least two units are occupied");
    for (int32_t i = 0; i < 100; i++) {
        delete s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
    }
    Log::info(
        "%s: inter %d, no-partner mutations %d, widened %d\n", label.c_str(), s->get_count_inter_crossover(),
        s->get_count_no_partner(), s->get_count_pool_widened()
    );
    if (explicit_lattice) {
        check(s->get_count_inter_crossover() > 0 && s->get_count_no_partner() == 0,
              label + ": every other unit is in the pool");
    } else {
        check(s->get_count_inter_crossover() == 0 && s->get_count_no_partner() > 0,
              label + ": empty pool as before T3, inter draws become no-partner mutations");
    }
    for (RNN_Genome* g : fill) {
        delete g;
    }
    delete examm;
}

// G3, G3b, G3c: breeding from units that are not full, partners from the pool, realised rates.
static void test_parent_selection(RNN_Genome* seed, SomPartnerRule rule, const string& label) {
    Log::info("\n========== G3/G3c: parent selection, partner = %s ==========\n", label.c_str());
    vector<string> types = {"simple"};
    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);

    // 2x2 torus, niche size 20, so no unit fills up in this test; half the children are crossovers.
    const int32_t niche_size = 20;
    SomSpeciationStrategy* s =
        new SomSpeciationStrategy(2, 2, niche_size, 0.5, 0.25, 0.25, seed, 1, 0.1, 1.0, 0.0, 0.0, 50, types);
    s->set_parent_selection(1, rule, true);
    EXAMM* examm = new EXAMM(
        niche_size, 4, 1000, 0, s, weight_rules, genome_property, "", "all_best_genomes", false, false, 0, 0, 0, 0,
        0.0, 0, 1, "fixed in test"
    );
    examm->set_possible_node_types(types);

    minstd_rand0 generator(321);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    function<void(int32_t, RNN_Genome*)> mutate_fn = [examm](int32_t n, RNN_Genome* g) { examm->mutate(n, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_fn = [examm](RNN_Genome* x, RNN_Genome* y) {
        return examm->crossover(x, y);
    };

    vector<RNN_Genome*> fill;
    for (int32_t i = 0; i < 4 * niche_size; i++) {
        fill.push_back(s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn));
    }

    // Insert ("evaluate") fill children until two units are occupied, so the partner path runs.
    auto count_occupied = [s]() {
        int32_t n = 0;
        for (int32_t u = 0; u < s->get_number_units(); u++) {
            n += s->get_unit_size(u) > 0 ? 1 : 0;
        }
        return n;
    };
    // Fill children are one mutation from the seed and nearly identical in weight space, so with
    // EXAMM's clock-seeded mutations they sometimes all map to one unit. Give alternate genomes
    // opposite weights (+3 / -3) so the map separates them into different units.
    int32_t inserted = 0;
    while (inserted < (int32_t) fill.size() && (inserted < 8 || count_occupied() < 2) && inserted < niche_size) {
        RNN_Genome* g = fill[inserted];
        vector<double> weights(g->get_number_weights(), inserted % 2 == 0 ? 3.0 : -3.0);
        g->set_weights(weights);
        s->insert_genome(g);
        inserted++;
    }
    int32_t occupied = count_occupied();
    bool any_full = false;
    for (int32_t u = 0; u < s->get_number_units(); u++) {
        any_full = any_full || s->get_unit_size(u) >= niche_size;
    }
    Log::info("inserted %d, occupied units: %d, any unit full: %s\n", inserted, occupied, any_full ? "yes" : "no");
    check(!any_full, "precondition: no unit is full");
    check(occupied >= 2, "precondition: at least two units are occupied");

    const int32_t children = 100;
    for (int32_t i = 0; i < children; i++) {
        RNN_Genome* g = s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
        delete g;
    }
    int32_t m = s->get_count_mutation(), ia = s->get_count_intra_crossover(), ie = s->get_count_inter_crossover();
    Log::info(
        "operators used: mutation %d, intra %d, inter %d, no-partner mutations %d, widened pools %d\n", m, ia, ie,
        s->get_count_no_partner(), s->get_count_pool_widened()
    );
    check(m + ia + ie == children, "operator counts add up to the children generated after the fill phase");
    check(ia + ie > 0, "G3c: crossover happens although no unit is full");
    if (occupied >= 2) {
        check(ie > 0, "G2: inter-unit crossover finds a partner in the mating pool");
        check(s->get_count_no_partner() == 0, "with two or more occupied units a partner always exists");
    } else {
        check(ie == 0, "with one occupied unit there is no inter-unit partner");
    }

    string headers = s->get_strategy_information_headers();
    string values = s->get_strategy_information_values();
    check(headers.find("Inter_Crossovers") != string::npos, "strategy log has operator-count columns");
    check(
        std::count(headers.begin(), headers.end(), ',') == std::count(values.begin(), values.end(), ','),
        "strategy log headers and values have the same number of columns"
    );

    for (RNN_Genome* g : fill) {
        delete g;
    }
    delete examm;
}

// G9: a fixed N is split over the K units; the remainder goes to the first units.
static void test_population_size(RNN_Genome* seed) {
    Log::info("\n========== G9: fixed population size N ==========\n");
    vector<string> types = {"simple"};
    function<void(int32_t, RNN_Genome*)> no_mutate = [](int32_t, RNN_Genome*) {};

    SomSpeciationStrategy* even = new SomSpeciationStrategy(2, 2, 99, 0.7, 0.2, 0.1, seed, 1, 0.1, 1.0, 0, 0, 50, types);
    even->set_population_size(64);
    even->initialize_population(no_mutate);
    bool all16 = true;
    for (int32_t u = 0; u < 4; u++) {
        all16 = all16 && even->get_unit_capacity(u) == 16;
    }
    check(all16 && even->get_population_size() == 64, "N = 64, K = 4: every unit holds 16, overriding the niche size");

    SomSpeciationStrategy* uneven = new SomSpeciationStrategy(3, 3, 99, 0.7, 0.2, 0.1, seed, 1, 0.1, 1.0, 0, 0, 50, types);
    uneven->set_population_size(64);
    uneven->initialize_population(no_mutate);
    int32_t total = 0, sevens = 0, eights = 0;
    for (int32_t u = 0; u < 9; u++) {
        total += uneven->get_unit_capacity(u);
        sevens += uneven->get_unit_capacity(u) == 7 ? 1 : 0;
        eights += uneven->get_unit_capacity(u) == 8 ? 1 : 0;
    }
    check(total == 64 && eights == 1 && sevens == 8, "N = 64, K = 9: capacities 8 + 8 x 7 sum to exactly N");

    SomSpeciationStrategy* cellular = new SomSpeciationStrategy(4, 4, 99, 0.7, 0.2, 0.1, seed, 1, 0.1, 1.0, 0, 0, 50, types);
    cellular->set_population_size(16);
    cellular->initialize_population(no_mutate);
    bool all1 = true;
    for (int32_t u = 0; u < 16; u++) {
        all1 = all1 && cellular->get_unit_capacity(u) == 1;
    }
    check(all1, "K = N = 16: capacity 1 per unit");

    SomSpeciationStrategy* legacy = new SomSpeciationStrategy(3, 3, 5, 0.7, 0.2, 0.1, seed, 1, 0.1, 1.0, 0, 0, 50, types);
    legacy->initialize_population(no_mutate);
    check(legacy->get_population_size() == 45 && legacy->get_unit_capacity(4) == 5, "without set_population_size, N = K x niche size");

    delete even;
    delete uneven;
    delete cellular;
    delete legacy;
}

// G12: with K = 1 the SOM chooses parents exactly like EXAMM's 1-island steady state once the
// population is full, and its bookkeeping (encode, BMU, map update, compress) draws nothing from
// the evolutionary random stream (D13). Operators are stubs that record which parents were used,
// so the comparison does not depend on EXAMM's clock-seeded mutation randomness.
static void test_k1_matches_steady_state(RNN_Genome* seed, EXAMM* examm) {
    Log::info("\n========== G12: K = 1 SOM against 1-island steady state ==========\n");
    vector<string> types = {"simple"};
    const int32_t n = 8;
    function<void(int32_t, RNN_Genome*)> no_mutate = [](int32_t, RNN_Genome*) {};

    IslandSpeciationStrategy* steady = new IslandSpeciationStrategy(
        1, n, 0.7, 0.3, 0.0, seed, "", "", 0, 1, 0, 0, false, false, false, "", 0, false, types, 0, 0.0, 0
    );
    steady->initialize_population(no_mutate);
    SomSpeciationStrategy* som =
        new SomSpeciationStrategy(1, 1, n, 0.7, 0.3, 0.0, seed, 1, 0.1, 1.0, 0.0, 0.0, /*compress*/ 3, types);
    som->initialize_population(no_mutate);

    // Distinct evaluated genomes, fed to both strategies in the same order.
    vector<RNN_Genome*> pool;
    for (int32_t i = 0; i < n + 40; i++) {
        RNN_Genome* g = seed->copy();
        examm->mutate(2, g);
        g->set_generation_id(1000 + i);
        g->set_group_id(0);
        pool.push_back(g);
    }
    int32_t next = 0;
    auto insert_next = [&]() {
        RNN_Genome* a = pool[next]->copy();
        RNN_Genome* b = pool[next]->copy();
        som->insert_genome(a);
        steady->insert_genome(b);
        delete a;
        delete b;
        next++;
    };

    // SOM fill phase: N children from the seed (draws nothing from the evolution stream).
    minstd_rand0 fill_generator(1);
    uniform_real_distribution<double> fill_rng(0.0, 1.0);
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> no_crossover = [](RNN_Genome* x, RNN_Genome*) { return x->copy(); };
    for (int32_t i = 0; i < n; i++) {
        delete som->generate_genome(fill_rng, fill_generator, no_mutate, no_crossover);
    }
    while (next < (int32_t) pool.size() && som->get_unit_size(0) < n) {
        insert_next();
    }
    check(som->get_unit_size(0) == n, "precondition: the single unit is full");

    // Recording operators.
    vector<string> log_som, log_steady;
    auto recorder = [](vector<string>* log) {
        return std::make_pair(
            function<void(int32_t, RNN_Genome*)>([log](int32_t, RNN_Genome* g) {
                log->push_back("m" + std::to_string(g->get_generation_id()));
            }),
            function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>([log](RNN_Genome* x, RNN_Genome* y) {
                log->push_back("c" + std::to_string(x->get_generation_id()) + "," + std::to_string(y->get_generation_id()));
                return x->copy();
            })
        );
    };
    auto rec_som = recorder(&log_som);
    auto rec_steady = recorder(&log_steady);

    minstd_rand0 generator_som(2026), generator_steady(2026);
    uniform_real_distribution<double> rng_som(0.0, 1.0), rng_steady(0.0, 1.0);
    const int32_t children = 200;
    for (int32_t i = 0; i < children; i++) {
        delete som->generate_genome(rng_som, generator_som, rec_som.first, rec_som.second);
        delete steady->generate_genome(rng_steady, generator_steady, rec_steady.first, rec_steady.second);
        if (i % 20 == 19 && next < (int32_t) pool.size()) {
            insert_next();  // the SOM encodes, updates its map and compresses here
        }
    }

    int32_t crossovers = 0;
    for (const string& s : log_som) {
        crossovers += s[0] == 'c' ? 1 : 0;
    }
    // The trace holds every operator call, including children both strategies discard and
    // regenerate because their outputs are unreachable, so it can be longer than `children`.
    Log::info(
        "K = 1 trace: %d operator calls for %d children, %d crossovers, %d inserts after filling\n",
        (int32_t) log_som.size(), children, crossovers, next - n
    );
    size_t first_diff = 0;
    while (first_diff < log_som.size() && first_diff < log_steady.size() && log_som[first_diff] == log_steady[first_diff]) {
        first_diff++;
    }
    if (log_som != log_steady) {
        Log::error(
            "first difference at child %zu: SOM %s, steady state %s\n", first_diff,
            first_diff < log_som.size() ? log_som[first_diff].c_str() : "(none)",
            first_diff < log_steady.size() ? log_steady[first_diff].c_str() : "(none)"
        );
    }
    check(
        (int32_t) log_som.size() >= children && crossovers > 0 && crossovers < (int32_t) log_som.size(),
        "precondition: the trace mixes mutation and crossover"
    );
    check(log_som == log_steady, "G12: K = 1 SOM picks the same parents as 1-island steady state, draw for draw");

    for (RNN_Genome* g : pool) {
        delete g;
    }
    delete som;
}

// G13-G15: the per-genome log, the map health log and the overhead timers agree with the
// strategy's own counters.
static void test_logging(RNN_Genome* seed, const string& output_directory) {
    Log::info("\n========== G13-G15: genome log, map health log, overhead ==========\n");
    vector<string> types = {"simple"};
    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);

    // 2x2 torus, 3 genomes per unit so units fill and evict; a health row every 5 inserts.
    const int32_t capacity = 3, interval = 5, total = 60;
    SomSpeciationStrategy* s =
        new SomSpeciationStrategy(2, 2, capacity, 0.5, 0.25, 0.25, seed, 1, 0.1, 1.0, 0.0, 0.0, 50, types);
    s->set_parent_selection(1, SOM_PARTNER_RANDOM, true);
    s->set_health_interval(interval);
    s->set_viz_interval(1);  // the dashboard is off by default
    string dir = output_directory + "/som_logging_test";
    s->set_log_directory(dir);
    check(!s->get_viz_directory().empty(), "live viz directory is set");
    {
        std::ifstream html(s->get_viz_directory() + "/som.html");
        std::ifstream json(s->get_viz_directory() + "/som.json");
        check(html.good(), "som_viz/som.html written when logging starts");
        check(json.good(), "som_viz/som.json written when logging starts");
    }
    EXAMM* examm = new EXAMM(
        capacity, 4, 1000, 0, s, weight_rules, genome_property, "", "all_best_genomes", false, false, 0, 0, 0, 0,
        0.0, 0, 1, "fixed in test"
    );
    examm->set_possible_node_types(types);

    minstd_rand0 generator(321);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    function<void(int32_t, RNN_Genome*)> mutate_fn = [examm](int32_t n, RNN_Genome* g) { examm->mutate(n, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_fn = [examm](RNN_Genome* x, RNN_Genome* y) {
        return examm->crossover(x, y);
    };

    // Each child is "evaluated" at once: random fitness, and weights near +3, -3, -3 in turn so
    // at least two units are used (fill children are otherwise nearly identical). The period of
    // 3 is out of step with the round robin over two units, so some children land in a unit
    // other than the one they were bred for (migrations).
    minstd_rand0 eval_generator(99);
    uniform_real_distribution<double> unit(0.0, 1.0);
    int32_t fill_children = 0;
    for (int32_t i = 0; i < total; i++) {
        RNN_Genome* g = s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
        if (g->get_group_id() < 0) {
            fill_children++;
        }
        vector<double> weights(g->get_number_weights());
        for (double& w : weights) {
            w = (i % 3 == 0 ? 3.0 : -3.0) + 0.1 * unit(eval_generator);
        }
        g->set_weights(weights);
        SomGenomeTestAccess::set_fitness(g, 1.0 + unit(eval_generator));
        s->insert_genome(g);
        delete g;
    }

    {
        std::ifstream json(s->get_viz_directory() + "/som.json");
        std::stringstream buffer;
        buffer << json.rdbuf();
        string body = buffer.str();
        check(body.find("\"evaluated\":" + std::to_string(total)) != string::npos,
              "som.json tracks evaluated count after inserts");
        check(body.find("\"genomes\":[") != string::npos, "som.json includes niche genomes for click-through");
        check(body.find("\"nodes\":[") != string::npos, "som.json includes NN topology for the unit panel");
        check(body.find("\"last_bmu\":") != string::npos, "som.json records the latest BMU");
    }

    // ---- genome log ----
    vector<vector<string>> rows = read_csv(dir + "/som_genome_log.csv");
    check(rows.size() == (size_t) total + 1, "G13: genome log has a header and one row per insert");
    if (rows.size() != (size_t) total + 1) {
        delete examm;
        return;
    }
    vector<string> header = rows[0];
    auto col = [&header](const string& name) {
        return (int32_t) (std::find(header.begin(), header.end(), name) - header.begin());
    };
    bool widths_match = true, sequential = true, kept_consistent = true, reasons_valid = true;
    bool migration_consistent = true, partners_consistent = true, parents_consistent = true;
    bool fill_targets = true, timings_valid = true, hops_consistent = true, fallback_consistent = true;
    int32_t n_fill = 0, n_mutation = 0, n_no_partner = 0, n_intra = 0, n_inter = 0;
    int32_t n_evicted = 0, n_rejected = 0, n_migrated = 0;
    for (size_t r = 1; r < rows.size(); r++) {
        const vector<string>& row = rows[r];
        if (row.size() != header.size()) {
            widths_match = false;
            continue;
        }
        sequential = sequential && std::stoi(row[col("Evaluated")]) == (int32_t) r;
        string op = row[col("Operator")];
        int32_t target = std::stoi(row[col("Target_Unit")]);
        int32_t partner = std::stoi(row[col("Partner_Unit")]);
        int32_t bmu = std::stoi(row[col("BMU")]);
        int32_t position = std::stoi(row[col("Unit_Position")]);
        int32_t kept = std::stoi(row[col("Kept")]);
        int32_t migrated = std::stoi(row[col("Migrated")]);
        string reason = row[col("Reason")];
        string parents = row[col("Parent_IDs")];
        int32_t n_parents = parents.empty() ? 0 : 1 + (int32_t) std::count(parents.begin(), parents.end(), ';');

        n_fill += op == "fill";
        n_mutation += op == "mutation";
        n_no_partner += op == "no_partner_mutation";
        n_intra += op == "intra_crossover";
        n_inter += op == "inter_crossover";

        kept_consistent = kept_consistent && (kept == 1) == (position >= 0);
        if (kept == 1) {
            reasons_valid = reasons_valid &&
                            (reason == "kept" || reason == "kept_evicted" || reason == "kept_reclaimed" ||
                             reason == "kept_replaced_duplicate");
        } else {
            reasons_valid = reasons_valid && (reason == "rejected_worse" || reason == "rejected_duplicate");
            n_rejected++;
        }
        n_evicted += reason == "kept_evicted";
        n_migrated += migrated;
        migration_consistent = migration_consistent && (migrated == 1) == (target >= 0 && target != bmu);
        if (op == "inter_crossover") {
            partners_consistent = partners_consistent && partner >= 0 && partner != target;
        } else {
            partners_consistent = partners_consistent && partner == -1;
        }
        if (op == "mutation" || op == "no_partner_mutation") {
            parents_consistent = parents_consistent && n_parents == 1;
        } else if (op == "intra_crossover" || op == "inter_crossover") {
            parents_consistent = parents_consistent && n_parents == 2;
        }
        if (op == "fill") {
            fill_targets = fill_targets && target == -1;
        }
        // T3: hops to the partner (default lattice r = 1: the Manhattan distance), and the fallback.
        int32_t hops = std::stoi(row[col("Partner_Hops")]);
        string fallback = row[col("Fallback")];
        if (op == "inter_crossover") {
            hops_consistent = hops_consistent && hops >= 1 &&
                              hops == SomSpeciationStrategy::lattice_manhattan(target, partner, 2, 2, true);
            fallback_consistent = fallback_consistent && (fallback == "none" || fallback == "widened");
        } else {
            hops_consistent = hops_consistent && hops == -1;
            fallback_consistent = fallback_consistent &&
                                  (op == "no_partner_mutation" ? fallback == "mutation" : fallback == "none");
        }
        timings_valid = timings_valid && std::stol(row[col("SOM_Insert_Us")]) >= 0 &&
                        std::stol(row[col("Wall_Ms")]) >= 0;
    }
    Log::info(
        "genome log: fill %d, mutation %d, no-partner %d, intra %d, inter %d; evicted %d, rejected %d, "
        "migrated %d\n",
        n_fill, n_mutation, n_no_partner, n_intra, n_inter, n_evicted, n_rejected, n_migrated
    );
    string documented = SomSpeciationStrategy::genome_log_header();
    check(
        header.size() == (size_t) std::count(documented.begin(), documented.end(), ',') + 1,
        "G13: genome log header is the documented one"
    );
    check(widths_match, "G13: every genome log row has as many columns as the header");
    check(sequential, "G13: Evaluated counts 1, 2, 3, ...");
    check(n_fill == fill_children, "G13: fill rows match the fill children");
    check(n_mutation + n_no_partner == s->get_count_mutation(), "G13: mutation rows match the mutation counter");
    check(n_no_partner == s->get_count_no_partner(), "G13: no-partner rows match their counter");
    check(n_intra == s->get_count_intra_crossover(), "G13: intra rows match the intra counter");
    check(n_inter == s->get_count_inter_crossover(), "G13: inter rows match the inter counter");
    check(fill_targets, "G13: fill children have no target unit");
    check(partners_consistent, "G13: only inter crossovers name a partner unit, never the target itself");
    check(parents_consistent, "G13: mutations have one parent id, crossovers two");
    check(kept_consistent, "G13: Kept is 1 exactly when the unit position is >= 0");
    check(reasons_valid, "G13: every row has a valid kept or rejected reason");
    check(n_evicted > 0, "precondition: some inserts evicted a genome");
    check(n_evicted == s->get_total_evictions(), "G13: evicted rows match the eviction counter");
    check(n_rejected == s->get_total_rejected(), "G13: rejected rows match the rejection counter");
    check(n_migrated > 0, "precondition: some children landed outside the unit they were bred for");
    check(migration_consistent, "G13: Migrated is 1 exactly when the BMU differs from the target unit");
    check(n_migrated == s->get_total_migrations(), "G13: migrated rows match the migration counter");
    check(timings_valid, "G15: per-insert SOM time and wall time are logged");
    check(hops_consistent, "T3: Partner_Hops is the lattice distance for inter crossovers, -1 otherwise");
    check(fallback_consistent, "T3: Fallback is none or widened for inter crossovers, mutation for no-partner rows");
    {
        std::ifstream topology_csv(dir + "/som_mating_topology.csv");
        check(topology_csv.good(), "T3: som_mating_topology.csv written with the logs");
    }

    // ---- map health log ----
    vector<vector<string>> map_rows = read_csv(dir + "/som_map_log.csv");
    check(map_rows.size() == (size_t) (total / interval) + 1, "G14: one map health row every 5 inserts");
    vector<string> map_header = map_rows.empty() ? vector<string>() : map_rows[0];
    auto mcol = [&map_header](const string& name) {
        return (int32_t) (std::find(map_header.begin(), map_header.end(), name) - map_header.begin());
    };
    bool map_widths = true, map_ranges = true, map_windows = true, none_misfiled = true;
    int32_t sum_migrations = 0, sum_evictions = 0, sum_rejected = 0, sum_moves = 0, sum_reassign_evictions = 0;
    for (size_t r = 1; r < map_rows.size(); r++) {
        const vector<string>& row = map_rows[r];
        if (row.size() != map_header.size()) {
            map_widths = false;
            continue;
        }
        int32_t living = std::stoi(row[mcol("Living")]);
        int32_t occupied = std::stoi(row[mcol("Occupied_Units")]);
        double share = std::stod(row[mcol("Max_Unit_Share")]);
        double qe = std::stod(row[mcol("Quantisation_Error")]);
        double te = std::stod(row[mcol("Topographic_Error")]);
        double misfiled = std::stod(row[mcol("Misfiled_Share")]);
        double som_share = std::stod(row[mcol("SOM_Share_Of_Wall")]);
        map_ranges = map_ranges && living >= 1 && living <= 4 * capacity && occupied >= 1 && occupied <= 4 &&
                     share > 0.0 && share <= 1.0 && qe >= 0.0 && te >= 0.0 && te <= 1.0 && misfiled >= 0.0 &&
                     misfiled <= 1.0 && som_share >= 0.0 && som_share <= 1.0;
        map_windows = map_windows && std::stoi(row[mcol("Evaluated")]) == (int32_t) r * interval &&
                      std::stoi(row[mcol("Window_Inserts")]) == interval;
        sum_migrations += std::stoi(row[mcol("Window_Migrations")]);
        sum_evictions += std::stoi(row[mcol("Window_Evictions")]);
        sum_rejected += std::stoi(row[mcol("Window_Rejected")]);
        sum_moves += std::stoi(row[mcol("Window_Reassign_Moves")]);
        sum_reassign_evictions += std::stoi(row[mcol("Window_Reassign_Evictions")]);
        none_misfiled = none_misfiled && misfiled == 0.0;
    }
    check(none_misfiled, "G8: with re-assignment (the default) no genome is misfiled at any health row");
    check(
        sum_moves == s->get_total_reassign_moves() && sum_reassign_evictions == s->get_total_reassign_evictions(),
        "G8: window re-assignment counts add up to the run totals"
    );
    int32_t genome_log_moves = 0;
    for (size_t r = 1; r < rows.size(); r++) {
        if (rows[r].size() == header.size()) {
            genome_log_moves += std::stoi(rows[r][col("Reassign_Moves")]);
        }
    }
    check(genome_log_moves == s->get_total_reassign_moves(), "G8: genome log re-assignment moves add up");
    Log::info(
        "re-assignment: %d moves, %d evictions over %d inserts\n", s->get_total_reassign_moves(),
        s->get_total_reassign_evictions(), total
    );
    check(map_widths, "G14: every map row has as many columns as the header");
    check(map_ranges, "G14: living, occupancy, shares and errors are in range");
    check(map_windows, "G14: rows fall every 5 inserts and each window holds 5 inserts");
    check(
        sum_migrations == s->get_total_migrations() && sum_evictions == s->get_total_evictions() &&
            sum_rejected == s->get_total_rejected(),
        "G14: window counts add up to the run totals"
    );

    SomMapHealth now = s->compute_map_health();
    int32_t living = 0;
    for (int32_t u = 0; u < s->get_number_units(); u++) {
        living += s->get_unit_size(u);
    }
    check(now.living == living, "G14: map health counts the living genomes");
    if (map_rows.size() > 1 && map_rows.back().size() == map_header.size()) {
        check(
            std::stoi(map_rows.back()[mcol("Living")]) == now.living &&
                std::fabs(std::stod(map_rows.back()[mcol("Quantisation_Error")]) - now.quantisation_error) <
                    1e-4 * (1.0 + now.quantisation_error),
            "G14: the last row matches the map as it is now (nothing inserted since)"
        );
    }

    check(s->get_som_insert_seconds() > 0.0, "G15: SOM insert time is measured");
    check(s->get_som_select_seconds() > 0.0, "G15: SOM selection time is measured");
    check(s->get_som_health_seconds() > 0.0, "G15: map health time is measured");

    delete examm;
}

// --som_viz_interval: off by default; 0 writes no dashboard at all; N rewrites som.json every N inserts.
static int32_t run_viz_inserts(RNN_Genome* seed, int32_t viz_interval, const string& dir, int32_t total) {
    vector<string> types = {"simple"};
    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);
    SomSpeciationStrategy* s =
        new SomSpeciationStrategy(2, 2, 3, 0.5, 0.25, 0.25, seed, 1, 0.1, 1.0, 0.0, 0.0, 50, types);
    if (viz_interval >= 0) {  // negative: leave the default
        s->set_viz_interval(viz_interval);
    }
    s->set_log_directory(dir);
    bool dashboard = !s->get_viz_directory().empty();
    EXAMM* examm = new EXAMM(
        3, 4, 1000, 0, s, weight_rules, genome_property, "", "all_best_genomes", false, false, 0, 0, 0, 0, 0.0, 0, 1, "fixed in test"
    );
    examm->set_possible_node_types(types);
    minstd_rand0 generator(17);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    function<void(int32_t, RNN_Genome*)> mutate_fn = [examm](int32_t n, RNN_Genome* g) { examm->mutate(n, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_fn = [examm](RNN_Genome* x, RNN_Genome* y) {
        return examm->crossover(x, y);
    };
    for (int32_t i = 0; i < total; i++) {
        RNN_Genome* g = s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
        SomGenomeTestAccess::set_fitness(g, 1.0 + rng_0_1(generator));
        s->insert_genome(g);
        delete g;
    }
    delete examm;
    return dashboard ? 1 : 0;
}

static void test_viz_interval(RNN_Genome* seed, const string& output_directory) {
    Log::info("\n========== Live dashboard interval (--som_viz_interval) ==========\n");
    string default_dir = output_directory + "/som_viz_default_test";
    check(run_viz_inserts(seed, -1, default_dir, 5) == 0, "default: dashboard is off");
    check(!std::ifstream(default_dir + "/som_viz/som.json").good(), "default: som.json is never written");

    string off_dir = output_directory + "/som_viz_off_test";
    check(run_viz_inserts(seed, 0, off_dir, 10) == 0, "interval 0: no dashboard directory is set");
    check(!std::ifstream(off_dir + "/som_viz/som.json").good(), "interval 0: som.json is never written");
    check(std::ifstream(off_dir + "/som_genome_log.csv").good(), "interval 0: the CSV logs are still written");

    string every_dir = output_directory + "/som_viz_every7_test";
    check(run_viz_inserts(seed, 7, every_dir, 20) == 1, "interval 7: dashboard directory is set");
    std::ifstream json(every_dir + "/som_viz/som.json");
    std::stringstream buffer;
    buffer << json.rdbuf();
    check(buffer.str().find("\"evaluated\":14,") != string::npos,
          "interval 7: after 20 inserts som.json was last rewritten at insert 14");
}

// G8: re-assignment. A 3x1 map with alpha = 1 and a tiny sigma, so only the BMU moves and it
// jumps exactly onto each insert. Every genome has the seed's structure and all weights equal to
// one value v, so descriptor distance is proportional to |v1 - v2| and the map is effectively 1D.
// Island keeps one genome per structure in a unit, so each unit holds one genome.
//
//   insert      v     fitness  BMU (prototype moves to v)       afterwards
//   A          +3.0   5        unit a                           a: A
//   B          -3.0   5        unit b                           b: B
//   C           0.0   1        unit c (the one left near 0)     c: C
//   X          +1.4   5        c (1.4 < 1.6 to a)               C is better, X rejected; C stays (1.4 < 3)
//   Y          -1.6   4        b (1.4 < 3.0 to c)               Y replaces B; C stays (1.4 < 1.6)
//   Z          +2.1   5        c (0.7 < 0.9 to a)               Z rejected; now C is 2.1 from c, 1.6 from b:
//                                                               re-assignment moves C to b, where Y (worse,
//                                                               same structure) is dropped: 1 move, 1 eviction.
// With sticky membership C stays in c although its BMU is b: one of the three living genomes
// (A, C, Y) is misfiled.
static void test_reassign(RNN_Genome* seed, bool reassign) {
    Log::info("\n========== G8: re-assignment (%s) ==========\n", reassign ? "re-assign" : "sticky");
    vector<string> types = {"simple"};
    RNN_Genome* flat_seed = seed->copy();
    vector<double> zeros(flat_seed->get_number_weights(), 0.0);
    flat_seed->set_weights(zeros);

    SomSpeciationStrategy* s = new SomSpeciationStrategy(
        3, 1, 2, 0.7, 0.3, 0.0, flat_seed, 1, /*alpha*/ 1.0, /*sigma*/ 1e-3, 0.0, 0.0, /*compress*/ 0, types
    );
    s->set_prototype_initialization(0.01, 7);
    s->set_reassign_membership(reassign);
    function<void(int32_t, RNN_Genome*)> no_mutate = [](int32_t, RNN_Genome*) {};
    s->initialize_population(no_mutate);

    auto unit_of = [s](int32_t generation_id) {
        for (int32_t u = 0; u < s->get_number_units(); u++) {
            for (RNN_Genome* g : s->get_unit_genomes(u)) {
                if (g->get_generation_id() == generation_id) {
                    return u;
                }
            }
        }
        return -1;
    };
    auto insert = [s, flat_seed](int32_t id, double v, double fitness) {
        RNN_Genome* g = flat_seed->copy();
        vector<double> weights(g->get_number_weights(), v);
        g->set_weights(weights);
        g->set_generation_id(id);
        SomGenomeTestAccess::set_fitness(g, fitness);
        s->insert_genome(g);
        delete g;
    };

    const int32_t A = 1, B = 2, C = 3, X = 4, Y = 5, Z = 6;
    insert(A, 3.0, 5.0);
    insert(B, -3.0, 5.0);
    insert(C, 0.0, 1.0);
    int32_t unit_a = unit_of(A), unit_b = unit_of(B), unit_c = unit_of(C);
    check(
        unit_a >= 0 && unit_b >= 0 && unit_c >= 0 && unit_a != unit_b && unit_b != unit_c && unit_a != unit_c,
        "precondition: A, B and C start in three different units"
    );
    insert(X, 1.4, 5.0);
    insert(Y, -1.6, 4.0);
    check(unit_of(C) == unit_c && unit_of(Y) == unit_b && unit_of(B) == -1, "precondition: Y replaced B; C has not moved");
    int32_t moves_before = s->get_total_reassign_moves();
    insert(Z, 2.1, 5.0);

    SomMapHealth h = s->compute_map_health();
    if (reassign) {
        check(moves_before == 0, "G8: no genome moves before the map has moved far enough");
        check(unit_of(C) == unit_b, "G8: C moves to its new BMU, unit b");
        check(unit_of(Y) == -1, "G8: Y, worse and the same structure, is dropped from unit b");
        check(s->get_unit_size(unit_c) == 0, "G8: unit c is left empty");
        check(unit_of(A) == unit_a, "G8: A, still nearest unit a, stays");
        check(
            s->get_total_reassign_moves() == 1 && s->get_total_reassign_evictions() == 1,
            "G8: one move and one eviction are counted"
        );
        check(h.misfiled_share == 0.0, "G8: after re-assignment no genome is misfiled");
        check(s->get_som_reassign_seconds() > 0.0, "G15: re-assignment time is measured");
    } else {
        check(unit_of(C) == unit_c && unit_of(Y) == unit_b, "sticky: C and Y stay where they were inserted");
        check(s->get_total_reassign_moves() == 0, "sticky: nothing is re-assigned");
        check(
            h.living == 3 && std::fabs(h.misfiled_share - 1.0 / 3.0) < 1e-12,
            "sticky: C, now nearer unit b, is the one misfiled genome of three"
        );
    }
    delete s;
    delete flat_seed;
}

// G20: the borrowing rule on its own, without genomes.
static void test_borrow_keep_counts() {
    Log::info("\n========== G20: borrowing rule (keep counts) ==========\n");
    using V = vector<vector<double>>;
    auto keep = [](const V& f, const vector<int32_t>& cap, int32_t n) {
        return SomSpeciationStrategy::borrow_keep_counts(f, cap, n);
    };
    vector<int32_t> caps = {2, 2, 2};

    check(keep(V{{1, 2, 3, 4}, {}, {5}}, caps, 6) == vector<int32_t>({4, 0, 1}),
          "lend: unit 0 keeps 2 own + 2 borrowed from empty unit 1, total 5 <= N = 6");
    check(keep(V{{1, 2, 3, 4}, {0.5, 0.6}, {5}}, caps, 6) == vector<int32_t>({3, 2, 1}),
          "over N: the worst borrowed genome (fitness 4) is dropped");
    check(keep(V{{1, 2, 3, 4}, {7, 9}, {5}}, caps, 6) == vector<int32_t>({3, 2, 1}),
          "reclaim: a genome worse than every borrower still gets its own unit's slot; the worst borrower goes");
    check(keep(V{{1, 2}, {3, 10}, {}}, caps, 6) == vector<int32_t>({2, 2, 0}), "under capacity everywhere: nothing dropped");
    check(keep(V{{1, 2, 3}, {1, 2, 3}, {}}, caps, 5) == vector<int32_t>({3, 2, 0}),
          "tie between borrowers: the lower unit index wins (no random draw)");
    check(keep(V{{1, 2, 3, 4, 5}}, {3}, 3) == vector<int32_t>({3}), "K = 1: keeps the best N, as steady state");

    // Invariants on random maps: total = min(N, living), own share always kept, kept is a prefix,
    // and no dropped borrower is better than a kept one.
    minstd_rand0 generator(2026);
    uniform_real_distribution<double> fitness(0.0, 1.0);
    bool ok = true;
    for (int32_t trial = 0; trial < 2000 && ok; trial++) {
        int32_t k = 1 + (int32_t) (generator() % 16);
        int32_t n = k + (int32_t) (generator() % 60);
        vector<int32_t> cap(k, n / k);
        for (int32_t u = 0; u < n % k; u++) {
            cap[u]++;
        }
        V f(k);
        int32_t living = 0;
        for (int32_t u = 0; u < k; u++) {
            int32_t size = (generator() % 3 == 0) ? 0 : (int32_t) (generator() % (2 * cap[u] + 3));
            for (int32_t i = 0; i < size; i++) {
                f[u].push_back(std::round(fitness(generator) * 20.0) / 20.0);  // coarse, so ties happen
            }
            std::sort(f[u].begin(), f[u].end());
            living += size;
        }
        vector<int32_t> kept = keep(f, cap, n);
        int32_t total = 0;
        double worst_kept_borrower = -1.0, best_dropped = 2.0;
        for (int32_t u = 0; u < k; u++) {
            int32_t size = (int32_t) f[u].size();
            ok = ok && kept[u] <= size && kept[u] >= std::min(size, cap[u]);
            total += kept[u];
            for (int32_t i = cap[u]; i < size; i++) {
                if (i < kept[u]) {
                    worst_kept_borrower = std::max(worst_kept_borrower, f[u][i]);
                } else {
                    best_dropped = std::min(best_dropped, f[u][i]);
                }
            }
        }
        ok = ok && total == std::min(n, living) && worst_kept_borrower <= best_dropped;
    }
    check(ok, "2,000 random maps: total = min(N, living), own share kept, no dropped borrower beats a kept one");
}

// G20 inside a run: children clustered near two points occupy few of the 9 units. Without
// borrowing the empty units' slots are lost; with it the population fills to N, and the logs
// agree with the counters. Living never exceeds N.
static void test_borrowing_run(RNN_Genome* seed, const string& output_directory, bool borrow, bool reassign) {
    string label = string(borrow ? "borrow" : "no borrow") + (reassign ? "" : ", sticky");
    Log::info("\n========== G20: borrowing in a run (%s) ==========\n", label.c_str());
    vector<string> types = {"simple"};
    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);

    const int32_t n = 27, interval = 10, total = 200;
    SomSpeciationStrategy* s = new SomSpeciationStrategy(3, 3, 3, 0.5, 0.25, 0.25, seed, 1, 0.1, 1.0, 0.0, 0.0, 50, types);
    s->set_population_size(n);
    s->set_reassign_membership(reassign);
    s->set_borrow_capacity(borrow);
    s->set_health_interval(interval);
    string dir = output_directory + "/som_borrow_test_" + (borrow ? "on" : "off") + (reassign ? "" : "_sticky");
    s->set_log_directory(dir);
    EXAMM* examm = new EXAMM(
        3, 9, 1000, 0, s, weight_rules, genome_property, "", "all_best_genomes", false, false, 0, 0, 0, 0, 0.0, 0, 1,
        "fixed in test"
    );
    examm->set_possible_node_types(types);
    check(s->get_borrow_capacity() == borrow, label + ": borrowing flag is kept");

    minstd_rand0 generator(4242);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    function<void(int32_t, RNN_Genome*)> mutate_fn = [examm](int32_t k, RNN_Genome* g) { examm->mutate(k, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_fn = [examm](RNN_Genome* x, RNN_Genome* y) {
        return examm->crossover(x, y);
    };
    minstd_rand0 eval_generator(77);
    bool never_over = true;
    int32_t max_borrowed = 0;
    for (int32_t i = 0; i < total; i++) {
        RNN_Genome* g = s->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
        vector<double> weights(g->get_number_weights());
        for (double& w : weights) {
            w = (i % 2 == 0 ? 3.0 : -3.0) + 0.1 * rng_0_1(eval_generator);
        }
        g->set_weights(weights);
        SomGenomeTestAccess::set_fitness(g, 1.0 + rng_0_1(eval_generator));
        s->insert_genome(g);
        delete g;
        int32_t living = s->compute_map_health().living;
        never_over = never_over && living <= n;
        max_borrowed = std::max(max_borrowed, s->get_borrowed_slots());
        if (!borrow) {
            for (int32_t u = 0; u < s->get_number_units(); u++) {
                never_over = never_over && s->get_unit_size(u) <= s->get_unit_capacity(u);
            }
        }
    }
    SomMapHealth h = s->compute_map_health();
    Log::info(
        "%s: living %d of %d, %d of 9 units occupied, borrowed slots at most %d, reclaims %d\n", label.c_str(), h.living,
        n, h.occupied_units, max_borrowed, s->get_total_reclaims()
    );
    check(never_over, label + ": living never exceeds N (and no unit its own capacity without borrowing)");
    if (borrow) {
        check(h.occupied_units < 9, label + ": precondition, some units are empty");
        check(max_borrowed > 0, label + ": occupied units borrow the empty units' slots");
        check(h.living > 3 * h.occupied_units, label + ": more genomes live than the occupied units' own capacity");
    } else {
        check(max_borrowed == 0 && s->get_total_reclaims() == 0, label + ": nothing is borrowed or reclaimed");
    }

    // Genome log: reclaims and rejections add up. Population log: one row per living genome.
    auto read_rows = [](const string& path) {
        vector<vector<string>> rows;
        std::ifstream in(path);
        string line;
        while (std::getline(in, line)) {
            vector<string> row;
            std::stringstream ss(line);
            string cell;
            while (std::getline(ss, cell, ',')) {
                row.push_back(cell);
            }
            rows.push_back(row);
        }
        return rows;
    };
    auto genome_rows = read_rows(dir + "/som_genome_log.csv");
    auto map_rows = read_rows(dir + "/som_map_log.csv");
    auto pop_rows = read_rows(dir + "/som_population_log.csv");
    auto column = [](const vector<string>& header, const string& name) {
        return (int32_t) (std::find(header.begin(), header.end(), name) - header.begin());
    };
    int32_t reason_col = column(genome_rows[0], "Reason");
    int32_t reclaimed = 0;
    for (size_t r = 1; r < genome_rows.size(); r++) {
        reclaimed += genome_rows[r][reason_col] == "kept_reclaimed" ? 1 : 0;
    }
    check(reclaimed == s->get_total_reclaims(), label + ": genome log kept_reclaimed rows = reclaim counter");
    int32_t living_col = column(map_rows[0], "Living"), borrowed_col = column(map_rows[0], "Borrowed_Slots");
    check(borrowed_col < (int32_t) map_rows[0].size(), label + ": map log has Borrowed_Slots");
    bool snapshots_match = map_rows.size() == 1 + total / interval;
    for (size_t r = 1; r < map_rows.size() && snapshots_match; r++) {
        int32_t evaluated = std::stoi(map_rows[r][0]);
        int32_t rows_at = 0;
        for (size_t p = 1; p < pop_rows.size(); p++) {
            rows_at += std::stoi(pop_rows[p][0]) == evaluated ? 1 : 0;
        }
        snapshots_match = rows_at == std::stoi(map_rows[r][living_col]);
    }
    check(snapshots_match, label + ": population log has one row per living genome at every health row");

    delete examm;
}

// G14 on a one-unit map: everything maps to the one unit, so nothing is misfiled, the
// largest unit holds everyone and there is no second BMU to be far away.
static void test_map_health_single_unit(RNN_Genome* seed) {
    Log::info("\n========== G14: map health with K = 1 ==========\n");
    vector<string> types = {"simple"};
    SomSpeciationStrategy* s =
        new SomSpeciationStrategy(1, 1, 5, 0.7, 0.3, 0.0, seed, 1, 0.1, 1.0, 0.0, 0.0, 50, types);
    function<void(int32_t, RNN_Genome*)> no_mutate = [](int32_t, RNN_Genome*) {};
    s->initialize_population(no_mutate);
    SomMapHealth empty = s->compute_map_health();
    check(empty.living == 0 && empty.occupied_units == 0, "G14: an empty map has no living genomes");
    for (int32_t i = 0; i < 3; i++) {
        RNN_Genome* g = seed->copy();
        vector<double> weights(g->get_number_weights(), 0.5 * (i + 1));
        g->set_weights(weights);
        g->set_generation_id(100 + i);
        SomGenomeTestAccess::set_fitness(g, 1.0 + i);
        s->insert_genome(g);
        delete g;
    }
    // Same structure, so the island keeps only the best of these as a duplicate; count what lives.
    SomMapHealth h = s->compute_map_health();
    check(
        h.living == s->get_unit_size(0) && h.living >= 1 && h.occupied_units == 1,
        "G14: K = 1 counts the living genomes, all in one unit"
    );
    check(h.max_unit_share == 1.0, "G14: K = 1 largest unit share is 1");
    check(h.topographic_error == 0.0 && h.misfiled_share == 0.0, "G14: K = 1 has no topographic or filing error");
    check(h.quantisation_error > 0.0, "G14: different genomes leave a positive quantisation error");
    delete s;
}

int main(int argc, char** argv) {
    vector<string> arguments = vector<string>(argv, argv + argc);
    if (!argument_exists(arguments, "--std_message_level")) {
        arguments.push_back("--std_message_level");
        arguments.push_back("INFO");
    }
    if (!argument_exists(arguments, "--file_message_level")) {
        arguments.push_back("--file_message_level");
        arguments.push_back("INFO");
    }
    if (!argument_exists(arguments, "--output_directory")) {
        arguments.push_back("--output_directory");
        arguments.push_back("som_speciation_test_output");
    }

    Log::initialize(arguments);
    Log::set_id("test_som_speciation");

    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);

    vector<string> inputs = {"in1"};
    vector<string> outputs = {"out1"};
    RNN_Genome* seed = create_ff(inputs, 1, 2, outputs, 1, weight_rules);
    seed->initialize_randomly();
    seed->set_bp_iterations(1);

    vector<string> possible_node_types = {"simple"};
    SomSpeciationStrategy* strategy = new SomSpeciationStrategy(
        /*grid_width*/ 3, /*grid_height*/ 3, /*max_niche_size*/ 3,
        /*mutation_rate*/ 0.7, /*intra*/ 0.2, /*inter*/ 0.1, seed,
        /*num_mutations*/ 1, /*learning_rate*/ 0.5, /*sigma*/ 1.5,
        /*lr_decay*/ 0.0, /*sigma_decay*/ 0.0, /*compress_interval*/ 2, possible_node_types
    );

    EXAMM* examm = new EXAMM(
        /*island_size*/ 3, /*number_islands*/ 9, /*max_genomes*/ 100, /*max_wallclock*/ 0, strategy, weight_rules,
        genome_property, /*output_directory*/ "", "all_best_genomes", false, false, 0, 0, 0, 0, 0.0, 0, 1, "fixed in test"
    );
    examm->set_possible_node_types(possible_node_types);

    check(strategy->get_generated_genomes() == 0, "starts with 0 generated genomes after EXAMM init");
    check(strategy->get_evaluated_genomes() == 0, "starts with 0 evaluated genomes after EXAMM init");

    RNN_Genome* g1 = seed->copy();
    int32_t pos1 = strategy->insert_genome(g1);
    check(strategy->get_evaluated_genomes() == 1, "evaluated count increments on insert");
    check(strategy->get_global_best_genome() != NULL, "global best set after first insert");
    check(pos1 == 0, "first insert is a new global best");
    int32_t bmu1 = g1->get_group_id();
    Log::info("First genome BMU niche = %d\n", bmu1);
    check(bmu1 >= 0 && bmu1 < 9, "BMU niche id is in range");

    RNN_Genome* g2 = g1->copy();
    strategy->insert_genome(g2);
    check(g2->get_group_id() == bmu1, "identical encoding maps to same BMU");
    check(strategy->get_evaluated_genomes() == 2, "two genomes evaluated");

    RNN_Genome* g3 = g1->copy();
    examm->mutate(3, g3);
    strategy->insert_genome(g3);
    Log::info("Mutated genome BMU niche = %d (first was %d)\n", g3->get_group_id(), bmu1);
    check(strategy->get_evaluated_genomes() == 3, "three genomes evaluated");
    // compress_interval=2 fires at evaluated=2 during the second insert.

    minstd_rand0 generator(42);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    function<void(int32_t, RNN_Genome*)> mutate_fn = [examm](int32_t n, RNN_Genome* g) { examm->mutate(n, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_fn = [examm](RNN_Genome* a, RNN_Genome* b) {
        return examm->crossover(a, b);
    };

    RNN_Genome* generated = strategy->generate_genome(rng_0_1, generator, mutate_fn, crossover_fn);
    check(generated != NULL, "generate_genome returns a genome");
    check(strategy->get_generated_genomes() >= 1, "generated count increments");
    Log::info("Generated genome id=%d group=%d\n", generated->get_generation_id(), generated->get_group_id());
    delete generated;

    string headers = strategy->get_strategy_information_headers();
    string values = strategy->get_strategy_information_values();
    check(headers.find("Unit_0_best_fitness") != string::npos, "strategy headers include Unit_0");
    check(!values.empty(), "strategy values non-empty");
    check(headers.find("Unit_8_size") != string::npos, "strategy headers cover full 3x3 grid");

    test_prototype_initialization(seed);
    test_fill_and_round_robin(seed);
    test_lattice_and_mating_pool();
    test_parent_selection(seed, SOM_PARTNER_RANDOM, "random pool member");
    test_parent_selection(seed, SOM_PARTNER_BEST, "best of a random pool unit");
    test_topology_pool_matches_radius_loop();
    test_topology_pool_specs();
    test_topology_fallback_run(seed, {"none"}, SOM_FALLBACK_INTRA, "none");
    test_topology_fallback_run(seed, {"none"}, SOM_FALLBACK_MUTATION, "none");
    test_topology_fallback_run(seed, {"none"}, SOM_FALLBACK_WIDEN, "none");
    test_topology_fallback_run(seed, {"ring"}, SOM_FALLBACK_INTRA, "ring");
    test_topology_fallback_run(seed, {"fully_connected"}, SOM_FALLBACK_INTRA, "fully_connected");
    test_radius_beyond_diameter(seed, false);
    test_radius_beyond_diameter(seed, true);
    test_population_size(seed);
    test_k1_matches_steady_state(seed, examm);
    string test_output_directory;
    get_argument(arguments, "--output_directory", true, test_output_directory);
    test_logging(seed, test_output_directory);
    test_viz_interval(seed, test_output_directory);
    test_map_health_single_unit(seed);
    test_reassign(seed, true);
    test_reassign(seed, false);
    test_borrow_keep_counts();
    test_borrowing_run(seed, test_output_directory, false, true);
    test_borrowing_run(seed, test_output_directory, true, true);
    test_borrowing_run(seed, test_output_directory, true, false);

    delete g1;
    delete g2;
    delete g3;
    // EXAMM deletes weight_rules and genome_property; strategy/seed intentionally retained by EXAMM lifetime.
    delete examm;
    delete seed;

    Log::info("\n========== SUMMARY: %d passed, %d failed ==========\n", g_pass, g_fail);
    Log::release_id("test_som_speciation");
    return g_fail == 0 ? 0 : 1;
}
