#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using std::function;
using std::minstd_rand0;
using std::string;
using std::uniform_real_distribution;
using std::vector;

#include "common/arguments.hxx"
#include "common/files.hxx"
#include "common/log.hxx"
#include "examm/examm.hxx"
#include "examm/map_elites_speciation_strategy.hxx"
#include "rnn/generate_nn.hxx"
#include "rnn/genome_property.hxx"
#include "rnn/rnn_genome.hxx"
#include "weights/weight_rules.hxx"

static int32_t g_pass = 0;
static int32_t g_fail = 0;

// Sets fitness without training (friend of RNN_Genome); the current weights become the best ones,
// as after training.
struct MapElitesGenomeTestAccess {
    static void set_fitness(RNN_Genome* g, double fitness) {
        g->best_validation_mse = fitness;
        g->best_validation_mae = fitness;
        vector<double> weights;
        g->get_weights(weights);
        g->set_best_parameters(weights);
    }
};

static void check(bool condition, const string& label) {
    if (condition) {
        Log::info("PASS: %s\n", label.c_str());
        g_pass++;
    } else {
        Log::error("FAIL: %s\n", label.c_str());
        g_fail++;
    }
}

static int32_t count_lines(const string& path) {
    std::ifstream in(path);
    string line;
    int32_t n = 0;
    while (std::getline(in, line)) {
        n++;
    }
    return n;
}

static string first_line(const string& path) {
    std::ifstream in(path);
    string line;
    std::getline(in, line);
    return line;
}

static vector<MapElitesDimension> test_dimensions() {
    return {
        {ME_HIDDEN_NODES, 0.0, 10.0, 10},
        {ME_RECURRENT_EDGES, 0.0, 10.0, 5},
    };
}

static void test_bins_and_cells() {
    typedef MapElitesSpeciationStrategy S;
    bool clamped = false;
    check(S::bin_of(0.0, 0.0, 10.0, 5, &clamped) == 0 && !clamped, "bin_of: min is bin 0");
    check(S::bin_of(1.99, 0.0, 10.0, 5, &clamped) == 0 && !clamped, "bin_of: just below a boundary");
    check(S::bin_of(2.0, 0.0, 10.0, 5, &clamped) == 1 && !clamped, "bin_of: boundary starts the next bin");
    check(S::bin_of(10.0, 0.0, 10.0, 5, &clamped) == 4 && !clamped, "bin_of: max is in the last bin");
    check(S::bin_of(-3.0, 0.0, 10.0, 5, &clamped) == 0 && clamped, "bin_of: below min clamps to bin 0");
    check(S::bin_of(99.0, 0.0, 10.0, 5, &clamped) == 4 && clamped, "bin_of: above max clamps to the last bin");
    check(S::bin_of(NAN, 0.0, 10.0, 5, &clamped) == 0 && clamped, "bin_of: NaN is clamped");

    MapElitesDescriptor d;
    bool all_round_trip = true;
    for (const char* name : {"hidden_nodes", "enabled_nodes", "edges", "recurrent_edges", "weights", "recurrent_depth",
                             "recurrent_share", "eval_ms"}) {
        all_round_trip = all_round_trip && S::parse_descriptor(name, d) && string(S::descriptor_name(d)) == name;
    }
    check(all_round_trip, "every descriptor name parses and round-trips");
    check(!S::parse_descriptor("fitness", d), "unknown descriptor rejected");
}

static void test_cell_indexing(RNN_Genome* seed) {
    vector<MapElitesDimension> dims = {
        {ME_HIDDEN_NODES, 0.0, 4.0, 4}, {ME_EDGES, 0.0, 3.0, 3}, {ME_WEIGHTS, 0.0, 2.0, 2}};
    vector<string> types = {"simple"};
    MapElitesSpeciationStrategy s(dims, 1, 0, 0.7, 1, seed, types);
    check(s.get_number_cells() == 24, "3-D grid has 4*3*2 cells");
    bool round_trip = true;
    for (int32_t cell = 0; cell < 24; cell++) {
        vector<int32_t> c = s.cell_coordinates(cell);
        vector<double> values = {c[0] + 0.5, c[1] + 0.5, c[2] + 0.5};
        round_trip = round_trip && s.cell_of(values, NULL) == cell;
    }
    check(round_trip, "cell_of(cell_coordinates(c)) == c for every cell (row-major, last dimension fastest)");
}

static void test_insert_and_elitism(RNN_Genome* seed) {
    vector<string> types = {"simple"};
    MapElitesSpeciationStrategy s(test_dimensions(), 1, 0, 0.7, 1, seed, types);
    function<void(int32_t, RNN_Genome*)> no_mutate = [](int32_t, RNN_Genome*) {};
    s.initialize_population(no_mutate);

    RNN_Genome* a = seed->copy();
    MapElitesGenomeTestAccess::set_fitness(a, 0.5);
    int32_t expected_cell = s.cell_of(s.describe(a), NULL);
    check(s.insert_genome(a) == 0, "first insert is a new global best");
    check(a->get_group_id() == expected_cell, "insert sets the group id to the genome's cell");
    check(s.get_occupied_cells() == 1, "one occupied cell");

    RNN_Genome* worse = seed->copy();
    worse->initialize_randomly();
    MapElitesGenomeTestAccess::set_fitness(worse, 0.9);
    check(s.insert_genome(worse) < 0, "worse genome in an occupied cell is rejected");

    RNN_Genome* better = seed->copy();
    better->initialize_randomly();
    MapElitesGenomeTestAccess::set_fitness(better, 0.1);
    check(s.insert_genome(better) == 0, "better genome replaces the elite and is a new global best");
    check(s.get_cell_genomes(expected_cell).size() == 1, "cell keeps one genome (cell size 1)");
    check(s.get_best_fitness() == 0.1, "global best fitness follows the elite");
    check(s.get_evaluated_genomes() == 3, "every insert counts as an evaluation");

    // SWEET bookkeeping copies are owned (and freed) by the strategy.
    s.add_evaluating_genome(seed->copy());
    s.remove_evaluating_genome(seed->copy());
    check(true, "add/remove_evaluating_genome take ownership without crashing");

    delete a;
    delete worse;
    delete better;
}

// A short run with EXAMM's own operators: generate, "train" (random fitness), insert.
static void test_run(RNN_Genome* seed, EXAMM* examm, const string& output_directory) {
    vector<string> types = {"simple"};
    int32_t initial_population = 10;
    MapElitesSpeciationStrategy s(test_dimensions(), 1, initial_population, 0.7, 2, seed, types);
    function<void(int32_t, RNN_Genome*)> mutate = [examm](int32_t n, RNN_Genome* g) { examm->mutate(n, g); };
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover = [examm](RNN_Genome* a, RNN_Genome* b) {
        return examm->crossover(a, b);
    };
    s.initialize_population(mutate);
    string dir = output_directory + "/map_elites_run";
    s.set_log_directory(dir);

    minstd_rand0 generator(13);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);

    RNN_Genome* first = s.generate_genome(rng_0_1, generator, mutate, crossover);
    check(s.get_count_seed() == 1 && first->get_group_id() == -1, "empty archive: seed copy with group -1");
    check(first->get_fitness() == EXAMM_MAX_DOUBLE, "generated genome has its fitness reset");
    MapElitesGenomeTestAccess::set_fitness(first, 1.0);
    s.insert_genome(first);
    delete first;

    const int32_t total = 200;
    bool fill_is_mutation = true;
    double best_seen = 1.0;
    for (int32_t i = 1; i < total; i++) {
        int32_t fills_before = s.get_count_fill();
        RNN_Genome* g = s.generate_genome(rng_0_1, generator, mutate, crossover);
        if (i < initial_population) {
            fill_is_mutation = fill_is_mutation && s.get_count_fill() == fills_before + 1;
        }
        double fitness = 0.1 + rng_0_1(generator);
        best_seen = std::min(best_seen, fitness);
        MapElitesGenomeTestAccess::set_fitness(g, fitness);
        s.insert_genome(g);
        delete g;
    }

    check(fill_is_mutation, "children before the initial population are mutations of elites");
    check(s.get_generated_genomes() == total && s.get_evaluated_genomes() == total, "generated == evaluated == 200");
    int32_t counted = s.get_count_seed() + s.get_count_fill() + s.get_count_mutation() + s.get_count_crossover();
    check(counted == total, "operator counts add up to the generated genomes");
    double after_fill = total - s.get_count_seed() - s.get_count_fill();
    double realised = after_fill > 0 ? s.get_count_mutation() / after_fill : 0.0;
    Log::info(
        "Realised mutation share %f over %d children; %d cells occupied, %d clamped\n", realised, (int32_t) after_fill,
        s.get_occupied_cells(), s.get_count_clamped()
    );
    check(std::fabs(realised - 0.7) < 0.12, "realised mutation share is close to 0.70");
    check(s.get_count_crossover() > 0, "crossover happens once two cells are occupied");
    check(s.get_occupied_cells() > 1, "the archive spreads over more than one cell");
    check(std::fabs(s.get_best_fitness() - best_seen) < 1e-12, "global best is the best fitness inserted");

    // Archive invariants: one genome per cell, and it maps to that cell.
    bool invariant = true;
    double best_in_archive = EXAMM_MAX_DOUBLE;
    for (int32_t cell = 0; cell < s.get_number_cells(); cell++) {
        vector<RNN_Genome*> genomes = s.get_cell_genomes(cell);
        invariant = invariant && genomes.size() <= 1;
        for (RNN_Genome* g : genomes) {
            invariant = invariant && s.cell_of(s.describe(g), NULL) == cell;
            best_in_archive = std::min(best_in_archive, g->get_fitness());
        }
    }
    check(invariant, "each cell holds at most one genome, and it belongs there");
    check(best_in_archive == s.get_best_fitness(), "the global best is in the archive");

    // Logs.
    string log = dir + "/map_elites_genome_log.csv";
    check(count_lines(log) == total + 1, "genome log has a header and one row per insert");
    check(
        first_line(log) == MapElitesSpeciationStrategy::genome_log_header(test_dimensions()),
        "genome log header matches genome_log_header()"
    );
    check(
        count_lines(dir + "/map_elites_archive.csv") == s.get_occupied_cells() + 1,
        "archive CSV is current after the last insert: one row per occupied cell"
    );

    string headers = s.get_strategy_information_headers();
    string values = s.get_strategy_information_values();
    size_t header_commas = std::count(headers.begin(), headers.end(), ',');
    size_t value_commas = std::count(values.begin(), values.end(), ',');
    check(header_commas == value_commas, "strategy log headers and values have the same width");
    string size_headers = s.get_size_information_headers();
    string size_values = s.get_size_information_values();
    check(
        std::count(size_headers.begin(), size_headers.end(), ',') ==
            std::count(size_values.begin(), size_values.end(), ','),
        "size log headers and values have the same width"
    );
}

int main(int argc, char** argv) {
    vector<string> arguments = vector<string>(argv, argv + argc);
    if (!argument_exists(arguments, "--std_message_level")) {
        arguments.push_back("--std_message_level");
        arguments.push_back("WARNING");
    }
    if (!argument_exists(arguments, "--file_message_level")) {
        arguments.push_back("--file_message_level");
        arguments.push_back("WARNING");
    }
    if (!argument_exists(arguments, "--output_directory")) {
        arguments.push_back("--output_directory");
        arguments.push_back("map_elites_test_output");
    }
    Log::initialize(arguments);
    Log::set_id("test_map_elites");
    string output_directory;
    get_argument(arguments, "--output_directory", true, output_directory);
    mkpath(output_directory.c_str(), 0777);

    WeightRules* weight_rules = new WeightRules();
    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->set_bp_iterations(1);

    vector<string> inputs = {"in1"};
    vector<string> outputs = {"out1"};
    RNN_Genome* seed = create_ff(inputs, 1, 2, outputs, 1, weight_rules);
    seed->initialize_randomly();
    seed->set_bp_iterations(1);

    vector<string> types = {"simple"};
    MapElitesSpeciationStrategy* strategy = new MapElitesSpeciationStrategy(test_dimensions(), 1, 9, 0.7, 1, seed, types);
    EXAMM* examm = new EXAMM(
        /*island_size*/ 3, /*number_islands*/ 3, /*max_genomes*/ 100, /*max_wallclock*/ 0, strategy, weight_rules,
        genome_property, /*output_directory*/ "", "all_best_genomes", false, false, 0, 0, 0, 0, 0.0, 0, 1, "fixed in test"
    );
    examm->set_possible_node_types(types);

    test_bins_and_cells();
    test_cell_indexing(seed);
    test_insert_and_elitism(seed);
    test_run(seed, examm, output_directory);

    delete examm;
    delete strategy;
    delete seed;

    Log::info("\n========== SUMMARY: %d passed, %d failed ==========\n", g_pass, g_fail);
    printf("SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    Log::release_id("test_map_elites");
    return g_fail == 0 ? 0 : 1;
}
