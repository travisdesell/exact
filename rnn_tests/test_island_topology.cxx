// T2: IslandSpeciationStrategy chooses inter-island partners through NicheTopology.
//
// Islands of one genome (cellular), so a single insert fills an island. Operators are stubs that
// record the parents' islands, so the checks do not depend on training.

#include <algorithm>
#include <functional>
using std::function;

#include <random>
using std::minstd_rand0;
using std::uniform_real_distribution;

#include <string>
using std::string;
#include <utility>
#include <vector>
using std::vector;

#include "common/arguments.hxx"
#include "common/log.hxx"
#include "examm/island_speciation_strategy.hxx"
#include "examm/niche_topology.hxx"
#include "rnn/generate_nn.hxx"
#include "rnn/rnn_genome.hxx"
#include "weights/weight_rules.hxx"

static int32_t g_pass = 0;
static int32_t g_fail = 0;

static void check(bool condition, const string& label) {
    if (condition) {
        Log::info("PASS: %s\n", label.c_str());
        g_pass++;
    } else {
        Log::error("FAIL: %s\n", label.c_str());
        g_fail++;
    }
}

static function<void(int32_t, RNN_Genome*)> no_mutate = [](int32_t, RNN_Genome*) {};

// Cellular strategy (mutation 0.7, inter 0.3) over k islands with the given topology.
static IslandSpeciationStrategy* make_strategy(
    RNN_Genome* seed, int32_t k, const vector<string>& spec, TopologyFallback fallback
) {
    vector<string> types = {"simple"};
    IslandSpeciationStrategy* s = new IslandSpeciationStrategy(
        k, 1, 0.7, 0.0, 0.3, seed, "", "", 0, 1, 0, 0, false, false, false, "", 0, false, types, 0, 0.0, 0, spec, 1,
        fallback, false
    );
    s->initialize_population(no_mutate);
    return s;
}

static void fill(IslandSpeciationStrategy* s, RNN_Genome* seed, const vector<int32_t>& which) {
    for (int32_t island : which) {
        RNN_Genome* g = seed->copy();
        g->set_group_id(island);
        g->set_generation_id(100 + island);
        s->insert_genome(g);
        delete g;
    }
}

static bool candidates_are(
    IslandSpeciationStrategy* s, int32_t island, const vector<int32_t>& expected, bool expected_widened
) {
    bool widened = !expected_widened;
    vector<int32_t> got = s->full_partner_candidates(island, &widened);
    return got == expected && widened == expected_widened;
}

static vector<int64_t> counters(IslandSpeciationStrategy* s) {
    // ",drawn,done,fallback_intra,fallback_mutation,widened"
    vector<int64_t> values;
    string v = s->get_run_summary_values();
    size_t pos = 0;
    while (pos < v.size()) {
        size_t next = v.find(',', pos + 1);
        values.push_back(std::stoll(v.substr(pos + 1, next == string::npos ? string::npos : next - pos - 1)));
        pos = next == string::npos ? v.size() : next;
    }
    return values;
}

static void test_candidates(RNN_Genome* seed) {
    Log::info("\n========== full_partner_candidates ==========\n");
    IslandSpeciationStrategy* fc = make_strategy(seed, 5, {"fully_connected"}, TopologyFallback::INTRA);
    fill(fc, seed, {0, 2, 3});
    check(candidates_are(fc, 0, {2, 3}, false), "fully_connected: every other full island, ascending");
    check(candidates_are(fc, 1, {0, 2, 3}, false), "fully_connected: a non-full island sees all full ones");
    delete fc;

    IslandSpeciationStrategy* ring = make_strategy(seed, 6, {"ring"}, TopologyFallback::INTRA);
    fill(ring, seed, {3});
    check(candidates_are(ring, 0, {}, false), "ring, intra fallback: no full neighbour, no widening");
    check(candidates_are(ring, 2, {3}, false), "ring: full neighbour 3 of island 2");
    check(candidates_are(ring, 4, {3}, false), "ring: full neighbour 3 of island 4");
    delete ring;

    IslandSpeciationStrategy* wide = make_strategy(seed, 6, {"ring"}, TopologyFallback::WIDEN);
    fill(wide, seed, {3});
    check(candidates_are(wide, 0, {3}, true), "ring, widen: island 0 reaches 3 at 3 hops");
    check(candidates_are(wide, 1, {3}, true), "ring, widen: island 1 reaches 3 at 2 hops");
    check(candidates_are(wide, 4, {3}, false), "ring, widen: a direct neighbour is not widened");
    fill(wide, seed, {5});
    check(candidates_are(wide, 0, {5}, false), "ring, widen: one hop first (5), not 3");
    delete wide;

    IslandSpeciationStrategy* none = make_strategy(seed, 4, {"none"}, TopologyFallback::WIDEN);
    fill(none, seed, {0, 1, 2, 3});
    check(candidates_are(none, 0, {}, false), "none, widen: nothing reachable");
    delete none;

    IslandSpeciationStrategy* star = make_strategy(seed, 5, {"star"}, TopologyFallback::WIDEN);
    fill(star, seed, {2, 3});
    check(candidates_are(star, 1, {2, 3}, true), "star, widen: leaf 1 reaches leaves 2, 3 through the empty hub");
    check(candidates_are(star, 0, {2, 3}, false), "star: hub sees full leaves");
    delete star;
}

// Generates n genomes with every island full and checks every crossover partner and the counters.
static void run_generation(
    RNN_Genome* seed, const string& label, int32_t k, const vector<string>& spec, TopologyFallback fallback,
    int32_t n, bool expect_crossover
) {
    IslandSpeciationStrategy* s = make_strategy(seed, k, spec, fallback);
    vector<int32_t> all;
    for (int32_t i = 0; i < k; i++) {
        all.push_back(i);
    }
    fill(s, seed, all);

    vector<std::pair<int32_t, int32_t>> parent_islands;
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover = [&](RNN_Genome* a, RNN_Genome* b) {
        parent_islands.push_back({a->get_group_id(), b->get_group_id()});
        return a->copy();
    };
    minstd_rand0 generator(12345);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);

    int32_t crossovers = 0, off_topology = 0;
    for (int32_t i = 0; i < n; i++) {
        parent_islands.clear();
        RNN_Genome* g = s->generate_genome(rng_0_1, generator, no_mutate, crossover);
        int32_t island = g->get_group_id();
        for (auto& p : parent_islands) {
            crossovers++;
            int32_t other = p.first == island ? p.second : p.first;
            const vector<int32_t>& nb = s->get_topology().neighbors(island);
            if (std::find(nb.begin(), nb.end(), other) == nb.end()) {
                off_topology++;
            }
        }
        delete g;
    }
    vector<int64_t> c = counters(s);  // drawn, done, fb_intra, fb_mutation, widened
    Log::info(
        "%s: drawn %lld done %lld fb_intra %lld fb_mutation %lld widened %lld, crossovers %d\n", label.c_str(),
        (long long) c[0], (long long) c[1], (long long) c[2], (long long) c[3], (long long) c[4], crossovers
    );
    check(c.size() == 5, label + ": five counters");
    check(c[0] == c[1] + c[2] + c[3], label + ": drawn = done + fallback intra + fallback mutation");
    check(c[0] > 0, label + ": inter-island crossover was drawn");
    check(off_topology == 0, label + ": every crossover partner is a listed neighbour");
    check(c[1] == crossovers, label + ": every done inter-island crossover called crossover once");
    if (expect_crossover) {
        check(c[1] == c[0], label + ": every draw had a full neighbour");
    } else {
        // one-genome islands: intra fallback cannot run, so it is mutation
        check(c[1] == 0 && c[3] == c[0] && crossovers == 0, label + ": every draw fell back to mutation");
    }
    delete s;
}

// T0 redirect under a topology: one-genome islands with an intra-island share (only reachable this
// way; --island_size 1 sets the intra rate to 0). Generates from island 0 only.
static void run_redirect(
    RNN_Genome* seed, const string& label, const vector<int32_t>& full, TopologyFallback fallback,
    int32_t expected_partner, bool expect_widened
) {
    vector<string> types = {"simple"};
    IslandSpeciationStrategy* s = new IslandSpeciationStrategy(
        6, 1, 0.7, 0.2, 0.1, seed, "", "", 0, 1, 0, 0, false, false, false, "", 0, false, types, 0, 0.0, 0, {"ring"}, 1,
        fallback, false
    );
    s->initialize_population(no_mutate);
    fill(s, seed, full);

    int32_t crossovers = 0, wrong_partner = 0;
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover = [&](RNN_Genome* a, RNN_Genome* b) {
        crossovers++;
        int32_t other = a->get_group_id() == 0 ? b->get_group_id() : a->get_group_id();
        if (other != expected_partner) {
            wrong_partner++;
        }
        return a->copy();
    };
    minstd_rand0 generator(777);
    uniform_real_distribution<double> rng_0_1(0.0, 1.0);
    for (int32_t i = 0; i < 300; i++) {
        delete s->generate_for_filled_island(rng_0_1, generator, no_mutate, crossover);
    }
    vector<int64_t> c = counters(s);
    int32_t to_inter = s->get_intra_redirected_inter(), to_mutation = s->get_intra_redirected_mutation();
    Log::info(
        "%s: redirected to inter %d, to mutation %d; inter drawn %lld done %lld widened %lld fb_mutation %lld\n",
        label.c_str(), to_inter, to_mutation, (long long) c[0], (long long) c[1], (long long) c[4], (long long) c[3]
    );
    check(c[0] == c[1] + c[2] + c[3], label + ": drawn = done + fallbacks");
    if (expected_partner < 0) {
        check(to_inter == 0 && to_mutation > 0, label + ": intra draws redirected to mutation (no full neighbour)");
        check(crossovers == 0 && c[1] == 0 && c[3] == c[0], label + ": no crossover, inter draws fell back to mutation");
    } else {
        check(to_inter > 0 && to_mutation == 0, label + ": intra draws redirected to inter-island crossover");
        check(wrong_partner == 0, label + ": every partner is the expected island");
        check(crossovers == c[1] + to_inter, label + ": crossovers = inter done + redirected (redirects not in Inter_Done)");
        check(expect_widened ? c[4] == c[1] : c[4] == 0, label + ": widened count");
    }
    delete s;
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
        arguments.push_back("island_topology_test_output");
    }
    Log::initialize(arguments);
    Log::set_id("test_island_topology");

    WeightRules* weight_rules = new WeightRules();
    vector<string> inputs = {"in1"};
    vector<string> outputs = {"out1"};
    RNN_Genome* seed = create_ff(inputs, 1, 2, outputs, 1, weight_rules);
    seed->initialize_randomly();

    test_candidates(seed);
    run_generation(seed, "ring 6", 6, {"ring"}, TopologyFallback::INTRA, 300, true);
    run_generation(seed, "torus 3 3", 9, {"torus", "3", "3"}, TopologyFallback::INTRA, 300, true);
    run_generation(seed, "random 2 3", 9, {"random", "2", "3"}, TopologyFallback::INTRA, 300, true);
    run_generation(seed, "fully_connected 5", 5, {"fully_connected"}, TopologyFallback::INTRA, 300, true);
    run_generation(seed, "none, intra", 5, {"none"}, TopologyFallback::INTRA, 300, false);
    run_generation(seed, "none, mutation", 5, {"none"}, TopologyFallback::MUTATION, 300, false);
    run_generation(seed, "none, widen", 5, {"none"}, TopologyFallback::WIDEN, 300, false);

    run_redirect(seed, "redirect, ring, only non-neighbour 3 full", {0, 3}, TopologyFallback::INTRA, -1, false);
    run_redirect(seed, "redirect, ring, neighbour 1 full", {0, 1, 3}, TopologyFallback::INTRA, 1, false);
    run_redirect(seed, "redirect, ring + widen, only 3 full", {0, 3}, TopologyFallback::WIDEN, 3, true);

    Log::warning("test_island_topology: %d passed, %d failed\n", g_pass, g_fail);
    delete seed;
    delete weight_rules;
    Log::release_id("test_island_topology");
    return g_fail == 0 ? 0 : 1;
}
