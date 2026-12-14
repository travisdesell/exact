// Unit tests for NicheTopology. The first sections port EXAQC's tests/test_topology.py case by
// case (same names, minus the test_ prefix); the later ones cover the EXAMM additions (mesh alias,
// torus, lattice against the SOM's mating pool, none, file, hops, write_csv).

#include <algorithm>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>
using std::set;
using std::string;
using std::to_string;
using std::vector;

#include "common/arguments.hxx"
#include "common/files.hxx"
#include "common/log.hxx"
#include "examm/niche_topology.hxx"
#include "examm/som_speciation_strategy.hxx"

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

static NicheTopology build(const vector<string>& spec, int32_t k, uint32_t seed = 1) {
    return NicheTopology::build_or_throw(spec, k, seed);
}

// Returns the error message, or "" if the spec built.
static string build_error(const vector<string>& spec, int32_t k, uint32_t seed = 1) {
    try {
        NicheTopology::build_or_throw(spec, k, seed);
        return "";
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
}

static void check_error(const vector<string>& spec, int32_t k, const string& expected, const string& label) {
    string message = build_error(spec, k);
    check(message == expected, label + " (got: '" + message + "')");
}

static set<int32_t> as_set(const vector<int32_t>& v) {
    return set<int32_t>(v.begin(), v.end());
}

static set<int32_t> all_but(int32_t k, int32_t self) {
    set<int32_t> s;
    for (int32_t i = 0; i < k; i++) {
        if (i != self) {
            s.insert(i);
        }
    }
    return s;
}

static bool no_self_loops(const NicheTopology& t) {
    for (int32_t i = 0; i < t.size(); i++) {
        const vector<int32_t>& n = t.neighbors(i);
        if (std::find(n.begin(), n.end(), i) != n.end()) {
            return false;
        }
    }
    return true;
}

static bool no_duplicates(const NicheTopology& t) {
    for (int32_t i = 0; i < t.size(); i++) {
        if (as_set(t.neighbors(i)).size() != t.neighbors(i).size()) {
            return false;
        }
    }
    return true;
}

static bool symmetric(const NicheTopology& t) {
    for (int32_t a = 0; a < t.size(); a++) {
        for (int32_t b : t.neighbors(a)) {
            const vector<int32_t>& back = t.neighbors(b);
            if (std::find(back.begin(), back.end(), a) == back.end()) {
                return false;
            }
        }
    }
    return true;
}

static bool sorted_lists(const NicheTopology& t) {
    for (int32_t i = 0; i < t.size(); i++) {
        if (!std::is_sorted(t.neighbors(i).begin(), t.neighbors(i).end())) {
            return false;
        }
    }
    return true;
}

// One component when edges are treated as undirected (EXAQC's assert_connected).
static bool connected_undirected(const NicheTopology& t) {
    int32_t k = t.size();
    vector<set<int32_t> > undirected(k);
    for (int32_t a = 0; a < k; a++) {
        for (int32_t b : t.neighbors(a)) {
            undirected[a].insert(b);
            undirected[b].insert(a);
        }
    }
    vector<bool> reached(k, false);
    vector<int32_t> frontier = {0};
    reached[0] = true;
    while (!frontier.empty()) {
        int32_t c = frontier.back();
        frontier.pop_back();
        for (int32_t n : undirected[c]) {
            if (!reached[n]) {
                reached[n] = true;
                frontier.push_back(n);
            }
        }
    }
    return std::find(reached.begin(), reached.end(), false) == reached.end();
}

// Every niche reachable from every other along directed edges.
static bool strongly_connected(const NicheTopology& t) {
    for (int32_t a = 0; a < t.size(); a++) {
        for (int32_t b = 0; b < t.size(); b++) {
            if (t.hops(a, b) < 0) {
                return false;
            }
        }
    }
    return true;
}

static bool same_graph(const NicheTopology& a, const NicheTopology& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (int32_t i = 0; i < a.size(); i++) {
        if (a.neighbors(i) != b.neighbors(i)) {
            return false;
        }
    }
    return true;
}

static bool all_have_neighbors(const NicheTopology& t) {
    for (int32_t i = 0; i < t.size(); i++) {
        if (t.neighbors(i).empty()) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Ported from EXAQC tests/test_topology.py
// ---------------------------------------------------------------------------------------------

static void test_fully_connected() {
    NicheTopology t4 = build({"fully_connected"}, 4);
    bool every_other = true;
    for (int32_t i = 0; i < 4; i++) {
        every_other = every_other && as_set(t4.neighbors(i)) == all_but(4, i);
    }
    check(every_other, "fully_connected_connects_every_other_island");

    // EXAQC's default argument is fully_connected; here the default is the caller's (T2 flags),
    // so check the explicit spec on 3 niches instead.
    NicheTopology t3 = build({"fully_connected"}, 3);
    bool three = true;
    for (int32_t i = 0; i < 3; i++) {
        three = three && as_set(t3.neighbors(i)) == all_but(3, i);
    }
    check(three, "fully_connected_is_the_default (explicit, k = 3)");

    NicheTopology t5 = build({"fully_connected"}, 5);
    check(
        no_self_loops(t5) && no_duplicates(t5) && symmetric(t5) && !t5.is_directed(),
        "fully_connected_has_no_self_loops_or_duplicates"
    );

    check(build({"fully_connected"}, 1).neighbors(0).empty(), "fully_connected_single_island_has_no_neighbors");
}

static void test_ring() {
    int32_t n = 5;
    NicheTopology t = build({"ring"}, n);
    bool ok = true;
    for (int32_t i = 0; i < n; i++) {
        ok = ok && as_set(t.neighbors(i)) == set<int32_t>{(i - 1 + n) % n, (i + 1) % n};
    }
    check(ok, "ring_connects_each_island_to_its_two_neighbors");

    NicheTopology t6 = build({"ring"}, 6);
    bool degree_two = true;
    for (int32_t i = 0; i < 6; i++) {
        degree_two = degree_two && t6.neighbors(i).size() == 2;
    }
    check(
        no_self_loops(t6) && no_duplicates(t6) && symmetric(t6) && degree_two,
        "ring_is_symmetric_without_self_loops_or_duplicates"
    );

    NicheTopology t2 = build({"ring"}, 2);
    check(
        no_self_loops(t2) && no_duplicates(t2) && t2.neighbors(0) == vector<int32_t>{1}
            && t2.neighbors(1) == vector<int32_t>{0},
        "ring_two_islands_has_no_duplicate_edges (k = 2: one edge)"
    );

    // Ring at k = 1 and k = 3 (task T1).
    check(build({"ring"}, 1).neighbors(0).empty(), "ring k = 1 has no edges");
    NicheTopology t3 = build({"ring"}, 3);
    check(
        t3.neighbors(0) == vector<int32_t>{1, 2} && t3.neighbors(1) == vector<int32_t>{0, 2}
            && t3.neighbors(2) == vector<int32_t>{0, 1} && t3.edge_count() == 6,
        "ring k = 3 is a triangle"
    );
}

static void test_star() {
    NicheTopology t = build({"star"}, 5);
    check(as_set(t.neighbors(0)) == set<int32_t>{1, 2, 3, 4}, "star_center_connects_to_all_others");
    bool leaves = true;
    for (int32_t i = 1; i < 5; i++) {
        leaves = leaves && t.neighbors(i) == vector<int32_t>{0};
    }
    check(leaves, "star_leaves_connect_only_to_center");
    check(no_self_loops(t) && no_duplicates(t) && symmetric(t), "star_is_symmetric_without_self_loops");
}

static void test_2d_mesh() {
    NicheTopology t = build({"2d_mesh", "3", "3"}, 9);
    check(
        as_set(t.neighbors(4)) == set<int32_t>{1, 3, 5, 7} && as_set(t.neighbors(0)) == set<int32_t>{1, 3}
            && as_set(t.neighbors(8)) == set<int32_t>{5, 7},
        "2d_mesh_grid_adjacency"
    );

    NicheTopology t23 = build({"2d_mesh", "2", "3"}, 6);
    check(no_self_loops(t23) && no_duplicates(t23) && symmetric(t23), "2d_mesh_is_symmetric_without_self_loops");
    // Orientation on a non-square mesh: 2 rows of 3 (index = x * y_dim + y).
    check(
        t23.neighbors(0) == vector<int32_t>{1, 3} && t23.neighbors(1) == vector<int32_t>{0, 2, 4}
            && t23.neighbors(5) == vector<int32_t>{2, 4},
        "2d_mesh 2 3 is two rows of three"
    );

    check_error(
        {"2d_mesh", "4"}, 4, "2d_mesh topology requires 2 additional argument(s): <x_dim> <y_dim>",
        "2d_mesh_requires_two_arguments"
    );
    check_error(
        {"2d_mesh", "2", "x"}, 4,
        "2d_mesh topology requires y_dim to be a non-negative integer, but found y_dim: x",
        "2d_mesh_requires_integer_arguments"
    );
    check_error(
        {"2d_mesh", "-1", "2"}, 4,
        "2d_mesh topology requires x_dim to be a non-negative integer, but found x_dim: -1",
        "2d_mesh rejects a negative dimension"
    );
    check_error(
        {"2d_mesh", "2", "2"}, 5, "2d_mesh requires x_dim (2) * y_dim (2) == n_islands (5)",
        "2d_mesh_dimensions_must_match_island_count"
    );
}

static void test_tree() {
    NicheTopology t = build({"tree", "2"}, 7);
    check(
        as_set(t.neighbors(0)) == set<int32_t>{1, 2} && as_set(t.neighbors(1)) == set<int32_t>{0, 3, 4}
            && as_set(t.neighbors(2)) == set<int32_t>{0, 5, 6} && as_set(t.neighbors(3)) == set<int32_t>{1}
            && as_set(t.neighbors(6)) == set<int32_t>{2},
        "tree_binary_parent_child_links"
    );
    check(no_self_loops(t) && no_duplicates(t) && symmetric(t), "tree_is_symmetric_without_self_loops");
    check_error(
        {"tree"}, 7, "tree topology requires 1 additional argument(s): <n_children>",
        "tree_requires_one_integer_argument (missing)"
    );
    check_error(
        {"tree", "x"}, 7, "tree topology requires n_children to be a non-negative integer, but found n_children: x",
        "tree_requires_one_integer_argument (not an integer)"
    );
    check(build({"tree", "0"}, 4).edge_count() == 0, "tree 0 is legal and has no edges");
}

static void test_random() {
    int32_t min_edges = 2, max_edges = 4;
    NicheTopology t = build({"random", to_string(min_edges), to_string(max_edges)}, 8, 0);
    bool bounds = true;
    for (int32_t i = 0; i < 8; i++) {
        int32_t d = (int32_t) t.neighbors(i).size();
        bounds = bounds && d >= min_edges && d <= max_edges;
    }
    check(bounds, "random_out_degree_within_bounds");

    check(no_self_loops(build({"random", "2", "4"}, 8, 1)), "random_has_no_self_loops");

    NicheTopology t2 = build({"random", "2", "4"}, 8, 2);
    bool reach_all = true;
    for (int32_t b = 0; b < 8; b++) {
        reach_all = reach_all && t2.hops(0, b) >= 0;
    }
    check(reach_all, "random_ring_guarantees_reachability");

    check_error(
        {"random", "2"}, 8, "random topology requires 2 additional argument(s): <min_edges> <max_edges>",
        "random_requires_two_integer_arguments (missing)"
    );
    check_error(
        {"random", "2", "y"}, 8,
        "random topology requires max_edges to be a non-negative integer, but found max_edges: y",
        "random_requires_two_integer_arguments (not an integer)"
    );
    check_error({"random", "4", "2"}, 8, "random requires max_edges (2) >= min_edges (4)", "random_rejects_max_less_than_min");
    check_error(
        {"random", "2", "4"}, 4, "random requires max_edges (4) < n_islands (4)",
        "random_rejects_max_edges_at_least_island_count"
    );
    check_error({"random", "0", "2"}, 8, "random requires min_edges (0) >= 1", "random rejects min_edges 0");

    // Extra checks: strong connectivity and degree bounds over many seeds, ring edge always present,
    // no duplicates, and the seed alone fixes the graph.
    bool all_ok = true;
    for (uint32_t seed = 0; seed < 25; seed++) {
        NicheTopology r = build({"random", "2", "4"}, 8, seed);
        all_ok = all_ok && connected_undirected(r) && all_have_neighbors(r) && strongly_connected(r)
                 && no_duplicates(r) && no_self_loops(r);
        for (int32_t i = 0; i < 8; i++) {
            const vector<int32_t>& n = r.neighbors(i);
            all_ok = all_ok && std::find(n.begin(), n.end(), (i + 1) % 8) != n.end();
            all_ok = all_ok && (int32_t) n.size() >= 2 && (int32_t) n.size() <= 4;
        }
    }
    check(all_ok, "random_leaves_no_disconnected_islands (25 seeds, strongly connected, ring kept, degree 2..4)");

    check(same_graph(build({"random", "2", "4"}, 8, 7), build({"random", "2", "4"}, 8, 7)), "random: same seed, same graph");
    bool some_differ = false;
    for (uint32_t seed = 1; seed < 10 && !some_differ; seed++) {
        some_differ = !same_graph(build({"random", "2", "4"}, 8, 0), build({"random", "2", "4"}, 8, seed));
    }
    check(some_differ, "random: different seeds give different graphs");

    bool directed_seen = false;
    for (uint32_t seed = 0; seed < 25 && !directed_seen; seed++) {
        directed_seen = build({"random", "2", "4"}, 8, seed).is_directed();
    }
    check(directed_seen, "random graphs are directed");

    check(build({"random", "1", "1"}, 6, 3).is_directed(), "random 1 1 is exactly the directed ring");
    check(build({"random", "1", "1"}, 6, 3).neighbors(5) == vector<int32_t>{0}, "random 1 1: 5 -> 0 only");
}

static void test_cross_topology() {
    vector<vector<string> > specs = {
        {"fully_connected"}, {"ring"}, {"star"}, {"2d_mesh", "2", "3"}, {"tree", "2"}
    };
    for (const vector<string>& spec : specs) {
        NicheTopology t = build(spec, 6);
        check(no_self_loops(t), "no_topology_creates_a_self_loop: " + t.name());
        check(
            connected_undirected(t) && all_have_neighbors(t) && symmetric(t) && !t.is_directed(),
            "no_topology_leaves_disconnected_islands (and symmetric): " + t.name()
        );
    }
    check_error({"hypercube"}, 4, "Unknown island topology specified: hypercube", "unknown topology is rejected");
}

// ---------------------------------------------------------------------------------------------
// EXAMM additions
// ---------------------------------------------------------------------------------------------

static void test_mesh_alias_and_names() {
    check(same_graph(build({"mesh", "2", "3"}, 6), build({"2d_mesh", "2", "3"}, 6)), "mesh is 2d_mesh");
    check(build({"2d_mesh", "2", "3"}, 6).name() == "mesh 2 3", "2d_mesh is named mesh");
    check(build({"lattice", "3", "3", "1"}, 9).name() == "lattice 3 3 1 wrap", "lattice name makes wrap explicit");
    check(build({"random", "02", "3"}, 8).name() == "random 2 3", "names are canonical integers");
    check(build({"ring", "ignored"}, 4).name() == "ring", "ring ignores extra arguments, as in EXAQC");
    check_error(
        {"mesh", "2", "2"}, 5, "mesh requires x_dim (2) * y_dim (2) == n_islands (5)", "mesh mismatch message uses mesh"
    );
    check_error({}, 4, "No topology specified", "empty spec is rejected");
    check_error({"ring"}, 0, "A niche topology needs at least one niche (got 0)", "k = 0 is rejected");

    // Building is idempotent: the same spec twice gives the same graph.
    vector<vector<string> > specs = {{"star"}, {"tree", "3"}, {"torus", "3", "4"}, {"lattice", "5", "2", "2", "bounded"}};
    bool idempotent = true;
    for (const vector<string>& spec : specs) {
        idempotent = idempotent && same_graph(build(spec, 10 + (spec[0] == "torus" ? 2 : 0)), build(spec, 10 + (spec[0] == "torus" ? 2 : 0)));
    }
    check(idempotent, "building is idempotent");
}

static void test_torus() {
    NicheTopology t = build({"torus", "3", "3"}, 9);
    bool four = true;
    for (int32_t i = 0; i < 9; i++) {
        four = four && t.neighbors(i).size() == 4;
    }
    check(four && symmetric(t) && no_self_loops(t), "torus 3 3: every niche has 4 neighbours");
    check(t.neighbors(0) == vector<int32_t>{1, 2, 3, 6}, "torus 3 3: corner 0 wraps to 2 and 6");
    check(t.neighbors(4) == vector<int32_t>{1, 3, 5, 7}, "torus 3 3: centre as mesh");

    check(same_graph(build({"lattice", "3", "3", "1", "wrap"}, 9), t), "lattice 3 3 1 wrap equals torus 3 3");
    check(same_graph(build({"lattice", "3", "3", "1"}, 9), t), "lattice 3 3 1 (default wrap) equals torus 3 3");

    // Non-square: torus x y is x rows of y columns, i.e. lattice y x 1 wrap; mesh x y likewise.
    check(same_graph(build({"torus", "3", "4"}, 12), build({"lattice", "4", "3", "1", "wrap"}, 12)), "torus 3 4 = lattice 4 3 1 wrap");
    check(same_graph(build({"mesh", "3", "4"}, 12), build({"lattice", "4", "3", "1", "bounded"}, 12)), "mesh 3 4 = lattice 4 3 1 bounded");
    NicheTopology t34 = build({"torus", "3", "4"}, 12);
    check(t34.neighbors(0) == vector<int32_t>{1, 3, 4, 8}, "torus 3 4: 0 wraps to 3 (row end) and 8 (column end)");

    // A dimension of 2 wraps onto the same niche (no duplicates); a dimension of 1 onto itself.
    NicheTopology t22 = build({"torus", "2", "2"}, 4);
    check(t22.neighbors(0) == vector<int32_t>{1, 2} && no_duplicates(t22), "torus 2 2 has 2 neighbours, no duplicates");
    NicheTopology t14 = build({"torus", "1", "4"}, 4);
    check(same_graph(t14, build({"ring"}, 4)) && no_self_loops(t14), "torus 1 4 is a ring, no self-loops");
    check(build({"torus", "1", "1"}, 1).neighbors(0).empty(), "torus 1 1 has no edges");

    check_error({"torus", "3"}, 9, "torus topology requires 2 additional argument(s): <x_dim> <y_dim>", "torus needs two arguments");
    check_error({"torus", "2", "2"}, 9, "torus requires x_dim (2) * y_dim (2) == n_niches (9)", "torus dimensions must match k");
}

static void test_lattice() {
    NicheTopology bounded = build({"lattice", "3", "3", "1", "bounded"}, 9);
    check(same_graph(bounded, build({"mesh", "3", "3"}, 9)), "lattice 3 3 1 bounded equals mesh 3 3");
    check(build({"lattice", "3", "3", "2", "wrap"}, 9).edge_count() == 72, "lattice 3 3 2 wrap is fully connected");
    check(build({"lattice", "3", "3", "0"}, 9).edge_count() == 0, "lattice radius 0 has no edges");
    check(
        build({"lattice", "5", "1", "2", "bounded"}, 5).neighbors(0) == vector<int32_t>{1, 2},
        "lattice 5 1 2 bounded: niche 0 reaches 1 and 2"
    );

    check_error(
        {"lattice", "3", "3"}, 9,
        "lattice topology requires 3 or 4 additional argument(s): <width> <height> <radius> [wrap|bounded]",
        "lattice needs 3 or 4 arguments"
    );
    check_error(
        {"lattice", "3", "3", "r"}, 9, "lattice topology requires radius to be a non-negative integer, but found radius: r",
        "lattice radius must be an integer"
    );
    check_error(
        {"lattice", "3", "3", "1", "donut"}, 9,
        "lattice topology requires its fourth argument to be wrap or bounded, but found: donut", "lattice mode is checked"
    );
    check_error(
        {"lattice", "4", "3", "1"}, 9, "lattice requires width (4) * height (3) == n_niches (9)",
        "lattice dimensions must match k"
    );

    // Against the SOM's mating pool with every unit occupied, for every target and every radius
    // the SOM loop can use (1..diameter; above it mating_pool_units returns an empty pool).
    vector<std::pair<int32_t, int32_t> > shapes = {{3, 3}, {4, 3}, {3, 4}, {5, 2}, {1, 4}, {4, 1}, {2, 2}, {6, 5}, {1, 1}};
    bool all_match = true;
    int32_t comparisons = 0;
    for (auto [width, height] : shapes) {
        int32_t k = width * height;
        vector<int32_t> occupied(k, 1);
        for (bool wrap : {true, false}) {
            int32_t diameter = wrap ? (height / 2 + width / 2) : (height - 1 + width - 1);
            for (int32_t r = 1; r <= std::max(diameter, 1); r++) {
                NicheTopology lattice = build(
                    {"lattice", to_string(width), to_string(height), to_string(r), wrap ? "wrap" : "bounded"}, k
                );
                for (int32_t target = 0; target < k; target++) {
                    int32_t used = 0;
                    vector<int32_t> pool =
                        SomSpeciationStrategy::mating_pool_units(target, r, occupied, width, height, wrap, &used);
                    comparisons++;
                    if (pool != lattice.neighbors(target) || (!pool.empty() && used != r)) {
                        all_match = false;
                        Log::error(
                            "lattice %d %d %d %s, target %d: SOM pool has %d units, lattice %d\n", width, height, r,
                            wrap ? "wrap" : "bounded", target, (int32_t) pool.size(),
                            (int32_t) lattice.neighbors(target).size()
                        );
                    }
                }
            }
        }
    }
    check(
        all_match && comparisons > 0,
        "lattice w h r matches SomSpeciationStrategy::mating_pool_units (" + to_string(comparisons) + " pools)"
    );
}

static void test_none() {
    NicheTopology t = build({"none"}, 5);
    check(t.edge_count() == 0 && !t.is_directed() && t.name() == "none", "none has no edges");
    check(t.hops(0, 1) == -1 && t.hops(2, 2) == 0 && t.within_hops(0, 10).empty(), "none: nothing is reachable");
    check_error({"none", "1"}, 5, "none topology takes no additional arguments", "none takes no arguments");
}

static void test_hops() {
    NicheTopology ring = build({"ring"}, 8);
    check(ring.hops(0, 0) == 0 && ring.hops(0, 1) == 1 && ring.hops(0, 4) == 4 && ring.hops(0, 7) == 1, "ring 8 hops");
    check(ring.within_hops(0, 2) == vector<int32_t>{1, 2, 6, 7}, "ring 8 within 2 hops of 0");
    check(ring.within_hops(0, 0).empty() && ring.within_hops(0, -1).empty(), "within_hops below 1 is empty");
    check(ring.within_hops(3, 100).size() == 7, "within_hops past the diameter is every other niche");

    NicheTopology star = build({"star"}, 6);
    check(star.hops(1, 2) == 2 && star.hops(0, 5) == 1, "star hops through the hub");

    // Directed: random 1 1 is the directed ring, so going back takes k - 1 hops.
    NicheTopology directed = build({"random", "1", "1"}, 5);
    check(directed.hops(0, 1) == 1 && directed.hops(1, 0) == 4, "directed ring hops follow edge direction");

    // On a torus, hops equal the lattice's Manhattan distance, so within_hops(h) = lattice radius h.
    NicheTopology torus = build({"torus", "5", "4"}, 20);
    bool matches = true;
    for (int32_t h = 1; h <= 4; h++) {
        NicheTopology lattice = build({"lattice", "4", "5", to_string(h), "wrap"}, 20);
        for (int32_t u = 0; u < 20; u++) {
            matches = matches && torus.within_hops(u, h) == lattice.neighbors(u);
        }
    }
    check(matches, "torus within_hops(h) equals lattice radius h");

    NicheTopology split = NicheTopology::build_or_throw({"tree", "0"}, 3, 1);
    check(split.hops(0, 2) == -1, "unreachable niche gives -1");
}

static void test_file_and_csv(const string& output_directory) {
    vector<std::pair<vector<string>, int32_t> > cases = {
        {{"random", "2", "4"}, 9}, {{"torus", "3", "3"}, 9}, {{"star"}, 5}, {{"tree", "2"}, 7}, {{"none"}, 3}
    };
    for (auto& [spec, k] : cases) {
        NicheTopology original = build(spec, k, 11);
        string path = output_directory + "/topology_" + spec[0] + ".csv";
        original.write_csv(path);
        NicheTopology loaded = build({"file", path}, k);
        check(
            same_graph(original, loaded) && loaded.is_directed() == original.is_directed() && loaded.name() == "file " + path,
            "write_csv then file round-trips: " + original.name()
        );
    }

    std::ifstream in(output_directory + "/topology_star.csv");
    string header, row;
    std::getline(in, header);
    std::getline(in, row);
    check(header == "niche,neighbor" && row == "0,1", "write_csv header and first row");

    string hand = output_directory + "/hand_made.csv";
    {
        std::ofstream out(hand);
        out << "# a small hand-made graph\n\n0,1\n1, 2\n2,0\n0,1\n";
    }
    NicheTopology h = build({"file", hand}, 4);
    check(
        h.neighbors(0) == vector<int32_t>{1} && h.neighbors(1) == vector<int32_t>{2} && h.neighbors(2) == vector<int32_t>{0}
            && h.neighbors(3).empty() && h.is_directed(),
        "file without header: comments, blanks, spaces, duplicates; niche 3 isolated"
    );

    string out_of_range = output_directory + "/out_of_range.csv";
    {
        std::ofstream out(out_of_range);
        out << "niche,neighbor\n0,5\n";
    }
    check_error(
        {"file", out_of_range}, 4, "file topology: line 2 of " + out_of_range + " names a niche outside 0..3: 0,5",
        "file rejects a niche out of range"
    );

    string self_loop = output_directory + "/self_loop.csv";
    {
        std::ofstream out(self_loop);
        out << "1,1\n";
    }
    check_error(
        {"file", self_loop}, 4, "file topology: line 1 of " + self_loop + " connects niche 1 to itself",
        "file rejects a self-loop"
    );

    string garbage = output_directory + "/garbage.csv";
    {
        std::ofstream out(garbage);
        out << "niche,neighbor\n0;1\n";
    }
    check_error(
        {"file", garbage}, 4,
        "file topology expects 'niche,neighbor' rows of non-negative integers, but line 2 of " + garbage + " is: 0;1",
        "file rejects a malformed row"
    );

    check_error(
        {"file", output_directory + "/missing.csv"}, 4, "file topology could not open " + output_directory + "/missing.csv",
        "file reports a missing file"
    );
    check_error({"file"}, 4, "file topology requires 1 additional argument(s): <path>", "file needs a path");
}

static void test_invariants() {
    vector<std::pair<vector<string>, int32_t> > cases = {
        {{"fully_connected"}, 7}, {{"ring"}, 7}, {{"star"}, 7}, {{"mesh", "2", "4"}, 8}, {{"tree", "3"}, 11},
        {{"random", "2", "5"}, 10}, {{"torus", "4", "4"}, 16}, {{"lattice", "5", "3", "2", "bounded"}, 15}, {{"none"}, 4}
    };
    bool ok = true;
    for (auto& [spec, k] : cases) {
        NicheTopology t = build(spec, k, 5);
        ok = ok && sorted_lists(t) && no_self_loops(t) && no_duplicates(t) && t.size() == k;
        if (spec[0] != "random") {
            ok = ok && symmetric(t) && !t.is_directed();
        }
    }
    check(ok, "every builder: sorted, no self-loops, no duplicates; all but random symmetric");

    // Degrees of each builder.
    check(build({"fully_connected"}, 7).edge_count() == 42, "fully_connected 7: 42 directed edges");
    check(build({"ring"}, 7).edge_count() == 14, "ring 7: 14");
    check(build({"star"}, 7).edge_count() == 12, "star 7: 12");
    check(build({"mesh", "3", "4"}, 12).edge_count() == 2 * 17, "mesh 3 4: 17 undirected edges");
    check(build({"tree", "3"}, 11).edge_count() == 20, "tree 3 over 11: 10 undirected edges");
    check(build({"torus", "4", "5"}, 20).edge_count() == 80, "torus 4 5: degree 4");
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
        arguments.push_back("niche_topology_test_output");
    }
    Log::initialize(arguments);
    Log::set_id("test_niche_topology");
    string output_directory;
    get_argument(arguments, "--output_directory", true, output_directory);
    mkpath(output_directory.c_str(), 0777);

    test_fully_connected();
    test_ring();
    test_star();
    test_2d_mesh();
    test_tree();
    test_random();
    test_cross_topology();
    test_mesh_alias_and_names();
    test_torus();
    test_lattice();
    test_none();
    test_hops();
    test_file_and_csv(output_directory);
    test_invariants();

    Log::warning("test_niche_topology: %d passed, %d failed\n", g_pass, g_fail);
    Log::release_id("test_niche_topology");
    return g_fail == 0 ? 0 : 1;
}
