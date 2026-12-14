#include "examm/niche_topology.hxx"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <random>
#include <sstream>
using std::invalid_argument;
using std::minstd_rand0;
using std::to_string;

#include "common/log.hxx"

namespace {

[[noreturn]] void fail(const string& message) {
    throw invalid_argument(message);
}

// Python's str.isdigit on ASCII: non-empty and digits only, so "-1", "x" and "" are rejected.
bool is_digits(const string& value) {
    if (value.empty()) {
        return false;
    }
    for (char c : value) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    return true;
}

// EXAQC's _parse_int_args: exactly names.size() non-negative integers, same messages.
vector<int32_t> parse_int_args(const vector<string>& args, const vector<string>& names, const string& topology_name) {
    if (args.size() != names.size()) {
        string expected;
        for (size_t i = 0; i < names.size(); i++) {
            expected += (i > 0 ? " <" : "<") + names[i] + ">";
        }
        fail(
            topology_name + " topology requires " + to_string(names.size()) + " additional argument(s): " + expected
        );
    }
    vector<int32_t> values;
    for (size_t i = 0; i < names.size(); i++) {
        // Values past int32 are rejected with the same message rather than overflowing.
        if (!is_digits(args[i]) || args[i].size() > 10 || std::stoll(args[i]) > INT32_MAX) {
            fail(
                topology_name + " topology requires " + names[i] + " to be a non-negative integer, but found "
                + names[i] + ": " + args[i]
            );
        }
        values.push_back((int32_t) std::stoll(args[i]));
    }
    return values;
}

// Same offsets as SomSpeciationStrategy::lattice_manhattan (row-major, shortest way round on a
// torus), copied so this module does not depend on the SOM.
int32_t lattice_manhattan(int32_t a, int32_t b, int32_t width, int32_t height, bool wrap) {
    int32_t dr = std::abs(a / width - b / width);
    int32_t dc = std::abs(a % width - b % width);
    if (wrap) {
        dr = std::min(dr, height - dr);
        dc = std::min(dc, width - dc);
    }
    return dr + dc;
}

void connect_lattice(vector<vector<int32_t> >& adjacency, int32_t width, int32_t height, int32_t radius, bool wrap) {
    int32_t k = (int32_t) adjacency.size();
    for (int32_t a = 0; a < k; a++) {
        for (int32_t u = 0; u < k; u++) {
            if (u != a && lattice_manhattan(a, u, width, height, wrap) <= radius) {
                adjacency[a].push_back(u);
            }
        }
    }
}

string trim(const string& s) {
    size_t begin = s.find_first_not_of(" \t\r\n");
    if (begin == string::npos) {
        return "";
    }
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

}  // namespace

NicheTopology::NicheTopology() : number_niches(0), seed(1), directed(false) {
}

NicheTopology NicheTopology::build(const vector<string>& spec, int32_t number_niches, uint32_t seed) {
    try {
        NicheTopology topology = build_or_throw(spec, number_niches, seed);
        Log::info(
            "Niche topology '%s' over %d niches: %ld directed edges, %s\n", topology.name().c_str(), number_niches,
            (long) topology.edge_count(), topology.is_directed() ? "directed" : "undirected"
        );
        return topology;
    } catch (const invalid_argument& e) {
        Log::fatal("%s\n", e.what());
        exit(1);
    }
}

NicheTopology NicheTopology::build_or_throw(const vector<string>& spec, int32_t number_niches, uint32_t seed) {
    if (spec.empty()) {
        fail("No topology specified");
    }
    if (number_niches < 1) {
        fail("A niche topology needs at least one niche (got " + to_string(number_niches) + ")");
    }

    NicheTopology topology;
    topology.number_niches = number_niches;
    topology.seed = seed;
    topology.adjacency.assign(number_niches, vector<int32_t>());
    vector<vector<int32_t> >& adj = topology.adjacency;
    const int32_t k = number_niches;

    const string& type = spec[0];
    vector<string> args(spec.begin() + 1, spec.end());

    // As in EXAQC, fully_connected, ring and star ignore any extra arguments.
    if (type == "fully_connected") {
        topology.spec = {type};
        for (int32_t i = 0; i < k; i++) {
            for (int32_t j = 0; j < k; j++) {
                if (j != i) {
                    adj[i].push_back(j);
                }
            }
        }

    } else if (type == "ring") {
        topology.spec = {type};
        for (int32_t i = 0; i < k - 1; i++) {
            adj[i].push_back(i + 1);
            adj[i + 1].push_back(i);
        }
        if (k > 2) {
            adj[0].push_back(k - 1);
            adj[k - 1].push_back(0);
        }

    } else if (type == "star") {
        topology.spec = {type};
        for (int32_t i = 1; i < k; i++) {
            adj[0].push_back(i);
            adj[i].push_back(0);
        }

    } else if (type == "2d_mesh" || type == "mesh") {
        vector<int32_t> v = parse_int_args(args, {"x_dim", "y_dim"}, type);
        int32_t x_dim = v[0], y_dim = v[1];
        if ((int64_t) x_dim * y_dim != k) {
            fail(
                type + " requires x_dim (" + to_string(x_dim) + ") * y_dim (" + to_string(y_dim) + ") == n_islands ("
                + to_string(k) + ")"
            );
        }
        topology.spec = {"mesh", to_string(x_dim), to_string(y_dim)};
        connect_lattice(adj, y_dim, x_dim, 1, false);

    } else if (type == "torus") {
        vector<int32_t> v = parse_int_args(args, {"x_dim", "y_dim"}, type);
        int32_t x_dim = v[0], y_dim = v[1];
        if ((int64_t) x_dim * y_dim != k) {
            fail(
                "torus requires x_dim (" + to_string(x_dim) + ") * y_dim (" + to_string(y_dim) + ") == n_niches ("
                + to_string(k) + ")"
            );
        }
        topology.spec = {"torus", to_string(x_dim), to_string(y_dim)};
        connect_lattice(adj, y_dim, x_dim, 1, true);

    } else if (type == "lattice") {
        if (args.size() != 3 && args.size() != 4) {
            fail("lattice topology requires 3 or 4 additional argument(s): <width> <height> <radius> [wrap|bounded]");
        }
        vector<string> numeric(args.begin(), args.begin() + 3);
        vector<int32_t> v = parse_int_args(numeric, {"width", "height", "radius"}, type);
        int32_t width = v[0], height = v[1], radius = v[2];
        string mode = args.size() == 4 ? args[3] : "wrap";
        if (mode != "wrap" && mode != "bounded") {
            fail("lattice topology requires its fourth argument to be wrap or bounded, but found: " + mode);
        }
        if ((int64_t) width * height != k) {
            fail(
                "lattice requires width (" + to_string(width) + ") * height (" + to_string(height) + ") == n_niches ("
                + to_string(k) + ")"
            );
        }
        topology.spec = {"lattice", to_string(width), to_string(height), to_string(radius), mode};
        connect_lattice(adj, width, height, radius, mode == "wrap");

    } else if (type == "tree") {
        int32_t n_children = parse_int_args(args, {"n_children"}, type)[0];
        topology.spec = {"tree", to_string(n_children)};
        for (int64_t i = 0; i < k; i++) {
            int64_t first_child = i * n_children + 1;
            for (int64_t j = 0; j < n_children && first_child + j < k; j++) {
                int32_t target = (int32_t) (first_child + j);
                adj[i].push_back(target);
                adj[target].push_back((int32_t) i);
            }
        }

    } else if (type == "random") {
        vector<int32_t> v = parse_int_args(args, {"min_edges", "max_edges"}, type);
        int32_t min_edges = v[0], max_edges = v[1];
        if (min_edges < 1) {
            fail("random requires min_edges (" + to_string(min_edges) + ") >= 1");
        }
        if (max_edges < min_edges) {
            fail("random requires max_edges (" + to_string(max_edges) + ") >= min_edges (" + to_string(min_edges) + ")");
        }
        if (max_edges >= k) {
            fail("random requires max_edges (" + to_string(max_edges) + ") < n_islands (" + to_string(k) + ")");
        }
        topology.spec = {"random", to_string(min_edges), to_string(max_edges)};

        // A directed ring makes every niche reachable from every other.
        for (int32_t i = 0; i < k; i++) {
            adj[i].push_back((i + 1) % k);
        }

        // minstd_rand0 is fully specified by the standard, but uniform_int_distribution and
        // std::shuffle are not, so the draws are done by hand with a modulus: the same seed then
        // gives the same graph with libc++ (macOS) and libstdc++ (the cluster).
        minstd_rand0 generator(seed);
        auto draw = [&generator](int32_t n) { return (int32_t) (generator() % (uint32_t) n); };

        for (int32_t i = 0; i < k; i++) {
            // The ring gives one out-edge, so draw the extra ones from [min - 1, max - 1].
            int32_t n_extra = (min_edges - 1) + draw(max_edges - min_edges + 1);
            vector<int32_t> candidates;
            for (int32_t j = 0; j < k; j++) {
                if (j != i && j != (i + 1) % k) {
                    candidates.push_back(j);
                }
            }
            int32_t m = std::min(n_extra, (int32_t) candidates.size());
            // Partial Fisher-Yates: the first m candidates become a uniform sample without replacement.
            for (int32_t t = 0; t < m; t++) {
                int32_t pick = t + draw((int32_t) candidates.size() - t);
                std::swap(candidates[t], candidates[pick]);
                adj[i].push_back(candidates[t]);
            }
        }

    } else if (type == "none") {
        if (!args.empty()) {
            fail("none topology takes no additional arguments");
        }
        topology.spec = {"none"};

    } else if (type == "file") {
        if (args.size() != 1) {
            fail("file topology requires 1 additional argument(s): <path>");
        }
        const string& path = args[0];
        std::ifstream in(path);
        if (!in.is_open()) {
            fail("file topology could not open " + path);
        }
        topology.spec = {"file", path};
        string line;
        int32_t line_number = 0;
        bool first_content_line = true;
        while (std::getline(in, line)) {
            line_number++;
            line = trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }
            size_t comma = line.find(',');
            string a = comma == string::npos ? line : trim(line.substr(0, comma));
            string b = comma == string::npos ? "" : trim(line.substr(comma + 1));
            bool numeric = comma != string::npos && is_digits(a) && is_digits(b) && a.size() <= 10 && b.size() <= 10;
            if (!numeric && first_content_line) {
                first_content_line = false;  // header row
                continue;
            }
            first_content_line = false;
            string where = "line " + to_string(line_number) + " of " + path;
            if (!numeric) {
                fail("file topology expects 'niche,neighbor' rows of non-negative integers, but " + where + " is: " + line);
            }
            int64_t from = std::stoll(a), to = std::stoll(b);
            if (from >= k || to >= k) {
                fail(
                    "file topology: " + where + " names a niche outside 0.." + to_string(k - 1) + ": " + line
                );
            }
            if (from == to) {
                fail("file topology: " + where + " connects niche " + a + " to itself");
            }
            adj[from].push_back((int32_t) to);
        }

    } else {
        fail("Unknown island topology specified: " + type);
    }

    topology.finalize();
    return topology;
}

void NicheTopology::finalize() {
    for (vector<int32_t>& list : adjacency) {
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
    }
    directed = false;
    for (int32_t a = 0; a < number_niches && !directed; a++) {
        for (int32_t b : adjacency[a]) {
            if (!std::binary_search(adjacency[b].begin(), adjacency[b].end(), a)) {
                directed = true;
                break;
            }
        }
    }
}

void NicheTopology::check_niche(int32_t niche, const char* what) const {
    if (niche < 0 || niche >= number_niches) {
        Log::fatal(
            "NicheTopology::%s: niche %d is outside 0..%d (%s)\n", what, niche, number_niches - 1, name().c_str()
        );
        exit(1);
    }
}

int32_t NicheTopology::size() const {
    return number_niches;
}

uint32_t NicheTopology::get_seed() const {
    return seed;
}

const vector<int32_t>& NicheTopology::neighbors(int32_t niche) const {
    check_niche(niche, "neighbors");
    return adjacency[niche];
}

bool NicheTopology::is_directed() const {
    return directed;
}

int64_t NicheTopology::edge_count() const {
    int64_t total = 0;
    for (const vector<int32_t>& list : adjacency) {
        total += (int64_t) list.size();
    }
    return total;
}

vector<int32_t> NicheTopology::bfs(int32_t from) const {
    vector<int32_t> distance(number_niches, -1);
    std::queue<int32_t> frontier;
    distance[from] = 0;
    frontier.push(from);
    while (!frontier.empty()) {
        int32_t current = frontier.front();
        frontier.pop();
        for (int32_t next : adjacency[current]) {
            if (distance[next] < 0) {
                distance[next] = distance[current] + 1;
                frontier.push(next);
            }
        }
    }
    return distance;
}

int32_t NicheTopology::hops(int32_t from, int32_t to) const {
    check_niche(from, "hops");
    check_niche(to, "hops");
    return bfs(from)[to];
}

vector<int32_t> NicheTopology::within_hops(int32_t niche, int32_t h) const {
    check_niche(niche, "within_hops");
    vector<int32_t> result;
    if (h < 1) {
        return result;
    }
    vector<int32_t> distance = bfs(niche);
    for (int32_t u = 0; u < number_niches; u++) {
        if (distance[u] >= 1 && distance[u] <= h) {
            result.push_back(u);
        }
    }
    return result;
}

string NicheTopology::name() const {
    string result;
    for (size_t i = 0; i < spec.size(); i++) {
        result += (i > 0 ? " " : "") + spec[i];
    }
    return result;
}

void NicheTopology::write_csv(const string& path) const {
    std::ofstream out(path);
    if (!out.is_open()) {
        Log::fatal("Could not open '%s' to write the niche topology\n", path.c_str());
        exit(1);
    }
    out << "niche,neighbor\n";
    for (int32_t a = 0; a < number_niches; a++) {
        for (int32_t b : adjacency[a]) {
            out << a << "," << b << "\n";
        }
    }
}
