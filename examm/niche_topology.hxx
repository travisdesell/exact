#ifndef EXAMM_NICHE_TOPOLOGY_HXX
#define EXAMM_NICHE_TOPOLOGY_HXX

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
using std::string;
using std::vector;

/**
 * A mating topology over niches 0..k-1 (islands, SOM units, MAP-Elites cells): niche i may take
 * the second parent of an inter-niche crossover from any of its out-neighbours.
 *
 * Built from a spec (the topology name followed by its arguments, as on the command line).
 * The first six follow EXAQC's src/evolution/topology.py, names, semantics and error messages:
 *
 *   fully_connected          every niche to every other
 *   ring                     i-1 and i+1, wrapping; k = 2 gives one edge, k = 1 none
 *   star                     niche 0 is the hub, the others connect only to it
 *   mesh x y  (or 2d_mesh)   bounded 4-neighbour grid, x rows of y columns (index = row * y + col),
 *                            x * y == k
 *   tree n                   n-ary tree in index order: i is the parent of i*n+1 .. i*n+n
 *   random min max           directed: a directed ring i -> i+1, then each niche gets a total
 *                            out-degree drawn uniformly from [min, max], no duplicates.
 *                            Needs 1 <= min <= max < k. Drawn from its own minstd_rand0(seed)
 *
 * and these are new:
 *
 *   torus x y                4-neighbour grid with wraparound, same layout as mesh
 *                            (= lattice y x 1 wrap)
 *   lattice w h r [wrap|bounded]
 *                            every niche within Manhattan distance r on a w-wide, h-high grid
 *                            (index = row * w + col, as SOM units are); default wrap. Equals
 *                            SomSpeciationStrategy::mating_pool_units at radius r with every unit
 *                            occupied (without its widening)
 *   none                     no edges
 *   file path                directed edges from a CSV of "niche,neighbor" rows (an optional
 *                            header, blank lines and lines starting with # are skipped)
 *
 * Neighbour lists are sorted ascending and hold no self-loops or duplicates. The class has no
 * dependence on Island or RNN_Genome. It is immutable once built, so it can be read from several
 * threads.
 */
class NicheTopology {
   private:
    int32_t number_niches;
    vector<string> spec;  // canonical spec tokens, see name()
    uint32_t seed;
    vector<vector<int32_t> > adjacency;
    bool directed;

    NicheTopology();

    // Sorts and de-duplicates each list and sets `directed`.
    void finalize();

    // Breadth-first hop counts from `from` along out-edges, -1 for unreachable niches.
    vector<int32_t> bfs(int32_t from) const;

    void check_niche(int32_t niche, const char* what) const;

   public:
    /**
     * Builds the topology, or exits with Log::fatal and the error message if the spec is invalid.
     * The seed only matters for random graphs.
     */
    static NicheTopology build(const vector<string>& spec, int32_t number_niches, uint32_t seed = 1);

    /**
     * As build(), but throws std::invalid_argument with the error message instead of exiting.
     */
    static NicheTopology build_or_throw(const vector<string>& spec, int32_t number_niches, uint32_t seed = 1);

    int32_t size() const;
    uint32_t get_seed() const;

    /** Out-neighbours of `niche`, ascending. */
    const vector<int32_t>& neighbors(int32_t niche) const;

    /** True when some edge a -> b has no b -> a. */
    bool is_directed() const;

    /** Number of directed edges (an undirected edge counts twice). */
    int64_t edge_count() const;

    /** Breadth-first distance along out-edges; 0 for from == to, -1 if unreachable. */
    int32_t hops(int32_t from, int32_t to) const;

    /** Niches at 1..h hops from `niche`, ascending; empty for h < 1. */
    vector<int32_t> within_hops(int32_t niche, int32_t h) const;

    /**
     * Canonical spec string, e.g. "ring", "mesh 3 3", "lattice 3 3 1 wrap", "random 2 3".
     * 2d_mesh is written as mesh and the lattice mode is always explicit. The random seed is not
     * part of the name; see get_seed().
     */
    string name() const;

    /** Writes a "niche,neighbor" header and one row per directed edge. */
    void write_csv(const string& path) const;
};

#endif
