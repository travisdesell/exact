#ifndef EXAMM_SOM_VECTOR_SPACE_HXX
#define EXAMM_SOM_VECTOR_SPACE_HXX

#include <cstdint>
#include <map>
using std::map;

#include <string>
using std::string;

#include <unordered_set>
using std::unordered_set;

#include <vector>
using std::vector;

#include "som_unit.hxx"

class RNN_Genome;

/**
 * How a genome is encoded and how two encodings are compared (--som_distance).
 *
 *   SOM_DISTANCE_SCALED    Weight encoding. Node i's squared weight differences are scaled by
 *                          s_i = 1 / n_i, n_i being that node's own weight count, so a 9-11-weight
 *                          gated node counts the same as a 1-weight simple node:
 *                          node_block_distance + euclidean(edges). s_i, the node scale, comes from
 *                          the node; there is no global coefficient.
 *   SOM_DISTANCE_RAW       Weight encoding, plain Euclidean over every weight of the node and
 *                          edge blocks together: sqrt(|node_a - node_b|^2 + |edge_a - edge_b|^2).
 *                          Gated nodes weigh in by their weight count.
 *   SOM_DISTANCE_INCLUSION Structure only. One slot per node innovation and one per edge
 *                          innovation, 1 if the gene is present and enabled and 0 otherwise, so a
 *                          gated node is one slot like any other node. Plain Euclidean over both
 *                          blocks together (for two genomes, the square root of the number of genes
 *                          they disagree on).
 *
 * In every mode a missing or disabled gene encodes as zeros. The mode fixes the vector layout,
 * so it must be set before the catalog holds any innovation.
 */
enum SomDistanceMode {
    SOM_DISTANCE_SCALED = 0,
    SOM_DISTANCE_RAW = 1,
    SOM_DISTANCE_INCLUSION = 2
};

/**
 * Shared innovation catalog for SOM encoding.
 *
 * Node and edge innovations are appended in first-seen order. Each node
 * innovation records how many weights that node type contributes so missing
 * or disabled genes can be zero-padded to a fixed layout. Under
 * SOM_DISTANCE_INCLUSION every node takes one slot instead of its weight count.
 *
 * On every insert, call expand_from_genome() so new innovations grow all
 * SomUnit vectors with trailing zeros. Periodically call compress() to drop
 * innovations that are absent or disabled across every living genome.
 */
class SomVectorSpace {
   private:
    // Ordered by first appearance; new innovations are always appended.
    vector<int32_t> node_innovations;
    vector<int32_t> node_weight_counts;  // parallel to node_innovations
    vector<int32_t> edge_innovations;   // feedforward + recurrent

    map<int32_t, int32_t> node_index;  // innovation -> index in node_innovations
    map<int32_t, int32_t> edge_index;  // innovation -> index in edge_innovations

    size_t node_vector_size;
    size_t edge_vector_size;

    // One entry per node-vector slot: s_i = 1 / n_i of the node that owns the slot, so slot k of
    // node i's slice holds 1 / node_weight_counts[i]. Kept the same length as the node vector by
    // expand_from_genome() (append) and recompute_sizes() (rebuild after compress). Read only by
    // the scaled distance, which then needs one flat pass and no division.
    vector<double> node_slot_scales;

    SomDistanceMode distance_mode;

    // Slots a node innovation takes in the node vector: its weight count, or 1 under inclusion.
    int32_t node_slot_width(int32_t catalog_index) const;
    // s_i of a node innovation: 1 / its weight count (1 if it has none, which only inclusion lays out).
    double node_slot_scale(int32_t catalog_index) const;
    void recompute_sizes();
    size_t node_offset(int32_t catalog_index) const;
    size_t edge_offset(int32_t catalog_index) const;

   public:
    SomVectorSpace();

    size_t get_node_vector_size() const;
    size_t get_edge_vector_size() const;
    const vector<int32_t>& get_node_innovations() const;
    const vector<int32_t>& get_edge_innovations() const;
    /** Weights per node innovation, parallel to get_node_innovations(), in every mode. */
    const vector<int32_t>& get_node_weight_counts() const;
    /** s_i = 1 / n_i per node-vector slot, the same length as the node vector. */
    const vector<double>& get_node_slot_scales() const;

    /** Per-slot scales for a layout: n_i copies of 1 / n_i for each node i, in catalog order. */
    static vector<double> slot_scales_for(const vector<int32_t>& node_weight_counts);

    /**
     * Register any innovations present in the genome that are not yet in the
     * catalog. Appends matching zero weights to every SomUnit in units.
     * Returns true if the catalog grew.
     */
    bool expand_from_genome(RNN_Genome* genome, vector<SomUnit>& units);

    /**
     * Build innovation-aligned node/edge vectors for a genome. Missing or
     * disabled genes contribute zeros of the catalogued width. Enabled genes
     * contribute their weights, or a single 1 under SOM_DISTANCE_INCLUSION.
     */
    void encode_genome(RNN_Genome* genome, vector<double>& node_vector, vector<double>& edge_vector) const;

    /**
     * Remove innovations that are missing or disabled in every genome.
     * Splices the same slices out of every SomUnit. Returns true if anything
     * was removed.
     */
    bool compress(const vector<RNN_Genome*>& genomes, vector<SomUnit>& units);

    /**
     * Distance between two encodings under the current mode:
     * combine(node_distance(node_a, node_b), edge_distance(edge_a, edge_b)).
     * Scaled: node_block_distance + euclidean(edges), where the node block scales each node's
     * slice by s_i = 1 / n_i from the catalog's per-node weight counts.
     * Prototypes and encodings stay raw; only distance normalises.
     * Raw and inclusion: plain Euclidean over both blocks together.
     */
    double distance(
        const vector<double>& node_a, const vector<double>& edge_a, const vector<double>& node_b,
        const vector<double>& edge_b
    ) const;

    double distance(const SomUnit& unit, const vector<double>& genome_node, const vector<double>& genome_edge) const;

    /**
     * The node-block component under the current mode: node_block_distance() when scaled,
     * plain euclidean() otherwise. Logged on insert next to edge_distance().
     */
    double node_distance(const vector<double>& node_a, const vector<double>& node_b) const;

    /** The edge-block component: plain euclidean() in every mode. */
    double edge_distance(const vector<double>& edge_a, const vector<double>& edge_b) const;

    /**
     * Joins the two components as distance() does: node + edge when scaled,
     * sqrt(node^2 + edge^2) otherwise.
     */
    double combine(double node_component, double edge_component) const;

    /**
     * Select the encoding and distance. Refused (returns false, mode unchanged) once the
     * catalog holds any innovation, because the vector layout depends on the mode.
     */
    bool set_distance_mode(SomDistanceMode mode);
    SomDistanceMode get_distance_mode() const;

    /** "scaled", "raw" or "inclusion". */
    static const char* distance_mode_name(SomDistanceMode mode);

    /** Parses a distance_mode_name(); returns false (mode unchanged) for anything else. */
    static bool parse_distance_mode(const string& name, SomDistanceMode& mode);

    /**
     * Node-block distance under this catalog's layout, one flat pass over the stored per-slot
     * scales: sqrt( sum over slots k of node_slot_scales[k] * (a_k - b_k)^2 ). Equal to the
     * per-node definition below (see weighted_squared_distance()).
     */
    double node_block_distance(const vector<double>& node_a, const vector<double>& node_b) const;

    /**
     * Definition, walking the layout node by node:
     * sqrt( sum over nodes i of s_i * (sum of squared differences over node i's weights) ),
     * s_i = 1 / weight_count_i. Each node's slice is contiguous and scaled only by its own count.
     * A 10-weight gated node and a 1-weight simple node with the same per-weight difference
     * contribute equally. Entries past the end of the layout (or of the shorter vector) are
     * compared against zeros, unnormalised, matching euclidean(). Kept as the reference the
     * flat version is tested against.
     */
    static double node_block_distance(
        const vector<double>& node_a, const vector<double>& node_b, const vector<int32_t>& node_weight_counts
    );

    /**
     * sqrt( sum over k of scales[k] * (a_k - b_k)^2 ). Slots past the end of scales get scale 1
     * and slots past the end of a vector are compared against zero, as in the per-node version.
     */
    static double weighted_squared_distance(
        const vector<double>& node_a, const vector<double>& node_b, const vector<double>& scales
    );

    static double euclidean(const vector<double>& a, const vector<double>& b);
};

#endif
