#ifndef EXAMM_GENOME_METRICS_HXX
#define EXAMM_GENOME_METRICS_HXX

#include <sstream>
using std::ostringstream;
#include <string>
using std::string;
#include <vector>
using std::vector;

#include "rnn/rnn_genome.hxx"

/**
 * Size-log helpers shared by the SOM and MAP-Elites strategies, so both write the same
 * columns for a genome. The island strategy keeps its own copy (it adds Harada_Frequency).
 */

/** Column keys written by append_genome_metric_values, in order. */
extern const vector<string> genome_size_metric_keys;

/** Appends one value per key of genome_size_metric_keys, each followed by ','. NULL writes zeros. */
void append_genome_metric_values(ostringstream& out, RNN_Genome* g, int32_t total_genomes);

/** Appends total and enabled node counts for each node type, each followed by ','. NULL writes zeros. */
void append_node_type_values(ostringstream& out, RNN_Genome* g, const vector<string>& possible_node_types);

/**
 * Appends prefix + key + "," for every key of genome_size_metric_keys, then
 * prefix + "NodeType_" + type + "_Total," and "_Enabled," for every node type.
 */
void append_genome_metric_headers(string& header, const string& prefix, const vector<string>& possible_node_types);

/**
 * Appends the metrics of a group of genomes (a SOM unit, a MAP-Elites archive): counts summed over
 * the group, the last genome's MSE, MAE and generation id, and the group size; then node type
 * counts summed over the group. Same columns as append_genome_metric_values + append_node_type_values.
 */
void append_group_metric_values(
    ostringstream& out, const vector<RNN_Genome*>& genomes, const vector<string>& possible_node_types
);

#endif
