#include "genome_metrics.hxx"

#include "rnn/rnn_node_interface.hxx"

const vector<string> genome_size_metric_keys = {
    "Total_Nodes",
    "Enabled_Nodes",
    "Enabled_Hidden_Layer_Nodes",
    "Disabled_Hidden_Layer_Nodes",
    "Total_Edges",
    "Enabled_Edges",
    "Total_Rec_Edges",
    "Enabled_Rec_Edges",
    "Total_Number_of_Hidden_Layer_Weights",
    "Best_Validation_MSE",
    "Best_Validation_MAE",
    "Generation_ID",
    "Total_Number_Outputs",
    "Total_Number_Weight",
    "Total_Number_Enabled_Weight",
    "Get_Number_Inputs",
    "Total_Genomes",
};

void append_genome_metric_values(ostringstream& out, RNN_Genome* g, int32_t total_genomes) {
    if (g == NULL) {
        for (size_t i = 0; i < genome_size_metric_keys.size(); i++) {
            out << "0,";
        }
        return;
    }
    // Total edge counts are not exposed publicly; log enabled counts in both slots.
    out << g->get_node_count() << ",";
    out << g->get_enabled_node_count() << ",";
    out << g->get_enabled_node_count_hidden_layer() << ",";
    out << g->get_disabled_node_count_hidden_layer() << ",";
    out << g->get_enabled_edge_count() << ",";
    out << g->get_enabled_edge_count() << ",";
    out << g->get_enabled_recurrent_edge_count() << ",";
    out << g->get_enabled_recurrent_edge_count() << ",";
    out << g->get_number_weights_enabled_hidden_layer_node() << ",";
    out << g->get_best_validation_mse() << ",";
    out << g->get_best_validation_mae() << ",";
    out << g->get_generation_id() << ",";
    out << g->get_number_outputs() << ",";
    out << g->get_number_weights() << ",";
    out << g->get_enabled_number_weights() << ",";
    out << g->get_number_inputs() << ",";
    out << total_genomes << ",";
}

void append_node_type_values(ostringstream& out, RNN_Genome* g, const vector<string>& possible_node_types) {
    for (string node_type : possible_node_types) {
        int32_t type = node_type_from_string(node_type);
        if (g == NULL) {
            out << "0,0,";
        } else {
            out << g->get_node_count(type) << ",";
            out << g->get_all_enabled_node_count(type) << ",";
        }
    }
}

void append_genome_metric_headers(string& header, const string& prefix, const vector<string>& possible_node_types) {
    for (const string& key : genome_size_metric_keys) {
        header.append(prefix + key + ",");
    }
    for (const string& node_type : possible_node_types) {
        header.append(prefix + "NodeType_" + node_type + "_Total,");
        header.append(prefix + "NodeType_" + node_type + "_Enabled,");
    }
}

void append_group_metric_values(
    ostringstream& out, const vector<RNN_Genome*>& genomes, const vector<string>& possible_node_types
) {
    int32_t total_node_count = 0;
    int32_t enabled_node_count = 0;
    int32_t enabled_hidden = 0;
    int32_t disabled_hidden = 0;
    int32_t total_edges = 0;
    int32_t enabled_edges = 0;
    int32_t total_rec = 0;
    int32_t enabled_rec = 0;
    int32_t hidden_weights = 0;
    int32_t total_outputs = 0;
    int32_t total_weights = 0;
    int32_t enabled_weights = 0;
    int32_t total_inputs = 0;
    int32_t generation_id = -1;
    double best_mse = -1;
    double best_mae = -1;

    for (RNN_Genome* g : genomes) {
        total_node_count += g->get_node_count();
        enabled_node_count += g->get_enabled_node_count();
        enabled_hidden += g->get_enabled_node_count_hidden_layer();
        disabled_hidden += g->get_disabled_node_count_hidden_layer();
        enabled_edges += g->get_enabled_edge_count();
        total_edges += g->get_enabled_edge_count();
        enabled_rec += g->get_enabled_recurrent_edge_count();
        total_rec += g->get_enabled_recurrent_edge_count();
        hidden_weights += g->get_number_weights_enabled_hidden_layer_node();
        best_mse = g->get_best_validation_mse();
        best_mae = g->get_best_validation_mae();
        generation_id = g->get_generation_id();
        total_outputs += g->get_number_outputs();
        total_weights += g->get_number_weights();
        enabled_weights += g->get_enabled_number_weights();
        total_inputs += g->get_number_inputs();
    }

    out << total_node_count << "," << enabled_node_count << "," << enabled_hidden << "," << disabled_hidden << ","
        << total_edges << "," << enabled_edges << "," << total_rec << "," << enabled_rec << "," << hidden_weights
        << "," << best_mse << "," << best_mae << "," << generation_id << "," << total_outputs << ","
        << total_weights << "," << enabled_weights << "," << total_inputs << "," << genomes.size() << ",";

    for (string node_type : possible_node_types) {
        int32_t type = node_type_from_string(node_type);
        int32_t total = 0;
        int32_t enabled = 0;
        for (RNN_Genome* g : genomes) {
            total += g->get_node_count(type);
            enabled += g->get_all_enabled_node_count(type);
        }
        out << total << "," << enabled << ",";
    }
}
