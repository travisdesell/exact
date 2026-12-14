#include <algorithm>
using std::sort;

#include <chrono>
#include <cstring>
#include <functional>
using std::bind;
using std::function;

#include <fstream>
using std::ofstream;

#include <iomanip>
using std::setprecision;
using std::setw;

#include <iostream>
using std::endl;

#include <random>
using std::minstd_rand0;
using std::uniform_int_distribution;
using std::uniform_real_distribution;

#include <string>
using std::string;
using std::to_string;

#include "common/files.hxx"
#include "common/log.hxx"
#include "examm.hxx"
#include "island_speciation_strategy.hxx"
#include "neat_speciation_strategy.hxx"
#include "rnn/delta_node.hxx"
#include "rnn/generate_nn.hxx"
#include "rnn/gru_node.hxx"
#include "rnn/lstm_node.hxx"
#include "rnn/mgu_node.hxx"
#include "rnn/rnn.hxx"
#include "rnn/rnn_genome.hxx"
#include "rnn/rnn_node.hxx"
#include "rnn/ugrnn_node.hxx"
#include "speciation_strategy.hxx"

EXAMM::~EXAMM() {
    delete weight_rules;
    delete genome_property;
    if (genome_stats_log_file != NULL) {
        genome_stats_log_file->close();
        delete genome_stats_log_file;
    }
    if (genome_log_file != NULL) {
        genome_log_file->close();
        delete genome_log_file;
    }
}

EXAMM::EXAMM(
    int32_t _island_size, int32_t _number_islands, int32_t _max_genomes, int32_t _max_wallclock_seconds, SpeciationStrategy* _speciation_strategy,
    WeightRules* _weight_rules, GenomeProperty* _genome_property, string _output_directory, string _save_genome_option, bool _generate_op_log, bool _generate_visualization_json,
    int32_t _growth_phase_genomes, int32_t _reduction_phase_genomes, int32_t _genome_size_log, int32_t _is_harada_selection, double _harada_selection_ratio, int32_t _is_sweet,
    uint32_t _seed, string _seed_source
)
    : island_size(_island_size),
      number_islands(_number_islands),
      max_genomes(_max_genomes),
      max_wallclock_seconds(_max_wallclock_seconds),
      speciation_strategy(_speciation_strategy),
      weight_rules(_weight_rules),
      genome_property(_genome_property),
      output_directory(_output_directory),
      save_genome_option(_save_genome_option),
      generate_op_log(_generate_op_log),
      generate_visualization_json(_generate_visualization_json),
      growth_phase_genomes(_growth_phase_genomes),
      reduction_phase_genomes(_reduction_phase_genomes),
      genome_size_log(_genome_size_log),
      seed(_seed),
      seed_source(_seed_source)
{
    total_bp_epochs = 0;
    returned_genomes = 0;
    total_generate_seconds = 0.0;
    total_operator_seconds = 0.0;
    total_strategy_insert_seconds = 0.0;
    total_insert_seconds = 0.0;
    total_wait_seconds = 0.0;
    total_evaluation_seconds = 0.0;
    edge_innovation_count = 0;
    node_innovation_count = 0;

    // The seed comes from --seed or, without it, from the clock (process_arguments.cxx); it is
    // printed and written to seeds.csv so a run's evolution stream can be repeated.
    generator = minstd_rand0(seed);
    Log::info("EXAMM seed: %u (%s)\n", seed, seed_source.c_str());
    rng_0_1 = uniform_real_distribution<double>(0.0, 1.0);
    rng_crossover_weight = uniform_real_distribution<double>(-0.5, 1.5);

    check_weight_initialize_validity();
    set_evolution_hyper_parameters();
    initialize_seed_genome();
    // make sure we don't duplicate node or edge innovation numbers

    function<void(int32_t, RNN_Genome*)> mutate_function = [=, this](int32_t max_mutations, RNN_Genome* genome) {
        this->mutate(max_mutations, genome);
    };

    Log::info("Finished initializing, now start EXAMM evolution\n");

    speciation_strategy->initialize_population(mutate_function);
    generate_log();
    write_seeds_file();
    generate_size_count();
    startClock = std::chrono::system_clock::now();

    is_harada_selection = _is_harada_selection;
    harada_selection_ratio = _harada_selection_ratio;
    is_sweet = _is_sweet;

}

void EXAMM::print() {
    if (Log::at_level(Log::TRACE)) {
        speciation_strategy->print();
    }
}

void EXAMM::write_seeds_file() {
    if (output_directory == "") {
        return;
    }
    mkpath(output_directory.c_str(), 0777);
    ofstream seeds_file(output_directory + "/seeds.csv");
    if (!seeds_file.is_open()) {
        Log::error("could not open %s/seeds.csv\n", output_directory.c_str());
        return;
    }
    seeds_file << "Stream,Seed,Source" << endl;
    seeds_file << "examm," << seed << "," << seed_source << endl;
    seeds_file << speciation_strategy->get_seed_information();
}

void EXAMM::generate_log() {
    if (output_directory != "") {
        Log::info("Generating fitness log\n");
        mkpath(output_directory.c_str(), 0777);
        log_file = new ofstream(output_directory + "/" + "fitness_log.csv");
        (*log_file) << "Inserted Genomes, Total BP Epochs, Time, Best Val. MAE, Best Val. MSE, Enabled Nodes, Enabled "
                       "Edges, Enabled Rec. Edges";
        (*log_file) << speciation_strategy->get_strategy_information_headers();
        (*log_file) << endl;

        if (generate_op_log) {
            op_log_file = new ofstream(output_directory + "/op_log.csv");
            op_log_ordering = {
                "genomes",     "crossover",    "island_crossover", "clone",        "add_edge", "add_recurrent_edge",
                "enable_edge", "disable_edge", "enable_node",      "disable_node",
            };
            // To get data about these ops without respect to node type,
            // you'll have to calculate the sum, e.g. sum split_node(x) for all node types x
            // to get information about split_node as a whole.
            vector<string> ops_with_node_type = {"add_node", "split_node", "merge_node", "split_edge"};
            for (int32_t i = 0; i < (int32_t) ops_with_node_type.size(); i++) {
                string op = ops_with_node_type[i];
                for (int32_t j = 0; j < (int32_t) possible_node_types.size(); j++) {
                    op_log_ordering.push_back(op + "(" + NODE_TYPES[possible_node_types[j]] + ")");
                }
            }
            for (int32_t i = 0; i < (int32_t) op_log_ordering.size(); i++) {
                string op = op_log_ordering[i];
                (*op_log_file) << op;
                (*op_log_file) << " Generated, ";
                (*op_log_file) << op;
                (*op_log_file) << " Inserted, ";
                inserted_counts[op] = 0;
                generated_counts[op] = 0;
            }
            (*op_log_file) << endl;
        }
        
        // Create genome stats log file for per-genome backprop statistics
        genome_stats_log_file = new ofstream(output_directory + "/" + "genome_stats_log.csv");
        (*genome_stats_log_file) << "Genome Number, Initial Fitness, Final Fitness, BP Epochs, BP Time (ms)" << endl;
        Log::info("Generating genome stats log\n");

        // One row per genome that comes back from a worker, whatever the strategy, so every arm
        // of a bias experiment logs the same things: parents (reproductive skew), evaluation time,
        // size (size drift), fitness and whether the strategy kept it.
        genome_log_file = new ofstream(output_directory + "/" + "genome_log.csv");
        (*genome_log_file) << "Returned,Generation_ID,Parent_IDs,Generated_By,Group_ID,Insert_Position,Inserted,"
                              "Eval_Ms,BP_Epochs,Fitness,Enabled_Nodes,Enabled_Edges,Enabled_Rec_Edges,Weights,"
                              "Wall_Ms,Generate_Us,Operator_Us,Strategy_Insert_Us,Insert_Us,Wait_Us,Master_Ms"
                           << endl;
    } else {
        log_file = NULL;
        op_log_file = NULL;
        genome_stats_log_file = NULL;
        genome_log_file = NULL;
    }
}

// generate size count log


void EXAMM::generate_size_count() {
    if (genome_size_log) {
        std::string size_dir = output_directory + "/" + "size_log";
        mkpath(size_dir.c_str(), 0777);
        Log::info("Generating neural network size log\n");
        // Creating size csv files and headers
        size_log_file = new ofstream(size_dir + "/" + "size_log.csv");
        (*size_log_file) << speciation_strategy->get_size_information_headers() << endl;
        (*size_log_file) << speciation_strategy->get_size_information_values() << endl;
        // Creating island best genome size file and headers
        best_genome_size_log = new ofstream(size_dir + "/" + "best_genome_size_log.csv");
        (*best_genome_size_log) << speciation_strategy->get_best_genome_size_information_headers() << endl;
        // Creating global best genome size file and headers
        global_best_genome_size_log = new ofstream(size_dir + "/" + "global_best_genome_size_log.csv");
        (*global_best_genome_size_log)
            << speciation_strategy->get_global_best_genome_size_information_headers() << endl;
        // Creating generated genome generation size file and headers
        generate_geneome_size_log_file = new ofstream(size_dir + "/" + "generate_geneome_size_log.csv");
        (*generate_geneome_size_log_file) << speciation_strategy->generate_genome_size_headers() << endl;
    } else {
        size_log_file = NULL;
        best_genome_size_log = NULL;
        global_best_genome_size_log = NULL;
        generate_geneome_size_log_file = NULL;
    }
}

void EXAMM::update_op_log_statistics(RNN_Genome* genome, int32_t insert_position) {
    // Name of the operator
    const map<string, int32_t>* generated_by_map = genome->get_generated_by_map();
    for (auto it = generated_by_map->begin(); it != generated_by_map->end(); it++) {
        string generated_by = it->first;
        if (generated_counts.count(generated_by) > 0) {
            generated_counts["genomes"] += 1;
            // Add one to the number of genomes generated by this operator
            generated_counts[generated_by] += 1;
            // If it was inserted add one to the number of genomes generated AND inserted by this operator
            if (insert_position >= 0) {
                inserted_counts["genomes"] += 1;
                inserted_counts[generated_by] += 1;
            }
        }
    }
}

void EXAMM::update_log() {
    if (log_file != NULL) {
        // make sure the log file is still good
        if (!log_file->good()) {
            log_file->close();
            delete log_file;
            string output_file = output_directory + "/fitness_log.csv";
            log_file = new ofstream(output_file, std::ios_base::app);
            if (!log_file->is_open()) {
                Log::error("could not open EXAMM output log: '%s'\n", output_file.c_str());
                exit(1);
            }
        }

        if (generate_op_log) {
            if (!op_log_file->good()) {
                op_log_file->close();
                delete op_log_file;
                string output_file = output_directory + "/op_log.csv";
                op_log_file = new ofstream(output_file, std::ios_base::app);
                if (!op_log_file->is_open()) {
                    Log::error("could not open EXAMM output log: '%s'\n", output_file.c_str());
                    exit(1);
                }
            }
            for (int32_t i = 0; i < (int32_t) op_log_ordering.size(); i++) {
                string op = op_log_ordering[i];
                (*op_log_file) << generated_counts[op] << ", " << inserted_counts[op] << ", ";
            }
            (*op_log_file) << endl;
        }
        RNN_Genome* best_genome = get_best_genome();
        if (best_genome == NULL) {
            best_genome = speciation_strategy->get_global_best_genome();
        }
        std::chrono::time_point<std::chrono::system_clock> currentClock = std::chrono::system_clock::now();
        long milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(currentClock - startClock).count();
        (*log_file) << speciation_strategy->get_evaluated_genomes() << "," << total_bp_epochs << "," << milliseconds
                    << "," << best_genome->best_validation_mae << "," << best_genome->best_validation_mse << ","
                    << best_genome->get_enabled_node_count() << "," << best_genome->get_enabled_edge_count() << ","
                    << best_genome->get_enabled_recurrent_edge_count()
                    << speciation_strategy->get_strategy_information_values() << endl;
    }
}

// void EXAMM::write_memory_log(string filename) {
//     ofstream log_file(filename);
//     log_file << memory_log.str();
//     log_file.close();
// }

// update the size logs

void EXAMM::update_size_log() {
    if(genome_size_log){
        (*size_log_file) << speciation_strategy->get_size_information_values() << endl;
        (*best_genome_size_log) << speciation_strategy->get_best_genome_size_information_values() << endl;
        (*global_best_genome_size_log) << speciation_strategy->get_global_best_genome_size_information_values() << endl;
    }
}

void EXAMM::set_possible_node_types(vector<string> possible_node_type_strings) {
    possible_node_types.clear();

    for (auto node_type : possible_node_type_strings) {
        possible_node_types.push_back(node_type_from_string(node_type));
    }
}

string EXAMM::get_output_directory() const {
    return output_directory;
}

double EXAMM::get_best_fitness() {
    return speciation_strategy->get_best_fitness();
}

double EXAMM::get_worst_fitness() {
    return speciation_strategy->get_worst_fitness();
}

RNN_Genome* EXAMM::get_best_genome() {
    return speciation_strategy->get_best_genome();
}

RNN_Genome* EXAMM::get_worst_genome() {
    return speciation_strategy->get_worst_genome();
}

namespace {
using examm_clock = std::chrono::steady_clock;

long microseconds_since(examm_clock::time_point start) {
    return (long) std::chrono::duration_cast<std::chrono::microseconds>(examm_clock::now() - start).count();
}

// Removes and returns the value stored for key, or 0 if there is none.
long take(map<int32_t, long>& by_id, int32_t key) {
    auto it = by_id.find(key);
    if (it == by_id.end()) {
        return 0;
    }
    long value = it->second;
    by_id.erase(it);
    return value;
}
}  // namespace

void EXAMM::add_wait_microseconds(int32_t generation_id, long microseconds) {
    wait_us_by_id[generation_id] += microseconds;
    total_wait_seconds += microseconds / 1e6;
}

void EXAMM::write_overhead_summary(double driver_busy_seconds) {
    double wall_seconds =
        std::chrono::duration<double>(std::chrono::system_clock::now() - startClock).count();
    double master_seconds = total_generate_seconds + total_insert_seconds;
    double busy_fraction = wall_seconds > 0 ? master_seconds / wall_seconds : 0.0;
    double overhead_per_evaluation =
        total_evaluation_seconds > 0 ? master_seconds / total_evaluation_seconds : 0.0;
    Log::info(
        "Overhead: wall %.1f s, master busy %.2f s (%.3f%% of wall; generate %.2f s of which operators %.2f s, "
        "insert %.2f s of which strategy %.2f s), worker wait %.2f s, evaluation %.1f s, %d returned\n",
        wall_seconds, master_seconds, 100.0 * busy_fraction, total_generate_seconds, total_operator_seconds,
        total_insert_seconds, total_strategy_insert_seconds, total_wait_seconds, total_evaluation_seconds,
        returned_genomes
    );
    speciation_strategy->log_run_summary();
    if (driver_busy_seconds >= 0) {
        Log::info(
            "MPI master busy %.2f s (%.3f%% of wall) including message handling\n", driver_busy_seconds,
            wall_seconds > 0 ? 100.0 * driver_busy_seconds / wall_seconds : 0.0
        );
    }
    if (output_directory == "") {
        return;
    }
    ofstream out(output_directory + "/overhead_summary.csv");
    out << "Returned,Wall_S,Generate_S,Operator_S,Strategy_Insert_S,Insert_S,Master_Busy_S,Master_Busy_Fraction,"
           "Wait_S,Evaluation_S,Master_Per_Evaluation_S,Driver_Busy_S,Driver_Busy_Fraction"
        << speciation_strategy->get_run_summary_headers() << "\n";
    out << returned_genomes << "," << wall_seconds << "," << total_generate_seconds << "," << total_operator_seconds
        << "," << total_strategy_insert_seconds << "," << total_insert_seconds << "," << master_seconds << ","
        << busy_fraction << "," << total_wait_seconds << "," << total_evaluation_seconds << ","
        << overhead_per_evaluation << ",";
    if (driver_busy_seconds >= 0) {
        out << driver_busy_seconds << "," << (wall_seconds > 0 ? driver_busy_seconds / wall_seconds : 0.0);
    } else {
        out << ",";
    }
    out << speciation_strategy->get_run_summary_values();
    out << "\n";
}

void EXAMM::write_genome_log(
    RNN_Genome* genome, int32_t insert_position, bool nan_fitness, long strategy_insert_us, long insert_us
) {
    int32_t id = genome->get_generation_id();
    long generate_us = take(generate_us_by_id, id);
    long operator_us = take(operator_us_by_id, id);
    long wait_us = take(wait_us_by_id, id);
    if (genome_log_file == NULL) {
        return;
    }
    string parents;
    for (size_t i = 0; i < genome->parent_ids.size(); i++) {
        parents += (i > 0 ? ";" : "") + std::to_string(genome->parent_ids[i]);
    }
    string generated_by;
    for (const auto& entry : *genome->get_generated_by_map()) {
        generated_by += (generated_by.empty() ? "" : ";") + entry.first;
    }
    long wall_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - startClock).count();
    (*genome_log_file) << returned_genomes << "," << genome->get_generation_id() << "," << parents << ","
                       << generated_by << "," << genome->get_group_id() << ","
                       << (nan_fitness ? string("nan") : std::to_string(insert_position)) << ","
                       << (!nan_fitness && insert_position >= 0 ? 1 : 0) << "," << genome->get_bp_time_milliseconds()
                       << "," << genome->get_bp_iterations() << "," << genome->get_fitness() << ","
                       << genome->get_enabled_node_count() << "," << genome->get_enabled_edge_count() << ","
                       << genome->get_enabled_recurrent_edge_count() << "," << genome->get_number_weights() << ","
                       << wall_ms << "," << generate_us << "," << operator_us << "," << strategy_insert_us << ","
                       << insert_us << "," << wait_us << ","
                       << (long) (1000.0 * (total_generate_seconds + total_insert_seconds)) << "\n";
    genome_log_file->flush();
}

// this will insert a COPY, original needs to be deleted
bool EXAMM::insert_genome(RNN_Genome* genome) {
    examm_clock::time_point insert_started = examm_clock::now();
    returned_genomes++;
    total_evaluation_seconds += genome->get_bp_time_milliseconds() / 1000.0;
    // discard genomes with NaN fitness
    if (std::isnan(genome->get_fitness()) || std::isinf(genome->get_fitness())) {
        long insert_us = microseconds_since(insert_started);
        total_insert_seconds += insert_us / 1e6;
        write_genome_log(genome, -1, true, 0, insert_us);
        return false;
    }

    int backprop_iterations = genome->get_bp_iterations();
    total_bp_epochs += backprop_iterations;
    if (!genome->sanity_check()) {
        Log::error("genome failed sanity check on insert!\n");
        exit(1);
    }

    // updates EXAMM's mapping of which genomes have been generated by what
    genome->update_generation_map(generated_from_map);
    examm_clock::time_point strategy_started = examm_clock::now();
    int32_t insert_position = speciation_strategy->insert_genome(genome);
    long strategy_insert_us = microseconds_since(strategy_started);
    total_strategy_insert_seconds += strategy_insert_us / 1e6;
    // Log::info("insert to speciation strategy complete, at position: %d\n", insert_position);

    // write this genome to disk if it was a new best found genome
    if (save_genome_option.compare("all_best_genomes") == 0) {
        // Log::info("save genome option compared, save genome option size: %d!\n", save_genome_option.size());

        if (insert_position == 0) {
            save_genome(genome, "rnn_genome");
        }
    }

    if (generate_visualization_json) {
        save_visualization_json(genome, "rnn_genome");
    }

    Log::debug("save visualization json complete\n");

    if (generate_visualization_json) {
        save_visualization_json(genome, "rnn_genome");
    }

    Log::debug("save visualization json complete\n");

    update_op_log_statistics(genome, insert_position);
    Log::debug("update op log statistics complete\n");

    // Write per-genome backprop stats to log file
    if (genome_stats_log_file != NULL) {
        // Make sure the log file is still good (similar to update_log)
        if (!genome_stats_log_file->good()) {
            genome_stats_log_file->close();
            delete genome_stats_log_file;
            string output_file = output_directory + "/genome_stats_log.csv";
            genome_stats_log_file = new ofstream(output_file, std::ios_base::app);
            if (!genome_stats_log_file->is_open()) {
                Log::error("could not open genome stats log: '%s'\n", output_file.c_str());
                genome_stats_log_file = NULL;
            }
        }

        if (genome_stats_log_file != NULL && genome->get_bp_stats_valid()) {
            (*genome_stats_log_file) << genome->get_generation_id() << ","
                << genome->get_initial_fitness_before_bp() << ","
                << genome->get_fitness() << ","
                << genome->get_bp_iterations() << ","
                << genome->get_bp_time_milliseconds() << endl;
            genome_stats_log_file->flush();  // Ensure data is written immediately
        }
    }
    update_log();

    // update size log.
    update_size_log();
    Log::debug("update op size log statistics\n");
    Log::debug("update log complete\n");

    // Logged last so Insert_Us covers all of the master's insert work (saving, logs, size logs).
    long insert_us = microseconds_since(insert_started);
    total_insert_seconds += insert_us / 1e6;
    write_genome_log(genome, insert_position, false, strategy_insert_us, insert_us);

    return insert_position >= 0;
}

void EXAMM::add_evaluating_genome(RNN_Genome* genome) {
    speciation_strategy->add_evaluating_genome(genome);
}

void EXAMM::remove_evaluating_genome(RNN_Genome* genome) {
    speciation_strategy->remove_evaluating_genome(genome);
}

bool EXAMM::uses_evaluating_genomes() const {
    return speciation_strategy->uses_evaluating_genomes();
}

void EXAMM::save_visualization_json(RNN_Genome* genome, string genome_name) {
    string output_filename =
        output_directory + "/" + genome_name + "_" + to_string(genome->get_generation_id()) + ".json";
    ofstream json_filestream(output_filename);

    json_filestream << "{" << endl;
    json_filestream << "\t\"generation_number\" : " << genome->generation_id << "," << endl;
    json_filestream << "\t\"group\" : " << genome->group_id << "," << endl;
    json_filestream << "\t\"fitness\" : " << genome->best_validation_mse << "," << endl;

    json_filestream << "\t\"parents\" : [";
    for (int32_t i = 0; i < genome->parent_ids.size(); i++) {
        if (i != 0) {
            json_filestream << ", ";
        }

        json_filestream << genome->parent_ids[i];
    }
    json_filestream << "]," << endl;

    sort(genome->nodes.begin(), genome->nodes.end(), sort_RNN_Nodes_by_innovation());
    sort(genome->edges.begin(), genome->edges.end(), sort_RNN_Edges_by_innovation());
    sort(genome->recurrent_edges.begin(), genome->recurrent_edges.end(), sort_RNN_Recurrent_Edges_by_innovation());

    bool first = true;
    json_filestream << "\t\"nodes\" : [\n";
    for (int32_t i = 0; i < genome->nodes.size(); i++) {
        RNN_Node_Interface* node = genome->nodes[i];

        if (node->enabled) {
            if (!first) {
                json_filestream << ",\n";
            }

            vector<double> weights;
            node->get_weights(weights);

            json_filestream << "\t\t{ \"n\" : " << node->innovation_number << ", \"type\" : \"" << NODE_TYPES[node->node_type] << "\", \"weights\" : [";
            for (int32_t j = 0; j < weights.size(); j++) {
                if (j != 0) {
                    json_filestream << ", ";
                }
                json_filestream << weights[j];
            }

            json_filestream << "]}";
            first = false;
        }
    }
    json_filestream << "\n";

    json_filestream << "\t]," << endl;

    json_filestream << "\t\"edges\" : [\n";

    first = true;
    for (int32_t i = 0; i < genome->edges.size(); i++) {
        RNN_Edge* edge = genome->edges[i];
        if (edge->enabled) {
            if (!first) {
                json_filestream << ",\n";
            }

            json_filestream << "\t\t{ \"n\" : " << edge->innovation_number << ", \"in\" : " << edge->input_node->innovation_number << ", \"on\" : " << edge->output_node->innovation_number << ", \"weight\" : " << edge->weight << " }";
            first = false;
        }
    }

    json_filestream << "\n\t]," << endl;

    json_filestream << "\t\"recurrent_edges\" : [\n";

    first = true;
    for (int32_t i = 0; i < genome->recurrent_edges.size(); i++) {
        RNN_Recurrent_Edge *recurrent_edge = genome->recurrent_edges[i];
        if (recurrent_edge->enabled) {
            if (!first) {
                json_filestream << ",\n";
            }

            json_filestream << "\t\t{ \"n\" : " << recurrent_edge->innovation_number << ", \"in\" : " << recurrent_edge->input_node->innovation_number << ", \"on\" : " << recurrent_edge->output_node->innovation_number << ", \"rd\" : " << recurrent_edge->recurrent_depth << ", \"weight\" : " << recurrent_edge->weight << " }";
            first = false;
        }
    }

    json_filestream << "\n\t]" << endl;

    json_filestream << "}" << endl;
    json_filestream.close();
}

// write function to save genomes to file
void EXAMM::save_genome(RNN_Genome* genome, string genome_name = "rnn_genome") {
    genome->write_graphviz(output_directory + "/" + genome_name + "_" + to_string(genome->get_generation_id()) + ".gv");
    ofstream equations_filestream(
        output_directory + "/" + genome_name + "_" + to_string(genome->get_generation_id()) + ".txt"
    );
    genome->write_equations(equations_filestream);
    genome->write_to_file(output_directory + "/" + genome_name + "_" + to_string(genome->get_generation_id()) + ".bin");
    save_visualization_json(genome, "rnn_genome");
 }

RNN_Genome* EXAMM::generate_genome() {
    if ((max_genomes > 0 && speciation_strategy->get_evaluated_genomes() > max_genomes) || (max_wallclock_seconds > 0 && std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now() - startClock).count() >= max_wallclock_seconds)) {
        RNN_Genome* global_best_genome = speciation_strategy->get_global_best_genome();
        save_genome(global_best_genome, "global_best_genome");

        if (save_genome_option.compare("entire_population") == 0) {
            speciation_strategy->save_entire_population(output_directory);
        }
        Log::info("max_genomes: %d", max_genomes);
        Log::info("max_wallclock_seconds: %d", max_wallclock_seconds);
        Log::info("elapsed_seconds: %d", std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now() - startClock).count());
        // Log::info("max_genomes reached, terminating search");
        return NULL;
    }

    // if (max_wallclock_seconds > 0) {
    //     std::chrono::time_point<std::chrono::system_clock> now = std::chrono::system_clock::now();
    //     int64_t elapsed_seconds = std::chrono::duration_cast<std::chrono::seconds>(now - startClock).count();
    //     if (elapsed_seconds >= max_wallclock_seconds) {
    //         RNN_Genome* global_best_genome = speciation_strategy->get_global_best_genome();
    //         save_genome(global_best_genome, "global_best_genome");
    //         if (save_genome_option.compare("entire_population") == 0) {
    //             speciation_strategy->save_entire_population(output_directory);
    //         }
    //         return NULL;
    //     }
    // }

    examm_clock::time_point generate_started = examm_clock::now();
    long operator_us = 0;  // time inside mutate/crossover, so selection = generate - operators

    function<void(int32_t, RNN_Genome*)> mutate_function = [&operator_us, this](int32_t max_mutations, RNN_Genome* genome) {
        examm_clock::time_point started = examm_clock::now();
        this->mutate(max_mutations, genome);
        operator_us += microseconds_since(started);
    };

    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover_function =
        [&operator_us, this](RNN_Genome* parent1, RNN_Genome* parent2) {
            examm_clock::time_point started = examm_clock::now();
            RNN_Genome* child = this->crossover(parent1, parent2);
            operator_us += microseconds_since(started);
            return child;
        };

    RNN_Genome* genome = speciation_strategy->generate_genome(rng_0_1, generator, mutate_function, crossover_function);

    int32_t backprop_iterations = genome_property->get_bp_iterations();
    int32_t bp_min = genome_property->get_bp_min();
    int32_t bp_max = genome_property->get_bp_max();
    float slope = genome_property->get_bp_slope();
    float exponent = genome_property->get_bp_exponent();
    string type = genome_property->get_backprop_iterations_type();

    int32_t generated_genomes = speciation_strategy->get_generated_genomes();

    if (type == "scaled") {
        backprop_iterations = floor(pow(slope * generated_genomes, exponent)) + bp_min;
        // backprop_iterations = floor(slope * pow(double(generated_genomes), exponent)) + bp_min;
    } else if (type == "rand") {
        std::uniform_int_distribution<int32_t> dist(bp_min, bp_max);
        backprop_iterations = dist(generator);
        Log::info("Random int generator generated this number: %d, from range between: %d and %d\n", backprop_iterations, bp_min, bp_max);

    // } else if (type == "acc") {
        // backprop_iterations = floor((generated_genomes / double(slope)) + exponent) + bp_min;
    } else if (type != "const") {
        Log::fatal("Unknown bp_iterations_type specified: %s\n", type.c_str());
        exit(1);
    }

    if (bp_max > 0 && backprop_iterations > bp_max) {
        // if specified, make sure backprop iterations can't be higher than the
        // specified maximum
        backprop_iterations = bp_max;
    }

    Log::info("calculating backprop iterations using %s: bp_min: %d, bp_max: %d, generated_genomes: %d, slope: %f exponent: %f is iterations: %d\n", type.c_str(), bp_min, bp_max, generated_genomes, slope, exponent, backprop_iterations);

    genome_property->set_bp_iterations(backprop_iterations);

    genome_property->set_genome_properties(genome);
    // if (!epigenetic_weights) genome->initialize_randomly();

    // this is just a sanity check, can most likely comment out (checking to see
    // if all the paramemters are sane)
    Log::debug("getting mu/sigma after random initialization of copy!\n");
    double _mu, _sigma;
    genome->get_mu_sigma(genome->best_parameters, _mu, _sigma);

    // Generate Genome size log tracking
    Log::info("Generated New Genome\n");
    if(genome_size_log){
        string genome_values =
            speciation_strategy->generate_genome_size_values(genome, speciation_strategy->get_generated_genomes());
        (*generate_geneome_size_log_file) << genome_values << endl;

        // Saving the genome to txt file
        genome->write_manual_txt(output_directory + "/" + "size_log"+ "/" + "generated_genome" + "_" + to_string(genome->get_generation_id()) + ".txt");
    }

    long generate_us = microseconds_since(generate_started);
    generate_us_by_id[genome->get_generation_id()] = generate_us;
    operator_us_by_id[genome->get_generation_id()] = operator_us;
    total_generate_seconds += generate_us / 1e6;
    total_operator_seconds += operator_us / 1e6;

    return genome;
}

int32_t EXAMM::get_random_node_type() {
    return possible_node_types[rng_0_1(generator) * possible_node_types.size()];
}

void EXAMM::mutate(int32_t max_mutations, RNN_Genome* g) {
    if (growth_phase_genomes > 0 && reduction_phase_genomes > 0) {
        if (((speciation_strategy->get_generated_genomes() - 1) % (growth_phase_genomes + reduction_phase_genomes))
            < growth_phase_genomes) {
            Log::info(
                "\t Entering growth phase at Generated Genome - %d\n", speciation_strategy->get_generated_genomes()
            );
            add_node_rate = 1;
            add_edge_rate = 1;
            add_recurrent_edge_rate = 1;
            enable_edge_rate = 1;
            enable_node_rate = 1;
            split_node_rate = 1;
            split_edge_rate = 1;
            clone_rate = 1;
            disable_node_rate = 0;
            disable_edge_rate = 0;
            merge_node_rate = 0;
            Log::info("\t setting add_node rate - %d\n", (int) add_node_rate);
            Log::info("\t setting disable_node rate - %d\n", (int) disable_node_rate);
            Log::info("\t setting values for Genome - %d\n", g->get_generation_id());
        } else {
            Log::info(
                "\t Entering shrink phase at Generated Genome - %d\n", speciation_strategy->get_generated_genomes()
            );
            add_node_rate = 0;
            add_edge_rate = 0;
            add_recurrent_edge_rate = 0;
            enable_edge_rate = 0;
            enable_node_rate = 0;
            split_node_rate = 0;
            split_edge_rate = 0;
            clone_rate = 1;
            disable_node_rate = 1;
            disable_edge_rate = 1;
            merge_node_rate = 1;
            Log::info("\t setting add_node rate - %d\n", (int) add_node_rate);
            Log::info("\t setting disable_node rate - %d\n", (int) disable_node_rate);
            Log::info("\t setting values for Genome - %d\n", g->get_generation_id());
        }
    }
    double total = clone_rate + add_edge_rate + add_recurrent_edge_rate + enable_edge_rate + disable_edge_rate
                   + split_edge_rate + add_node_rate + enable_node_rate + disable_node_rate + split_node_rate
                   + merge_node_rate;

    bool modified = false;

    double mu, sigma;

    // g->write_graphviz("rnn_genome_premutate_" + to_string(g->get_generation_id()) + ".gv");

    // this genome will have copied over the parent ids of its parent, we can clear that and
    // set the generation id to the parent's generation id.
    g->parent_ids.clear();
    g->parent_ids.push_back(g->generation_id);

    g->get_mu_sigma(g->best_parameters, mu, sigma);
    g->clear_generated_by();
    // the the weights in the genome to it's best parameters
    // for epigenetic iniitalization
    if (g->best_parameters.size() == 0) {
        g->set_weights(g->initial_parameters);
        g->get_mu_sigma(g->initial_parameters, mu, sigma);
    } else {
        g->set_weights(g->best_parameters);
        g->get_mu_sigma(g->best_parameters, mu, sigma);
    }

    int32_t number_mutations = 0;

    for (;;) {
        if (modified) {
            modified = false;
            number_mutations++;
        }
        if (number_mutations >= max_mutations) {
            break;
        }

        g->assign_reachability();
        double rng = rng_0_1(generator) * total;
        int32_t new_node_type = get_random_node_type();
        string node_type_str = NODE_TYPES[new_node_type];
        Log::debug("rng: %lf, total: %lf, new node type: %d (%s)\n", rng, total, new_node_type, node_type_str.c_str());

        if (rng < clone_rate) {
            Log::debug("\tcloned\n");
            g->set_generated_by("clone");
            modified = true;
            continue;
        }
        rng -= clone_rate;
        if (rng < add_edge_rate) {
            modified = g->add_edge(mu, sigma, edge_innovation_count);
            Log::debug("\tadding edge, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("add_edge");
            }
            continue;
        }
        rng -= add_edge_rate;

        if (rng < add_recurrent_edge_rate) {
            uniform_int_distribution<int32_t> dist = genome_property->get_recurrent_depth_dist();
            modified = g->add_recurrent_edge(mu, sigma, dist, edge_innovation_count);
            Log::debug("\tadding recurrent edge, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("add_recurrent_edge");
            }
            continue;
        }
        rng -= add_recurrent_edge_rate;

        if (rng < enable_edge_rate) {
            modified = g->enable_edge();
            Log::debug("\tenabling edge, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("enable_edge");
            }
            continue;
        }
        rng -= enable_edge_rate;

        if (rng < disable_edge_rate) {
            modified = g->disable_edge();
            Log::debug("\tdisabling edge, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("disable_edge");
            }
            continue;
        }
        rng -= disable_edge_rate;

        if (rng < split_edge_rate) {
            uniform_int_distribution<int32_t> dist = genome_property->get_recurrent_depth_dist();
            modified = g->split_edge(mu, sigma, new_node_type, dist, edge_innovation_count, node_innovation_count);
            Log::debug("\tsplitting edge, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("split_edge(" + node_type_str + ")");
            }
            continue;
        }
        rng -= split_edge_rate;

        if (rng < add_node_rate) {
            uniform_int_distribution<int32_t> dist = genome_property->get_recurrent_depth_dist();
            modified = g->add_node(mu, sigma, new_node_type, dist, edge_innovation_count, node_innovation_count);
            Log::debug("\tadding node, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("add_node(" + node_type_str + ")");
            }
            continue;
        }
        rng -= add_node_rate;

        if (rng < enable_node_rate) {
            modified = g->enable_node();
            Log::debug("\tenabling node, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("enable_node");
            }
            continue;
        }
        rng -= enable_node_rate;

        if (rng < disable_node_rate) {
            modified = g->disable_node();
            Log::debug("\tdisabling node, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("disable_node");
            }
            continue;
        }
        rng -= disable_node_rate;

        if (rng < split_node_rate) {
            uniform_int_distribution<int32_t> dist = genome_property->get_recurrent_depth_dist();
            modified = g->split_node(mu, sigma, new_node_type, dist, edge_innovation_count, node_innovation_count);
            Log::debug("\tsplitting node, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("split_node(" + node_type_str + ")");
            }
            continue;
        }
        rng -= split_node_rate;

        if (rng < merge_node_rate) {
            uniform_int_distribution<int32_t> dist = genome_property->get_recurrent_depth_dist();
            modified = g->merge_node(mu, sigma, new_node_type, dist, edge_innovation_count, node_innovation_count);
            Log::debug("\tmerging node, modified: %d\n", modified);
            if (modified) {
                g->set_generated_by("merge_node(" + node_type_str + ")");
            }
            continue;
        }
        rng -= merge_node_rate;
    }

    // get the new set of parameters (as new paramters may have been
    // added duriung mutation) and set them to the initial parameters
    // for epigenetic_initialization

    vector<double> new_parameters;

    g->get_weights(new_parameters);
    g->initial_parameters = new_parameters;

    if (Log::at_level(Log::DEBUG)) {
        g->get_mu_sigma(new_parameters, mu, sigma);
    }

    g->assign_reachability();

    // reset the genomes statistics (as these carry over on copy)
    g->best_validation_mse = EXAMM_MAX_DOUBLE;
    g->best_validation_mae = EXAMM_MAX_DOUBLE;

    if (Log::at_level(Log::DEBUG)) {
        Log::debug("checking parameters after mutation\n");
        g->get_mu_sigma(g->initial_parameters, mu, sigma);
    }

    g->best_parameters.clear();
}

void EXAMM::attempt_node_insert(
    vector<RNN_Node_Interface*>& child_nodes, const RNN_Node_Interface* node, const vector<double>& new_weights
) {
    for (int32_t i = 0; i < (int32_t) child_nodes.size(); i++) {
        if (child_nodes[i]->get_innovation_number() == node->get_innovation_number()) {
            return;
        }
    }

    RNN_Node_Interface* node_copy = node->copy();
    node_copy->set_weights(new_weights);

    child_nodes.insert(
        upper_bound(child_nodes.begin(), child_nodes.end(), node_copy, sort_RNN_Nodes_by_depth()), node_copy
    );
}

void EXAMM::attempt_edge_insert(
    vector<RNN_Edge*>& child_edges, vector<RNN_Node_Interface*>& child_nodes, RNN_Edge* edge, RNN_Edge* second_edge,
    bool set_enabled
) {
    for (int32_t i = 0; i < (int32_t) child_edges.size(); i++) {
        if (child_edges[i]->get_innovation_number() == edge->get_innovation_number()) {
            Log::fatal(
                "ERROR in crossover! trying to push an edge with innovation_number: %d and it already exists in the "
                "vector!\n",
                edge->get_innovation_number()
            );

            Log::fatal("vector innovation numbers: ");
            for (int32_t i = 0; i < (int32_t) child_edges.size(); i++) {
                Log::fatal("\t%d", child_edges[i]->get_innovation_number());
            }

            Log::fatal("This should never happen!\n");
            exit(1);

            return;
        } else if (child_edges[i]->get_input_innovation_number() == edge->get_input_innovation_number()
                   && child_edges[i]->get_output_innovation_number() == edge->get_output_innovation_number()) {
            Log::debug(
                "Not inserting edge in crossover operation as there was already an edge with the same input and output "
                "innovation numbers!\n"
            );
            return;
        }
    }

    vector<double> new_input_weights, new_output_weights;
    double new_weight = 0.0;
    if (second_edge != NULL) {
        double crossover_value = rng_crossover_weight(generator);
        new_weight = crossover_value * -(second_edge->weight - edge->weight) + edge->weight;

        Log::trace(
            "EDGE WEIGHT CROSSOVER :: better: %lf, worse: %lf, crossover_value: %lf, new_weight: %lf\n", edge->weight,
            second_edge->weight, crossover_value, new_weight
        );

        vector<double> input_weights1, input_weights2, output_weights1, output_weights2;
        edge->get_input_node()->get_weights(input_weights1);
        edge->get_output_node()->get_weights(output_weights1);

        second_edge->get_input_node()->get_weights(input_weights2);
        second_edge->get_output_node()->get_weights(output_weights2);

        new_input_weights.resize(input_weights1.size());
        new_output_weights.resize(output_weights1.size());

        // can check to see if input weights lengths are same
        // can check to see if output weights lengths are same

        for (int32_t i = 0; i < (int32_t) new_input_weights.size(); i++) {
            new_input_weights[i] = crossover_value * -(input_weights2[i] - input_weights1[i]) + input_weights1[i];
            Log::trace("\tnew input weights[%d]: %lf\n", i, new_input_weights[i]);
        }

        for (int32_t i = 0; i < (int32_t) new_output_weights.size(); i++) {
            new_output_weights[i] = crossover_value * -(output_weights2[i] - output_weights1[i]) + output_weights1[i];
            Log::trace("\tnew output weights[%d]: %lf\n", i, new_output_weights[i]);
        }

    } else {
        new_weight = edge->weight;
        edge->get_input_node()->get_weights(new_input_weights);
        edge->get_output_node()->get_weights(new_output_weights);
    }

    attempt_node_insert(child_nodes, edge->get_input_node(), new_input_weights);
    attempt_node_insert(child_nodes, edge->get_output_node(), new_output_weights);

    RNN_Edge* edge_copy = edge->copy(child_nodes);

    edge_copy->enabled = set_enabled;
    edge_copy->weight = new_weight;

    // edges have already been copied
    child_edges.insert(
        upper_bound(child_edges.begin(), child_edges.end(), edge_copy, sort_RNN_Edges_by_depth()), edge_copy
    );
}

void EXAMM::attempt_recurrent_edge_insert(
    vector<RNN_Recurrent_Edge*>& child_recurrent_edges, vector<RNN_Node_Interface*>& child_nodes,
    RNN_Recurrent_Edge* recurrent_edge, RNN_Recurrent_Edge* second_edge, bool set_enabled
) {
    for (int32_t i = 0; i < (int32_t) child_recurrent_edges.size(); i++) {
        if (child_recurrent_edges[i]->get_innovation_number() == recurrent_edge->get_innovation_number()) {
            Log::fatal(
                "ERROR in crossover! trying to push an recurrent_edge with innovation_number: %d  and it already "
                "exists in the vector!\n",
                recurrent_edge->get_innovation_number()
            );
            Log::fatal("vector innovation numbers:\n");
            for (int32_t i = 0; i < (int32_t) child_recurrent_edges.size(); i++) {
                Log::fatal("\t %d", child_recurrent_edges[i]->get_innovation_number());
            }

            Log::fatal("This should never happen!\n");
            exit(1);

            return;
        } else if (child_recurrent_edges[i]->get_input_innovation_number()
                       == recurrent_edge->get_input_innovation_number()
                   && child_recurrent_edges[i]->get_output_innovation_number()
                          == recurrent_edge->get_output_innovation_number()) {
            Log::debug(
                "Not inserting recurrent_edge in crossover operation as there was already an recurrent_edge with the "
                "same input and output innovation numbers!\n"
            );
            return;
        }
    }

    vector<double> new_input_weights, new_output_weights;
    double new_weight = 0.0;
    if (second_edge != NULL) {
        double crossover_value = rng_crossover_weight(generator);
        new_weight = crossover_value * -(second_edge->weight - recurrent_edge->weight) + recurrent_edge->weight;

        Log::debug(
            "RECURRENT EDGE WEIGHT CROSSOVER :: better: %lf, worse: %lf, crossover_value: %lf, new_weight: %lf\n",
            recurrent_edge->weight, second_edge->weight, crossover_value, new_weight
        );

        vector<double> input_weights1, input_weights2, output_weights1, output_weights2;
        recurrent_edge->get_input_node()->get_weights(input_weights1);
        recurrent_edge->get_output_node()->get_weights(output_weights1);

        second_edge->get_input_node()->get_weights(input_weights2);
        second_edge->get_output_node()->get_weights(output_weights2);

        new_input_weights.resize(input_weights1.size());
        new_output_weights.resize(output_weights1.size());

        for (int32_t i = 0; i < (int32_t) new_input_weights.size(); i++) {
            new_input_weights[i] = crossover_value * -(input_weights2[i] - input_weights1[i]) + input_weights1[i];
            Log::trace("\tnew input weights[%d]: %lf\n", i, new_input_weights[i]);
        }

        for (int32_t i = 0; i < (int32_t) new_output_weights.size(); i++) {
            new_output_weights[i] = crossover_value * -(output_weights2[i] - output_weights1[i]) + output_weights1[i];
            Log::trace("\tnew output weights[%d]: %lf\n", i, new_output_weights[i]);
        }

    } else {
        new_weight = recurrent_edge->weight;
        recurrent_edge->get_input_node()->get_weights(new_input_weights);
        recurrent_edge->get_output_node()->get_weights(new_output_weights);
    }

    attempt_node_insert(child_nodes, recurrent_edge->get_input_node(), new_input_weights);
    attempt_node_insert(child_nodes, recurrent_edge->get_output_node(), new_output_weights);

    RNN_Recurrent_Edge* recurrent_edge_copy = recurrent_edge->copy(child_nodes);

    recurrent_edge_copy->enabled = set_enabled;
    recurrent_edge_copy->weight = new_weight;

    // recurrent_edges have already been copied
    child_recurrent_edges.insert(
        upper_bound(
            child_recurrent_edges.begin(), child_recurrent_edges.end(), recurrent_edge_copy,
            sort_RNN_Recurrent_Edges_by_depth()
        ),
        recurrent_edge_copy
    );
}

RNN_Genome* EXAMM::crossover(RNN_Genome* p1, RNN_Genome* p2) {
    Log::info("generating new genome by crossover!\n");
    Log::info("p1->island: %d, p2->island: %d\n", p1->get_group_id(), p2->get_group_id());
    Log::info("p1->number_inputs: %d, p2->number_inputs: %d\n", p1->get_number_inputs(), p2->get_number_inputs());

    for (int32_t i = 0; i < (int32_t) p1->nodes.size(); i++) {
        Log::debug(
            "p1 node[%d], in: %d, depth: %lf, layer_type: %d, node_type: %d, reachable: %d, enabled: %d\n", i,
            p1->nodes[i]->get_innovation_number(), p1->nodes[i]->get_depth(), p1->nodes[i]->get_layer_type(),
            p1->nodes[i]->get_node_type(), p1->nodes[i]->is_reachable(), p1->nodes[i]->is_enabled()
        );
    }

    for (int32_t i = 0; i < (int32_t) p2->nodes.size(); i++) {
        Log::debug(
            "p2 node[%d], in: %d, depth: %lf, layer_type: %d, node_type: %d, reachable: %d, enabled: %d\n", i,
            p2->nodes[i]->get_innovation_number(), p2->nodes[i]->get_depth(), p2->nodes[i]->get_layer_type(),
            p2->nodes[i]->get_node_type(), p2->nodes[i]->is_reachable(), p2->nodes[i]->is_enabled()
        );
    }

    double _mu, _sigma;
    Log::debug("getting p1 mu/sigma!\n");
    if (p1->best_parameters.size() == 0) {
        p1->set_weights(p1->initial_parameters);
        p1->get_mu_sigma(p1->initial_parameters, _mu, _sigma);
    } else {
        p1->set_weights(p1->best_parameters);
        p1->get_mu_sigma(p1->best_parameters, _mu, _sigma);
    }

    Log::debug("getting p2 mu/sigma!\n");
    if (p2->best_parameters.size() == 0) {
        p2->set_weights(p2->initial_parameters);
        p2->get_mu_sigma(p2->initial_parameters, _mu, _sigma);
    } else {
        p2->set_weights(p2->best_parameters);
        p2->get_mu_sigma(p2->best_parameters, _mu, _sigma);
    }

    // nodes are copied in the attempt_node_insert_function
    vector<RNN_Node_Interface*> child_nodes;
    vector<RNN_Edge*> child_edges;
    vector<RNN_Recurrent_Edge*> child_recurrent_edges;

    // edges are not sorted in order of innovation number, they need to be
    vector<RNN_Edge*> p1_edges = p1->edges;
    vector<RNN_Edge*> p2_edges = p2->edges;

    sort(p1_edges.begin(), p1_edges.end(), sort_RNN_Edges_by_innovation());
    sort(p2_edges.begin(), p2_edges.end(), sort_RNN_Edges_by_innovation());

    Log::debug("\tp1 innovation numbers AFTER SORT:\n");
    for (int32_t i = 0; i < (int32_t) p1_edges.size(); i++) {
        Log::trace("\t\t%d\n", p1_edges[i]->innovation_number);
    }
    Log::debug("\tp2 innovation numbers AFTER SORT:\n");
    for (int32_t i = 0; i < (int32_t) p2_edges.size(); i++) {
        Log::debug("\t\t%d\n", p2_edges[i]->innovation_number);
    }

    vector<RNN_Recurrent_Edge*> p1_recurrent_edges = p1->recurrent_edges;
    vector<RNN_Recurrent_Edge*> p2_recurrent_edges = p2->recurrent_edges;

    sort(p1_recurrent_edges.begin(), p1_recurrent_edges.end(), sort_RNN_Recurrent_Edges_by_innovation());
    sort(p2_recurrent_edges.begin(), p2_recurrent_edges.end(), sort_RNN_Recurrent_Edges_by_innovation());

    int32_t p1_position = 0;
    int32_t p2_position = 0;

    while (p1_position < (int32_t) p1_edges.size() && p2_position < (int32_t) p2_edges.size()) {
        RNN_Edge* p1_edge = p1_edges[p1_position];
        RNN_Edge* p2_edge = p2_edges[p2_position];

        int32_t p1_innovation = p1_edge->innovation_number;
        int32_t p2_innovation = p2_edge->innovation_number;

        if (p1_innovation == p2_innovation) {
            attempt_edge_insert(child_edges, child_nodes, p1_edge, p2_edge, true);

            p1_position++;
            p2_position++;
        } else if (p1_innovation < p2_innovation) {
            bool set_enabled = rng_0_1(generator) < more_fit_crossover_rate;
            if (p1_edge->is_reachable()) {
                set_enabled = true;
            } else {
                set_enabled = false;
            }

            attempt_edge_insert(child_edges, child_nodes, p1_edge, NULL, set_enabled);

            p1_position++;
        } else {
            bool set_enabled = rng_0_1(generator) < less_fit_crossover_rate;
            if (p2_edge->is_reachable() && set_enabled) {
                set_enabled = true;
            } else {
                set_enabled = false;
            }

            attempt_edge_insert(child_edges, child_nodes, p2_edge, NULL, set_enabled);

            p2_position++;
        }
    }

    while (p1_position < (int32_t) p1_edges.size()) {
        RNN_Edge* p1_edge = p1_edges[p1_position];

        bool set_enabled = rng_0_1(generator) < more_fit_crossover_rate;
        if (p1_edge->is_reachable()) {
            set_enabled = true;
        } else {
            set_enabled = false;
        }

        attempt_edge_insert(child_edges, child_nodes, p1_edge, NULL, set_enabled);

        p1_position++;
    }

    while (p2_position < (int32_t) p2_edges.size()) {
        RNN_Edge* p2_edge = p2_edges[p2_position];

        bool set_enabled = rng_0_1(generator) < less_fit_crossover_rate;
        if (p2_edge->is_reachable() && set_enabled) {
            set_enabled = true;
        } else {
            set_enabled = false;
        }

        attempt_edge_insert(child_edges, child_nodes, p2_edge, NULL, set_enabled);

        p2_position++;
    }

    // do the same for recurrent_edges
    p1_position = 0;
    p2_position = 0;

    while (p1_position < (int32_t) p1_recurrent_edges.size() && p2_position < (int32_t) p2_recurrent_edges.size()) {
        RNN_Recurrent_Edge* p1_recurrent_edge = p1_recurrent_edges[p1_position];
        RNN_Recurrent_Edge* p2_recurrent_edge = p2_recurrent_edges[p2_position];

        int32_t p1_innovation = p1_recurrent_edge->innovation_number;
        int32_t p2_innovation = p2_recurrent_edge->innovation_number;

        if (p1_innovation == p2_innovation) {
            // do weight crossover
            attempt_recurrent_edge_insert(
                child_recurrent_edges, child_nodes, p1_recurrent_edge, p2_recurrent_edge, true
            );

            p1_position++;
            p2_position++;
        } else if (p1_innovation < p2_innovation) {
            bool set_enabled = rng_0_1(generator) < more_fit_crossover_rate;
            if (p1_recurrent_edge->is_reachable()) {
                set_enabled = true;
            } else {
                set_enabled = false;
            }

            attempt_recurrent_edge_insert(child_recurrent_edges, child_nodes, p1_recurrent_edge, NULL, set_enabled);

            p1_position++;
        } else {
            bool set_enabled = rng_0_1(generator) < less_fit_crossover_rate;
            if (p2_recurrent_edge->is_reachable() && set_enabled) {
                set_enabled = true;
            } else {
                set_enabled = false;
            }

            attempt_recurrent_edge_insert(child_recurrent_edges, child_nodes, p2_recurrent_edge, NULL, set_enabled);

            p2_position++;
        }
    }

    while (p1_position < (int32_t) p1_recurrent_edges.size()) {
        RNN_Recurrent_Edge* p1_recurrent_edge = p1_recurrent_edges[p1_position];

        bool set_enabled = rng_0_1(generator) < more_fit_crossover_rate;
        if (p1_recurrent_edge->is_reachable()) {
            set_enabled = true;
        } else {
            set_enabled = false;
        }

        attempt_recurrent_edge_insert(child_recurrent_edges, child_nodes, p1_recurrent_edge, NULL, set_enabled);

        p1_position++;
    }

    while (p2_position < (int32_t) p2_recurrent_edges.size()) {
        RNN_Recurrent_Edge* p2_recurrent_edge = p2_recurrent_edges[p2_position];

        bool set_enabled = rng_0_1(generator) < less_fit_crossover_rate;
        if (p2_recurrent_edge->is_reachable() && set_enabled) {
            set_enabled = true;
        } else {
            set_enabled = false;
        }

        attempt_recurrent_edge_insert(child_recurrent_edges, child_nodes, p2_recurrent_edge, NULL, set_enabled);

        p2_position++;
    }

    sort(child_nodes.begin(), child_nodes.end(), sort_RNN_Nodes_by_depth());
    sort(child_edges.begin(), child_edges.end(), sort_RNN_Edges_by_depth());
    sort(child_recurrent_edges.begin(), child_recurrent_edges.end(), sort_RNN_Recurrent_Edges_by_depth());

    RNN_Genome* child = new RNN_Genome(child_nodes, child_edges, child_recurrent_edges, weight_rules);
    genome_property->set_genome_properties(child);
    // child->set_parameter_names(input_parameter_names, output_parameter_names);
    // child->set_normalize_bounds(normalize_type, normalize_mins, normalize_maxs, normalize_avgs, normalize_std_devs);

    // set the genome's parent ids
    child->parent_ids.clear();
    child->parent_ids.push_back(p1->generation_id);
    child->parent_ids.push_back(p2->generation_id);

    if (p1->get_group_id() == p2->get_group_id()) {
        child->set_generated_by("crossover");
    } else {
        child->set_generated_by("island_crossover");
    }

    double mu, sigma;

    vector<double> new_parameters;

    // if weight_inheritance is same, all the weights of the child genome would be initialized as weight_initialize
    // method
    WeightType weight_initialize = weight_rules->get_weight_initialize_method();
    WeightType weight_inheritance = weight_rules->get_weight_inheritance_method();
    if (weight_inheritance == weight_initialize && weight_inheritance != WeightType::GP) {
        Log::debug(
            "weight inheritance at crossover method is %s, setting weights to %s randomly \n",
            WEIGHT_TYPES_STRING[weight_inheritance].c_str(), WEIGHT_TYPES_STRING[weight_inheritance].c_str()
        );
        child->initialize_randomly();
    }

    child->get_weights(new_parameters);
    Log::debug("getting mu/sigma before assign reachability\n");
    child->get_mu_sigma(new_parameters, mu, sigma);

    child->assign_reachability();

    // reset the genomes statistics (as these carry over on copy)
    child->best_validation_mse = EXAMM_MAX_DOUBLE;
    child->best_validation_mae = EXAMM_MAX_DOUBLE;

    // get the new set of parameters (as new paramters may have been
    // added duriung mutatino) and set them to the initial parameters
    // for epigenetic_initialization
    child->get_weights(new_parameters);
    child->initial_parameters = new_parameters;

    Log::debug("checking parameters after crossover\n");
    child->get_mu_sigma(child->initial_parameters, mu, sigma);

    child->best_parameters.clear();

    return child;
}

// uniform_int_distribution<int32_t> EXAMM::get_recurrent_depth_dist() {
//     return uniform_int_distribution<int32_t>(this->min_recurrent_depth, this->max_recurrent_depth);
// }

void EXAMM::check_weight_initialize_validity() {
    WeightType weight_initialize = weight_rules->get_weight_initialize_method();
    WeightType weight_inheritance = weight_rules->get_weight_inheritance_method();
    WeightType mutated_component_weight = weight_rules->get_mutated_components_weight_method();

    if (weight_initialize < 0) {
        Log::fatal("Weight initalization is set to NONE, this should not happen! \n");
        exit(1);
    }
    if (weight_inheritance < 0) {
        Log::fatal("Weight inheritance is set to NONE, this should not happen! \n");
        exit(1);
    }
    if (mutated_component_weight < 0) {
        Log::fatal("Mutated component weight is set to NONE, this should not happen! \n");
        exit(1);
    }
    if (weight_initialize == WeightType::LAMARCKIAN) {
        Log::fatal("Weight initialization method is set to Lamarckian! \n");
        exit(1);
    }
    if (weight_inheritance != weight_initialize && weight_inheritance != WeightType::LAMARCKIAN) {
        Log::fatal(
            "Weight initialize is %s, weight inheritance is %s\n", WEIGHT_TYPES_STRING[weight_initialize].c_str(),
            WEIGHT_TYPES_STRING[weight_inheritance].c_str()
        );
        exit(1);
    }
    if (mutated_component_weight != weight_initialize && mutated_component_weight != WeightType::LAMARCKIAN) {
        Log::fatal(
            "Weight initialize is %s, new component weight is %s\n", WEIGHT_TYPES_STRING[weight_initialize].c_str(),
            WEIGHT_TYPES_STRING[mutated_component_weight].c_str()
        );
        exit(1);
    }
}

void EXAMM::initialize_seed_genome() {
    RNN_Genome* seed_genome = speciation_strategy->get_seed_genome();
    edge_innovation_count = seed_genome->get_max_edge_innovation_count() + 1;
    node_innovation_count = seed_genome->get_max_node_innovation_count() + 1;

    seed_genome->set_generated_by("initial");
    seed_genome->best_validation_mse = EXAMM_MAX_DOUBLE;
    seed_genome->best_validation_mse = EXAMM_MAX_DOUBLE;
    seed_genome->best_validation_mae = EXAMM_MAX_DOUBLE;
    seed_genome->best_parameters.clear();
}

void EXAMM::set_evolution_hyper_parameters() {
    more_fit_crossover_rate = 1.00;
    less_fit_crossover_rate = 0.50;

    clone_rate = 1.0;
    add_edge_rate = 1.0;
    add_recurrent_edge_rate = 1.0;
    enable_edge_rate = 1.0;
    disable_edge_rate = 1.0;
    split_edge_rate = 0.0;

    bool node_ops = true;
    if (node_ops) {
        add_node_rate = 1.0;
        enable_node_rate = 1.0;
        // disable_node_rate = 3.0;
        disable_node_rate = 1.0;
        split_node_rate = 1.0;
        merge_node_rate = 1.0;

    } else {
        add_node_rate = 0.0;
        enable_node_rate = 0.0;
        disable_node_rate = 0.0;
        split_node_rate = 0.0;
        merge_node_rate = 0.0;
    }
}
