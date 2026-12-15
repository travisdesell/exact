#ifndef EXAMM_HXX
#define EXAMM_HXX

#include <fstream>
using std::ofstream;

#include <map>
using std::map;

#include <sstream>
using std::ostringstream;

#include <string>
using std::string;
using std::to_string;

#include <vector>
using std::vector;

#include "rnn/genome_property.hxx"
#include "rnn/rnn_genome.hxx"
#include "speciation_strategy.hxx"
#include "time_series/time_series.hxx"
#include "weights/weight_rules.hxx"

class EXAMM {
   private:
    int32_t island_size;
    int32_t number_islands;

    int32_t max_genomes;
    int32_t max_wallclock_seconds;
    int32_t total_bp_epochs;
    SpeciationStrategy* speciation_strategy;
    WeightRules* weight_rules;
    GenomeProperty* genome_property;

    int32_t edge_innovation_count;
    int32_t node_innovation_count;

    map<string, int32_t> inserted_from_map;
    map<string, int32_t> generated_from_map;

    minstd_rand0 generator;
    uniform_real_distribution<double> rng_0_1;
    uniform_real_distribution<double> rng_crossover_weight;

    double more_fit_crossover_rate;
    double less_fit_crossover_rate;

    double clone_rate;

    double add_edge_rate;
    double add_recurrent_edge_rate;
    double enable_edge_rate;
    double disable_edge_rate;
    double split_edge_rate;

    double add_node_rate;
    double enable_node_rate;
    double disable_node_rate;
    double split_node_rate;
    double merge_node_rate;

    vector<int32_t> possible_node_types = {SIMPLE_NODE, JORDAN_NODE, ELMAN_NODE, UGRNN_NODE,
                                           MGU_NODE,    GRU_NODE,    DELTA_NODE, LSTM_NODE};

    vector<string> op_log_ordering;
    map<string, int32_t> inserted_counts;
    map<string, int32_t> generated_counts;

    string output_directory;
    ofstream* log_file;
    ofstream* op_log_file;
    ofstream* genome_stats_log_file;
    ofstream* genome_log_file;  // one row per returned genome, for every strategy (evaluation-time bias)
    int32_t returned_genomes;   // genomes back from workers, NaN-fitness discards included

    // Overhead timers (H4, E3): master-side time spent outside evaluation, the same for every
    // strategy. Per genome in genome_log.csv, totals in overhead_summary.csv.
    map<int32_t, long> generate_us_by_id;  // generation id -> generate_genome() us, until logged
    map<int32_t, long> operator_us_by_id;  // generation id -> us inside mutate/crossover, until logged
    map<int32_t, long> wait_us_by_id;      // generation id -> lock wait the driver reported, until logged
    double total_generate_seconds;         // generate_genome(), operators included
    double total_operator_seconds;         // mutate and crossover only
    double total_strategy_insert_seconds;  // speciation_strategy->insert_genome() only
    double total_insert_seconds;           // insert_genome() up to its genome_log.csv row
    double total_wait_seconds;             // workers waiting for the master (threaded driver only)
    double total_evaluation_seconds;       // sum of the workers' backprop times
    ofstream* size_log_file;
    ofstream* generate_geneome_size_log_file;
    ofstream* best_genome_size_log;
    ofstream* global_best_genome_size_log;
    std::chrono::time_point<std::chrono::system_clock> startClock;

    string genome_file_name;
    string save_genome_option;

    bool generate_op_log;
    bool generate_visualization_json;

    int32_t growth_phase_genomes;
    int32_t reduction_phase_genomes;
    // size log check
    int32_t genome_size_log;

    double harada_selection_ratio;
    int32_t is_harada_selection;

    // The key is the genome's generation_id
    // This is for Selection WhilE Evaluating (SWEET)
    int32_t is_sweet;

    uint32_t seed;       // seed of EXAMM's evolution stream (generator)
    string seed_source;  // "--seed" or "clock"

    /** Writes seeds.csv (this run's seeds and where each came from) to the output directory. */
    void write_seeds_file();

   public:
    EXAMM(
        int32_t _island_size, int32_t _number_islands, int32_t _max_genomes, int32_t _max_wallclock_seconds, 
        SpeciationStrategy* _speciation_strategy, WeightRules* _weight_rules, GenomeProperty* _genome_property, 
        string _output_directory, string _save_genome_option, bool _generate_op_log, bool _generate_visualization_json,
        int32_t _growth_phase_genomes, int32_t _reduction_phase_genomes, int32_t _genome_size_log, int32_t _is_harada_selection, 
        double _harada_selection_ratio, int32_t _is_sweet, uint32_t _seed, string _seed_source
    );

    ~EXAMM();

    void print();
    void update_log();

    void set_possible_node_types(vector<string> possible_node_type_strings);

    uniform_int_distribution<int32_t> get_recurrent_depth_dist();
    // update the size logs
    void update_size_log();
    // generate the logs of csv
    void generate_size_count();

    int32_t get_random_node_type();

    RNN_Genome* generate_genome();
    bool insert_genome(RNN_Genome* genome);

    /**
     * Time a worker spent waiting for the master on this genome's behalf (lock wait in the
     * threaded driver), logged in its genome_log.csv row as Wait_Us. Calls add up.
     */
    void add_wait_microseconds(int32_t generation_id, long microseconds);

    /**
     * Writes overhead_summary.csv (one row: wall time, master busy time by part, worker wait,
     * evaluation time) into the output directory and logs it. Call once, after the search ends.
     * driver_busy_seconds: the MPI master's whole message handling (receive, (de)serialise,
     * generate/insert, send); negative when the driver has none (threaded driver), left blank.
     */
    void write_overhead_summary(double driver_busy_seconds = -1.0);

    void mutate(int32_t max_mutations, RNN_Genome* p1);

    void attempt_node_insert(
        vector<RNN_Node_Interface*>& child_nodes, const RNN_Node_Interface* node, const vector<double>& new_weights
    );
    void attempt_edge_insert(
        vector<RNN_Edge*>& child_edges, vector<RNN_Node_Interface*>& child_nodes, RNN_Edge* edge, RNN_Edge* second_edge,
        bool set_enabled
    );
    void attempt_recurrent_edge_insert(
        vector<RNN_Recurrent_Edge*>& child_recurrent_edges, vector<RNN_Node_Interface*>& child_nodes,
        RNN_Recurrent_Edge* recurrent_edge, RNN_Recurrent_Edge* second_edge, bool set_enabled
    );
    RNN_Genome* crossover(RNN_Genome* p1, RNN_Genome* p2);

    double get_best_fitness();
    double get_worst_fitness();
    RNN_Genome* get_best_genome();
    RNN_Genome* get_worst_genome();

    void save_visualization_json(RNN_Genome* genome, string genome_name);
    void save_genome(RNN_Genome* genome, string genome_name);
    void add_evaluating_genome(RNN_Genome* genome);
    void remove_evaluating_genome(RNN_Genome* genome);
    bool uses_evaluating_genomes() const;

    string get_output_directory() const;

    void check_weight_initialize_validity();
    void generate_log();
    void set_evolution_hyper_parameters();
    void initialize_seed_genome();
    void update_op_log_statistics(RNN_Genome* genome, int32_t insert_position);
    /** One genome_log.csv row. insert_position < 0: not kept; nan_fitness: discarded before the strategy saw it. */
    void write_genome_log(
        RNN_Genome* genome, int32_t insert_position, bool nan_fitness, long strategy_insert_us, long insert_us
    );
};

#endif
