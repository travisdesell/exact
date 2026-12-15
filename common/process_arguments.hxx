#ifndef PROCESS_ARGUMENTS_HXX
#define PROCESS_ARGUMENTS_HXX

#include <chrono>
#include <string>
using std::string;

#include <thread>
using std::thread;

#include <vector>
using std::vector;

#include "common/arguments.hxx"
#include "common/log.hxx"
#include "examm/examm.hxx"
#include "examm/island_speciation_strategy.hxx"
#include "examm/neat_speciation_strategy.hxx"
#include "examm/map_elites_speciation_strategy.hxx"
#include "examm/som_speciation_strategy.hxx"
#include "rnn/rnn_genome.hxx"
#include "time_series/time_series.hxx"

EXAMM* generate_examm_from_arguments(
    const vector<string>& arguments, TimeSeriesSets* time_series_sets, WeightRules* weight_rules,
    RNN_Genome* seed_genome
);
SpeciationStrategy* generate_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
);
IslandSpeciationStrategy* generate_island_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
);
NeatSpeciationStrategy* generate_neat_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
);
SomSpeciationStrategy* generate_som_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
);
MapElitesSpeciationStrategy* generate_map_elites_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
);

bool is_island_strategy(string strategy_name);
bool is_neat_strategy(string strategy_name);
bool is_som_strategy(string strategy_name);
bool is_map_elites_strategy(string strategy_name);
void set_island_transfer_learning_parameters(
    const vector<string>& arguments, IslandSpeciationStrategy* island_strategy
);

void write_time_series_to_file(const vector<string>& arguments, TimeSeriesSets* time_series_sets);
void get_train_validation_data(
    const vector<string>& arguments, TimeSeriesSets* time_series_sets, vector<vector<vector<double> > >& traing_inputs,
    vector<vector<vector<double> > >& train_outputs, vector<vector<vector<double> > >& test_inputs,
    vector<vector<vector<double> > >& test_outputs
);
void slice_input_data(
    vector<vector<vector<double> > >& traing_inputs, vector<vector<vector<double> > >& train_outputs,
    int32_t sequence_length
);
vector<vector<double> > slice_time_series(
    int32_t start_index, int32_t sequence_length, int32_t num_parameter, const vector<vector<double> >& time_series
);

/**
 * Equalised evaluation time for evaluation-time bias experiments (--pad_evaluation_ms): after
 * training, sleep until the evaluation has taken pad_ms in total, so every genome takes the same
 * time to come back. pad_ms <= 0 does nothing. Returns the overrun in ms (> 0 when training alone
 * took longer than pad_ms, so that genome was not equalised).
 */
long pad_evaluation(std::chrono::steady_clock::time_point started, int32_t pad_ms);

#endif