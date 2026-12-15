#include <functional>
using std::function;

#include <algorithm>
#include <chrono>

// #include <iostream>

#include <random>
#include <utility>

using std::minstd_rand0;
using std::uniform_real_distribution;

#include <string>
using std::string;

#include "common/files.hxx"
#include "common/log.hxx"
#include "examm.hxx"
#include "island_speciation_strategy.hxx"
#include "rnn/rnn_genome.hxx"

/**
 *
 */
IslandSpeciationStrategy::IslandSpeciationStrategy(
    int32_t _number_of_islands, int32_t _max_island_size, double _mutation_rate, double _intra_island_crossover_rate,
    double _inter_island_crossover_rate, RNN_Genome* _seed_genome, string _island_ranking_method,
    string _repopulation_method, int32_t _extinction_event_generation_number, int32_t _num_mutations,
    int32_t _islands_to_exterminate, int32_t _max_genomes, bool _repeat_extinction, bool _start_filled,
    bool _transfer_learning, string _transfer_learning_version, int32_t _seed_stirs, bool _tl_epigenetic_weights,
    std::vector<std::string> possible_node_types, int32_t _is_harada_selection, double _harada_selection_ratio,
    int32_t _is_sweet, const vector<string>& _topology_spec, uint32_t _topology_seed,
    TopologyFallback _topology_fallback, bool _repopulate_from_neighbors
)
    : generation_island(0),
      number_of_islands(_number_of_islands),
      max_island_size(_max_island_size),
      mutation_rate(_mutation_rate),
      intra_island_crossover_rate(_intra_island_crossover_rate),
      inter_island_crossover_rate(_inter_island_crossover_rate),
      generated_genomes(0),
      evaluated_genomes(0),
      seed_genome(_seed_genome),
      island_ranking_method(_island_ranking_method),
      repopulation_method(_repopulation_method),
      extinction_event_generation_number(_extinction_event_generation_number),
      num_mutations(_num_mutations),
      islands_to_exterminate(_islands_to_exterminate),
      max_genomes(_max_genomes),
      repeat_extinction(_repeat_extinction),
      start_filled(_start_filled),
      topology(NicheTopology::build(_topology_spec, _number_of_islands, _topology_seed)),
      topology_fallback(_topology_fallback),
      repopulate_from_neighbors(_repopulate_from_neighbors),
      inter_drawn(0),
      inter_done(0),
      inter_fallback_intra(0),
      inter_fallback_mutation(0),
      inter_widened(0),
      repopulate_widened(0),
      repopulate_all(0),
      transfer_learning(_transfer_learning),
      transfer_learning_version(_transfer_learning_version),
      seed_stirs(_seed_stirs),
      tl_epigenetic_weights(_tl_epigenetic_weights) {
    double rate_sum = mutation_rate + intra_island_crossover_rate + inter_island_crossover_rate;
    if (rate_sum != 1.0) {
        mutation_rate = mutation_rate / rate_sum;
        intra_island_crossover_rate = intra_island_crossover_rate / rate_sum;
        inter_island_crossover_rate = inter_island_crossover_rate / rate_sum;
    }

    intra_island_crossover_rate += mutation_rate;
    inter_island_crossover_rate += intra_island_crossover_rate;

    // set the generation id for the initial minimal genome
    seed_genome->set_generation_id(generated_genomes);
    global_best_genome = NULL;

    Log::info("Speciation method is: island (Default is the island-based speciation strategy).\n");
    Log::info("Island Strategy: Number of mutations is set to %d\n", num_mutations);
    if (extinction_event_generation_number > 0) {
        Log::info("Island Strategy: Doing island repopulation\n");
        Log::info("Island Strategy: Extinction event generation number is %d\n", extinction_event_generation_number);
        Log::info("Island Strategy: Repopulation method is %s\n", repopulation_method.c_str());
        Log::info("Island Strategy: Island ranking method is %s\n", island_ranking_method.c_str());
        Log::info("Island Strategy: Repeat extinction is set to %s\n", repeat_extinction ? "true" : "false");
        Log::info("Island Strategy: islands_to_exterminate is set to %d\n", islands_to_exterminate);
    }

    Log::info("Island Strategy: Doing transfer learning: %s\n", transfer_learning ? "true" : "false");

    if (transfer_learning) {
        Log::info("Transfer learning version is %s\n", transfer_learning_version.c_str());
        Log::info("Apply seed stirs: %d\n", seed_stirs);
    }

    // Get possible node types for NN size logs
    this->possible_node_types = possible_node_types;

    is_harada_selection = _is_harada_selection;
    harada_selection_ratio = _harada_selection_ratio;
    is_sweet = _is_sweet;
    seed_islands = 0;
    seeds_generated = 0;
    intra_redirected_inter = 0;
    intra_redirected_mutation = 0;
    sweet_intra = 0;
    sweet_inter = 0;
    sweet_empty_pool_intra = 0;
    sweet_empty_pool_inter = 0;
    if (max_island_size == 1) {
        Log::info(
            "Island Strategy: islands of one genome (cellular): no intra-island crossover, mutation %.2f, inter-island "
            "crossover %.2f\n",
            mutation_rate, 1.0 - mutation_rate
        );
    }
    Log::info("Is this harada selection %d\n", is_harada_selection);
    Log::info("The harada selection ratio %f\n", harada_selection_ratio);
    Log::info("Is this SWEET selection %d\n", is_sweet);
    Log::info(
        "Island Strategy: topology %s (seed %u, %s, %lld directed edges), fallback %s, repopulate from %s\n",
        topology.name().c_str(), topology.get_seed(), topology.is_directed() ? "directed" : "undirected",
        (long long) topology.edge_count(), topology_fallback_name(topology_fallback),
        repopulate_from_neighbors ? "neighbors" : "all"
    );
}

const NicheTopology& IslandSpeciationStrategy::get_topology() const {
    return topology;
}

void IslandSpeciationStrategy::set_log_directory(const string& dir) const {
    if (dir == "") {
        return;
    }
    mkpath(dir.c_str(), 0777);
    topology.write_csv(dir + "/topology.csv");
}

void IslandSpeciationStrategy::initialize_population(function<void(int32_t, RNN_Genome*)>& mutate) {
    for (int32_t i = 0; i < number_of_islands; i++) {
        Island* new_island = new Island(i, max_island_size);
        if (start_filled) {
            new_island->fill_with_mutated_genomes(seed_genome, seed_stirs, tl_epigenetic_weights, mutate);
        }
        islands.push_back(new_island);
    }
}

void IslandSpeciationStrategy::set_seed_islands(int32_t n) {
    seed_islands = n;
    if (seed_islands > 0 && seed_islands < number_of_islands) {
        Log::info(
            "Island Strategy: %d of %d islands start from the seed genome; the rest are filled with offspring of "
            "genomes on the other islands\n",
            seed_islands, number_of_islands
        );
    }
}

int32_t IslandSpeciationStrategy::get_intra_redirected_inter() const {
    return intra_redirected_inter;
}

int32_t IslandSpeciationStrategy::get_intra_redirected_mutation() const {
    return intra_redirected_mutation;
}

void IslandSpeciationStrategy::log_run_summary() const {
    Log::info(
        "Island Strategy: intra-island crossover drawn on an island of fewer than 2 genomes: %d redirected to "
        "inter-island crossover, %d to mutation\n",
        intra_redirected_inter, intra_redirected_mutation
    );
    if (is_sweet) {
        Log::info(
            "Island Strategy: SWEET%s selection ran on %d intra-island and %d inter-island crossovers; %d intra and %d "
            "inter fell back to plain selection (evaluating pool empty)\n",
            is_harada_selection ? "+Harada" : "", sweet_intra, sweet_inter, sweet_empty_pool_intra,
            sweet_empty_pool_inter
        );
    }
    Log::info(
        "Island Strategy: topology %s: inter-island crossover drawn %d, done %d (%d with a partner 2+ hops away), "
        "fell back to intra %d, to mutation %d (fallback %s)\n",
        topology.name().c_str(), inter_drawn, inter_done, inter_widened, inter_fallback_intra,
        inter_fallback_mutation, topology_fallback_name(topology_fallback)
    );
    if (repopulate_from_neighbors) {
        Log::info(
            "Island Strategy: repopulation from neighbours widened past one hop %d times, used every island %d times\n",
            repopulate_widened, repopulate_all
        );
    }
}

string IslandSpeciationStrategy::get_run_summary_headers() const {
    return ",Inter_Drawn,Inter_Done,Inter_Fallback_Intra,Inter_Fallback_Mutation,Inter_Widened";
}

string IslandSpeciationStrategy::get_run_summary_values() const {
    return "," + std::to_string(inter_drawn) + "," + std::to_string(inter_done) + ","
           + std::to_string(inter_fallback_intra) + "," + std::to_string(inter_fallback_mutation) + ","
           + std::to_string(inter_widened);
}

int32_t IslandSpeciationStrategy::get_generated_genomes() const {
    return generated_genomes;
}

int32_t IslandSpeciationStrategy::get_evaluated_genomes() const {
    return evaluated_genomes;
}

RNN_Genome* IslandSpeciationStrategy::get_best_genome() {
    // the global_best_genome is updated every time a genome is inserted
    return global_best_genome;
}

RNN_Genome* IslandSpeciationStrategy::get_worst_genome() {
    int32_t worst_genome_island = -1;
    double worst_fitness = -EXAMM_MAX_DOUBLE;

    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        if (islands[i]->size() > 0) {
            double island_worst_fitness = islands[i]->get_worst_fitness();
            if (island_worst_fitness > worst_fitness) {
                worst_fitness = island_worst_fitness;
                worst_genome_island = i;
            }
        }
    }

    if (worst_genome_island < 0) {
        return NULL;
    } else {
        return islands[worst_genome_island]->get_worst_genome();
    }
}

double IslandSpeciationStrategy::get_best_fitness() {
    RNN_Genome* best_genome = get_best_genome();
    if (best_genome == NULL) {
        return EXAMM_MAX_DOUBLE;
    } else {
        return best_genome->get_fitness();
    }
}

double IslandSpeciationStrategy::get_worst_fitness() {
    RNN_Genome* worst_genome = get_worst_genome();
    if (worst_genome == NULL) {
        return EXAMM_MAX_DOUBLE;
    } else {
        return worst_genome->get_fitness();
    }
}

bool IslandSpeciationStrategy::islands_full() const {
    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        if (!islands[i]->is_full()) {
            return false;
        }
    }

    return true;
}

// this will insert a COPY, original needs to be deleted
// returns 0 if a new global best, < 0 if not inserted, > 0 otherwise
int32_t IslandSpeciationStrategy::insert_genome(RNN_Genome* genome) {
    Log::debug("inserting genome!\n");
    repopulate();

    bool new_global_best = false;
    if (global_best_genome == NULL) {
        // this is the first insert of a genome so it's the global best by default
        global_best_genome = genome->copy();
        new_global_best = true;
    } else if (global_best_genome->get_fitness() > genome->get_fitness()) {
        // since we're re-setting this to a copy you need to delete it.
        delete global_best_genome;
        global_best_genome = genome->copy();
        new_global_best = true;
    }
    evaluated_genomes++;
    int32_t island = genome->get_group_id();

    Log::info("Island %d: inserting genome\n", island);
    /*
    Log::info("genome weight init type: %s\n", genome->weight_rules->get_weight_initialize_method_name().c_str());
    Log::info("genome weight inherit type: %s\n", genome->weight_rules->get_weight_inheritance_method_name().c_str());
    Log::info(
        "genome mutated component type: %s\n", genome->weight_rules->get_mutated_components_weight_method_name().c_str()
    );
    */
    if (islands[island] == NULL) {
        Log::fatal("ERROR: island[%d] is null!\n", island);
    }
    int32_t insert_position = islands[island]->insert_genome(genome);
    Log::info("Island %d: Insert position was: %d\n", island, insert_position);

    if (insert_position == 0) {
        if (new_global_best) {
            return 0;
        } else {
            return 1;
        }
    } else {
        return insert_position;  // will be -1 if not inserted, or > 0 if not the global best
    }
}

int32_t IslandSpeciationStrategy::get_worst_island_by_best_genome() {
    int32_t worst_island = -1;
    double worst_best_fitness = 0;
    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        if (islands[i]->size() > 0) {
            if (islands[i]->get_erase_again_num() > 0) {
                continue;
            }
            double island_best_fitness = islands[i]->get_best_fitness();
            if (island_best_fitness > worst_best_fitness) {
                worst_best_fitness = island_best_fitness;
                worst_island = i;
            }
        }
    }
    return worst_island;
}

void IslandSpeciationStrategy::repopulate() {
    if (extinction_event_generation_number != 0) {
        bool have_room_for_cycle = (evaluated_genomes > 1) && (evaluated_genomes % extinction_event_generation_number == 0)
            && ((max_genomes <= 0) || (max_genomes - evaluated_genomes >= extinction_event_generation_number));

        if (have_room_for_cycle) {
            if (island_ranking_method.compare("EraseWorst") == 0 || island_ranking_method.compare("") == 0) {
                Log::info("erasing worst island!\n");
                global_best_genome = get_best_genome()->copy();
                vector<int32_t> rank = rank_islands();
                for (int32_t i = 0; i < islands_to_exterminate; i++) {
                    if (rank[i] >= 0) {
                        Log::info("found island: %d is the worst island \n", rank[0]);
                        islands[rank[i]]->erase_island();
                        islands[rank[i]]->erase_structure_map();
                        islands[rank[i]]->set_status(Island::REPOPULATING);
                    } else {
                        Log::error("Didn't find the worst island!");
                    }
                    // set this so the island would not be re-killed in 5 rounds
                    if (!repeat_extinction) {
                        set_erased_islands_status();
                    }
                }
            }
        }
    }
}

vector<int32_t> IslandSpeciationStrategy::rank_islands() {
    vector<int32_t> island_rank;
    int32_t temp;
    double fitness_j1, fitness_j2;
    Log::info("ranking islands \n");
    Log::info("repeat extinction: %s \n", repeat_extinction ? "true" : "false");
    for (int32_t i = 0; i < number_of_islands; i++) {
        if (repeat_extinction) {
            island_rank.push_back(i);
        } else {
            if (islands[i]->get_erase_again_num() == 0) {
                island_rank.push_back(i);
            }
        }
    }

    for (int32_t i = 0; i < (int32_t) island_rank.size() - 1; i++) {
        for (int32_t j = 0; j < (int32_t) island_rank.size() - i - 1; j++) {
            fitness_j1 = islands[island_rank[j]]->get_best_fitness();
            fitness_j2 = islands[island_rank[j + 1]]->get_best_fitness();
            if (fitness_j1 < fitness_j2) {
                temp = island_rank[j];
                island_rank[j] = island_rank[j + 1];
                island_rank[j + 1] = temp;
            }
        }
    }
    Log::debug("island rank: \n");
    for (int32_t i = 0; i < (int32_t) island_rank.size(); i++) {
        Log::debug("island: %d fitness %f \n", island_rank[i], islands[island_rank[i]]->get_best_fitness());
    }
    return island_rank;
}

RNN_Genome* IslandSpeciationStrategy::generate_for_initializing_island(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, function<void(int32_t, RNN_Genome*)>& mutate,
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    Island* current_island = islands[generation_island];
    RNN_Genome* new_genome = NULL;
    if (current_island->size() == 0 && seed_islands > 0 && seeds_generated >= seed_islands) {
        // Early start: enough islands were seeded, so fill this one from the others.
        new_genome = generate_from_other_islands(rng_0_1, generator, mutate, crossover);
    }
    if (new_genome != NULL) {
        Log::info("Island %d: empty island filled with an offspring of other islands\n", generation_island);
    } else if (current_island->size() == 0) {
        seeds_generated++;
        Log::info("Island %d: starting island with minimal genome\n", generation_island);
        new_genome = seed_genome->copy();
        new_genome->initialize_randomly();

        bool stir_seed_genome = false;
        if (stir_seed_genome) {
            Log::info("Stir the seed genome with %d mutations\n", seed_stirs);
            mutate(seed_stirs, new_genome);
            if (!tl_epigenetic_weights) {
                new_genome->initialize_randomly();
            }
        }
    } else {
        Log::info("Island %d: island is initializing but not empty, mutating a random genome\n", generation_island);
        while (new_genome == NULL) {
            current_island->copy_random_genome(rng_0_1, generator, &new_genome);
            mutate(num_mutations, new_genome);
            if (new_genome->outputs_unreachable()) {
                // no path from at least one input to the outputs
                delete new_genome;
                new_genome = NULL;
            }
        }
    }
    new_genome->best_validation_mse = EXAMM_MAX_DOUBLE;
    new_genome->best_validation_mae = EXAMM_MAX_DOUBLE;

    return new_genome;
}

RNN_Genome* IslandSpeciationStrategy::generate_for_repopulating_island(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, function<void(int32_t, RNN_Genome*)>& mutate,
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    Log::info("Island %d: island is repopulating \n", generation_island);
    // Island *current_island = islands[generation_island];
    RNN_Genome* new_genome = NULL;

    if (repopulation_method.compare("randomParents") == 0 || repopulation_method.compare("randomparents") == 0) {
        Log::info("Island %d: island is repopulating through random parents method!\n", generation_island);
        new_genome = parents_repopulation("randomParents", rng_0_1, generator, mutate, crossover);

    } else if (repopulation_method.compare("bestParents") == 0 || repopulation_method.compare("bestparents") == 0) {
        Log::info("Island %d: island is repopulating through best parents method!\n", generation_island);
        new_genome = parents_repopulation("bestParents", rng_0_1, generator, mutate, crossover);

    } else if (repopulation_method.compare("bestGenome") == 0 || repopulation_method.compare("bestgenome") == 0) {
        RNN_Genome* best = get_global_best_genome();
        if (repopulate_from_neighbors) {
            // the best genome among the island's (full) neighbours
            best = NULL;
            for (int32_t source : repopulation_sources(1)) {
                RNN_Genome* candidate = islands[source]->get_best_genome();
                if (candidate != NULL && (best == NULL || candidate->get_fitness() < best->get_fitness())) {
                    best = candidate;
                }
            }
            if (best == NULL) {
                best = get_global_best_genome();
            }
        }
        new_genome = best->copy();
        mutate(num_mutations, new_genome);

    } else if (repopulation_method.compare("bestIsland") == 0 || repopulation_method.compare("bestisland") == 0) {
        // copy the best island to the worst at once
        Log::info(
            "Island %d: island is repopulating through bestIsland method! Coping the best island to the population "
            "island\n",
            generation_island
        );
        Log::info(
            "Island %d: island current size is: %d \n", generation_island,
            islands[generation_island]->get_genomes().size()
        );
        int32_t best_island_id = get_best_genome()->get_group_id();
        repopulate_by_copy_island(best_island_id, mutate);
        if (new_genome == NULL) {
            new_genome = generate_for_filled_island(rng_0_1, generator, mutate, crossover);
        }
    } else {
        Log::fatal("Wrong repopulation method: %s\n", repopulation_method.c_str());
        exit(1);
    }
    return new_genome;
}

RNN_Genome* IslandSpeciationStrategy::generate_genome(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, function<void(int32_t, RNN_Genome*)>& mutate,
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    Log::debug("getting island: %d\n", generation_island);
    Island* current_island = islands[generation_island];
    RNN_Genome* new_genome = NULL;

    if (current_island->is_initializing()) {
        // islands could start with full of mutated seed genomes, it can be used with or without transfer learning
        new_genome = generate_for_initializing_island(rng_0_1, generator, mutate, crossover);
    } else if (current_island->is_full()) {
        new_genome = generate_for_filled_island(rng_0_1, generator, mutate, crossover);
    } else if (current_island->is_repopulating()) {
        new_genome = generate_for_repopulating_island(rng_0_1, generator, mutate, crossover);
    }
    if (new_genome == NULL) {
        Log::info("Island %d: new genome is still null, regenerating\n", generation_island);
        new_genome = generate_genome(rng_0_1, generator, mutate, crossover);
    }
    generated_genomes++;
    new_genome->set_generation_id(generated_genomes);
    islands[generation_island]->set_latest_generation_id(generated_genomes);
    new_genome->set_group_id(generation_island);

    if (current_island->is_initializing()) {
        RNN_Genome* genome_copy = new_genome->copy();
        Log::debug("inserting genome copy!\n");
        insert_genome(genome_copy);
    }
    generation_island++;
    if (generation_island >= (int32_t) islands.size()) {
        generation_island = 0;
    }

    return new_genome;
}

int32_t IslandSpeciationStrategy::number_filled_islands() {
    int32_t n_filled = 0;

    for (int32_t i = 0; i < number_of_islands; i++) {
        if (islands[i]->is_full()) {
            n_filled++;
        }
    }

    return n_filled;
}

vector<int32_t> IslandSpeciationStrategy::full_partner_candidates(int32_t island, bool* widened) const {
    // fully_connected: neighbors(island) is every other island, ascending, so this is the list
    // EXAMM always drew from.
    vector<int32_t> candidates;
    for (int32_t neighbor : topology.neighbors(island)) {
        if (islands[neighbor]->is_full()) {
            candidates.push_back(neighbor);
        }
    }
    if (widened != NULL) {
        *widened = false;
    }
    if (candidates.empty() && topology_fallback == TopologyFallback::WIDEN) {
        size_t reachable = topology.neighbors(island).size();
        for (int32_t h = 2; h < number_of_islands && candidates.empty(); h++) {
            vector<int32_t> within = topology.within_hops(island, h);
            if (within.size() == reachable) {
                break;  // nothing new within h hops: no full island is reachable
            }
            reachable = within.size();
            for (int32_t other : within) {
                if (islands[other]->is_full()) {
                    candidates.push_back(other);
                }
            }
        }
        if (!candidates.empty() && widened != NULL) {
            *widened = true;
        }
    }
    return candidates;
}

int32_t IslandSpeciationStrategy::get_other_full_island(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, int32_t first_island
) {
    // select a full neighbour of first_island randomly
    bool widened = false;
    vector<int32_t> other_filled_islands = full_partner_candidates(first_island, &widened);
    if (other_filled_islands.empty()) {
        Log::fatal("Island %d: no full neighbour for inter-island crossover\n", first_island);
        exit(1);
    }
    int32_t other_island = other_filled_islands[rng_0_1(generator) * other_filled_islands.size()];
    Log::info(
        "Island %d: inter-island partner island %d (%s)\n", first_island, other_island,
        widened ? "widened" : "neighbour"
    );

    return other_island;
}

vector<int32_t> IslandSpeciationStrategy::repopulation_sources(int32_t min_count) {
    vector<int32_t> all_full;
    for (int32_t i = 0; i < number_of_islands; i++) {
        if (islands[i]->is_full()) {
            all_full.push_back(i);
        }
    }
    if (!repopulate_from_neighbors) {
        return all_full;
    }

    // The neighbours of the exterminated island, widened hop by hop until min_count are full.
    vector<int32_t> sources;
    size_t reachable = 0;
    for (int32_t h = 1; h < std::max(number_of_islands, 2); h++) {
        vector<int32_t> within = topology.within_hops(generation_island, h);
        if (h > 1 && within.size() == reachable) {
            break;
        }
        reachable = within.size();
        sources.clear();
        for (int32_t other : within) {
            if (islands[other]->is_full()) {
                sources.push_back(other);
            }
        }
        if ((int32_t) sources.size() >= min_count) {
            if (h > 1) {
                repopulate_widened++;
            }
            Log::info(
                "Island %d: repopulating from %d full island(s) within %d hop(s)\n", generation_island,
                (int32_t) sources.size(), h
            );
            return sources;
        }
    }
    repopulate_all++;
    Log::info(
        "Island %d: fewer than %d full islands reachable in the topology, repopulating from every full island\n",
        generation_island, min_count
    );
    return all_full;
}

RNN_Genome* IslandSpeciationStrategy::generate_from_other_islands(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, function<void(int32_t, RNN_Genome*)>& mutate,
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    vector<int32_t> donors;
    for (int32_t i = 0; i < number_of_islands; i++) {
        if (i != generation_island && islands[i]->size() > 0) {
            donors.push_back(i);
        }
    }
    if (donors.empty()) {
        return NULL;
    }

    RNN_Genome* genome = NULL;
    for (int32_t attempt = 0; attempt < 10 && genome == NULL; attempt++) {
        int32_t first = donors[std::min((int32_t) (rng_0_1(generator) * donors.size()), (int32_t) donors.size() - 1)];
        if (donors.size() == 1 || rng_0_1(generator) < mutation_rate) {
            islands[first]->copy_random_genome(rng_0_1, generator, &genome);
            mutate(num_mutations, genome);
        } else {
            int32_t second = first;
            while (second == first) {
                second = donors[std::min((int32_t) (rng_0_1(generator) * donors.size()), (int32_t) donors.size() - 1)];
            }
            RNN_Genome* parent1 = NULL;
            islands[first]->copy_random_genome(rng_0_1, generator, &parent1);
            RNN_Genome* parent2 = islands[second]->get_best_genome()->copy();
            // the first parent is the more fit one, as in inter-island crossover
            if (parent1->get_fitness() > parent2->get_fitness()) {
                std::swap(parent1, parent2);
            }
            genome = crossover(parent1, parent2);
            delete parent1;
            delete parent2;
        }
        if (genome != NULL && genome->outputs_unreachable()) {
            delete genome;
            genome = NULL;
        }
    }
    return genome;
}

// The parent selection a crossover on this island runs, mirroring the branches below. SWEET needs
// a genome of this island out for evaluation; without one it falls back to plain random selection
// (not to Harada, even when Harada is on).
const char* IslandSpeciationStrategy::selection_name(Island* island) const {
    bool pool = island->evaluating_genomes.size() > 0;
    if (is_sweet && pool) {
        return is_harada_selection ? "SWEET+Harada" : "SWEET";
    }
    if (!is_sweet && is_harada_selection) {
        return "Harada";
    }
    return is_sweet ? "plain (SWEET on, evaluating pool empty)" : "plain";
}

RNN_Genome* IslandSpeciationStrategy::generate_for_filled_island(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, function<void(int32_t, RNN_Genome*)>& mutate,
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    Island* island = islands[generation_island];
    RNN_Genome* genome;
    double r = rng_0_1(generator);

    // An island of one genome (cellular EA, or an island down to one genome) cannot supply two
    // distinct parents, and inter-island crossover needs a full neighbour in the topology (for
    // fully_connected: another full island). The operator is settled here by rewriting r, so the
    // branches below are reached only when they can run.
    bool can_intra = island->size() >= 2;
    bool widened = false;
    bool can_inter = island->is_full() && !full_partner_candidates(generation_island, &widened).empty();

    // Inter-island crossover drawn: done with a (possibly widened) neighbour, or the fallback.
    // intra (and widen with nothing reachable): intra-island crossover, mutation if the island
    // holds fewer than 2 genomes; mutation: mutation.
    if (island->is_full() && r >= intra_island_crossover_rate) {
        inter_drawn++;
        if (can_inter) {
            inter_done++;
            if (widened) {
                inter_widened++;
            }
        } else if (topology_fallback == TopologyFallback::MUTATION || !can_intra) {
            inter_fallback_mutation++;
            r = 0.0;  // lands in the mutation branch below
        } else {
            inter_fallback_intra++;
            r = mutation_rate;  // lands in the intra-island branch below (can_intra, !can_inter)
        }
        if (!can_inter) {
            Log::info(
                "Island %d: no full neighbour, inter-island crossover fell back to %s\n", generation_island,
                r == 0.0 ? "mutation" : "intra-island crossover"
            );
        }
    }

    // Intra-island crossover drawn on an island of fewer than 2 genomes: inter-island crossover
    // with a neighbour if there is one, else mutation.
    // (An inter draw that fell back to intra above has can_intra, so it never comes here.)
    bool intra_drawn = island->is_full() && r >= mutation_rate && r < intra_island_crossover_rate;
    if (intra_drawn && !can_intra) {
        if (can_inter) {
            intra_redirected_inter++;
            r = intra_island_crossover_rate;  // lands in the inter-island branch below
        } else {
            intra_redirected_mutation++;
            r = 0.0;  // lands in the mutation branch below
        }
        Log::info(
            "Island %d: holds %d genome(s), intra-island crossover redirected (%d to inter, %d to mutation so far)\n",
            generation_island, island->size(), intra_redirected_inter, intra_redirected_mutation
        );
    }

    // ========================================================================
    // 1. MUTATION: INSIDE CURRENT ISLAND ONLY
    // ========================================================================

    // if the island isn't full, or our random number is less
    // than the mutation rate, generate a new genome by mutation.
    if (!island->is_full() || r < mutation_rate) {
        Log::debug("performing mutation\n");
        island->copy_random_genome(rng_0_1, generator, &genome);
        mutate(num_mutations, genome);

    // ========================================================================
    // 2. INTRA-ISLAND CROSSOVER: BOTH PARENTS INSIDE CURRENT ISLAND
    // ========================================================================

    } else if (can_intra && (r < intra_island_crossover_rate || !can_inter)) {
        // if the island is full and if we're under the intra island crossover rate, or
        // if there are no other filled islands, do intra-island crossover
        Log::debug("performing intra-island crossover\n");
        // select two distinct parent genomes in the same island
        RNN_Genome *parent1 = NULL, *parent2 = NULL;

        Log::info(
            "Island %d: intra-island crossover, %s selection, evaluating pool %d\n", generation_island,
            selection_name(island), (int32_t) island->evaluating_genomes.size()
        );

        // BOTH SWEET AND HARADA
        if (is_sweet && island->evaluating_genomes.size() > 0 && is_harada_selection) {
            sweet_intra++;
            island->copy_two_SWEET_Harada_genomes(rng_0_1, generator, &parent1, &parent2, harada_selection_ratio);
            genome = crossover(parent1, parent2);
            double inherited_harada_frequency = (parent1->search_frequency + parent2->search_frequency)/2;
            genome->search_frequency = inherited_harada_frequency;
        } 
        // SWEET ONLY (No Harada)
        else if (is_sweet && island->evaluating_genomes.size() > 0 && !is_harada_selection) {
            sweet_intra++;
            island->copy_two_SWEET_genomes(rng_0_1, generator, &parent1, &parent2);
            genome = crossover(parent1, parent2);
        }
        // HARADA ONLY (No Sweet)
        else if (!is_sweet && is_harada_selection) {
            Log::info("Using Harada Selection: %f\n", harada_selection_ratio);
            island->copy_two_harada_genomes(rng_0_1, generator, &parent1, &parent2, harada_selection_ratio);
            genome = crossover(parent1, parent2);
            double inherited_harada_frequency = (parent1->search_frequency + parent2->search_frequency)/2;
            genome->search_frequency = inherited_harada_frequency;
        } else {
            if (is_sweet) {
                sweet_empty_pool_intra++;
            }
            island->copy_two_random_genomes(rng_0_1, generator, &parent1, &parent2);
            genome = crossover(parent1, parent2);
        }
        delete parent1;
        delete parent2;
    } 
    
    // ========================================================================
    // 3. INTER-ISLAND CROSSOVER: CROSSING BORDERS (INSIDE + OUTSIDE)
    // ========================================================================

    else {
        // get a random genome from this island
        RNN_Genome* parent1 = NULL;
        // get the best genome from the other island
        RNN_Genome* parent2 = NULL;

        Log::info(
            "Island %d: inter-island crossover, %s selection, evaluating pool %d\n", generation_island,
            selection_name(island), (int32_t) island->evaluating_genomes.size()
        );

        // BOTH SWEET AND HARADA
        if (is_sweet && island->evaluating_genomes.size() > 0 && is_harada_selection) {
            sweet_inter++;
            island->copy_random_SWEET_Harada_genome(rng_0_1, generator, &parent1, harada_selection_ratio);

            int32_t other_island_index = get_other_full_island(rng_0_1, generator, generation_island);
            islands[other_island_index]->copy_random_SWEET_Harada_genome(rng_0_1, generator, &parent2, harada_selection_ratio);

            // --- Size Comparison (Smallest weights = Parent 1) ---
            if (parent1->get_enabled_number_weights() > parent2->get_enabled_number_weights()) {
                RNN_Genome* tmp = parent1;
                parent1 = parent2;
                parent2 = tmp;
            }
            genome = crossover(parent1, parent2);  // new RNN GENOME
            genome->search_frequency = (parent1->search_frequency + parent2->search_frequency) / 2.0;
        } 
        // SWEET ONLY (No Harada)
        else if (is_sweet && island->evaluating_genomes.size() > 0 && !is_harada_selection) {
            sweet_inter++;
            island->copy_random_SWEET_genome(rng_0_1, generator, &parent1);

            int32_t other_island_index = get_other_full_island(rng_0_1, generator, generation_island);
            islands[other_island_index]->copy_random_SWEET_genome(rng_0_1, generator, &parent2);

            // --- Size Comparison (Smallest weights = Parent 1) ---
            if (parent1->get_enabled_number_weights() > parent2->get_enabled_number_weights()) {
                RNN_Genome* tmp = parent1;
                parent1 = parent2;
                parent2 = tmp;
            }
            genome = crossover(parent1, parent2);  // new RNN GENOME
        }
        // HARADA ONLY (No Sweet)
        else if (!is_sweet && is_harada_selection) {
            Log::info("Using Harada Selection: %f\n", harada_selection_ratio);
            island->copy_random_genome_harada_selection(rng_0_1, generator, &parent1, harada_selection_ratio);

            int32_t other_island_index = get_other_full_island(rng_0_1, generator, generation_island);
            islands[other_island_index]->copy_random_genome_harada_selection(rng_0_1, generator, &parent2, harada_selection_ratio);

            // swap so the first parent is the more fit parent
            if (parent1->get_fitness() > parent2->get_fitness()) {
                RNN_Genome* tmp = parent1;
                parent1 = parent2;
                parent2 = tmp;
            }
            genome = crossover(parent1, parent2);  // new RNN GENOME

            double inherited_harada_frequency = (parent1->search_frequency + parent2->search_frequency)/2;
            genome->search_frequency = inherited_harada_frequency;
        } else {
            if (is_sweet) {
                sweet_empty_pool_inter++;
            }
            island->copy_random_genome(rng_0_1, generator, &parent1);

            int32_t other_island_index = get_other_full_island(rng_0_1, generator, generation_island);

            // get the best genome from the other island
            parent2 = islands[other_island_index]->get_best_genome()->copy();  // new RNN GENOME

            // swap so the first parent is the more fit parent
            if (parent1->get_fitness() > parent2->get_fitness()) {
                RNN_Genome* tmp = parent1;
                parent1 = parent2;
                parent2 = tmp;
            }
            genome = crossover(parent1, parent2);  // new RNN GENOME
        }
        delete parent1;
        delete parent2;
    }

    if (genome->outputs_unreachable()) {
        // no path from at least one input to the outputs
        delete genome;
        genome = NULL;
    }
    return genome;
}

void IslandSpeciationStrategy::add_evaluating_genome(RNN_Genome* genome) {
    int32_t island_id = genome->get_group_id();
    if (!is_sweet || island_id < 0 || island_id >= (int32_t) islands.size()) {
        delete genome;
        return;
    }
    islands[island_id]->add_evaluating_genome(genome);  // the island owns it now
    Log::debug(
        "SWEET: genome %d out for evaluation, island %d pool size %d\n", genome->get_generation_id(), island_id,
        (int32_t) islands[island_id]->evaluating_genomes.size()
    );
}

void IslandSpeciationStrategy::remove_evaluating_genome(RNN_Genome* genome) {
    int32_t island_id = genome->get_group_id();
    if (island_id >= 0 && island_id < (int32_t) islands.size()) {
        islands[island_id]->remove_evaluating_genome(genome->get_generation_id());
    }
    delete genome;
}

bool IslandSpeciationStrategy::uses_evaluating_genomes() const {
    return is_sweet != 0;
}

void IslandSpeciationStrategy::print(string indent) const {
    Log::trace("%sIslands: \n", indent.c_str());
    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        Log::trace("%sIsland %d:\n", indent.c_str(), i);
        islands[i]->print(indent + "\t");
    }
}

/**
 * Gets speciation strategy information headers for logs
 */
string IslandSpeciationStrategy::get_strategy_information_headers() const {
    string info_header = "";
    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        info_header.append(",");
        info_header.append("Island_");
        info_header.append(to_string(i));
        info_header.append("_best_fitness");
        info_header.append(",");
        info_header.append("Island_");
        info_header.append(to_string(i));
        info_header.append("_worst_fitness");
    }
    return info_header;
}

/**
 * Gets speciation strategy information values for logs
 */
string IslandSpeciationStrategy::get_strategy_information_values() const {
    string info_value = "";
    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        double best_fitness = islands[i]->get_best_fitness();
        double worst_fitness = islands[i]->get_worst_fitness();
        info_value.append(",");
        info_value.append(to_string(best_fitness));
        info_value.append(",");
        info_value.append(to_string(worst_fitness));
    }
    return info_value;
}

static const vector<string> size_metric_keys = {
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
    "Harada_Frequency"
};

/**
 * Gets speciation strategy information headers for size logs
 */
string IslandSpeciationStrategy::get_size_information_headers() {
    string info_header = "";

    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        // General island metrics
        for (const auto& key : size_metric_keys) {
            info_header.append("Island_" + std::to_string(i) + "_" + key + ",");
        }

        // Node type counts for island
        for (const auto& node_type : possible_node_types) {
            info_header.append("Island_" + std::to_string(i) + "_NodeType_" + node_type + "_Total,");
            info_header.append("Island_" + std::to_string(i) + "_NodeType_" + node_type + "_Enabled,");
        }

        // Best genome metrics
        for (const auto& key : size_metric_keys) {
            info_header.append("Island_" + std::to_string(i) + "_Best_Genome_" + key + ",");
        }

        // Node type counts for best genome
        for (const auto& node_type : possible_node_types) {
            info_header.append("Island_" + std::to_string(i) + "_Best_Genome_NodeType_" + node_type + "_Total,");
            info_header.append("Island_" + std::to_string(i) + "_Best_Genome_NodeType_" + node_type + "_Enabled,");
        }
    }

    // Global best genome metrics
    for (const auto& key : size_metric_keys) {
        info_header.append("Global_Best_Genome_");
        info_header.append(key);
        info_header.append(",");
    }

    // Node type counts for global best genome
    for (const auto& node_type : possible_node_types) {
        info_header.append("Global_Best_Genome_NodeType_");
        info_header.append(node_type);
        info_header.append("_Total,");
        info_header.append("Global_Best_Genome_NodeType_");
        info_header.append(node_type);
        info_header.append("_Enabled,");
    }

    return info_header;
}

/**
 * Gets speciation strategy information values for neural network size logs of best genome.
 */
string IslandSpeciationStrategy::get_best_genome_size_information_headers() {
    string info_header = "";

    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        for (const auto& key : size_metric_keys) {
            info_header.append("Island_");
            info_header.append(std::to_string(i));
            info_header.append("_Best_Genome_");
            info_header.append(key);
            info_header.append(",");
        }

        for (const auto& node_type : possible_node_types) {
            info_header.append("Island_");
            info_header.append(std::to_string(i));
            info_header.append("_Best_Genome_NodeType_");
            info_header.append(node_type);
            info_header.append("_Total,");
            info_header.append("Island_");
            info_header.append(std::to_string(i));
            info_header.append("_Best_Genome_NodeType_");
            info_header.append(node_type);
            info_header.append("_Enabled,");
        }
    }

    return info_header;
}

/**
 * Gets speciation strategy information values for neural network size logs of best genome.
 */
string IslandSpeciationStrategy::get_global_best_genome_size_information_headers() {
    string info_header = "";

    for (const auto& key : size_metric_keys) {
        info_header.append("Global_Best_Genome_");
        info_header.append(key);
        info_header.append(",");
    }

    for (const auto& node_type : possible_node_types) {
        info_header.append("Global_Best_Genome_NodeType_");
        info_header.append(node_type);
        info_header.append("_Total,");
        info_header.append("Global_Best_Genome_NodeType_");
        info_header.append(node_type);
        info_header.append("_Enabled,");
    }

    return info_header;
}

/**
 *  Gets speciation strategy information values for neural network size logs.
 */
string IslandSpeciationStrategy::get_size_information_values() {
    string info_value = "";

    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        // ===== ISLAND (ALL GENOMES) AGGREGATES =====
        int32_t total_node_count = 0;
        int32_t enabled_node_count = 0;
        int32_t enabled_hidden_layer_node_count = 0;
        int32_t disabled_hidden_layer_node_count = 0;
        int32_t total_edge_count = 0;
        int32_t enabled_edge_count = 0;
        int32_t total_rec_edge_count = 0;
        int32_t enabled_rec_edge_count = 0;
        int32_t total_number_hidden_layer_weights = 0;
        int32_t total_number_outputs = 0;
        int32_t total_number_weight = 0;
        int32_t total_number_enabled_weight = 0;
        int32_t total_number_inputs = 0;
        int32_t generation_id = -1;
        double best_mse = -1;
        double best_mae = -1;
        int32_t total_genomes = 0;

        std::unordered_map<int32_t, int32_t> island_total_node_type_counts;
        std::unordered_map<int32_t, int32_t> island_enabled_node_type_counts;
        std::vector<double> harada_search_frequencies;

        std::vector<RNN_Genome*> genomes = islands[i]->get_genomes();
        for (RNN_Genome* g : genomes) {
            total_node_count += g->get_node_count();
            enabled_node_count += g->get_enabled_node_count();
            enabled_hidden_layer_node_count += g->get_enabled_node_count_hidden_layer();
            disabled_hidden_layer_node_count += g->get_disabled_node_count_hidden_layer();
            total_edge_count += (int32_t) g->edges.size();
            enabled_edge_count += g->get_enabled_edge_count();
            total_rec_edge_count += (int32_t) g->recurrent_edges.size();
            enabled_rec_edge_count += g->get_enabled_recurrent_edge_count();
            total_number_hidden_layer_weights += g->get_number_weights_enabled_hidden_layer_node();
            best_mse = g->get_best_validation_mse();
            best_mae = g->get_best_validation_mae();
            generation_id = g->get_generation_id();
            total_number_outputs += g->get_number_outputs();
            total_number_weight += g->get_number_weights();
            total_number_enabled_weight += g->get_enabled_number_weights();
            total_number_inputs += g->get_number_inputs();
            total_genomes++;
            harada_search_frequencies.push_back(g->search_frequency);

            for (std::string& node_type_str1 : possible_node_types) {
                int32_t type_id = node_type_from_string(node_type_str1);
                island_total_node_type_counts[type_id] += g->get_node_count(type_id);
                island_enabled_node_type_counts[type_id] += g->get_all_enabled_node_count(type_id);
            }
        }

        // Append values in the same order as in size_metric_keys
        info_value.append(std::to_string(total_node_count) + ",");
        info_value.append(std::to_string(enabled_node_count) + ",");
        info_value.append(std::to_string(enabled_hidden_layer_node_count) + ",");
        info_value.append(std::to_string(disabled_hidden_layer_node_count) + ",");
        info_value.append(std::to_string(total_edge_count) + ",");
        info_value.append(std::to_string(enabled_edge_count) + ",");
        info_value.append(std::to_string(total_rec_edge_count) + ",");
        info_value.append(std::to_string(enabled_rec_edge_count) + ",");
        info_value.append(std::to_string(total_number_hidden_layer_weights) + ",");
        info_value.append(std::to_string(best_mse) + ",");
        info_value.append(std::to_string(best_mae) + ",");
        info_value.append(std::to_string(generation_id) + ",");
        info_value.append(std::to_string(total_number_outputs) + ",");
        info_value.append(std::to_string(total_number_weight) + ",");
        info_value.append(std::to_string(total_number_enabled_weight) + ",");
        info_value.append(std::to_string(total_number_inputs) + ",");
        info_value.append(std::to_string(total_genomes) + ",");

        // Convert the array of harada_search_frequencies to a string representation
        std::string harada_search_frequencies_string = "[";
        for (size_t k = 0; k < harada_search_frequencies.size(); ++k) {
            harada_search_frequencies_string += std::to_string(harada_search_frequencies[k]);
            if (k < harada_search_frequencies.size() - 1) {
                harada_search_frequencies_string += "; "; // Add comma between values
            }
        }
        harada_search_frequencies_string += "]";

        // Append this list to info_value string
        info_value.append(harada_search_frequencies_string + ",");

        for (std::string& node_type_str : possible_node_types) {
            int32_t type_id = node_type_from_string(node_type_str);
            info_value.append(std::to_string(island_total_node_type_counts[type_id]) + ",");
            info_value.append(std::to_string(island_enabled_node_type_counts[type_id]) + ",");
        }

        // ===== ISLAND BEST GENOME VALUES =====
        RNN_Genome* best = islands[i]->get_best_genome();

        int32_t best_gen_id = -1;
        int32_t best_nodes = 0;
        int32_t best_enabled_nodes = 0;
        int32_t best_enabled_hidden = 0;
        int32_t best_disabled_hidden = 0;
        int32_t best_edges = 0;
        int32_t best_enabled_edges = 0;
        int32_t best_rec_edges = 0;
        int32_t best_enabled_rec_edges = 0;
        int32_t best_hidden_layer_weights = 0;
        int32_t best_number_outputs = 0;
        int32_t best_number_weights = 0;
        int32_t best_number_enabled_weights = 0;
        int32_t best_number_inputs = 0;
        double best_best_mse = -1.0;
        double best_best_mae = -1.0;
        int32_t total_best_genomes = 1;
        double island_global_best_genome_harada_search_frequencies = 1.0;

        std::unordered_map<int32_t, int32_t> best_total_node_type_counts;
        std::unordered_map<int32_t, int32_t> best_enabled_node_type_counts;

        if (best != nullptr) {
            best_gen_id = best->get_generation_id();
            best_nodes = best->get_node_count();
            best_enabled_nodes = best->get_enabled_node_count();
            best_enabled_hidden = best->get_enabled_node_count_hidden_layer();
            best_disabled_hidden = best->get_disabled_node_count_hidden_layer();
            best_edges = (int32_t) best->edges.size();
            best_enabled_edges = best->get_enabled_edge_count();
            best_rec_edges = (int32_t) best->recurrent_edges.size();
            best_enabled_rec_edges = best->get_enabled_recurrent_edge_count();
            best_hidden_layer_weights = best->get_number_weights_enabled_hidden_layer_node();
            best_number_outputs = best->get_number_outputs();
            best_number_weights = best->get_number_weights();
            best_number_enabled_weights = best->get_enabled_number_weights();
            best_number_inputs = best->get_number_inputs();
            best_best_mse = best->get_best_validation_mse();
            best_best_mae = best->get_best_validation_mae();
            island_global_best_genome_harada_search_frequencies = best->search_frequency;

            for (std::string& node_type_str : possible_node_types) {
                int32_t type_id = node_type_from_string(node_type_str);
                best_total_node_type_counts[type_id] = best->get_node_count(type_id);
                best_enabled_node_type_counts[type_id] = best->get_all_enabled_node_count(type_id);
            }
        }

        // Append best genome values in the same order as size_metric_keys
        info_value.append(std::to_string(best_nodes) + ",");
        info_value.append(std::to_string(best_enabled_nodes) + ",");
        info_value.append(std::to_string(best_enabled_hidden) + ",");
        info_value.append(std::to_string(best_disabled_hidden) + ",");
        info_value.append(std::to_string(best_edges) + ",");
        info_value.append(std::to_string(best_enabled_edges) + ",");
        info_value.append(std::to_string(best_rec_edges) + ",");
        info_value.append(std::to_string(best_enabled_rec_edges) + ",");
        info_value.append(std::to_string(best_hidden_layer_weights) + ",");
        info_value.append(std::to_string(best_best_mse) + ",");
        info_value.append(std::to_string(best_best_mae) + ",");
        info_value.append(std::to_string(best_gen_id) + ",");
        info_value.append(std::to_string(best_number_outputs) + ",");
        info_value.append(std::to_string(best_number_weights) + ",");
        info_value.append(std::to_string(best_number_enabled_weights) + ",");
        info_value.append(std::to_string(best_number_inputs) + ",");
        info_value.append(std::to_string(total_best_genomes) + ",");
        info_value.append(std::to_string(island_global_best_genome_harada_search_frequencies) + ",");

        for (std::string& node_type_str : possible_node_types) {
            int32_t type_id = node_type_from_string(node_type_str);
            info_value.append(std::to_string(best_total_node_type_counts[type_id]) + ",");
            info_value.append(std::to_string(best_enabled_node_type_counts[type_id]) + ",");
        }
    }

    // ===== GLOBAL BEST GENOME VALUES =====
    int32_t global_best_generation_id = -1;
    int32_t global_total_nodes = 0;
    int32_t global_enabled_nodes = 0;
    int32_t global_enabled_hidden_layer_nodes = 0;
    int32_t global_disabled_hidden_layer_nodes = 0;
    int32_t global_total_edges = 0;
    int32_t global_enabled_edges = 0;
    int32_t global_total_rec_edges = 0;
    int32_t global_enabled_rec_edges = 0;
    int32_t global_total_hidden_layer_weights = 0;
    double global_best_mse = -1;
    double global_best_mae = -1;
    int32_t global_total_outputs = 0;
    int32_t global_total_weights = 0;
    int32_t global_total_enabled_weights = 0;
    int32_t global_total_inputs = 0;
    int32_t global_total_best_genomes = 1;
    double global_best_genome_harada_search_frequencies = 1.0;

    std::unordered_map<int32_t, int32_t> global_total_node_type_counts;
    std::unordered_map<int32_t, int32_t> global_enabled_node_type_counts;

    RNN_Genome* global_best = get_global_best_genome();

    if (global_best != NULL) {
        global_best_generation_id = global_best->get_generation_id();
        global_total_nodes = global_best->get_node_count();
        global_enabled_nodes = global_best->get_enabled_node_count();
        global_enabled_hidden_layer_nodes = global_best->get_enabled_node_count_hidden_layer();
        global_disabled_hidden_layer_nodes = global_best->get_disabled_node_count_hidden_layer();
        global_total_edges = (int32_t) global_best->edges.size();
        global_enabled_edges = global_best->get_enabled_edge_count();
        global_total_rec_edges = (int32_t) global_best->recurrent_edges.size();
        global_enabled_rec_edges = global_best->get_enabled_recurrent_edge_count();
        global_total_hidden_layer_weights = global_best->get_number_weights_enabled_hidden_layer_node();
        global_best_mse = global_best->get_best_validation_mse();
        global_best_mae = global_best->get_best_validation_mae();
        global_total_outputs = global_best->get_number_outputs();
        global_total_weights = global_best->get_number_weights();
        global_total_enabled_weights = global_best->get_enabled_number_weights();
        global_total_inputs = global_best->get_number_inputs();
        global_best_genome_harada_search_frequencies = global_best->search_frequency;

        for (std::string& node_type_str : possible_node_types) {
            int32_t type_id = node_type_from_string(node_type_str);
            global_total_node_type_counts[type_id] = global_best->get_node_count(type_id);
            global_enabled_node_type_counts[type_id] = global_best->get_all_enabled_node_count(type_id);
        }
    }

    // Append values in the same order as size_metric_keys
    info_value.append(std::to_string(global_total_nodes) + ",");
    info_value.append(std::to_string(global_enabled_nodes) + ",");
    info_value.append(std::to_string(global_enabled_hidden_layer_nodes) + ",");
    info_value.append(std::to_string(global_disabled_hidden_layer_nodes) + ",");
    info_value.append(std::to_string(global_total_edges) + ",");
    info_value.append(std::to_string(global_enabled_edges) + ",");
    info_value.append(std::to_string(global_total_rec_edges) + ",");
    info_value.append(std::to_string(global_enabled_rec_edges) + ",");
    info_value.append(std::to_string(global_total_hidden_layer_weights) + ",");
    info_value.append(std::to_string(global_best_mse) + ",");
    info_value.append(std::to_string(global_best_mae) + ",");
    info_value.append(std::to_string(global_best_generation_id) + ",");
    info_value.append(std::to_string(global_total_outputs) + ",");
    info_value.append(std::to_string(global_total_weights) + ",");
    info_value.append(std::to_string(global_total_enabled_weights) + ",");
    info_value.append(std::to_string(global_total_inputs) + ",");
    info_value.append(std::to_string(global_total_best_genomes) + ",");
    info_value.append(std::to_string(global_best_genome_harada_search_frequencies) + ",");

    for (std::string& node_type_str : possible_node_types) {
        int32_t type_id = node_type_from_string(node_type_str);
        info_value.append(std::to_string(global_total_node_type_counts[type_id]) + ",");
        info_value.append(std::to_string(global_enabled_node_type_counts[type_id]) + ",");
    }

    return info_value;
}

/**
 * Gets speciation strategy information values for neural network size logs of best genomes.
 */
string IslandSpeciationStrategy::get_best_genome_size_information_values() {
    string info_value = "";

    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        int32_t best_gen_id = -1;
        int32_t best_nodes = 0;
        int32_t best_enabled_nodes = 0;
        int32_t best_enabled_hidden = 0;
        int32_t best_disabled_hidden = 0;
        int32_t best_edges = 0;
        int32_t best_enabled_edges = 0;
        int32_t best_rec_edges = 0;
        int32_t best_enabled_rec_edges = 0;
        int32_t best_hidden_layer_weights = 0;
        int32_t best_number_outputs = 0;
        int32_t best_number_weights = 0;
        int32_t best_number_enabled_weights = 0;
        int32_t best_number_inputs = 0;
        double best_best_mse = -1.0;
        double best_best_mae = -1.0;
        int32_t total_best_genomes = 1;
        double best_genome_harada_search_frequencies = 1.0;

        std::unordered_map<int32_t, int32_t> best_total_node_type_counts;
        std::unordered_map<int32_t, int32_t> best_enabled_node_type_counts;

        RNN_Genome* best = islands[i]->get_best_genome();
        if (best != nullptr) {
            best_gen_id = best->get_generation_id();
            best_nodes = best->get_node_count();
            best_enabled_nodes = best->get_enabled_node_count();
            best_enabled_hidden = best->get_enabled_node_count_hidden_layer();
            best_disabled_hidden = best->get_disabled_node_count_hidden_layer();
            best_edges = (int32_t) best->edges.size();
            best_enabled_edges = best->get_enabled_edge_count();
            best_rec_edges = (int32_t) best->recurrent_edges.size();
            best_enabled_rec_edges = best->get_enabled_recurrent_edge_count();
            best_hidden_layer_weights = best->get_number_weights_enabled_hidden_layer_node();
            best_number_outputs = best->get_number_outputs();
            best_number_weights = best->get_number_weights();
            best_number_enabled_weights = best->get_enabled_number_weights();
            best_number_inputs = best->get_number_inputs();
            best_best_mse = best->get_best_validation_mse();
            best_best_mae = best->get_best_validation_mae();
            best_genome_harada_search_frequencies = best->search_frequency;
            for (std::string& node_type_str : possible_node_types) {
                int32_t type_id = node_type_from_string(node_type_str);
                best_total_node_type_counts[type_id] = best->get_node_count(type_id);
                best_enabled_node_type_counts[type_id] = best->get_all_enabled_node_count(type_id);
            }
        }

        // Append best genome values in the same order as size_metric_keys
        info_value.append(std::to_string(best_nodes) + ",");
        info_value.append(std::to_string(best_enabled_nodes) + ",");
        info_value.append(std::to_string(best_enabled_hidden) + ",");
        info_value.append(std::to_string(best_disabled_hidden) + ",");
        info_value.append(std::to_string(best_edges) + ",");
        info_value.append(std::to_string(best_enabled_edges) + ",");
        info_value.append(std::to_string(best_rec_edges) + ",");
        info_value.append(std::to_string(best_enabled_rec_edges) + ",");
        info_value.append(std::to_string(best_hidden_layer_weights) + ",");
        info_value.append(std::to_string(best_best_mse) + ",");
        info_value.append(std::to_string(best_best_mae) + ",");
        info_value.append(std::to_string(best_gen_id) + ",");
        info_value.append(std::to_string(best_number_outputs) + ",");
        info_value.append(std::to_string(best_number_weights) + ",");
        info_value.append(std::to_string(best_number_enabled_weights) + ",");
        info_value.append(std::to_string(best_number_inputs) + ",");
        info_value.append(std::to_string(total_best_genomes) + ",");
        info_value.append(std::to_string(best_genome_harada_search_frequencies) + ",");
        for (std::string& node_type_str : possible_node_types) {
            int32_t type_id = node_type_from_string(node_type_str);
            info_value.append(std::to_string(best_total_node_type_counts[type_id]) + ",");
            info_value.append(std::to_string(best_enabled_node_type_counts[type_id]) + ",");
        }
    }
    return info_value;
}

/**
 * Gets speciation strategy information values for neural network size logs of global best genome.
 */
string IslandSpeciationStrategy::get_global_best_genome_size_information_values() {
    string info_value = "";
    int32_t global_best_generation_id = -1;
    int32_t total_node_count = 0;
    int32_t enabled_node_count = 0;
    int32_t enabled_hidden_layer_node_count = 0;
    int32_t disabled_hidden_layer_node_count = 0;
    int32_t total_edge_count = 0;
    int32_t enabled_edge_count = 0;
    int32_t total_rec_edge_count = 0;
    int32_t enabled_rec_edge_count = 0;
    int32_t number_of_hidden_layer_weights = 0;
    int32_t number_of_outputs = 0;
    int32_t number_of_weights = 0;
    int32_t number_of_enabled_weights = 0;
    int32_t number_of_inputs = 0;
    int32_t total_best_global_genomes = 1;
    double best_genome_harada_search_frequencies = 1.0;
    double best_mse = -1;
    double best_mae = -1;

    std::unordered_map<int32_t, int32_t> total_node_type_counts;
    std::unordered_map<int32_t, int32_t> enabled_node_type_counts;

    RNN_Genome* best = get_global_best_genome();

    if (best != NULL) {
        global_best_generation_id = best->get_generation_id();
        total_node_count = best->get_node_count();
        enabled_node_count = best->get_enabled_node_count();
        enabled_hidden_layer_node_count = best->get_enabled_node_count_hidden_layer();
        disabled_hidden_layer_node_count = best->get_disabled_node_count_hidden_layer();
        total_edge_count = (int32_t) best->edges.size();
        enabled_edge_count = best->get_enabled_edge_count();
        total_rec_edge_count = (int32_t) best->recurrent_edges.size();
        enabled_rec_edge_count = best->get_enabled_recurrent_edge_count();
        number_of_hidden_layer_weights = best->get_number_weights_enabled_hidden_layer_node();
        number_of_outputs = best->get_number_outputs();
        number_of_weights = best->get_number_weights();
        number_of_enabled_weights = best->get_enabled_number_weights();
        number_of_inputs = best->get_number_inputs();
        best_mse = best->get_best_validation_mse();
        best_mae = best->get_best_validation_mae();
        best_genome_harada_search_frequencies = best->search_frequency;

        for (std::string& node_type_str : possible_node_types) {
            int32_t type_id = node_type_from_string(node_type_str);
            total_node_type_counts[type_id] = best->get_node_count(type_id);
            enabled_node_type_counts[type_id] = best->get_all_enabled_node_count(type_id);
        }
    }

    // Append values in same order as size_metric_keys
    info_value.append(std::to_string(total_node_count) + ",");
    info_value.append(std::to_string(enabled_node_count) + ",");
    info_value.append(std::to_string(enabled_hidden_layer_node_count) + ",");
    info_value.append(std::to_string(disabled_hidden_layer_node_count) + ",");
    info_value.append(std::to_string(total_edge_count) + ",");
    info_value.append(std::to_string(enabled_edge_count) + ",");
    info_value.append(std::to_string(total_rec_edge_count) + ",");
    info_value.append(std::to_string(enabled_rec_edge_count) + ",");
    info_value.append(std::to_string(number_of_hidden_layer_weights) + ",");
    info_value.append(std::to_string(best_mse) + ",");
    info_value.append(std::to_string(best_mae) + ",");
    info_value.append(std::to_string(global_best_generation_id) + ",");
    info_value.append(std::to_string(number_of_outputs) + ",");
    info_value.append(std::to_string(number_of_weights) + ",");
    info_value.append(std::to_string(number_of_enabled_weights) + ",");
    info_value.append(std::to_string(number_of_inputs) + ",");
    info_value.append(std::to_string(total_best_global_genomes) + ",");
    info_value.append(std::to_string(best_genome_harada_search_frequencies) + ",");

    for (std::string& node_type_str : possible_node_types) {
        int32_t type_id = node_type_from_string(node_type_str);
        info_value.append(std::to_string(total_node_type_counts[type_id]) + ",");
        info_value.append(std::to_string(enabled_node_type_counts[type_id]) + ",");
    }

    return info_value;
}

/**
 * Get the complete generate genome headers
 */
string IslandSpeciationStrategy::generate_genome_size_headers() {
    string info_header = "";
    // General Genome metrics
    for (const auto& key : size_metric_keys) {
        info_header.append("Genome_" + key + ",");
    }

    // Node type counts for genome
    for (const auto& node_type : possible_node_types) {
        info_header.append("Genome_NodeType_" + node_type + "_Total,");
        info_header.append("Genome_NodeType_" + node_type + "_Enabled,");
    }
    info_header.append("Generated_Genomes,");

    // Global best genome metrics
    for (const auto& key : size_metric_keys) {
        info_header.append("Global_Best_Genome_");
        info_header.append(key);
        info_header.append(",");
    }

    // Node type counts for global best genome
    for (const auto& node_type : possible_node_types) {
        info_header.append("Global_Best_Genome_NodeType_");
        info_header.append(node_type);
        info_header.append("_Total,");
        info_header.append("Global_Best_Genome_NodeType_");
        info_header.append(node_type);
        info_header.append("_Enabled,");
    }

    return info_header;
}

/**
 * Get the complete generate genome values
 */
string IslandSpeciationStrategy::generate_genome_size_values(RNN_Genome* g, int32_t generated_genomes) {
    string info_value = "";

    int32_t total_node_count = 0;
    int32_t enabled_node_count = 0;
    int32_t enabled_hidden_layer_node_count = 0;
    int32_t disabled_hidden_layer_node_count = 0;
    int32_t total_edge_count = 0;
    int32_t enabled_edge_count = 0;
    int32_t total_rec_edge_count = 0;
    int32_t enabled_rec_edge_count = 0;
    int32_t total_number_hidden_layer_weights = 0;
    int32_t total_number_outputs = 0;
    int32_t total_number_weight = 0;
    int32_t total_number_enabled_weight = 0;
    int32_t total_number_inputs = 0;
    int32_t generation_id = -1;
    double genome_harada_search_frequencies = 1.0;
    double best_mse = -1;
    double best_mae = -1;
    int32_t total_genomes = 0;

    std::unordered_map<int32_t, int32_t> island_total_node_type_counts;
    std::unordered_map<int32_t, int32_t> island_enabled_node_type_counts;
    total_node_count += g->get_node_count();
    enabled_node_count += g->get_enabled_node_count();
    enabled_hidden_layer_node_count += g->get_enabled_node_count_hidden_layer();
    disabled_hidden_layer_node_count += g->get_disabled_node_count_hidden_layer();
    total_edge_count += (int32_t) g->edges.size();
    enabled_edge_count += g->get_enabled_edge_count();
    total_rec_edge_count += (int32_t) g->recurrent_edges.size();
    enabled_rec_edge_count += g->get_enabled_recurrent_edge_count();
    total_number_hidden_layer_weights += g->get_number_weights_enabled_hidden_layer_node();
    best_mse = g->get_best_validation_mse();
    best_mae = g->get_best_validation_mae();
    generation_id = g->get_generation_id();
    total_number_outputs += g->get_number_outputs();
    total_number_weight += g->get_number_weights();
    total_number_enabled_weight += g->get_enabled_number_weights();
    total_number_inputs += g->get_number_inputs();
    genome_harada_search_frequencies = g->search_frequency;
    total_genomes++;

    for (std::string& node_type_str1 : possible_node_types) {
        int32_t type_id = node_type_from_string(node_type_str1);
        island_total_node_type_counts[type_id] += g->get_node_count(type_id);
        island_enabled_node_type_counts[type_id] += g->get_all_enabled_node_count(type_id);
    }

    // Append values in the same order as in size_metric_keys
    info_value.append(std::to_string(total_node_count) + ",");
    info_value.append(std::to_string(enabled_node_count) + ",");
    info_value.append(std::to_string(enabled_hidden_layer_node_count) + ",");
    info_value.append(std::to_string(disabled_hidden_layer_node_count) + ",");
    info_value.append(std::to_string(total_edge_count) + ",");
    info_value.append(std::to_string(enabled_edge_count) + ",");
    info_value.append(std::to_string(total_rec_edge_count) + ",");
    info_value.append(std::to_string(enabled_rec_edge_count) + ",");
    info_value.append(std::to_string(total_number_hidden_layer_weights) + ",");
    info_value.append(std::to_string(best_mse) + ",");
    info_value.append(std::to_string(best_mae) + ",");
    info_value.append(std::to_string(generation_id) + ",");
    info_value.append(std::to_string(total_number_outputs) + ",");
    info_value.append(std::to_string(total_number_weight) + ",");
    info_value.append(std::to_string(total_number_enabled_weight) + ",");
    info_value.append(std::to_string(total_number_inputs) + ",");
    info_value.append(std::to_string(total_genomes) + ",");
    info_value.append(std::to_string(genome_harada_search_frequencies) + ",");

    for (std::string& node_type_str : possible_node_types) {
        int32_t type_id = node_type_from_string(node_type_str);
        info_value.append(std::to_string(island_total_node_type_counts[type_id]) + ",");
        info_value.append(std::to_string(island_enabled_node_type_counts[type_id]) + ",");
    }
    info_value.append(std::to_string(generated_genomes) + ",");


    // ===== GLOBAL BEST GENOME VALUES =====
    int32_t global_best_generation_id = -1;
    int32_t global_total_nodes = 0;
    int32_t global_enabled_nodes = 0;
    int32_t global_enabled_hidden_layer_nodes = 0;
    int32_t global_disabled_hidden_layer_nodes = 0;
    int32_t global_total_edges = 0;
    int32_t global_enabled_edges = 0;
    int32_t global_total_rec_edges = 0;
    int32_t global_enabled_rec_edges = 0;
    int32_t global_total_hidden_layer_weights = 0;
    double global_best_mse = -1;
    double global_best_mae = -1;
    int32_t global_total_outputs = 0;
    int32_t global_total_weights = 0;
    int32_t global_total_enabled_weights = 0;
    int32_t global_total_inputs = 0;
    int32_t global_total_best_genomes = 1;
    double global_best_genome_harada_search_frequencies = 1.0;

    std::unordered_map<int32_t, int32_t> global_total_node_type_counts;
    std::unordered_map<int32_t, int32_t> global_enabled_node_type_counts;

    RNN_Genome* global_best = get_global_best_genome();

    if (global_best != NULL) {
        global_best_generation_id = global_best->get_generation_id();
        global_total_nodes = global_best->get_node_count();
        global_enabled_nodes = global_best->get_enabled_node_count();
        global_enabled_hidden_layer_nodes = global_best->get_enabled_node_count_hidden_layer();
        global_disabled_hidden_layer_nodes = global_best->get_disabled_node_count_hidden_layer();
        global_total_edges = (int32_t) global_best->edges.size();
        global_enabled_edges = global_best->get_enabled_edge_count();
        global_total_rec_edges = (int32_t) global_best->recurrent_edges.size();
        global_enabled_rec_edges = global_best->get_enabled_recurrent_edge_count();
        global_total_hidden_layer_weights = global_best->get_number_weights_enabled_hidden_layer_node();
        global_best_mse = global_best->get_best_validation_mse();
        global_best_mae = global_best->get_best_validation_mae();
        global_total_outputs = global_best->get_number_outputs();
        global_total_weights = global_best->get_number_weights();
        global_total_enabled_weights = global_best->get_enabled_number_weights();
        global_total_inputs = global_best->get_number_inputs();
        global_best_genome_harada_search_frequencies = global_best->search_frequency;

        for (std::string& node_type_str : possible_node_types) {
            int32_t type_id = node_type_from_string(node_type_str);
            global_total_node_type_counts[type_id] = global_best->get_node_count(type_id);
            global_enabled_node_type_counts[type_id] = global_best->get_all_enabled_node_count(type_id);
        }
    }

    // Append values in the same order as size_metric_keys
    info_value.append(std::to_string(global_total_nodes) + ",");
    info_value.append(std::to_string(global_enabled_nodes) + ",");
    info_value.append(std::to_string(global_enabled_hidden_layer_nodes) + ",");
    info_value.append(std::to_string(global_disabled_hidden_layer_nodes) + ",");
    info_value.append(std::to_string(global_total_edges) + ",");
    info_value.append(std::to_string(global_enabled_edges) + ",");
    info_value.append(std::to_string(global_total_rec_edges) + ",");
    info_value.append(std::to_string(global_enabled_rec_edges) + ",");
    info_value.append(std::to_string(global_total_hidden_layer_weights) + ",");
    info_value.append(std::to_string(global_best_mse) + ",");
    info_value.append(std::to_string(global_best_mae) + ",");
    info_value.append(std::to_string(global_best_generation_id) + ",");
    info_value.append(std::to_string(global_total_outputs) + ",");
    info_value.append(std::to_string(global_total_weights) + ",");
    info_value.append(std::to_string(global_total_enabled_weights) + ",");
    info_value.append(std::to_string(global_total_inputs) + ",");
    info_value.append(std::to_string(global_total_best_genomes) + ",");
    info_value.append(std::to_string(global_best_genome_harada_search_frequencies) + ",");

    for (std::string& node_type_str : possible_node_types) {
        int32_t type_id = node_type_from_string(node_type_str);
        info_value.append(std::to_string(global_total_node_type_counts[type_id]) + ",");
        info_value.append(std::to_string(global_enabled_node_type_counts[type_id]) + ",");
    }

    return info_value;
}


RNN_Genome* IslandSpeciationStrategy::parents_repopulation(
    string method, uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator,
    function<void(int32_t, RNN_Genome*)>& mutate, function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    RNN_Genome* genome = NULL;

    Log::debug("generation island: %d \n", generation_island);

    if (number_filled_islands() < 2) {
        Log::fatal("tried to do parent repopulation when there were only %d full islands.\n", number_filled_islands());
        exit(1);
    }

    // Two different source islands: any full islands (--repopulate_from all, EXAMM's original
    // draw), or full neighbours of the island being repopulated (neighbors).
    vector<int32_t> sources = repopulation_sources(2);
    int32_t parent_island1 = sources[rng_0_1(generator) * sources.size()];
    sources.erase(std::find(sources.begin(), sources.end(), parent_island1));
    int32_t parent_island2 = sources[rng_0_1(generator) * sources.size()];

    RNN_Genome* parent1 = NULL;
    RNN_Genome* parent2 = NULL;

    while (parent1 == NULL) {
        if (method.compare("randomParents") == 0) {
            islands[parent_island1]->copy_random_genome(rng_0_1, generator, &parent1);
        } else if (method.compare("bestParents") == 0) {
            parent1 = islands[parent_island1]->get_best_genome();
        }
    }

    while (parent2 == NULL) {
        if (method.compare("randomParents") == 0) {
            islands[parent_island2]->copy_random_genome(rng_0_1, generator, &parent2);
        } else if (method.compare("bestParents") == 0) {
            parent2 = islands[parent_island2]->get_best_genome();
        }
    }

    Log::debug(
        "current island is %d, the parent1 island is %d, parent 2 island is %d\n", generation_island, parent_island1,
        parent_island2
    );

    // swap so the first parent is the more fit parent
    if (parent1->get_fitness() > parent2->get_fitness()) {
        RNN_Genome* tmp = parent1;
        parent1 = parent2;
        parent2 = tmp;
    }
    genome = crossover(parent1, parent2);

    mutate(num_mutations, genome);

    if (genome->outputs_unreachable()) {
        // no path from at least one input to the outputs
        delete genome;
        genome = generate_genome(rng_0_1, generator, mutate, crossover);
    }
    return genome;
}

void IslandSpeciationStrategy::repopulate_by_copy_island(
    int32_t best_island_id, function<void(int32_t, RNN_Genome*)>& mutate
) {
    vector<RNN_Genome*> best_island_genomes = islands[best_island_id]->get_genomes();
    for (int32_t i = 0; i < (int32_t) best_island_genomes.size(); i++) {
        // copy the genome from the best island
        RNN_Genome* copy = best_island_genomes[i]->copy();
        mutate(num_mutations, copy);

        generated_genomes++;
        copy->set_generation_id(generated_genomes);
        islands[generation_island]->set_latest_generation_id(generated_genomes);
        copy->set_group_id(generation_island);
        insert_genome(copy);
    }
}

RNN_Genome* IslandSpeciationStrategy::get_global_best_genome() {
    return global_best_genome;
}

void IslandSpeciationStrategy::set_erased_islands_status() {
    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        if (islands[i]->get_erase_again_num() > 0) {
            islands[i]->set_erase_again_num();
            Log::debug("Island %d can be removed in %d rounds.\n", i, islands[i]->get_erase_again_num());
        }
    }
}

RNN_Genome* IslandSpeciationStrategy::get_seed_genome() {
    return seed_genome;
}
// write a save entire population function with an input saving function

void IslandSpeciationStrategy::save_entire_population(string output_path) {
    for (int32_t i = 0; i < (int32_t) islands.size(); i++) {
        islands[i]->save_population(output_path);
    }
}
