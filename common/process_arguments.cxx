#include <string>
using std::string;

#include <vector>
using std::vector;

#include "common/seed.hxx"
#include "process_arguments.hxx"
#include "rnn/generate_nn.hxx"

namespace {
// EXAMM's operator rates, the one definition every niching strategy (islands, NEAT, SOM) starts
// from, so that a strategy cannot drift from EXAMM's defaults and a comparison between strategies
// varies only the niching. Mutation 0.70, intra-niche crossover 0.20, inter-niche crossover 0.10.
struct OperatorRates {
    double mutation = 0.70;
    double intra_crossover = 0.20;
    double inter_crossover = 0.10;

    // A single niche has no other niche to mate with: inter-niche crossover's share goes to
    // intra-niche crossover (0.70 / 0.30 / 0).
    void single_niche() {
        intra_crossover += inter_crossover;
        inter_crossover = 0.0;
    }
};
}  // namespace

EXAMM* generate_examm_from_arguments(
    const vector<string>& arguments, TimeSeriesSets* time_series_sets, WeightRules* weight_rules,
    RNN_Genome* seed_genome
) {
    Log::info("Getting arguments for EXAMM\n");
    int32_t island_size;
    get_argument(arguments, "--island_size", true, island_size);
    int32_t number_islands;
    get_argument(arguments, "--number_islands", true, number_islands);
    
    int32_t max_genomes = 0;
    get_argument(arguments, "--max_genomes", false, max_genomes);
    int64_t max_wallclock_seconds = 0;
    get_argument(arguments, "--max_wallclock_seconds", false, max_wallclock_seconds);
    if (max_genomes <= 0 && max_wallclock_seconds <= 0) {
        Log::fatal("Either --max_genomes or --max_wallclock_seconds must be provided and be > 0.\n");
        exit(1);
    }

    string output_directory = "";
    get_argument(arguments, "--output_directory", false, output_directory);
    vector<string> possible_node_types;
    get_argument_vector(arguments, "--possible_node_types", false, possible_node_types);
    string save_genome_option = "all_best_genomes";
    get_argument(arguments, "--save_genome_option", false, save_genome_option);
    int32_t growth_phase_genomes = 0;
    get_argument(arguments, "--growth_phase_genomes", false, growth_phase_genomes);
    int32_t reduction_phase_genomes = 0;
    get_argument(arguments, "--reduction_phase_genomes", false, reduction_phase_genomes);

    bool generate_op_log = false;
    get_argument(arguments, "--generate_op_log", false, generate_op_log);

    bool generate_visualization_json = false;
    get_argument(arguments, "--generate_visualization_json", false, generate_visualization_json);

    int32_t genome_size_log;
    get_argument(arguments, "--genome_size_log", false, genome_size_log);

    int32_t is_harada_selection = 0;
    get_argument(arguments, "--is_harada_selection", false, is_harada_selection);

    double harada_selection_ratio = 0.0;
    get_argument(arguments, "--harada_selection_ratio", false, harada_selection_ratio);

    // This is for Selection WhilE Evaluating (SWEET)
    int32_t is_sweet = 0;
    get_argument(arguments, "--is_sweet", false, is_sweet);

    // Seed of EXAMM's evolution stream: --seed if given, else the clock. Either way EXAMM prints
    // it and writes it to seeds.csv, so --seed <that value> repeats the stream.
    uint32_t examm_seed = 0;
    string examm_seed_source = "--seed";
    if (!get_argument(arguments, "--seed", false, examm_seed)) {
        examm_seed = clock_seed(1);
        examm_seed_source = "clock";
    }

    if (max_genomes > 0) {
        Log::info(
            "Setting up examm with %d islands, island size %d, and max_genome %d\n", number_islands, island_size,
            max_genomes
        );
    } else {
        Log::info(
            "Setting up examm with %d islands, island size %d, and unlimited genomes (no cap)\n", number_islands,
            island_size
        );
    }
    if (max_wallclock_seconds > 0) {
        Log::info("Max wallclock seconds set to %lld seconds\n", (long long) max_wallclock_seconds);
    }

    // random_sequence_length = argument_exists(arguments, "--random_sequence_length");
    // get_argument(arguments, "--sequence_length_lower_bound", false, sequence_length_lower_bound);
    // get_argument(arguments, "--sequence_length_upper_bound", false, sequence_length_upper_bound);

    vector<string> dnas_node_type_strings;
    get_argument_vector(arguments, "--dnas_node_types", false, dnas_node_type_strings);
    if (dnas_node_type_strings.size() != 0) {
        dnas_node_types.clear();
        for (auto node_type : dnas_node_type_strings) {
            dnas_node_types.push_back(node_type_from_string(node_type));
        }

        Log::info("Using following node types for dnas: ");
        for (auto s : dnas_node_type_strings) {
            Log::info_no_header("%s", s.c_str());
        }
        Log::info_no_header("\n");
    }

    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->generate_genome_property_from_arguments(arguments);
    genome_property->get_time_series_parameters(time_series_sets);

    SpeciationStrategy* speciation_strategy = generate_speciation_strategy_from_arguments(arguments, seed_genome);

    EXAMM* examm = new EXAMM(
        island_size, number_islands, max_genomes, max_wallclock_seconds, speciation_strategy, weight_rules, genome_property, output_directory,
        save_genome_option, generate_op_log, generate_visualization_json, growth_phase_genomes, reduction_phase_genomes,
        genome_size_log, is_harada_selection, harada_selection_ratio, is_sweet, examm_seed, examm_seed_source
    );
    if (possible_node_types.size() > 0) {
        examm->set_possible_node_types(possible_node_types);
    }

    return examm;
}

SpeciationStrategy* generate_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
) {
    SpeciationStrategy* speciation_strategy = NULL;
    string speciation_method = "";
    get_argument(arguments, "--speciation_method", false, speciation_method);

    if (is_island_strategy(speciation_method)) {
        Log::info("Using Island speciation strategy\n");
        speciation_strategy = generate_island_speciation_strategy_from_arguments(arguments, seed_genome);
    } else if (is_neat_strategy(speciation_method)) {
        Log::info("Using Neat speciation strategy\n");
        speciation_strategy = generate_neat_speciation_strategy_from_arguments(arguments, seed_genome);
    } else if (is_som_strategy(speciation_method)) {
        Log::info("Using SOM speciation strategy\n");
        speciation_strategy = generate_som_speciation_strategy_from_arguments(arguments, seed_genome);
    } else if (is_map_elites_strategy(speciation_method)) {
        Log::info("Using MAP-Elites speciation strategy\n");
        speciation_strategy = generate_map_elites_speciation_strategy_from_arguments(arguments, seed_genome);
    } else {
        Log::fatal("Wrong speciation strategy method %s\n", speciation_method.c_str());
        exit(1);
    }
    return speciation_strategy;
}

IslandSpeciationStrategy* generate_island_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
) {
    int32_t island_size;
    get_argument(arguments, "--island_size", true, island_size);
    int32_t number_islands;
    get_argument(arguments, "--number_islands", true, number_islands);
    int32_t max_genomes = 0;
    get_argument(arguments, "--max_genomes", false, max_genomes);
    int64_t max_wallclock_seconds = 0;
    get_argument(arguments, "--max_wallclock_seconds", false, max_wallclock_seconds);
    if (max_genomes <= 0 && max_wallclock_seconds <= 0) {
        Log::fatal("Either --max_genomes or --max_wallclock_seconds must be provided and > 0.\n");
        exit(1);
    }
    int32_t extinction_event_generation_number = 0;
    get_argument(arguments, "--extinction_event_generation_number", false, extinction_event_generation_number);
    int32_t islands_to_exterminate = 0;
    get_argument(arguments, "--islands_to_exterminate", false, islands_to_exterminate);
    string island_ranking_method = "";
    get_argument(arguments, "--island_ranking_method", false, island_ranking_method);
    string repopulation_method = "";
    get_argument(arguments, "--repopulation_method", false, repopulation_method);
    int32_t num_mutations = 1;
    get_argument(arguments, "--num_mutations", false, num_mutations);
    int32_t is_harada_selection = 0;
    get_argument(arguments, "--is_harada_selection", false, is_harada_selection);
    double harada_selection_ratio = 0.0;
    get_argument(arguments, "--harada_selection_ratio", false, harada_selection_ratio);
    // This is for Selection WhilE Evaluating (SWEET)
    int32_t is_sweet = 0;
    get_argument(arguments, "--is_sweet", false, is_sweet);


    OperatorRates rates;
    if (number_islands == 1) {
        rates.single_niche();
    }
    double mutation_rate = rates.mutation, intra_island_co_rate = rates.intra_crossover,
           inter_island_co_rate = rates.inter_crossover;
    if (island_size == 1) {
        // Cellular EA: an island of one genome has no second parent inside it, so intra-island
        // crossover's share goes to inter-island crossover (mutation 0.70, inter 0.30). With a
        // single island of one genome there is no partner anywhere: mutation only.
        inter_island_co_rate = (number_islands == 1) ? 0.0 : inter_island_co_rate + intra_island_co_rate;
        intra_island_co_rate = 0.0;
    }

    bool repeat_extinction = argument_exists(arguments, "--repeat_extinction");
    string transfer_learning_version = "";
    bool transfer_learning = get_argument(arguments, "--transfer_learning_version", false, transfer_learning_version);
    int32_t seed_stirs = 0;
    get_argument(arguments, "--seed_stirs", false, seed_stirs);
    bool start_filled = argument_exists(arguments, "--start_filled");
    bool tl_epigenetic_weights = argument_exists(arguments, "--tl_epigenetic_weights");

    vector<string> possible_node_types;
    get_argument_vector(arguments, "--possible_node_types", false, possible_node_types);

    // ---- Mating topology over islands (T2) ----
    // --topology <spec...>: which islands may be inter-island crossover partners (NicheTopology:
    // fully_connected, ring, star, mesh x y, torus x y, tree n, random min max, lattice w h r
    // [wrap|bounded], none, file path). Default fully_connected, EXAMM's original behaviour.
    // --topology_seed N: seed of the random topology's own generator (default 1).
    // --topology_fallback intra|mutation|widen: inter drawn but no full neighbour (default intra).
    // --repopulate_from all|neighbors: extinction repopulation sources (default all).
    // Rates stay 0.70 / 0.20 / 0.10 for every topology; with none every inter draw falls back.
    vector<string> topology_spec;
    if (!get_argument_vector(arguments, "--topology", false, topology_spec) || topology_spec.empty()) {
        topology_spec = {"fully_connected"};
    }
    int32_t topology_seed = 1;
    get_argument(arguments, "--topology_seed", false, topology_seed);
    string topology_fallback = "intra";
    get_argument(arguments, "--topology_fallback", false, topology_fallback);
    string repopulate_from = "all";
    get_argument(arguments, "--repopulate_from", false, repopulate_from);
    if (repopulate_from != "all" && repopulate_from != "neighbors") {
        Log::fatal("--repopulate_from must be 'all' or 'neighbors' (got '%s')\n", repopulate_from.c_str());
        exit(1);
    }
    // ---- end T2 ----

    IslandSpeciationStrategy* island_strategy = new IslandSpeciationStrategy(
        number_islands, island_size, mutation_rate, intra_island_co_rate, inter_island_co_rate, seed_genome,
        island_ranking_method, repopulation_method, extinction_event_generation_number, num_mutations,
        islands_to_exterminate, max_genomes, repeat_extinction, start_filled, transfer_learning,
        transfer_learning_version, seed_stirs, tl_epigenetic_weights, possible_node_types,
        is_harada_selection, harada_selection_ratio, is_sweet, topology_spec, (uint32_t) topology_seed,
        topology_fallback_from_string(topology_fallback), repopulate_from == "neighbors"
    );
    string topology_output_directory = "";
    get_argument(arguments, "--output_directory", false, topology_output_directory);
    island_strategy->set_log_directory(topology_output_directory);

    // --seed_islands F: only the first F empty islands start from the seed genome; the others are
    // filled with offspring of the seeded islands, so evolution starts after F genomes instead of
    // after one seed per island (useful for many small islands, e.g. a cellular EA).
    int32_t seed_islands = 0;
    get_argument(arguments, "--seed_islands", false, seed_islands);
    if (seed_islands < 0 || seed_islands > number_islands) {
        Log::fatal("--seed_islands must be in [0, %d] (got %d)\n", number_islands, seed_islands);
        exit(1);
    }
    island_strategy->set_seed_islands(seed_islands);

    return island_strategy;
}

NeatSpeciationStrategy* generate_neat_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
) {
    // bool seed_genome_was_minimal = true;
    double species_threshold = 0.0;
    get_argument(arguments, "--species_threshold", false, species_threshold);
    double fitness_threshold = 100;
    get_argument(arguments, "--fitness_threshold", false, fitness_threshold);
    double neat_c1 = 1;
    get_argument(arguments, "--neat_c1", false, neat_c1);
    double neat_c2 = 1;
    get_argument(arguments, "--neat_c2", false, neat_c2);
    double neat_c3 = 1;
    get_argument(arguments, "--neat_c3", false, neat_c3);
    OperatorRates rates;
    vector<string> possible_node_types;
    get_argument_vector(arguments, "--possible_node_types", false, possible_node_types);
    int32_t is_harada_selection = 0;
    get_argument(arguments, "--is_harada_selection", false, is_harada_selection);

    NeatSpeciationStrategy* neat_strategy = new NeatSpeciationStrategy(
        rates.mutation, rates.intra_crossover, rates.inter_crossover, seed_genome, species_threshold, fitness_threshold,
        neat_c1, neat_c2, neat_c3, possible_node_types, is_harada_selection
    );
    return neat_strategy;
}

bool is_island_strategy(string strategy_name) {
    if (strategy_name.compare("") == 0 || strategy_name.compare("island") == 0) {
        return true;
    } else {
        return false;
    }
}

bool is_neat_strategy(string strategy_name) {
    if (strategy_name.compare("neat") == 0) {
        return true;
    } else {
        return false;
    }
}

bool is_som_strategy(string strategy_name) {
    return strategy_name.compare("som") == 0;
}

SomSpeciationStrategy* generate_som_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
) {
    int32_t som_width = 5;
    get_argument(arguments, "--som_width", false, som_width);
    int32_t som_height = 5;
    get_argument(arguments, "--som_height", false, som_height);

    // G9: --som_population_size N fixes the total population and gives each unit N/K, so the K
    // ladder (H3) does not change N. Without it, N = K * niche size as before.
    int32_t population_size = 0;
    bool fixed_population = get_argument(arguments, "--som_population_size", false, population_size);
    int32_t niche_size = 0;
    if (fixed_population) {
        int32_t k = som_width * som_height;
        niche_size = k > 0 ? (population_size + k - 1) / k : 0;
    } else if (!get_argument(arguments, "--som_niche_size", false, niche_size)) {
        get_argument(arguments, "--island_size", true, niche_size);
    }

    int32_t num_mutations = 1;
    get_argument(arguments, "--num_mutations", false, num_mutations);

    // Research Plan start values (constant, no decay). The earlier 0.5 and 2.0 moved the whole
    // 3x3 map as one and, with re-assignment, left a third of N alive (smoke runs, 29 Nov).
    double learning_rate = 0.1;
    get_argument(arguments, "--som_learning_rate", false, learning_rate);
    double neighborhood_radius = 1.0;
    get_argument(arguments, "--som_sigma", false, neighborhood_radius);
    double learning_rate_decay = 0.0;
    get_argument(arguments, "--som_learning_rate_decay", false, learning_rate_decay);
    double radius_decay = 0.0;
    get_argument(arguments, "--som_sigma_decay", false, radius_decay);
    int32_t compress_interval = 50;
    get_argument(arguments, "--som_compress_interval", false, compress_interval);

    // EXAMM's operator rates, as the islands: mutation 0.70, intra-unit crossover 0.20,
    // inter-unit crossover 0.10 (one unit: 0.70 / 0.30 / 0).
    OperatorRates rates;
    if (som_width * som_height == 1) {
        rates.single_niche();
    }

    vector<string> possible_node_types;
    get_argument_vector(arguments, "--possible_node_types", false, possible_node_types);

    SomSpeciationStrategy* strategy = new SomSpeciationStrategy(
        som_width, som_height, niche_size, rates.mutation, rates.intra_crossover, rates.inter_crossover, seed_genome,
        num_mutations,
        learning_rate, neighborhood_radius, learning_rate_decay, radius_decay, compress_interval, possible_node_types
    );

    if (fixed_population) {
        strategy->set_population_size(population_size);
    }

    // Descriptor distance (D3): scaled (node i's weights scaled by 1/n_i), raw (plain L2 over all
    // weights) or inclusion (L2 over 0/1 presence of each node and edge innovation).
    string distance_name = "scaled";
    get_argument(arguments, "--som_distance", false, distance_name);
    SomDistanceMode distance_mode = SOM_DISTANCE_SCALED;
    if (!SomVectorSpace::parse_distance_mode(distance_name, distance_mode)) {
        Log::fatal("--som_distance must be 'scaled', 'raw' or 'inclusion' (got %s)\n", distance_name.c_str());
        exit(1);
    }
    strategy->set_distance_mode(distance_mode);

    // Prototype init: seed encoding + U(-noise, noise) from a SOM-only stream (G6, D13).
    double init_noise = 0.1;
    get_argument(arguments, "--som_init_noise", false, init_noise);
    // Seed of the SOM-only stream: --som_seed if given, else the clock (a different salt from
    // EXAMM's, so the two streams are unrelated). Logged and written to seeds.csv.
    uint32_t som_seed = 0;
    string som_seed_source = "--som_seed";
    if (!get_argument(arguments, "--som_seed", false, som_seed)) {
        som_seed = clock_seed(2);
        som_seed_source = "clock";
    }
    strategy->set_prototype_initialization(init_noise, som_seed, som_seed_source);

    // Parent selection (G2, G3, D2): mating radius r, partner rule, torus or bounded grid.
    int32_t mating_radius = 1;
    get_argument(arguments, "--som_mating_radius", false, mating_radius);
    string partner = "random";
    get_argument(arguments, "--som_partner", false, partner);
    SomPartnerRule partner_rule = SOM_PARTNER_RANDOM;
    if (partner.compare("best") == 0) {
        partner_rule = SOM_PARTNER_BEST;
    } else if (partner.compare("random") != 0) {
        Log::fatal("--som_partner must be 'random' or 'best' (got %s)\n", partner.c_str());
        exit(1);
    }
    bool wraparound = !argument_exists(arguments, "--som_no_wraparound");
    strategy->set_parent_selection(mating_radius, partner_rule, wraparound);

    // T3, mating topology: who may supply the partner of an inter-unit crossover.
    //   --som_mating_topology <spec...>  a NicheTopology spec over the units (fully_connected, ring,
    //       star, mesh x y, torus x y, tree n, random min max, lattice w h r [wrap|bounded], none,
    //       file path). Default: lattice <som_width> <som_height> <som_mating_radius> wrap, or bounded
    //       with --som_no_wraparound, which reproduces pre-T3 runs exactly. The learning
    //       neighbourhood (--som_sigma) and --som_no_wraparound for it are not affected.
    //   --topology_seed N  seed of random topologies (default 1); same flag as the island strategy.
    //   --topology_fallback widen|intra|mutation  no occupied neighbour: widen the pool (default,
    //       pre-T3), intra-unit crossover (mutation if the unit holds one genome), or mutation.
    //       Same flag name as the island strategy (T2), whose default is intra; Part B arms set intra.
    // Matched to the islands: the operator rates always are (OperatorRates); --som_partner best
    // also matches the partner rule, the best genome of the partner unit, as islands take the
    // best genome of the other island.
    vector<string> mating_topology;
    if (get_argument_vector(arguments, "--som_mating_topology", false, mating_topology)) {
        if (mating_topology.empty()) {
            Log::fatal("--som_mating_topology needs a topology name, e.g. ring or torus 3 3\n");
            exit(1);
        }
        uint32_t topology_seed = 1;
        get_argument(arguments, "--topology_seed", false, topology_seed);
        strategy->set_mating_topology(mating_topology, topology_seed);
    }
    string topology_fallback = "widen";
    get_argument(arguments, "--topology_fallback", false, topology_fallback);
    SomTopologyFallback fallback = SOM_FALLBACK_WIDEN;
    if (!SomSpeciationStrategy::parse_topology_fallback(topology_fallback, fallback)) {
        Log::fatal("--topology_fallback must be 'widen', 'intra' or 'mutation' (got '%s')\n", topology_fallback.c_str());
        exit(1);
    }
    strategy->set_topology_fallback(fallback);

    // Membership (G8, D8): re-assign to the current BMU after every insert unless --som_sticky.
    strategy->set_reassign_membership(!argument_exists(arguments, "--som_sticky"));

    // G20, empty-slot borrowing: under-full units lend their free slots to the fittest genomes
    // that do not fit their own unit, so up to N genomes live (--som_borrow on|off).
    string borrow = strategy->get_borrow_capacity() ? "on" : "off";
    get_argument(arguments, "--som_borrow", false, borrow);
    if (borrow != "on" && borrow != "off") {
        Log::fatal("--som_borrow must be 'on' or 'off' (got '%s')\n", borrow.c_str());
        exit(1);
    }
    strategy->set_borrow_capacity(borrow == "on");

    // Logging (G13, G14): per-genome and map health CSVs next to EXAMM's own logs.
    int32_t health_interval = 100;
    get_argument(arguments, "--som_health_interval", false, health_interval);
    strategy->set_health_interval(health_interval);
    // Live dashboard: som.json every N inserts; off by default (0), since it costs master time.
    int32_t viz_interval = 0;
    get_argument(arguments, "--som_viz_interval", false, viz_interval);
    strategy->set_viz_interval(viz_interval);
    string output_directory = "";
    get_argument(arguments, "--output_directory", false, output_directory);
    strategy->set_log_directory(output_directory);

    return strategy;
}

bool is_map_elites_strategy(string strategy_name) {
    return strategy_name.compare("map_elites") == 0;
}

MapElitesSpeciationStrategy* generate_map_elites_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
) {
    // Descriptors (D3: hand descriptors), e.g. --me_descriptors hidden_nodes recurrent_depth.
    vector<string> names;
    get_argument_vector(arguments, "--me_descriptors", false, names);
    if (names.empty()) {
        names = {"hidden_nodes", "recurrent_depth"};
    }
    // Bins: one value for every descriptor, or one per descriptor. Default 10.
    vector<int32_t> bins;
    get_argument_vector(arguments, "--me_bins", false, bins);
    if (bins.empty()) {
        bins.push_back(10);
    }
    // Bounds: one per descriptor; missing ones take the descriptor's default.
    vector<double> mins, maxs;
    get_argument_vector(arguments, "--me_min", false, mins);
    get_argument_vector(arguments, "--me_max", false, maxs);
    if (bins.size() != 1 && bins.size() != names.size()) {
        Log::fatal("--me_bins needs one value or one per descriptor (%zu descriptors)\n", names.size());
        exit(1);
    }
    if ((!mins.empty() && mins.size() != names.size()) || (!maxs.empty() && maxs.size() != names.size())) {
        Log::fatal("--me_min and --me_max need one value per descriptor (%zu descriptors)\n", names.size());
        exit(1);
    }

    vector<MapElitesDimension> dimensions;
    for (size_t i = 0; i < names.size(); i++) {
        MapElitesDimension d;
        if (!MapElitesSpeciationStrategy::parse_descriptor(names[i], d.descriptor)) {
            Log::fatal(
                "Unknown MAP-Elites descriptor '%s' (hidden_nodes, enabled_nodes, edges, recurrent_edges, weights, "
                "recurrent_depth, recurrent_share, eval_ms)\n",
                names[i].c_str()
            );
            exit(1);
        }
        MapElitesSpeciationStrategy::default_bounds(d.descriptor, d.min_value, d.max_value);
        if (!mins.empty()) {
            d.min_value = mins[i];
        }
        if (!maxs.empty()) {
            d.max_value = maxs[i];
        }
        d.bins = bins.size() == 1 ? bins[0] : bins[i];
        dimensions.push_back(d);
    }

    // Comparability with the island strategy: the same population budget for the mutation-only
    // start (islands fill by mutation until island_size genomes each), the same mutation rate
    // (0.70; crossover takes the island strategy's intra + inter share) and the same --num_mutations.
    int32_t island_size = 0, number_islands = 0;
    get_argument(arguments, "--island_size", true, island_size);
    get_argument(arguments, "--number_islands", true, number_islands);
    int32_t initial_population = island_size * number_islands;
    get_argument(arguments, "--me_initial_population", false, initial_population);
    double mutation_rate = OperatorRates().mutation;
    get_argument(arguments, "--me_mutation_rate", false, mutation_rate);
    int32_t num_mutations = 1;
    get_argument(arguments, "--num_mutations", false, num_mutations);
    int32_t cell_size = 1;
    get_argument(arguments, "--me_cell_size", false, cell_size);

    vector<string> possible_node_types;
    get_argument_vector(arguments, "--possible_node_types", false, possible_node_types);

    MapElitesSpeciationStrategy* strategy = new MapElitesSpeciationStrategy(
        dimensions, cell_size, initial_population, mutation_rate, num_mutations, seed_genome, possible_node_types
    );

    string output_directory = "";
    get_argument(arguments, "--output_directory", false, output_directory);
    strategy->set_log_directory(output_directory);

    return strategy;
}

void write_time_series_to_file(const vector<string>& arguments, TimeSeriesSets* time_series_sets) {
    if (argument_exists(arguments, "--write_time_series")) {
        string base_filename;
        get_argument(arguments, "--write_time_series", true, base_filename);
        time_series_sets->write_time_series_sets(base_filename);
    }
}

void get_train_validation_data(
    const vector<string>& arguments, TimeSeriesSets* time_series_sets, vector<vector<vector<double> > >& train_inputs,
    vector<vector<vector<double> > >& train_outputs, vector<vector<vector<double> > >& validation_inputs,
    vector<vector<vector<double> > >& validation_outputs
) {
    int32_t time_offset = 1;
    get_argument(arguments, "--time_offset", true, time_offset);

    time_series_sets->export_training_series(time_offset, train_inputs, train_outputs);
    time_series_sets->export_test_series(time_offset, validation_inputs, validation_outputs);

    int32_t sequence_length = 0;
    if (get_argument(arguments, "--train_sequence_length", false, sequence_length)) {
        Log::info("Slicing input training data with time sequence length: %d\n", sequence_length);
        slice_input_data(train_inputs, train_outputs, sequence_length);
    }

    int32_t validation_sequence_length = 0;
    if (get_argument(arguments, "--validation_sequence_length", false, validation_sequence_length)) {
        Log::info("Slicing input validation data with time sequence length: %d\n", validation_sequence_length);
        slice_input_data(validation_inputs, validation_outputs, validation_sequence_length);
    }

    Log::info("Generating time series data finished! \n");
}

void slice_input_data(
    vector<vector<vector<double> > >& inputs, vector<vector<vector<double> > >& outputs, int32_t sequence_length
) {
    vector<vector<vector<double> > > sliced_inputs;
    vector<vector<vector<double> > > sliced_outputs;
    for (int32_t n = 0; n < (int32_t) inputs.size(); n++) {
        int32_t num_row = (int32_t) inputs[n][0].size();
        int32_t num_inputs = (int32_t) inputs[n].size();
        int32_t num_outputs = (int32_t) outputs[n].size();
        int32_t current_row = 0;
        while (current_row + sequence_length <= num_row) {
            vector<vector<double> > current_time_series_input;   // <each parameter <time series values>>
            vector<vector<double> > current_time_series_output;  // <each parameter <time series values>>
            current_time_series_input = slice_time_series(current_row, sequence_length, num_inputs, inputs[n]);
            current_time_series_output = slice_time_series(current_row, sequence_length, num_outputs, outputs[n]);
            sliced_inputs.push_back(current_time_series_input);
            sliced_outputs.push_back(current_time_series_output);
            current_row = current_row + sequence_length;
        }
        Log::info("Before slicing, original time series %d has %d parameters, and %d length\n", n, num_inputs, num_row);
    }

    inputs.clear();
    outputs.clear();

    inputs.assign(sliced_inputs.begin(), sliced_inputs.end());
    outputs.assign(sliced_outputs.begin(), sliced_outputs.end());
    Log::info(
        "After slicing, sliced training input data has %d sets, and %d parameters and length %d \n", inputs.size(),
        inputs[0].size(), inputs[0][0].size()
    );
    Log::info(
        "After slicing, sliced training output data has %d sets, and %d parameters and length %d \n", outputs.size(),
        outputs[0].size(), outputs[0][0].size()
    );
}

vector<vector<double> > slice_time_series(
    int32_t start_index, int32_t sequence_length, int32_t num_parameter, const vector<vector<double> >& time_series
) {
    vector<vector<double> > current_time_series;
    for (int32_t j = 0; j < num_parameter; j++) {
        vector<double> current_parameter_slice;
        current_parameter_slice.assign(
            time_series[j].begin() + start_index, time_series[j].begin() + start_index + sequence_length
        );
        current_time_series.push_back(current_parameter_slice);
    }
    return current_time_series;
}

long pad_evaluation(std::chrono::steady_clock::time_point started, int32_t pad_ms) {
    if (pad_ms <= 0) {
        return 0;
    }
    std::chrono::steady_clock::time_point target = started + std::chrono::milliseconds(pad_ms);
    std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    if (now >= target) {
        long overrun = std::chrono::duration_cast<std::chrono::milliseconds>(now - target).count();
        Log::warning("evaluation took %ld ms longer than --pad_evaluation_ms %d; not equalised\n", overrun, pad_ms);
        return overrun;
    }
    std::this_thread::sleep_until(target);
    return 0;
}
