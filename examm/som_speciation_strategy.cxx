#include "som_speciation_strategy.hxx"

#include <algorithm>
#include <cstdlib>
#include <sstream>
using std::ostringstream;
using std::to_string;

#include "common/log.hxx"
#include "rnn/rnn_node_interface.hxx"

namespace {

const vector<string> size_metric_keys = {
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
        for (size_t i = 0; i < size_metric_keys.size(); i++) {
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

}  // namespace

SomSpeciationStrategy::SomSpeciationStrategy(
    int32_t _grid_width, int32_t _grid_height, int32_t _max_niche_size, double _mutation_rate,
    double _intra_niche_crossover_rate, double _inter_niche_crossover_rate, RNN_Genome* _seed_genome,
    int32_t _num_mutations, double _learning_rate, double _neighborhood_radius, double _learning_rate_decay,
    double _radius_decay, int32_t _compress_interval, const vector<string>& _possible_node_types
)
    : generation_unit(0),
      grid_width(_grid_width),
      grid_height(_grid_height),
      number_units(_grid_width * _grid_height),
      max_niche_size(_max_niche_size),
      population_size(_grid_width * _grid_height * _max_niche_size),
      unit_capacity((size_t) std::max(0, _grid_width * _grid_height), _max_niche_size),
      mutation_rate(_mutation_rate),
      intra_niche_crossover_rate(_intra_niche_crossover_rate),
      inter_niche_crossover_rate(_inter_niche_crossover_rate),
      generated_genomes(0),
      evaluated_genomes(0),
      num_mutations(_num_mutations),
      compress_interval(_compress_interval),
      learning_rate(_learning_rate),
      neighborhood_radius(_neighborhood_radius),
      learning_rate_decay(_learning_rate_decay),
      radius_decay(_radius_decay),
      prototype_noise(0.1),
      som_seed(7),
      som_generator(7),
      population_initialized(false),
      mating_radius(1),
      partner_rule(SOM_PARTNER_RANDOM),
      wraparound(true),
      count_mutation(0),
      count_intra_crossover(0),
      count_inter_crossover(0),
      count_no_partner(0),
      count_pool_widened(0),
      seed_genome(_seed_genome),
      global_best_genome(NULL),
      possible_node_types(_possible_node_types) {
    if (grid_width <= 0 || grid_height <= 0) {
        Log::fatal("SOM grid dimensions must be > 0 (got %dx%d)\n", grid_width, grid_height);
        exit(1);
    }
    if (max_niche_size <= 0) {
        Log::fatal("SOM niche size must be > 0 (got %d)\n", max_niche_size);
        exit(1);
    }

    double rate_sum = mutation_rate + intra_niche_crossover_rate + inter_niche_crossover_rate;
    if (rate_sum != 1.0 && rate_sum > 0.0) {
        mutation_rate /= rate_sum;
        intra_niche_crossover_rate /= rate_sum;
        inter_niche_crossover_rate /= rate_sum;
    }
    // Cumulative thresholds for generation sampling (same pattern as Island/NEAT).
    intra_niche_crossover_rate += mutation_rate;
    inter_niche_crossover_rate += intra_niche_crossover_rate;

    seed_genome->set_generation_id(generated_genomes);

    Log::info(
        "Speciation method is: SOM (%dx%d grid, niche size %d, alpha=%f, sigma=%f)\n", grid_width, grid_height,
        max_niche_size, learning_rate, neighborhood_radius
    );
}

int32_t SomSpeciationStrategy::row_of(int32_t index) const {
    return index / grid_width;
}

int32_t SomSpeciationStrategy::col_of(int32_t index) const {
    return index % grid_width;
}

double SomSpeciationStrategy::grid_distance(int32_t a, int32_t b) const {
    return lattice_euclidean(a, b, grid_width, grid_height, wraparound);
}

namespace {

// Row and column offsets between two row-major units, shortest way round on a torus.
void lattice_offsets(int32_t a, int32_t b, int32_t width, int32_t height, bool wrap, int32_t& dr, int32_t& dc) {
    dr = std::abs(a / width - b / width);
    dc = std::abs(a % width - b % width);
    if (wrap) {
        dr = std::min(dr, height - dr);
        dc = std::min(dc, width - dc);
    }
}

}  // namespace

double SomSpeciationStrategy::lattice_euclidean(int32_t a, int32_t b, int32_t width, int32_t height, bool wrap) {
    int32_t dr, dc;
    lattice_offsets(a, b, width, height, wrap, dr, dc);
    return std::sqrt((double) (dr * dr + dc * dc));
}

int32_t SomSpeciationStrategy::lattice_manhattan(int32_t a, int32_t b, int32_t width, int32_t height, bool wrap) {
    int32_t dr, dc;
    lattice_offsets(a, b, width, height, wrap, dr, dc);
    return dr + dc;
}

vector<int32_t> SomSpeciationStrategy::mating_pool_units(
    int32_t target, int32_t radius, const vector<int32_t>& unit_sizes, int32_t width, int32_t height, bool wrap,
    int32_t* used_radius
) {
    int32_t diameter = wrap ? (height / 2 + width / 2) : (height - 1 + width - 1);
    vector<int32_t> pool;
    int32_t r = std::max(1, radius);
    for (; r <= std::max(diameter, 1); r++) {
        pool.clear();
        for (int32_t u = 0; u < (int32_t) unit_sizes.size(); u++) {
            if (u == target || unit_sizes[u] <= 0) {
                continue;
            }
            if (lattice_manhattan(target, u, width, height, wrap) <= r) {
                pool.push_back(u);
            }
        }
        if (!pool.empty()) {
            break;
        }
    }
    if (used_radius != NULL) {
        *used_radius = pool.empty() ? -1 : r;
    }
    return pool;
}

void SomSpeciationStrategy::set_parent_selection(int32_t radius, SomPartnerRule rule, bool wrap) {
    if (radius < 1) {
        Log::fatal("SOM mating radius must be >= 1 (got %d)\n", radius);
        exit(1);
    }
    mating_radius = radius;
    partner_rule = rule;
    wraparound = wrap;
    Log::info(
        "SOM parent selection: mating radius %d, partner %s, lattice %s\n", mating_radius,
        partner_rule == SOM_PARTNER_BEST ? "best of a random pool unit" : "random pool member",
        wraparound ? "torus" : "bounded grid"
    );
}

vector<int32_t> SomSpeciationStrategy::unit_sizes() const {
    vector<int32_t> sizes(number_units, 0);
    for (int32_t u = 0; u < number_units; u++) {
        sizes[u] = niches[u]->size();
    }
    return sizes;
}

int32_t SomSpeciationStrategy::get_count_mutation() const {
    return count_mutation;
}

int32_t SomSpeciationStrategy::get_count_intra_crossover() const {
    return count_intra_crossover;
}

int32_t SomSpeciationStrategy::get_count_inter_crossover() const {
    return count_inter_crossover;
}

int32_t SomSpeciationStrategy::get_count_no_partner() const {
    return count_no_partner;
}

int32_t SomSpeciationStrategy::get_count_pool_widened() const {
    return count_pool_widened;
}

void SomSpeciationStrategy::initialize_population(function<void(int32_t, RNN_Genome*)>& /*mutate*/) {
    units.assign((size_t) number_units, SomUnit());
    niches.clear();
    niches.reserve((size_t) number_units);
    for (int32_t i = 0; i < number_units; i++) {
        niches.push_back(new Island(i, unit_capacity[i]));
    }

    // Seed the catalog so unit vectors start at a consistent size.
    vector_space.expand_from_genome(seed_genome, units);

    // G6: start every prototype at the seed's encoding plus small noise from the SOM-only
    // stream. All-zero prototypes tie, and find_bmu then sends every early insert to unit 0.
    vector<double> seed_node, seed_edge;
    vector_space.encode_genome(seed_genome, seed_node, seed_edge);
    som_generator.seed(som_seed);
    uniform_real_distribution<double> noise(-prototype_noise, prototype_noise);
    for (SomUnit& unit : units) {
        for (size_t w = 0; w < unit.node_vector.size(); w++) {
            unit.node_vector[w] = seed_node[w] + (prototype_noise > 0.0 ? noise(som_generator) : 0.0);
        }
        for (size_t w = 0; w < unit.edge_vector.size(); w++) {
            unit.edge_vector[w] = seed_edge[w] + (prototype_noise > 0.0 ? noise(som_generator) : 0.0);
        }
    }
    population_initialized = true;

    Log::info(
        "SOM population initialized: %d niches, node_vector_size=%zu edge_vector_size=%zu, prototypes = seed "
        "+ U(-%f, %f), som_seed=%u\n",
        number_units, vector_space.get_node_vector_size(), vector_space.get_edge_vector_size(), prototype_noise,
        prototype_noise, som_seed
    );
}

void SomSpeciationStrategy::set_node_block_weight(double mu) {
    vector_space.set_node_block_weight(mu);
    Log::info("SOM node-block weight mu=%f\n", mu);
}

void SomSpeciationStrategy::set_population_size(int32_t n) {
    if (population_initialized) {
        Log::warning("SOM population size set after the population was initialised; ignored\n");
        return;
    }
    if (n < number_units) {
        Log::fatal("SOM population size N = %d is smaller than the number of units K = %d\n", n, number_units);
        exit(1);
    }
    population_size = n;
    int32_t base = n / number_units;
    int32_t extra = n % number_units;
    for (int32_t u = 0; u < number_units; u++) {
        unit_capacity[u] = base + (u < extra ? 1 : 0);
    }
    max_niche_size = base + (extra > 0 ? 1 : 0);
    if (extra > 0) {
        Log::warning(
            "SOM: K = %d does not divide N = %d; %d units hold %d genomes, %d hold %d\n", number_units, n, extra,
            base + 1, number_units - extra, base
        );
    }
    Log::info("SOM population size N = %d over K = %d units (capacity %d per unit)\n", n, number_units, base);
}

int32_t SomSpeciationStrategy::get_population_size() const {
    return population_size;
}

int32_t SomSpeciationStrategy::get_unit_capacity(int32_t unit) const {
    return unit_capacity[unit];
}

void SomSpeciationStrategy::set_prototype_initialization(double noise, uint32_t seed) {
    if (population_initialized) {
        Log::warning("SOM prototype initialisation set after the population was initialised; ignored\n");
        return;
    }
    if (noise < 0.0) {
        Log::fatal("SOM prototype noise must be >= 0 (got %f)\n", noise);
        exit(1);
    }
    prototype_noise = noise;
    som_seed = seed;
}

const vector<SomUnit>& SomSpeciationStrategy::get_units() const {
    return units;
}

int32_t SomSpeciationStrategy::get_unit_size(int32_t unit) const {
    return niches[unit]->size();
}

int32_t SomSpeciationStrategy::get_number_units() const {
    return number_units;
}

int32_t SomSpeciationStrategy::get_generated_genomes() const {
    return generated_genomes;
}

int32_t SomSpeciationStrategy::get_evaluated_genomes() const {
    return evaluated_genomes;
}

RNN_Genome* SomSpeciationStrategy::get_best_genome() {
    return global_best_genome;
}

RNN_Genome* SomSpeciationStrategy::get_global_best_genome() {
    return global_best_genome;
}

RNN_Genome* SomSpeciationStrategy::get_seed_genome() {
    return seed_genome;
}

RNN_Genome* SomSpeciationStrategy::get_worst_genome() {
    RNN_Genome* worst = NULL;
    double worst_fitness = -EXAMM_MAX_DOUBLE;
    for (Island* niche : niches) {
        if (niche->size() == 0) {
            continue;
        }
        RNN_Genome* candidate = niche->get_worst_genome();
        if (candidate != NULL && candidate->get_fitness() > worst_fitness) {
            worst_fitness = candidate->get_fitness();
            worst = candidate;
        }
    }
    return worst;
}

double SomSpeciationStrategy::get_best_fitness() {
    if (global_best_genome == NULL) {
        return EXAMM_MAX_DOUBLE;
    }
    return global_best_genome->get_fitness();
}

double SomSpeciationStrategy::get_worst_fitness() {
    RNN_Genome* worst = get_worst_genome();
    if (worst == NULL) {
        return EXAMM_MAX_DOUBLE;
    }
    return worst->get_fitness();
}

int32_t SomSpeciationStrategy::find_bmu(const vector<double>& node_vector, const vector<double>& edge_vector) const {
    int32_t bmu = 0;
    double best = vector_space.distance(units[0], node_vector, edge_vector);
    for (int32_t i = 1; i < number_units; i++) {
        double d = vector_space.distance(units[i], node_vector, edge_vector);
        if (d < best) {
            best = d;
            bmu = i;
        }
    }
    return bmu;
}

void SomSpeciationStrategy::update_neighborhood(
    int32_t bmu, const vector<double>& node_vector, const vector<double>& edge_vector
) {
    double alpha = learning_rate;
    if (learning_rate_decay > 0.0) {
        alpha = learning_rate * std::exp(-(double) evaluated_genomes * learning_rate_decay);
    }
    double sigma = neighborhood_radius;
    if (radius_decay > 0.0) {
        sigma = neighborhood_radius * std::exp(-(double) evaluated_genomes * radius_decay);
    }
    if (sigma < 1e-8) {
        sigma = 1e-8;
    }

    for (int32_t i = 0; i < number_units; i++) {
        double d = grid_distance(bmu, i);
        double h = std::exp(-(d * d) / (2.0 * sigma * sigma));
        double scale = alpha * h;
        if (scale < 1e-12) {
            continue;
        }

        SomUnit& unit = units[i];
        for (size_t w = 0; w < unit.node_vector.size() && w < node_vector.size(); w++) {
            unit.node_vector[w] += scale * (node_vector[w] - unit.node_vector[w]);
        }
        for (size_t w = 0; w < unit.edge_vector.size() && w < edge_vector.size(); w++) {
            unit.edge_vector[w] += scale * (edge_vector[w] - unit.edge_vector[w]);
        }
    }
}

vector<RNN_Genome*> SomSpeciationStrategy::collect_living_genomes() const {
    vector<RNN_Genome*> living;
    for (Island* niche : niches) {
        vector<RNN_Genome*> genomes = niche->get_genomes();
        living.insert(living.end(), genomes.begin(), genomes.end());
    }
    return living;
}

void SomSpeciationStrategy::maybe_compress() {
    if (compress_interval <= 0) {
        return;
    }
    if (evaluated_genomes == 0 || (evaluated_genomes % compress_interval) != 0) {
        return;
    }
    vector<RNN_Genome*> living = collect_living_genomes();
    if (living.empty()) {
        return;
    }
    bool removed = vector_space.compress(living, units);
    if (removed) {
        Log::info(
            "SOM catalog compressed at evaluated=%d (node_size=%zu edge_size=%zu)\n", evaluated_genomes,
            vector_space.get_node_vector_size(), vector_space.get_edge_vector_size()
        );
    }
}

int32_t SomSpeciationStrategy::insert_genome(RNN_Genome* genome) {
    bool new_global_best = false;
    if (global_best_genome == NULL) {
        global_best_genome = genome->copy();
        new_global_best = true;
    } else if (global_best_genome->get_fitness() > genome->get_fitness()) {
        delete global_best_genome;
        global_best_genome = genome->copy();
        new_global_best = true;
    }

    evaluated_genomes++;

    bool grew = vector_space.expand_from_genome(genome, units);
    if (grew) {
        Log::info(
            "SOM catalog grew on insert (node_size=%zu edge_size=%zu)\n", vector_space.get_node_vector_size(),
            vector_space.get_edge_vector_size()
        );
    }

    vector<double> node_vector, edge_vector;
    vector_space.encode_genome(genome, node_vector, edge_vector);

    int32_t bmu = find_bmu(node_vector, edge_vector);
    // Log both blocks separately so the node-block weight mu can be chosen from runs.
    double bmu_node_distance = vector_space.node_block_distance(units[bmu].node_vector, node_vector);
    double bmu_edge_distance = SomVectorSpace::euclidean(units[bmu].edge_vector, edge_vector);
    double bmu_distance = vector_space.get_node_block_weight() * bmu_node_distance + bmu_edge_distance;
    Log::info(
        "SOM insert: BMU=%d (row=%d col=%d) distance=%f (node=%f edge=%f mu=%f) fitness=%f\n", bmu, row_of(bmu),
        col_of(bmu), bmu_distance, bmu_node_distance, bmu_edge_distance, vector_space.get_node_block_weight(),
        genome->get_fitness()
    );

    update_neighborhood(bmu, node_vector, edge_vector);

    genome->set_group_id(bmu);
    int32_t insert_position = niches[bmu]->insert_genome(genome);
    Log::info("SOM niche %d: insert position %d\n", bmu, insert_position);

    maybe_compress();

    if (insert_position == 0) {
        return new_global_best ? 0 : 1;
    }
    return insert_position;
}

RNN_Genome* SomSpeciationStrategy::copy_partner(
    int32_t target_unit, uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator
) {
    // G2: the partner comes from the lattice neighbourhood, widened until a unit is occupied.
    int32_t used_radius = -1;
    vector<int32_t> pool =
        mating_pool_units(target_unit, mating_radius, unit_sizes(), grid_width, grid_height, wraparound, &used_radius);
    if (pool.empty()) {
        return NULL;
    }
    if (used_radius > mating_radius) {
        count_pool_widened++;
    }

    if (partner_rule == SOM_PARTNER_BEST) {
        // Island rule (ablation): best genome of a random unit in the pool.
        int32_t unit = pool[std::min((int32_t) (rng_0_1(generator) * pool.size()), (int32_t) pool.size() - 1)];
        return niches[unit]->get_best_genome()->copy();
    }

    // G3: a random genome of the pool, every genome equally likely.
    int32_t total = 0;
    for (int32_t unit : pool) {
        total += niches[unit]->size();
    }
    int32_t pick = std::min((int32_t) (rng_0_1(generator) * total), total - 1);
    for (int32_t unit : pool) {
        int32_t size = niches[unit]->size();
        if (pick < size) {
            return niches[unit]->get_genomes()[pick]->copy();
        }
        pick -= size;
    }
    return NULL;  // not reached
}

int32_t SomSpeciationStrategy::fill_size() const {
    // Total capacity N (G9): K * niche size, or the N given to set_population_size().
    return population_size;
}

int32_t SomSpeciationStrategy::number_living_genomes() const {
    int32_t n = 0;
    for (Island* niche : niches) {
        n += niche->size();
    }
    return n;
}

bool SomSpeciationStrategy::is_filling() const {
    return generated_genomes < fill_size() || number_living_genomes() == 0;
}

int32_t SomSpeciationStrategy::next_occupied_unit() {
    // G4: round robin that skips empty units. An empty unit is a region of descriptor
    // space no evaluated genome maps to; giving it turns would inject seed genomes for
    // the whole run.
    for (int32_t step = 0; step < number_units; step++) {
        int32_t unit = generation_unit;
        generation_unit = (generation_unit + 1) % number_units;
        if (niches[unit]->size() > 0) {
            return unit;
        }
    }
    return -1;
}

RNN_Genome* SomSpeciationStrategy::generate_for_filling(
    uniform_real_distribution<double>& /*rng_0_1*/, minstd_rand0& /*generator*/,
    function<void(int32_t, RNN_Genome*)>& mutate
) {
    // Fill phase (as in the toy): the first child is the seed with random weights, every
    // later one a mutation of it. Nothing is inserted before it is evaluated (G5).
    RNN_Genome* new_genome = NULL;
    if (generated_genomes == 0) {
        Log::info("SOM fill: seed genome with random weights\n");
        new_genome = seed_genome->copy();
        new_genome->initialize_randomly();
    } else {
        Log::debug("SOM fill: mutating the seed genome (%d of %d)\n", generated_genomes + 1, fill_size());
        while (new_genome == NULL) {
            new_genome = seed_genome->copy();
            new_genome->initialize_randomly();
            mutate(num_mutations, new_genome);
            if (new_genome->outputs_unreachable()) {
                delete new_genome;
                new_genome = NULL;
            }
        }
    }

    new_genome->best_validation_mse = EXAMM_MAX_DOUBLE;
    new_genome->best_validation_mae = EXAMM_MAX_DOUBLE;
    return new_genome;
}

RNN_Genome* SomSpeciationStrategy::generate_for_unit(
    int32_t target_unit, uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator,
    function<void(int32_t, RNN_Genome*)>& mutate, function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    // The target unit is occupied (next_occupied_unit). Units no longer need to be full to
    // breed (G3c): intra crossover needs two genomes in the unit, inter crossover one plus a
    // partner in the mating pool.
    enum { OP_MUTATION, OP_INTRA, OP_INTER } op;
    Island* niche = niches[target_unit];
    RNN_Genome* genome = NULL;
    bool no_partner = false;
    double r = rng_0_1(generator);

    RNN_Genome* partner = NULL;
    if (r < mutation_rate) {
        op = OP_MUTATION;
    } else if (r < intra_niche_crossover_rate && niche->size() >= 2) {
        op = OP_INTRA;
    } else {
        // Inter crossover, or intra drawn with only one genome at home (as in the toy).
        partner = copy_partner(target_unit, rng_0_1, generator);
        if (partner != NULL) {
            op = OP_INTER;
        } else {
            op = OP_MUTATION;
            no_partner = true;
        }
    }

    if (op == OP_MUTATION) {
        Log::debug("SOM niche %d: mutation%s\n", target_unit, no_partner ? " (no crossover partner)" : "");
        niche->copy_random_genome(rng_0_1, generator, &genome);
        mutate(num_mutations, genome);
    } else if (op == OP_INTRA) {
        Log::debug("SOM niche %d: intra-niche crossover\n", target_unit);
        RNN_Genome *parent1 = NULL, *parent2 = NULL;
        niche->copy_two_random_genomes(rng_0_1, generator, &parent1, &parent2);
        genome = crossover(parent1, parent2);
        delete parent1;
        delete parent2;
    } else {
        Log::debug("SOM niche %d: inter-niche crossover with unit %d\n", target_unit, partner->get_group_id());
        RNN_Genome* parent1 = NULL;
        niche->copy_random_genome(rng_0_1, generator, &parent1);
        RNN_Genome* parent2 = partner;
        // EXAMM's crossover expects the fitter parent first (lower fitness is better).
        if (parent1->get_fitness() > parent2->get_fitness()) {
            RNN_Genome* tmp = parent1;
            parent1 = parent2;
            parent2 = tmp;
        }
        genome = crossover(parent1, parent2);
        delete parent1;
        delete parent2;
    }

    if (genome != NULL && genome->outputs_unreachable()) {
        delete genome;
        genome = NULL;
    }

    // Count only children actually returned, so the log shows realised operator rates.
    if (genome != NULL) {
        if (op == OP_MUTATION) {
            count_mutation++;
            if (no_partner) {
                count_no_partner++;
            }
        } else if (op == OP_INTRA) {
            count_intra_crossover++;
        } else {
            count_inter_crossover++;
        }
    }
    return genome;
}

RNN_Genome* SomSpeciationStrategy::generate_genome(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator,
    function<void(int32_t, RNN_Genome*)>& mutate, function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    RNN_Genome* new_genome = NULL;
    int32_t target_unit = is_filling() ? -1 : next_occupied_unit();

    if (target_unit < 0) {
        new_genome = generate_for_filling(rng_0_1, generator, mutate);
    } else {
        new_genome = generate_for_unit(target_unit, rng_0_1, generator, mutate, crossover);
    }

    if (new_genome == NULL) {
        Log::info("SOM niche %d: regenerate after null genome\n", target_unit);
        return generate_genome(rng_0_1, generator, mutate, crossover);
    }

    generated_genomes++;
    new_genome->set_generation_id(generated_genomes);
    if (target_unit >= 0) {
        niches[target_unit]->set_latest_generation_id(generated_genomes);
    }
    // The unit it was bred for (-1 while filling); insert_genome moves it to its BMU.
    new_genome->set_group_id(target_unit);

    // G5: no copy is inserted before evaluation. insert_genome sees only evaluated genomes,
    // so the map never learns from untrained weights and evaluated_genomes (the max_genomes
    // budget) counts real evaluations only.
    return new_genome;
}

void SomSpeciationStrategy::print(string indent) const {
    Log::trace("%sSOM niches:\n", indent.c_str());
    for (int32_t i = 0; i < number_units; i++) {
        Log::trace("%sUnit %d (r=%d c=%d):\n", indent.c_str(), i, row_of(i), col_of(i));
        niches[i]->print(indent + "\t");
    }
}

string SomSpeciationStrategy::get_strategy_information_headers() const {
    string header;
    for (int32_t i = 0; i < number_units; i++) {
        header.append(",Unit_");
        header.append(to_string(i));
        header.append("_best_fitness");
        header.append(",Unit_");
        header.append(to_string(i));
        header.append("_worst_fitness");
        header.append(",Unit_");
        header.append(to_string(i));
        header.append("_size");
    }
    header.append(",Mutations,Intra_Crossovers,Inter_Crossovers,No_Partner_Mutations,Pool_Widenings");
    return header;
}

string SomSpeciationStrategy::get_strategy_information_values() const {
    string value;
    for (int32_t i = 0; i < number_units; i++) {
        value.append(",");
        value.append(to_string(niches[i]->get_best_fitness()));
        value.append(",");
        value.append(to_string(niches[i]->get_worst_fitness()));
        value.append(",");
        value.append(to_string(niches[i]->size()));
    }
    // Cumulative counts of the operators actually used (G3c).
    value.append("," + to_string(count_mutation) + "," + to_string(count_intra_crossover) + "," +
                 to_string(count_inter_crossover) + "," + to_string(count_no_partner) + "," +
                 to_string(count_pool_widened));
    return value;
}

string SomSpeciationStrategy::get_size_information_headers() {
    string header;
    for (int32_t i = 0; i < number_units; i++) {
        for (const string& key : size_metric_keys) {
            header.append("Unit_" + to_string(i) + "_" + key + ",");
        }
        for (const string& node_type : possible_node_types) {
            header.append("Unit_" + to_string(i) + "_NodeType_" + node_type + "_Total,");
            header.append("Unit_" + to_string(i) + "_NodeType_" + node_type + "_Enabled,");
        }
        for (const string& key : size_metric_keys) {
            header.append("Unit_" + to_string(i) + "_Best_Genome_" + key + ",");
        }
        for (const string& node_type : possible_node_types) {
            header.append("Unit_" + to_string(i) + "_Best_Genome_NodeType_" + node_type + "_Total,");
            header.append("Unit_" + to_string(i) + "_Best_Genome_NodeType_" + node_type + "_Enabled,");
        }
    }
    for (const string& key : size_metric_keys) {
        header.append("Global_Best_Genome_" + key + ",");
    }
    for (const string& node_type : possible_node_types) {
        header.append("Global_Best_Genome_NodeType_" + node_type + "_Total,");
        header.append("Global_Best_Genome_NodeType_" + node_type + "_Enabled,");
    }
    return header;
}

string SomSpeciationStrategy::get_size_information_values() {
    ostringstream out;
    for (int32_t i = 0; i < number_units; i++) {
        vector<RNN_Genome*> genomes = niches[i]->get_genomes();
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

        RNN_Genome* best = niches[i]->get_best_genome();
        append_genome_metric_values(out, best, best == NULL ? 0 : 1);
        append_node_type_values(out, best, possible_node_types);
    }

    append_genome_metric_values(out, global_best_genome, global_best_genome == NULL ? 0 : 1);
    append_node_type_values(out, global_best_genome, possible_node_types);
    return out.str();
}

string SomSpeciationStrategy::get_best_genome_size_information_headers() {
    string header;
    for (int32_t i = 0; i < number_units; i++) {
        for (const string& key : size_metric_keys) {
            header.append("Unit_" + to_string(i) + "_Best_Genome_" + key + ",");
        }
        for (const string& node_type : possible_node_types) {
            header.append("Unit_" + to_string(i) + "_Best_Genome_NodeType_" + node_type + "_Total,");
            header.append("Unit_" + to_string(i) + "_Best_Genome_NodeType_" + node_type + "_Enabled,");
        }
    }
    return header;
}

string SomSpeciationStrategy::get_best_genome_size_information_values() {
    ostringstream out;
    for (int32_t i = 0; i < number_units; i++) {
        RNN_Genome* best = niches[i]->get_best_genome();
        append_genome_metric_values(out, best, best == NULL ? 0 : 1);
        append_node_type_values(out, best, possible_node_types);
    }
    return out.str();
}

string SomSpeciationStrategy::get_global_best_genome_size_information_headers() {
    string header;
    for (const string& key : size_metric_keys) {
        header.append("Global_Best_Genome_" + key + ",");
    }
    for (const string& node_type : possible_node_types) {
        header.append("Global_Best_Genome_NodeType_" + node_type + "_Total,");
        header.append("Global_Best_Genome_NodeType_" + node_type + "_Enabled,");
    }
    return header;
}

string SomSpeciationStrategy::get_global_best_genome_size_information_values() {
    ostringstream out;
    append_genome_metric_values(out, global_best_genome, global_best_genome == NULL ? 0 : 1);
    append_node_type_values(out, global_best_genome, possible_node_types);
    return out.str();
}

string SomSpeciationStrategy::generate_genome_size_headers() {
    string header = "Generated_Genomes,";
    for (const string& key : size_metric_keys) {
        header.append("Generated_Genome_" + key + ",");
    }
    for (const string& node_type : possible_node_types) {
        header.append("Generated_Genome_NodeType_" + node_type + "_Total,");
        header.append("Generated_Genome_NodeType_" + node_type + "_Enabled,");
    }
    return header;
}

string SomSpeciationStrategy::generate_genome_size_values(RNN_Genome* new_genome, int32_t generated) {
    ostringstream out;
    out << generated << ",";
    append_genome_metric_values(out, new_genome, 1);
    append_node_type_values(out, new_genome, possible_node_types);
    return out.str();
}

void SomSpeciationStrategy::save_entire_population(string output_path) {
    for (int32_t i = 0; i < number_units; i++) {
        niches[i]->save_population(output_path);
    }
}
