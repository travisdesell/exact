#include "map_elites_speciation_strategy.hxx"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
using std::ostringstream;
using std::to_string;

#include "common/files.hxx"
#include "common/log.hxx"
#include "genome_metrics.hxx"

namespace {

typedef std::chrono::steady_clock me_clock;

double seconds_since(me_clock::time_point start) {
    return std::chrono::duration<double>(me_clock::now() - start).count();
}

struct DescriptorInfo {
    MapElitesDescriptor descriptor;
    const char* name;
    double default_min;
    double default_max;
};

// Defaults cover EXAMM's usual range (max recurrent depth 10); widen them per dataset with
// --me_min / --me_max if the Clamped column in the genome log is often 1.
const DescriptorInfo descriptor_table[] = {
    {ME_HIDDEN_NODES, "hidden_nodes", 0.0, 50.0},
    {ME_ENABLED_NODES, "enabled_nodes", 0.0, 100.0},
    {ME_EDGES, "edges", 0.0, 200.0},
    {ME_RECURRENT_EDGES, "recurrent_edges", 0.0, 100.0},
    {ME_WEIGHTS, "weights", 0.0, 1000.0},
    {ME_RECURRENT_DEPTH, "recurrent_depth", 0.0, 10.0},
    {ME_RECURRENT_SHARE, "recurrent_share", 0.0, 1.0},
    {ME_EVAL_MS, "eval_ms", 0.0, 60000.0},
};

const DescriptorInfo* find_descriptor(MapElitesDescriptor descriptor) {
    for (const DescriptorInfo& info : descriptor_table) {
        if (info.descriptor == descriptor) {
            return &info;
        }
    }
    return NULL;
}

}  // namespace

MapElitesSpeciationStrategy::MapElitesSpeciationStrategy(
    const vector<MapElitesDimension>& _dimensions, int32_t _cell_size, int32_t _initial_population,
    double _mutation_rate, int32_t _num_mutations, RNN_Genome* _seed_genome, const vector<string>& _possible_node_types
)
    : dimensions(_dimensions),
      number_cells(1),
      cell_size(_cell_size),
      initial_population(_initial_population),
      mutation_rate(_mutation_rate),
      num_mutations(_num_mutations),
      generated_genomes(0),
      evaluated_genomes(0),
      seed_genome(_seed_genome),
      global_best_genome(NULL),
      possible_node_types(_possible_node_types),
      count_seed(0),
      count_fill(0),
      count_mutation(0),
      count_crossover(0),
      count_no_partner(0),
      count_new_cells(0),
      count_improvements(0),
      count_rejected(0),
      count_clamped(0),
      genome_log(NULL),
      archive_path(""),
      start_time(me_clock::now()),
      archive_seconds(0.0) {
    if (dimensions.empty()) {
        Log::fatal("MAP-Elites needs at least one descriptor\n");
        exit(1);
    }
    for (const MapElitesDimension& d : dimensions) {
        if (d.bins <= 0 || !(d.max_value > d.min_value)) {
            Log::fatal(
                "MAP-Elites descriptor %s needs bins > 0 and max > min (got %d bins, [%f, %f])\n",
                descriptor_name(d.descriptor), d.bins, d.min_value, d.max_value
            );
            exit(1);
        }
        if (number_cells > 10000000 / d.bins) {
            Log::fatal("MAP-Elites grid has more than 10^7 cells; use fewer bins\n");
            exit(1);
        }
        number_cells *= d.bins;
    }
    if (cell_size <= 0) {
        Log::fatal("MAP-Elites cell size must be > 0 (got %d)\n", cell_size);
        exit(1);
    }
    if (mutation_rate < 0.0 || mutation_rate > 1.0) {
        Log::fatal("MAP-Elites mutation rate must be in [0, 1] (got %f)\n", mutation_rate);
        exit(1);
    }

    seed_genome->set_generation_id(generated_genomes);

    string grid;
    for (const MapElitesDimension& d : dimensions) {
        grid += (grid.empty() ? "" : " x ") + string(descriptor_name(d.descriptor)) + "[" + to_string(d.min_value) +
                ", " + to_string(d.max_value) + "]/" + to_string(d.bins);
    }
    Log::info(
        "Speciation method is: MAP-Elites (%s = %d cells, cell size %d, initial population %d, mutation rate %f)\n",
        grid.c_str(), number_cells, cell_size, initial_population, mutation_rate
    );
}

MapElitesSpeciationStrategy::~MapElitesSpeciationStrategy() {
    if (genome_log != NULL) {
        genome_log->close();
        delete genome_log;
    }
    for (Island* cell : cells) {
        delete cell;
    }
    if (global_best_genome != NULL) {
        delete global_best_genome;
    }
}

// ---------------------------------------------------------------- descriptors and cells

bool MapElitesSpeciationStrategy::parse_descriptor(const string& name, MapElitesDescriptor& descriptor) {
    for (const DescriptorInfo& info : descriptor_table) {
        if (name == info.name) {
            descriptor = info.descriptor;
            return true;
        }
    }
    return false;
}

const char* MapElitesSpeciationStrategy::descriptor_name(MapElitesDescriptor descriptor) {
    const DescriptorInfo* info = find_descriptor(descriptor);
    return info == NULL ? "unknown" : info->name;
}

void MapElitesSpeciationStrategy::default_bounds(MapElitesDescriptor descriptor, double& min_value, double& max_value) {
    const DescriptorInfo* info = find_descriptor(descriptor);
    min_value = info == NULL ? 0.0 : info->default_min;
    max_value = info == NULL ? 1.0 : info->default_max;
}

double MapElitesSpeciationStrategy::descriptor_value(RNN_Genome* genome, MapElitesDescriptor descriptor) {
    switch (descriptor) {
        case ME_HIDDEN_NODES:
            return genome->get_enabled_node_count_hidden_layer();
        case ME_ENABLED_NODES:
            return genome->get_enabled_node_count();
        case ME_EDGES:
            return genome->get_enabled_edge_count();
        case ME_RECURRENT_EDGES:
            return genome->get_enabled_recurrent_edge_count();
        case ME_WEIGHTS:
            return genome->get_enabled_number_weights();
        case ME_RECURRENT_DEPTH:
            return genome->get_avg_recurrent_depth();
        case ME_RECURRENT_SHARE: {
            double recurrent = genome->get_enabled_recurrent_edge_count();
            double all = recurrent + genome->get_enabled_edge_count();
            return all > 0.0 ? recurrent / all : 0.0;
        }
        case ME_EVAL_MS:
            return (double) genome->get_bp_time_milliseconds();
    }
    return 0.0;
}

int32_t MapElitesSpeciationStrategy::bin_of(double value, double min_value, double max_value, int32_t bins, bool* clamped) {
    double scaled = (value - min_value) / (max_value - min_value) * bins;
    int32_t bin = std::isfinite(scaled) ? (int32_t) std::floor(scaled) : (scaled > 0 ? bins : -1);
    bool outside = value < min_value || value > max_value || !std::isfinite(value);
    if (clamped != NULL) {
        *clamped = outside;
    }
    // max itself belongs to the last bin.
    return std::min(std::max(bin, 0), bins - 1);
}

vector<double> MapElitesSpeciationStrategy::describe(RNN_Genome* genome) const {
    vector<double> values;
    values.reserve(dimensions.size());
    for (const MapElitesDimension& d : dimensions) {
        values.push_back(descriptor_value(genome, d.descriptor));
    }
    return values;
}

int32_t MapElitesSpeciationStrategy::cell_of(const vector<double>& values, bool* clamped) const {
    int32_t cell = 0;
    bool any_clamped = false;
    for (size_t i = 0; i < dimensions.size(); i++) {
        const MapElitesDimension& d = dimensions[i];
        bool outside = false;
        cell = cell * d.bins + bin_of(values[i], d.min_value, d.max_value, d.bins, &outside);
        any_clamped = any_clamped || outside;
    }
    if (clamped != NULL) {
        *clamped = any_clamped;
    }
    return cell;
}

vector<int32_t> MapElitesSpeciationStrategy::cell_coordinates(int32_t cell) const {
    vector<int32_t> coordinates(dimensions.size(), 0);
    for (int32_t i = (int32_t) dimensions.size() - 1; i >= 0; i--) {
        coordinates[i] = cell % dimensions[i].bins;
        cell /= dimensions[i].bins;
    }
    return coordinates;
}

// ---------------------------------------------------------------- population

void MapElitesSpeciationStrategy::initialize_population(function<void(int32_t, RNN_Genome*)>& /*mutate*/) {
    for (Island* cell : cells) {
        delete cell;
    }
    cells.clear();
    occupied.clear();
    cells.reserve((size_t) number_cells);
    for (int32_t i = 0; i < number_cells; i++) {
        cells.push_back(new Island(i, cell_size));
    }
    start_time = me_clock::now();
    Log::info("MAP-Elites archive initialized: %d empty cells\n", number_cells);
}

int32_t MapElitesSpeciationStrategy::random_occupied_cell(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, int32_t exclude
) {
    int32_t available = (int32_t) occupied.size() - (exclude >= 0 ? 1 : 0);
    if (available <= 0) {
        return -1;
    }
    int32_t pick = std::min((int32_t) (rng_0_1(generator) * available), available - 1);
    for (int32_t cell : occupied) {
        if (cell == exclude) {
            continue;
        }
        if (pick == 0) {
            return cell;
        }
        pick--;
    }
    return -1;  // not reached
}

RNN_Genome* MapElitesSpeciationStrategy::generate_child(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, function<void(int32_t, RNN_Genome*)>& mutate,
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover, MapElitesGenerationRecord& record
) {
    record = {ME_OP_UNKNOWN, -1, -1};

    if (occupied.empty()) {
        // No evaluated genome yet: EXAMM's rule for an empty island.
        Log::info("MAP-Elites: archive empty, seed genome with random weights\n");
        RNN_Genome* genome = seed_genome->copy();
        genome->initialize_randomly();
        record.op = ME_OP_SEED;
        return genome;
    }

    me_clock::time_point started = me_clock::now();
    bool filling = generated_genomes < initial_population;
    bool want_crossover = !filling && rng_0_1(generator) >= mutation_rate;
    int32_t cell = random_occupied_cell(rng_0_1, generator, -1);
    int32_t partner_cell = -1;
    if (want_crossover) {
        partner_cell = random_occupied_cell(rng_0_1, generator, cell);
        if (partner_cell < 0 && cells[cell]->size() >= 2) {
            partner_cell = cell;  // one occupied cell holding two or more genomes
        }
    }
    archive_seconds += seconds_since(started);

    record.parent_cell = cell;
    RNN_Genome* genome = NULL;
    if (want_crossover && partner_cell >= 0) {
        RNN_Genome *parent1 = NULL, *parent2 = NULL;
        if (partner_cell == cell) {
            cells[cell]->copy_two_random_genomes(rng_0_1, generator, &parent1, &parent2);
        } else {
            cells[cell]->copy_random_genome(rng_0_1, generator, &parent1);
            cells[partner_cell]->copy_random_genome(rng_0_1, generator, &parent2);
        }
        // EXAMM's crossover expects the fitter parent first (lower fitness is better).
        if (parent1->get_fitness() > parent2->get_fitness()) {
            std::swap(parent1, parent2);
        }
        Log::debug("MAP-Elites: crossover of cells %d and %d\n", cell, partner_cell);
        genome = crossover(parent1, parent2);
        delete parent1;
        delete parent2;
        record.op = ME_OP_CROSSOVER;
        record.partner_cell = partner_cell;
    } else {
        Log::debug("MAP-Elites: mutating an elite of cell %d\n", cell);
        cells[cell]->copy_random_genome(rng_0_1, generator, &genome);
        mutate(num_mutations, genome);
        record.op = filling ? ME_OP_FILL : (want_crossover ? ME_OP_NO_PARTNER : ME_OP_MUTATION);
    }
    return genome;
}

RNN_Genome* MapElitesSpeciationStrategy::generate_genome(
    uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, function<void(int32_t, RNN_Genome*)>& mutate,
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
) {
    MapElitesGenerationRecord record;
    RNN_Genome* genome = NULL;
    while (genome == NULL) {
        genome = generate_child(rng_0_1, generator, mutate, crossover, record);
        if (genome != NULL && genome->outputs_unreachable()) {
            // no path from at least one input to the outputs
            delete genome;
            genome = NULL;
        }
    }

    // Count only children actually returned, so the log shows realised operator rates.
    switch (record.op) {
        case ME_OP_SEED:
            count_seed++;
            break;
        case ME_OP_FILL:
            count_fill++;
            break;
        case ME_OP_MUTATION:
            count_mutation++;
            break;
        case ME_OP_CROSSOVER:
            count_crossover++;
            break;
        case ME_OP_NO_PARTNER:
            count_no_partner++;
            count_mutation++;
            break;
        default:
            break;
    }

    // Reset the copied statistics, as the island strategy does.
    genome->best_validation_mse = EXAMM_MAX_DOUBLE;
    genome->best_validation_mae = EXAMM_MAX_DOUBLE;

    generated_genomes++;
    genome->set_generation_id(generated_genomes);
    // The parent's cell (-1 for seed copies); insert_genome moves it to the cell it maps to.
    genome->set_group_id(record.parent_cell);
    pending[generated_genomes] = record;
    return genome;
}

int32_t MapElitesSpeciationStrategy::insert_genome(RNN_Genome* genome) {
    bool new_global_best = false;
    if (global_best_genome == NULL || global_best_genome->get_fitness() > genome->get_fitness()) {
        if (global_best_genome != NULL) {
            delete global_best_genome;
        }
        global_best_genome = genome->copy();
        new_global_best = true;
    }
    evaluated_genomes++;

    MapElitesGenerationRecord record = {ME_OP_UNKNOWN, genome->get_group_id(), -1};
    auto found = pending.find(genome->get_generation_id());
    if (found != pending.end()) {
        record = found->second;
        pending.erase(found);
    }

    me_clock::time_point started = me_clock::now();
    vector<double> values = describe(genome);
    bool clamped = false;
    int32_t cell = cell_of(values, &clamped);
    double insert_seconds = seconds_since(started);
    if (clamped) {
        count_clamped++;
    }

    Island* target = cells[cell];
    bool was_empty = target->size() == 0;
    double previous_best = target->get_best_fitness();

    genome->set_group_id(cell);
    int32_t insert_position = target->insert_genome(genome);

    const char* reason = "rejected";
    if (insert_position < 0) {
        count_rejected++;
    } else if (was_empty) {
        reason = "new_cell";
        count_new_cells++;
        occupied.push_back(cell);
    } else if (insert_position == 0) {
        reason = "improved";
        count_improvements++;
    } else {
        reason = "kept";
    }

    if (genome_log != NULL) {
        string parents;
        for (size_t i = 0; i < genome->parent_ids.size(); i++) {
            parents += (i > 0 ? ";" : "") + to_string(genome->parent_ids[i]);
        }
        string generated_by;
        for (const auto& entry : *genome->get_generated_by_map()) {
            generated_by += (generated_by.empty() ? "" : ";") + entry.first;
        }
        string coordinates;
        for (int32_t c : cell_coordinates(cell)) {
            coordinates += (coordinates.empty() ? "" : ";") + to_string(c);
        }
        ostringstream row;
        row << evaluated_genomes << "," << genome->get_generation_id() << "," << parents << ","
            << operator_name(record.op) << "," << generated_by << "," << record.parent_cell << ","
            << record.partner_cell << "," << cell << "," << coordinates << ",";
        for (double v : values) {
            row << v << ",";
        }
        row << (clamped ? 1 : 0) << "," << genome->get_bp_time_milliseconds() << "," << genome->get_bp_iterations()
            << "," << genome->get_fitness() << "," << (was_empty ? -1.0 : previous_best) << "," << insert_position
            << "," << (insert_position >= 0 ? 1 : 0) << "," << reason << "," << (new_global_best ? 1 : 0) << ","
            << occupied.size() << "," << (long) (1000.0 * seconds_since(start_time)) << ","
            << (long) (1e6 * insert_seconds);
        (*genome_log) << row.str() << "\n";
        genome_log->flush();
    }
    archive_seconds += insert_seconds;

    if (insert_position >= 0) {
        write_archive();  // at most one row per cell; EXAMM saves the population only on request
    }

    if (insert_position == 0) {
        return new_global_best ? 0 : 1;
    }
    return insert_position;
}

void MapElitesSpeciationStrategy::add_evaluating_genome(RNN_Genome* genome) {
    delete genome;
}

void MapElitesSpeciationStrategy::remove_evaluating_genome(RNN_Genome* genome) {
    delete genome;
}

// ---------------------------------------------------------------- logging

const char* MapElitesSpeciationStrategy::operator_name(MapElitesOperator op) {
    switch (op) {
        case ME_OP_SEED:
            return "seed";
        case ME_OP_FILL:
            return "fill_mutation";
        case ME_OP_MUTATION:
            return "mutation";
        case ME_OP_CROSSOVER:
            return "crossover";
        case ME_OP_NO_PARTNER:
            return "no_partner_mutation";
        default:
            return "unknown";
    }
}

string MapElitesSpeciationStrategy::genome_log_header(const vector<MapElitesDimension>& dimensions) {
    string header = "Evaluated,Generation_ID,Parent_IDs,Operator,Generated_By,Parent_Cell,Partner_Cell,Cell,Cell_Bins,";
    for (const MapElitesDimension& d : dimensions) {
        header += "D_" + string(descriptor_name(d.descriptor)) + ",";
    }
    header += "Clamped,Eval_Ms,BP_Epochs,Fitness,Previous_Cell_Best,Cell_Position,Kept,Reason,New_Global_Best,"
              "Occupied_Cells,Wall_Ms,ME_Insert_Us";
    return header;
}

void MapElitesSpeciationStrategy::set_log_directory(const string& dir) {
    if (dir.empty()) {
        return;
    }
    mkpath(dir.c_str(), 0777);
    archive_path = dir + "/map_elites_archive.csv";
    if (genome_log == NULL) {
        genome_log = new ofstream(dir + "/map_elites_genome_log.csv");
        if (!genome_log->is_open()) {
            Log::error("MAP-Elites: could not open %s/map_elites_genome_log.csv\n", dir.c_str());
            delete genome_log;
            genome_log = NULL;
        } else {
            (*genome_log) << genome_log_header(dimensions) << std::endl;
        }
    }
    Log::info("MAP-Elites logs in %s\n", dir.c_str());
}

void MapElitesSpeciationStrategy::write_archive() const {
    if (archive_path.empty()) {
        return;
    }
    // Write to a temporary file and rename, so a reader never sees half an archive.
    string temporary = archive_path + ".tmp";
    ofstream out(temporary);
    if (!out.is_open()) {
        Log::error("MAP-Elites: could not write %s\n", temporary.c_str());
        return;
    }
    out << "Evaluated,Cell,Cell_Bins,";
    for (const MapElitesDimension& d : dimensions) {
        out << "Bin_Low_" << descriptor_name(d.descriptor) << ",";
    }
    for (const MapElitesDimension& d : dimensions) {
        out << "D_" << descriptor_name(d.descriptor) << ",";
    }
    out << "Genomes,Best_Generation_ID,Best_Fitness,Best_Validation_MAE,Best_Eval_Ms\n";

    vector<int32_t> sorted = occupied;
    std::sort(sorted.begin(), sorted.end());
    for (int32_t cell : sorted) {
        RNN_Genome* best = cells[cell]->get_best_genome();
        vector<int32_t> coordinates = cell_coordinates(cell);
        out << evaluated_genomes << "," << cell << ",";
        for (size_t i = 0; i < coordinates.size(); i++) {
            out << (i > 0 ? ";" : "") << coordinates[i];
        }
        out << ",";
        for (size_t i = 0; i < dimensions.size(); i++) {
            const MapElitesDimension& d = dimensions[i];
            out << d.min_value + coordinates[i] * (d.max_value - d.min_value) / d.bins << ",";
        }
        for (double v : describe(best)) {
            out << v << ",";
        }
        out << cells[cell]->size() << "," << best->get_generation_id() << "," << best->get_fitness() << ","
            << best->get_best_validation_mae() << "," << best->get_bp_time_milliseconds() << "\n";
    }
    out.close();
    std::rename(temporary.c_str(), archive_path.c_str());
}

// ---------------------------------------------------------------- accessors

int32_t MapElitesSpeciationStrategy::get_number_cells() const {
    return number_cells;
}

int32_t MapElitesSpeciationStrategy::get_occupied_cells() const {
    return (int32_t) occupied.size();
}

double MapElitesSpeciationStrategy::get_coverage() const {
    return (double) occupied.size() / number_cells;
}

double MapElitesSpeciationStrategy::get_mean_elite_fitness() const {
    if (occupied.empty()) {
        return EXAMM_MAX_DOUBLE;
    }
    double sum = 0.0;
    for (int32_t cell : occupied) {
        sum += cells[cell]->get_best_fitness();
    }
    return sum / occupied.size();
}

vector<RNN_Genome*> MapElitesSpeciationStrategy::get_cell_genomes(int32_t cell) const {
    return cells[cell]->get_genomes();
}

const vector<MapElitesDimension>& MapElitesSpeciationStrategy::get_dimensions() const {
    return dimensions;
}

int32_t MapElitesSpeciationStrategy::get_count_seed() const {
    return count_seed;
}

int32_t MapElitesSpeciationStrategy::get_count_fill() const {
    return count_fill;
}

int32_t MapElitesSpeciationStrategy::get_count_mutation() const {
    return count_mutation;
}

int32_t MapElitesSpeciationStrategy::get_count_crossover() const {
    return count_crossover;
}

int32_t MapElitesSpeciationStrategy::get_count_no_partner() const {
    return count_no_partner;
}

int32_t MapElitesSpeciationStrategy::get_count_clamped() const {
    return count_clamped;
}

int32_t MapElitesSpeciationStrategy::get_generated_genomes() const {
    return generated_genomes;
}

int32_t MapElitesSpeciationStrategy::get_evaluated_genomes() const {
    return evaluated_genomes;
}

RNN_Genome* MapElitesSpeciationStrategy::get_best_genome() {
    return global_best_genome;
}

RNN_Genome* MapElitesSpeciationStrategy::get_global_best_genome() {
    return global_best_genome;
}

RNN_Genome* MapElitesSpeciationStrategy::get_seed_genome() {
    return seed_genome;
}

RNN_Genome* MapElitesSpeciationStrategy::get_worst_genome() {
    RNN_Genome* worst = NULL;
    for (int32_t cell : occupied) {
        RNN_Genome* candidate = cells[cell]->get_worst_genome();
        if (candidate != NULL && (worst == NULL || candidate->get_fitness() > worst->get_fitness())) {
            worst = candidate;
        }
    }
    return worst;
}

double MapElitesSpeciationStrategy::get_best_fitness() {
    return global_best_genome == NULL ? EXAMM_MAX_DOUBLE : global_best_genome->get_fitness();
}

double MapElitesSpeciationStrategy::get_worst_fitness() {
    RNN_Genome* worst = get_worst_genome();
    return worst == NULL ? EXAMM_MAX_DOUBLE : worst->get_fitness();
}

void MapElitesSpeciationStrategy::print(string indent) const {
    Log::trace("%sMAP-Elites archive: %d of %d cells occupied\n", indent.c_str(), (int32_t) occupied.size(), number_cells);
    for (int32_t cell : occupied) {
        Log::trace("%sCell %d:\n", indent.c_str(), cell);
        cells[cell]->print(indent + "\t");
    }
}

string MapElitesSpeciationStrategy::get_strategy_information_headers() const {
    // One summary per row rather than one column per cell: grids have hundreds of cells.
    return ",Occupied_Cells,Coverage,Mean_Elite_Fitness,Worst_Elite_Fitness,Seed_Copies,Fill_Mutations,Mutations,"
           "Crossovers,No_Partner_Mutations,New_Cells,Improvements,Rejected,Clamped,ME_Seconds";
}

string MapElitesSpeciationStrategy::get_strategy_information_values() const {
    double worst = -1.0;
    for (int32_t cell : occupied) {
        worst = std::max(worst, cells[cell]->get_best_fitness());
    }
    ostringstream out;
    out << "," << occupied.size() << "," << get_coverage() << "," << get_mean_elite_fitness() << ","
        << (occupied.empty() ? EXAMM_MAX_DOUBLE : worst) << "," << count_seed << "," << count_fill << ","
        << count_mutation << "," << count_crossover << "," << count_no_partner << "," << count_new_cells << ","
        << count_improvements << "," << count_rejected << "," << count_clamped << "," << archive_seconds;
    return out.str();
}

namespace {

vector<RNN_Genome*> archive_genomes(const vector<Island*>& cells, const vector<int32_t>& occupied) {
    vector<RNN_Genome*> genomes;
    for (int32_t cell : occupied) {
        for (RNN_Genome* g : cells[cell]->get_genomes()) {
            genomes.push_back(g);
        }
    }
    return genomes;
}

}  // namespace

// The size logs treat the whole archive as one group (like one SOM unit), then its best genome.
string MapElitesSpeciationStrategy::get_size_information_headers() {
    string header;
    append_genome_metric_headers(header, "Archive_", possible_node_types);
    append_genome_metric_headers(header, "Archive_Best_Genome_", possible_node_types);
    append_genome_metric_headers(header, "Global_Best_Genome_", possible_node_types);
    return header;
}

string MapElitesSpeciationStrategy::get_size_information_values() {
    ostringstream out;
    append_group_metric_values(out, archive_genomes(cells, occupied), possible_node_types);
    append_genome_metric_values(out, global_best_genome, global_best_genome == NULL ? 0 : 1);
    append_node_type_values(out, global_best_genome, possible_node_types);
    append_genome_metric_values(out, global_best_genome, global_best_genome == NULL ? 0 : 1);
    append_node_type_values(out, global_best_genome, possible_node_types);
    return out.str();
}

string MapElitesSpeciationStrategy::get_best_genome_size_information_headers() {
    string header;
    append_genome_metric_headers(header, "Archive_Best_Genome_", possible_node_types);
    return header;
}

string MapElitesSpeciationStrategy::get_best_genome_size_information_values() {
    ostringstream out;
    append_genome_metric_values(out, global_best_genome, global_best_genome == NULL ? 0 : 1);
    append_node_type_values(out, global_best_genome, possible_node_types);
    return out.str();
}

string MapElitesSpeciationStrategy::get_global_best_genome_size_information_headers() {
    string header;
    append_genome_metric_headers(header, "Global_Best_Genome_", possible_node_types);
    return header;
}

string MapElitesSpeciationStrategy::get_global_best_genome_size_information_values() {
    ostringstream out;
    append_genome_metric_values(out, global_best_genome, global_best_genome == NULL ? 0 : 1);
    append_node_type_values(out, global_best_genome, possible_node_types);
    return out.str();
}

string MapElitesSpeciationStrategy::generate_genome_size_headers() {
    string header = "Generated_Genomes,";
    append_genome_metric_headers(header, "Generated_Genome_", possible_node_types);
    return header;
}

string MapElitesSpeciationStrategy::generate_genome_size_values(RNN_Genome* new_genome, int32_t generated) {
    ostringstream out;
    out << generated << ",";
    append_genome_metric_values(out, new_genome, 1);
    append_node_type_values(out, new_genome, possible_node_types);
    return out.str();
}

void MapElitesSpeciationStrategy::save_entire_population(string output_path) {
    for (int32_t cell : occupied) {
        cells[cell]->save_population(output_path);
    }
    write_archive();
}
