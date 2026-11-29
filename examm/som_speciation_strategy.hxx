#ifndef EXAMM_SOM_SPECIATION_STRATEGY_HXX
#define EXAMM_SOM_SPECIATION_STRATEGY_HXX

#include <cmath>
#include <functional>
using std::function;

#include <random>
using std::minstd_rand0;
using std::uniform_real_distribution;

#include <string>
using std::string;

#include <vector>
using std::vector;

#include "island.hxx"
#include "rnn/rnn_genome.hxx"
#include "som_unit.hxx"
#include "som_vector_space.hxx"
#include "speciation_strategy.hxx"

/**
 * SMEA-style speciation: a 2D SOM grid of niches.
 *
 * Each cell has a SomUnit (node/edge weight vectors) and an Island (capped local
 * population). On insert, the genome is encoded, the BMU is found by
 * SomVectorSpace distance, SOM weights are updated in the neighborhood, and the
 * genome is inserted into the BMU's Island.
 *
 * Generation: while the population is filling (fewer than K * niche_size genomes
 * generated, or none evaluated yet) children are mutations of the seed genome and
 * carry group id -1. After that, the target unit is chosen round robin over
 * occupied units only. Only evaluated genomes ever reach insert_genome, so the
 * map learns only from evaluated genomes and evaluated_genomes counts real
 * evaluations.
 *
 * Prototypes start at the seed genome's encoding plus U(-noise, noise), drawn from
 * a SOM-only random stream so the evolutionary stream is untouched (D13).
 *
 * Parent selection for a target unit t (the toy's rule, EXAMM's operator rates):
 *   - with P(mutation): mutate a random genome of t;
 *   - otherwise crossover. With p_intra of crossovers both parents come from t (needs
 *     >= 2 genomes there); the rest take a random genome of t and a partner from the
 *     mating pool: occupied units u != t with lattice distance d(t, u) <= r, where r
 *     widens from mating_radius until the pool is non-empty. No partner anywhere ->
 *     mutation. Units do not need to be full to breed.
 *   - partner = a random genome of the pool (default) or the best genome of a random
 *     pool unit (island rule, for the ablation).
 * Lattice distances wrap around (2D torus, D2) unless wraparound is switched off:
 * Euclidean for the learning kernel, Manhattan for the mating radius.
 */
enum SomPartnerRule { SOM_PARTNER_RANDOM = 0, SOM_PARTNER_BEST = 1 };

class SomSpeciationStrategy : public SpeciationStrategy {
   private:
    int32_t generation_unit;  // round-robin cursor over units
    int32_t grid_width;
    int32_t grid_height;
    int32_t number_units;
    int32_t max_niche_size;       // largest unit capacity
    int32_t population_size;      // N: total capacity, fixed while K varies (G9)
    vector<int32_t> unit_capacity;  // N/K per unit; the first N mod K units hold one more

    double mutation_rate;
    double intra_niche_crossover_rate;
    double inter_niche_crossover_rate;

    int32_t generated_genomes;
    int32_t evaluated_genomes;
    int32_t num_mutations;
    int32_t compress_interval;

    double learning_rate;
    double neighborhood_radius;
    double learning_rate_decay;
    double radius_decay;

    double prototype_noise;   // half-width of the uniform noise added to the seed encoding
    uint32_t som_seed;        // seed of the SOM-only random stream
    minstd_rand0 som_generator;
    bool population_initialized;

    int32_t mating_radius;       // starting lattice radius r for the inter-unit partner
    SomPartnerRule partner_rule;
    bool wraparound;             // torus (true) or bounded grid

    // Operators actually used, for the strategy log (Patterson et al. saw crossover run far
    // below its configured rate, so the realised rates are logged, not assumed).
    int32_t count_mutation;
    int32_t count_intra_crossover;
    int32_t count_inter_crossover;
    int32_t count_no_partner;     // inter crossover drawn but no partner anywhere -> mutation
    int32_t count_pool_widened;   // partner found only after widening r

    RNN_Genome* seed_genome;
    RNN_Genome* global_best_genome;

    SomVectorSpace vector_space;
    vector<SomUnit> units;
    vector<Island*> niches;

    vector<string> possible_node_types;

    int32_t row_of(int32_t index) const;
    int32_t col_of(int32_t index) const;
    double grid_distance(int32_t a, int32_t b) const;
    int32_t find_bmu(const vector<double>& node_vector, const vector<double>& edge_vector) const;
    void update_neighborhood(int32_t bmu, const vector<double>& node_vector, const vector<double>& edge_vector);
    void maybe_compress();
    vector<RNN_Genome*> collect_living_genomes() const;
    vector<int32_t> unit_sizes() const;

    /** A copy of a partner for target_unit from its mating pool, or NULL if no other unit is occupied. */
    RNN_Genome* copy_partner(
        int32_t target_unit, uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator
    );

    int32_t fill_size() const;
    int32_t number_living_genomes() const;
    bool is_filling() const;
    /** Next unit holding at least one genome, round robin; -1 if every unit is empty. */
    int32_t next_occupied_unit();

    RNN_Genome* generate_for_filling(
        uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator,
        function<void(int32_t, RNN_Genome*)>& mutate
    );
    RNN_Genome* generate_for_unit(
        int32_t target_unit, uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator,
        function<void(int32_t, RNN_Genome*)>& mutate, function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
    );

   public:
    SomSpeciationStrategy(
        int32_t _grid_width, int32_t _grid_height, int32_t _max_niche_size, double _mutation_rate,
        double _intra_niche_crossover_rate, double _inter_niche_crossover_rate, RNN_Genome* _seed_genome,
        int32_t _num_mutations, double _learning_rate, double _neighborhood_radius, double _learning_rate_decay,
        double _radius_decay, int32_t _compress_interval, const vector<string>& _possible_node_types
    );

    /** Weight mu on the normalised node block against the edge block (default 1.0). */
    void set_node_block_weight(double mu);

    /**
     * Prototype initialisation: seed encoding plus U(-noise, noise) per entry, drawn from
     * a SOM-only stream seeded with seed. Must be called before initialize_population()
     * (EXAMM's constructor calls it). Defaults: noise 0.1, seed 7.
     */
    void set_prototype_initialization(double noise, uint32_t seed);

    /**
     * Parent selection (G2, G3, D2). radius >= 1 is the starting mating radius r; rule picks
     * the partner (random member or best of a random unit); wrap selects torus or bounded
     * grid. Defaults: r = 1, random partner, torus.
     */
    void set_parent_selection(int32_t radius, SomPartnerRule rule, bool wrap);

    /**
     * G9: fix the total population N and split it over the K units, N/K each, the first
     * N mod K units holding one more. Overrides the per-unit niche size given to the
     * constructor (which otherwise sets N = K * niche size). Must be called before
     * initialize_population(); N must be >= K.
     */
    void set_population_size(int32_t n);
    int32_t get_population_size() const;
    int32_t get_unit_capacity(int32_t unit) const;

    /** Read-only views for tests and logging. */
    const vector<SomUnit>& get_units() const;
    int32_t get_unit_size(int32_t unit) const;
    int32_t get_number_units() const;
    int32_t get_count_mutation() const;
    int32_t get_count_intra_crossover() const;
    int32_t get_count_inter_crossover() const;
    int32_t get_count_no_partner() const;
    int32_t get_count_pool_widened() const;

    /** Lattice helpers, pure so they can be tested without genomes. Units are row-major. */
    static double lattice_euclidean(int32_t a, int32_t b, int32_t width, int32_t height, bool wrap);
    static int32_t lattice_manhattan(int32_t a, int32_t b, int32_t width, int32_t height, bool wrap);
    /**
     * Occupied units u != target with lattice_manhattan(target, u) <= r, starting at r = radius
     * and widening by 1 until the pool is non-empty or r exceeds the lattice diameter.
     * used_radius (if not NULL) receives the r that produced the pool.
     */
    static vector<int32_t> mating_pool_units(
        int32_t target, int32_t radius, const vector<int32_t>& unit_sizes, int32_t width, int32_t height, bool wrap,
        int32_t* used_radius
    );

    int32_t get_generated_genomes() const override;
    int32_t get_evaluated_genomes() const override;

    double get_best_fitness() override;
    double get_worst_fitness() override;
    RNN_Genome* get_best_genome() override;
    RNN_Genome* get_worst_genome() override;

    int32_t insert_genome(RNN_Genome* genome) override;

    RNN_Genome* generate_genome(
        uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator,
        function<void(int32_t, RNN_Genome*)>& mutate, function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
    ) override;

    void print(string indent = "") const override;

    string get_strategy_information_headers() const override;
    string get_strategy_information_values() const override;

    string get_size_information_headers() override;
    string get_size_information_values() override;
    string get_best_genome_size_information_headers() override;
    string get_best_genome_size_information_values() override;
    string get_global_best_genome_size_information_headers() override;
    string get_global_best_genome_size_information_values() override;
    string generate_genome_size_headers() override;
    string generate_genome_size_values(RNN_Genome* new_genome, int32_t generated_genomes) override;

    RNN_Genome* get_global_best_genome() override;
    void initialize_population(function<void(int32_t, RNN_Genome*)>& mutate) override;
    RNN_Genome* get_seed_genome() override;
    void save_entire_population(string output_path) override;
};

#endif
