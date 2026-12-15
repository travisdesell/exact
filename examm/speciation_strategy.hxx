#ifndef EXAMM_SPECIATION_STRATEGY_HXX
#define EXAMM_SPECIATION_STRATEGY_HXX

#include <functional>
using std::function;
#include <string>
using std::string;
#include <random>
using std::minstd_rand0;
using std::uniform_real_distribution;

class SpeciationStrategy {
   public:
        /**
     * \return the number of generated genomes.
     */
    virtual int32_t get_generated_genomes() const = 0;

    /**
     * \return the number of inserted genomes.
     */
    virtual int32_t get_evaluated_genomes() const = 0;

    /**
     * Gets the fitness of the best genome of all the islands
     * \return the best fitness over all islands
     */
    virtual double get_best_fitness() = 0;

    /**
     * Gets the fitness of the worst genome of all the islands
     * \return the worst fitness over all islands
     */
    virtual double get_worst_fitness() = 0;

    /**
     * Gets the best genome of all the islands
     * \return the best genome of all islands
     */
    virtual RNN_Genome* get_best_genome() = 0;

    /**
     * Gets the the worst genome of all the islands
     * \return the worst genome of all islands
     */
    virtual RNN_Genome* get_worst_genome() = 0;

    /**
     * Inserts a <b>copy</b> of the genome into this speciation strategy.
     *
     * The caller of this method will need to free the memory of the genome passed
     * into this method.
     *
     * \param genome is the genome to insert.
     * \return a value < 0 if the genome was not inserted, 0 if it was a new best genome
     * or > 0 otherwise.
     */
    virtual int32_t insert_genome(RNN_Genome* genome) = 0;

    /**
     * Generates a new genome.
     *
     * \param rng_0_1 is the random number distribution that generates random numbers between 0 (inclusive) and 1
     * (non=inclusive). \param generator is the random number generator \param mutate is the a function which performs a
     * mutation on a genome \param crossover is the function which performs crossover between two genomes
     *
     * \return the newly generated genome.
     */
    virtual RNN_Genome* generate_genome(
        uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator,
        function<void(int32_t, RNN_Genome*)>& mutate, function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover
    ) = 0;

    /**
     * SWEET's pool of genomes out for evaluation. The strategy owns the genome it is passed (the
     * drivers pass a copy) and deletes it, whether it stores it or not.
     */
    virtual void add_evaluating_genome(RNN_Genome* genome) {
        delete genome;
    }
    virtual void remove_evaluating_genome(RNN_Genome* genome) {
        delete genome;
    }
    /** \return true if this strategy selects from the evaluating pool (SWEET is on). */
    virtual bool uses_evaluating_genomes() const {
        return false;
    }

    /**
     * Prints out all the island's populations
     *
     * \param indent is how much to indent what is printed out
     */
    virtual void print(string indent = "") const = 0;

    /**
     * Gets speciation strategy information headers for logs
     */
    virtual string get_strategy_information_headers() const = 0;

    /**
     * Gets speciation strategy information values for logs
     */
    virtual string get_strategy_information_values() const = 0;

    /**
     * Gets speciation strategy information headers for neural network size logs.
    */
    virtual string get_size_information_headers() = 0;

    /**
     * Gets speciation strategy information values for neural network size logs.
     */
    virtual string get_size_information_values() = 0;
    
    /**
     * Gets speciation strategy information headers for best genome size logs.
     */
    virtual string get_best_genome_size_information_headers() = 0;

    /**
     * Gets speciation strategy information headers for global best genome size logs.
     */
    virtual string get_global_best_genome_size_information_headers() = 0;

    /**
     * Gets speciation strategy information values for best genome size logs.
     */
    virtual string get_best_genome_size_information_values() = 0;

    /**
     * Gets speciation strategy information values for global best genome size logs.
     */
    virtual string get_global_best_genome_size_information_values() = 0;

    /**
     * Get the complete generate genome headers
     */
    virtual string generate_genome_size_headers() = 0;

    /**
     * Get the complete generate genome values
     */
    virtual string generate_genome_size_values(RNN_Genome* new_genome, int32_t generated_genomes) = 0;

    virtual RNN_Genome* get_global_best_genome() = 0;
    virtual void initialize_population(function<void(int32_t, RNN_Genome*)>& mutate) = 0;
    virtual RNN_Genome* get_seed_genome() = 0;
    virtual void save_entire_population(string output_path) = 0;

    /**
     * Seeds of the strategy's own random streams, as seeds.csv rows "stream,seed,source\n".
     * Strategies that draw only from EXAMM's generator have none.
     */
    virtual string get_seed_information() const {
        return "";
    }

    /**
     * Logs the strategy's end-of-run counters once, when the run finishes. Strategies with no
     * counters log nothing.
     */
    virtual void log_run_summary() const {
    }

    /**
     * Extra overhead_summary.csv columns of the strategy's end-of-run counters: headers and values,
     * each starting with a comma (e.g. ",Inter_Drawn,Inter_Done"), or "" for none.
     */
    virtual string get_run_summary_headers() const {
        return "";
    }
    virtual string get_run_summary_values() const {
        return "";
    }
};

#endif
