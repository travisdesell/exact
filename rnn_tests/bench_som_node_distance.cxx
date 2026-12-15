// Benchmark: per-node reference vs flat per-slot node-block distance (SomVectorSpace).
// Not part of the CMake build. From the repo root, after building into build/:
//   B=build; L="$B/examm/libexamm_strategy.a $B/rnn/libexamm_nn.a $B/common/libexact_common.a \
//     $B/time_series/libexact_time_series.a $B/weights/libexact_weights.a"
//   c++ -O3 -funroll-loops -std=gnu++20 -I. -c examm/som_vector_space.cxx -o /tmp/svs.o
//   c++ -O3 -funroll-loops -std=gnu++20 -I. -c rnn_tests/bench_som_node_distance.cxx -o /tmp/bench.o
//   c++ -fsanitize=address /tmp/bench.o /tmp/svs.o $L $L -o /tmp/bench_som_node_distance
// (-fsanitize=address only at link: the prebuilt libraries are ASan-instrumented, the timed code is not.)
// Prints nodes, slots, ns per call (old, new), speedup and the largest absolute difference.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "examm/som_vector_space.hxx"
using std::vector;

int main() {
    // Weight counts of EXAMM node types: simple/RNN/multiply 1, LSTM 11, GRU 9, ENARC/DAG 10, MGU/UGRNN/delta 6.
    const int32_t types[] = {1, 1, 1, 11, 9, 10, 6, 6, 6};
    std::minstd_rand0 rng(7);
    std::uniform_int_distribution<int> pick(0, 8);
    std::uniform_real_distribution<double> w(-2.0, 2.0);
    printf("nodes,slots,old_ns,new_ns,speedup,max_abs_diff\n");
    for (int nodes : {10, 30, 100, 300, 1000}) {
        vector<int32_t> counts(nodes);
        for (auto& c : counts) c = types[pick(rng)];
        vector<double> scales = SomVectorSpace::slot_scales_for(counts);
        size_t slots = scales.size();
        // 64 prototypes x 1 genome, as a BMU search over a grid does.
        const int units = 64;
        vector<vector<double>> protos(units, vector<double>(slots));
        vector<double> g(slots);
        for (auto& p : protos) for (auto& x : p) x = w(rng);
        for (auto& x : g) x = w(rng);

        long reps = std::max(20L, 20000000L / (long) (slots * units));
        double sink = 0, max_diff = 0;
        for (int u = 0; u < units; u++) {
            double a = SomVectorSpace::node_block_distance(protos[u], g, counts);
            double b = SomVectorSpace::weighted_squared_distance(protos[u], g, scales);
            max_diff = std::max(max_diff, std::fabs(a - b));
        }
        auto time = [&](auto f) {
            double best = 1e300;
            for (int round = 0; round < 7; round++) {
                auto t0 = std::chrono::steady_clock::now();
                for (long r = 0; r < reps; r++)
                    for (int u = 0; u < units; u++) sink += f(protos[u]);
                double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
                best = std::min(best, ns / (reps * units));
            }
            return best;
        };
        double t_old = time([&](const vector<double>& p) { return SomVectorSpace::node_block_distance(p, g, counts); });
        double t_new = time([&](const vector<double>& p) { return SomVectorSpace::weighted_squared_distance(p, g, scales); });
        printf("%d,%zu,%.1f,%.1f,%.2f,%.2e\n", nodes, slots, t_old, t_new, t_old / t_new, max_diff);
        if (sink == 42) puts("");
    }
}
