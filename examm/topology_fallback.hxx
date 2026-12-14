#ifndef EXAMM_TOPOLOGY_FALLBACK_HXX
#define EXAMM_TOPOLOGY_FALLBACK_HXX

// What a niche strategy does when inter-niche crossover is drawn but the niche has no full
// neighbour in its NicheTopology (--topology_fallback). Shared by the island strategy (T2,
// default intra) and the SOM strategy (T3, default widen).
//
//   intra    : crossover inside the niche if it holds >= 2 genomes, else mutation (EXAQC's default)
//   mutation : mutation
//   widen    : neighbours within 2, 3, ... hops until one is full; if none is reachable, as intra

#include <string>
using std::string;

#include "common/log.hxx"

enum class TopologyFallback { INTRA, MUTATION, WIDEN };

inline bool parse_topology_fallback(const string& name, TopologyFallback& fallback) {
    if (name == "intra") {
        fallback = TopologyFallback::INTRA;
    } else if (name == "mutation") {
        fallback = TopologyFallback::MUTATION;
    } else if (name == "widen") {
        fallback = TopologyFallback::WIDEN;
    } else {
        return false;
    }
    return true;
}

/** Parses --topology_fallback's value; Log::fatal and exit on anything else. */
inline TopologyFallback topology_fallback_from_string(const string& name) {
    TopologyFallback fallback = TopologyFallback::INTRA;
    if (!parse_topology_fallback(name, fallback)) {
        Log::fatal("--topology_fallback must be 'intra', 'mutation' or 'widen' (got '%s')\n", name.c_str());
        exit(1);
    }
    return fallback;
}

inline const char* topology_fallback_name(TopologyFallback fallback) {
    switch (fallback) {
        case TopologyFallback::INTRA:
            return "intra";
        case TopologyFallback::MUTATION:
            return "mutation";
        case TopologyFallback::WIDEN:
            return "widen";
    }
    return "intra";
}

#endif
