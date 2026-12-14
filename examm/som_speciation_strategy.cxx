#include "som_speciation_strategy.hxx"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <queue>
#include <sstream>
#include <tuple>
#include <utility>
using std::istringstream;
using std::ostringstream;
using std::to_string;

#include "common/files.hxx"
#include "common/log.hxx"
#include "genome_metrics.hxx"
#include "rnn/rnn_edge.hxx"
#include "rnn/rnn_node_interface.hxx"
#include "rnn/rnn_recurrent_edge.hxx"

namespace {

typedef std::chrono::steady_clock som_clock;

double seconds_since(som_clock::time_point start) {
    return std::chrono::duration<double>(som_clock::now() - start).count();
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
      som_seed_source("built-in default"),
      som_generator(7),
      population_initialized(false),
      mating_radius(1),
      partner_rule(SOM_PARTNER_RANDOM),
      wraparound(true),
      mating_topology(NULL),
      explicit_topology(false),
      topology_fallback(SOM_FALLBACK_WIDEN),
      count_mutation(0),
      count_intra_crossover(0),
      count_inter_crossover(0),
      count_no_partner(0),
      count_pool_widened(0),
      count_fallback_intra(0),
      genome_log(NULL),
      map_log(NULL),
      health_interval(100),
      viz_directory(""),
      viz_interval(0),
      last_bmu(-1),
      total_migrations(0),
      total_evictions(0),
      total_rejected(0),
      window_inserts(0),
      window_migrations(0),
      window_evictions(0),
      window_rejected(0),
      window_node_distance(0.0),
      window_edge_distance(0.0),
      reassign_membership(true),
      total_reassign_moves(0),
      total_reassign_evictions(0),
      window_reassign_moves(0),
      window_reassign_evictions(0),
      borrow_capacity(false),  // G20: off by default (best genome in the borrowing comparison, 14 Dec 2026)
      total_reclaims(0),
      window_reclaims(0),
      population_log(NULL),
      start_time(std::chrono::steady_clock::now()),
      som_insert_seconds(0.0),
      som_select_seconds(0.0),
      som_health_seconds(0.0),
      som_reassign_seconds(0.0),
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

SomSpeciationStrategy::~SomSpeciationStrategy() {
    delete mating_topology;
    if (genome_log != NULL) {
        genome_log->close();
        delete genome_log;
    }
    if (map_log != NULL) {
        map_log->close();
        delete map_log;
    }
}

const char* SomSpeciationStrategy::operator_name(SomOperator op) {
    switch (op) {
        case SOM_OP_FILL:
            return "fill";
        case SOM_OP_MUTATION:
            return "mutation";
        case SOM_OP_INTRA:
            return "intra_crossover";
        case SOM_OP_INTER:
            return "inter_crossover";
        case SOM_OP_NO_PARTNER:
            return "no_partner_mutation";
        default:
            return "unknown";
    }
}

const char* SomSpeciationStrategy::fallback_reason_name(SomFallbackReason reason) {
    switch (reason) {
        case SOM_REASON_WIDENED:
            return "widened";
        case SOM_REASON_INTRA:
            return "intra";
        case SOM_REASON_MUTATION:
            return "mutation";
        default:
            return "none";
    }
}

const char* SomSpeciationStrategy::topology_fallback_name(SomTopologyFallback fallback) {
    switch (fallback) {
        case SOM_FALLBACK_INTRA:
            return "intra";
        case SOM_FALLBACK_MUTATION:
            return "mutation";
        default:
            return "widen";
    }
}

bool SomSpeciationStrategy::parse_topology_fallback(const string& name, SomTopologyFallback& fallback) {
    if (name == "widen") {
        fallback = SOM_FALLBACK_WIDEN;
    } else if (name == "intra") {
        fallback = SOM_FALLBACK_INTRA;
    } else if (name == "mutation") {
        fallback = SOM_FALLBACK_MUTATION;
    } else {
        return false;
    }
    return true;
}

string SomSpeciationStrategy::genome_log_header() {
    return "Evaluated,Generation_ID,Parent_IDs,Operator,Generated_By,Target_Unit,Partner_Unit,BMU,BMU_Row,BMU_Col,"
           "Migrated,Node_Distance,Edge_Distance,Distance,Eval_Ms,BP_Epochs,Fitness,Enabled_Nodes,Enabled_Edges,"
           "Enabled_Rec_Edges,Weights,Unit_Position,Kept,Reason,Removed_Generation_ID,New_Global_Best,Wall_Ms,"
           "SOM_Insert_Us,Reassign_Moves,Reassign_Evictions,Reassign_Us,Partner_Hops,Fallback";
}

string SomSpeciationStrategy::map_log_header() {
    return "Evaluated,Wall_Seconds,Living,Occupied_Units,Max_Unit_Share,Quantisation_Error,Topographic_Error,"
           "Misfiled_Share,Window_Inserts,Window_Migrations,Window_Evictions,Window_Rejected,"
           "Window_Reassign_Moves,Window_Reassign_Evictions,Mean_Node_Distance,Mean_Edge_Distance,"
           "Node_Vector_Size,Edge_Vector_Size,Alpha,Sigma,SOM_Insert_Seconds,SOM_Select_Seconds,"
           "SOM_Health_Seconds,SOM_Reassign_Seconds,SOM_Share_Of_Wall,Borrowed_Slots,Window_Reclaims";
}

void SomSpeciationStrategy::set_log_directory(const string& dir) {
    if (dir.empty()) {
        return;
    }
    mkpath(dir.c_str(), 0777);
    // T3: the mating graph over the units, "niche,neighbor" per directed edge.
    get_mating_topology().write_csv(dir + "/som_mating_topology.csv");
    if (genome_log == NULL) {
        genome_log = new ofstream(dir + "/som_genome_log.csv");
        if (!genome_log->is_open()) {
            Log::error("SOM: could not open %s/som_genome_log.csv\n", dir.c_str());
            delete genome_log;
            genome_log = NULL;
        } else {
            (*genome_log) << genome_log_header() << std::endl;
        }
    }
    if (map_log == NULL) {
        map_log = new ofstream(dir + "/som_map_log.csv");
        if (!map_log->is_open()) {
            Log::error("SOM: could not open %s/som_map_log.csv\n", dir.c_str());
            delete map_log;
            map_log = NULL;
        } else {
            (*map_log) << map_log_header() << std::endl;
        }
    }
    if (population_log == NULL) {
        population_log = new ofstream(dir + "/som_population_log.csv");
        if (!population_log->is_open()) {
            Log::error("SOM: could not open %s/som_population_log.csv\n", dir.c_str());
            delete population_log;
            population_log = NULL;
        } else {
            (*population_log) << "Evaluated,Unit,Unit_Size,Unit_Capacity,Generation_ID,Fitness,Weights" << std::endl;
        }
    }

    Log::info("SOM logs in %s (map health every %d inserts)\n", dir.c_str(), health_interval);
    if (viz_interval <= 0) {
        viz_directory = "";
        return;
    }
    viz_directory = dir + "/som_viz";
    mkpath(viz_directory.c_str(), 0777);
    write_som_html();
    write_som_viz();
    Log::info(
        "SOM live dashboard every %d inserts: %s/som.html  (serve with: cd %s && python3 -m http.server 8765)\n",
        viz_interval, viz_directory.c_str(), viz_directory.c_str()
    );
}

void SomSpeciationStrategy::set_viz_interval(int32_t interval) {
    viz_interval = std::max(0, interval);
    if (viz_interval == 0) {
        viz_directory = "";
    }
}

string SomSpeciationStrategy::get_viz_directory() const {
    return viz_directory;
}

void SomSpeciationStrategy::set_health_interval(int32_t interval) {
    health_interval = std::max(0, interval);
}

void SomSpeciationStrategy::write_som_viz() {
    if (viz_directory.empty()) {
        return;
    }

    auto json_escape = [](const string& s) {
        string out;
        out.reserve(s.size() + 8);
        for (char c : s) {
            switch (c) {
                case '\\':
                    out += "\\\\";
                    break;
                case '"':
                    out += "\\\"";
                    break;
                case '\n':
                    out += "\\n";
                    break;
                case '\r':
                    out += "\\r";
                    break;
                case '\t':
                    out += "\\t";
                    break;
                default:
                    out += c;
            }
        }
        return out;
    };

    auto write_genome_topology_json = [&](ostream& out, RNN_Genome* g) {
        out << "\"nodes\":[";
        bool first = true;
        for (RNN_Node_Interface* node : g->nodes) {
            if (!first) {
                out << ",";
            }
            first = false;
            int32_t type = node->get_node_type();
            string type_name =
                (type >= 0 && type < NUMBER_NODE_TYPES) ? NODE_TYPES[type] : ("type_" + to_string(type));
            out << "{\"n\":" << node->get_innovation_number() << ",\"type\":\"" << json_escape(type_name)
                << "\",\"layer\":" << node->get_layer_type() << ",\"depth\":" << node->get_depth()
                << ",\"enabled\":" << (node->is_enabled() ? "true" : "false") << "}";
        }
        out << "],\"edges\":[";
        first = true;
        for (RNN_Edge* edge : g->edges) {
            if (!first) {
                out << ",";
            }
            first = false;
            out << "{\"n\":" << edge->get_innovation_number() << ",\"in\":" << edge->get_input_innovation_number()
                << ",\"on\":" << edge->get_output_innovation_number() << ",\"w\":" << edge->weight
                << ",\"enabled\":" << (edge->is_enabled() ? "true" : "false") << ",\"recurrent\":false}";
        }
        for (RNN_Recurrent_Edge* edge : g->recurrent_edges) {
            if (!first) {
                out << ",";
            }
            first = false;
            out << "{\"n\":" << edge->get_innovation_number() << ",\"in\":" << edge->get_input_innovation_number()
                << ",\"on\":" << edge->get_output_innovation_number() << ",\"w\":" << edge->weight
                << ",\"enabled\":" << (edge->is_enabled() ? "true" : "false") << ",\"recurrent\":true,\"rd\":"
                << edge->get_recurrent_depth() << "}";
        }
        out << "]";
    };

    string path = viz_directory + "/som.json";
    string tmp_path = viz_directory + "/som.json.tmp";
    ofstream out(tmp_path);
    if (!out.is_open()) {
        Log::error("SOM: could not write %s\n", tmp_path.c_str());
        return;
    }

    // Niches may still be empty if set_log_directory runs before initialize_population.
    if (niches.empty() || (int32_t) niches.size() != number_units) {
        out << "{\"evaluated\":0,\"generated\":0,\"width\":" << grid_width << ",\"height\":" << grid_height
            << ",\"alpha\":" << learning_rate << ",\"sigma\":" << neighborhood_radius
            << ",\"last_bmu\":-1,\"best_fitness\":" << EXAMM_MAX_DOUBLE
            << ",\"node_vector_size\":0,\"edge_vector_size\":0,\"population_size\":" << population_size
            << ",\"distance\":\"" << SomVectorSpace::distance_mode_name(vector_space.get_distance_mode()) << "\""
            << ",\"units\":[]}";
        out.close();
        std::rename(tmp_path.c_str(), path.c_str());
        return;
    }

    double best_fit = get_best_fitness();
    out << std::setprecision(8);
    out << "{\"evaluated\":" << evaluated_genomes << ",\"generated\":" << generated_genomes
        << ",\"width\":" << grid_width << ",\"height\":" << grid_height << ",\"alpha\":" << current_alpha()
        << ",\"sigma\":" << current_sigma() << ",\"last_bmu\":" << last_bmu << ",\"best_fitness\":" << best_fit
        << ",\"node_vector_size\":" << vector_space.get_node_vector_size()
        << ",\"edge_vector_size\":" << vector_space.get_edge_vector_size()
        << ",\"population_size\":" << population_size << ",\"distance\":\""
        << SomVectorSpace::distance_mode_name(vector_space.get_distance_mode()) << "\",\"units\":[";

    for (int32_t i = 0; i < number_units; i++) {
        if (i > 0) {
            out << ",";
        }
        vector<RNN_Genome*> genomes = niches[i] != NULL ? niches[i]->get_genomes() : vector<RNN_Genome*>();
        double unit_best = niches[i] != NULL ? niches[i]->get_best_fitness() : EXAMM_MAX_DOUBLE;
        out << "{\"id\":" << i << ",\"row\":" << row_of(i) << ",\"col\":" << col_of(i)
            << ",\"size\":" << (int32_t) genomes.size() << ",\"capacity\":" << get_unit_capacity(i)
            << ",\"best_fitness\":" << unit_best << ",\"genomes\":[";
        for (size_t gi = 0; gi < genomes.size(); gi++) {
            RNN_Genome* g = genomes[gi];
            if (gi > 0) {
                out << ",";
            }
            out << "{\"generation_id\":" << g->get_generation_id() << ",\"fitness\":" << g->get_fitness()
                << ",\"enabled_nodes\":" << g->get_enabled_node_count()
                << ",\"enabled_edges\":" << g->get_enabled_edge_count()
                << ",\"enabled_rec_edges\":" << g->get_enabled_recurrent_edge_count()
                << ",\"weights\":" << g->get_number_weights() << ",\"parents\":[";
            for (size_t p = 0; p < g->parent_ids.size(); p++) {
                if (p > 0) {
                    out << ",";
                }
                out << g->parent_ids[p];
            }
            out << "],\"hash\":\"" << json_escape(g->get_structural_hash()) << "\",";
            write_genome_topology_json(out, g);
            out << "}";
        }
        out << "]}";
    }
    out << "]}";
    out.close();

    // Atomic-ish replace so the browser never reads a half-written file.
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        Log::error("SOM: could not replace %s\n", path.c_str());
    }
}

void SomSpeciationStrategy::write_som_html() const {
    if (viz_directory.empty()) {
        return;
    }
    string path = viz_directory + "/som.html";
    ofstream out(path);
    if (!out.is_open()) {
        Log::error("SOM: could not write %s\n", path.c_str());
        return;
    }

    out << R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>EXAMM SOM live map</title>
<style>
  :root {
    --bg: #0f1419;
    --panel: #1a222c;
    --ink: #e7eef7;
    --muted: #8b9bb0;
    --accent: #3dd6c6;
    --warn: #f0a202;
    --line: #2a3644;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    background: radial-gradient(1200px 600px at 10% -10%, #1c2a38, var(--bg));
    color: var(--ink); min-height: 100vh;
  }
  header {
    display: flex; flex-wrap: wrap; gap: 1rem; align-items: baseline;
    justify-content: space-between; padding: 1rem 1.25rem; border-bottom: 1px solid var(--line);
  }
  h1 { margin: 0; font-size: 1.15rem; letter-spacing: 0.04em; font-weight: 600; }
  .meta { color: var(--muted); font-size: 0.85rem; display: flex; flex-wrap: wrap; gap: 0.85rem; }
  .meta strong { color: var(--accent); font-weight: 600; }
  main {
    display: grid; grid-template-columns: minmax(280px, 1fr) minmax(320px, 1.1fr);
    gap: 1rem; padding: 1rem 1.25rem 2rem;
  }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .panel {
    background: color-mix(in srgb, var(--panel) 92%, black);
    border: 1px solid var(--line); border-radius: 12px; padding: 0.9rem;
  }
  .panel h2 { margin: 0 0 0.75rem; font-size: 0.95rem; color: var(--muted); font-weight: 600; }
  #grid {
    display: grid; gap: 6px; width: 100%; aspect-ratio: 1;
    max-width: min(70vh, 100%); margin: 0 auto;
  }
  .cell {
    position: relative; border-radius: 8px; border: 1px solid #314054;
    cursor: pointer; display: flex; flex-direction: column; justify-content: space-between;
    padding: 0.35rem; min-height: 0; transition: transform 0.12s ease, box-shadow 0.12s ease;
    background: #15202b;
  }
  .cell:hover { transform: translateY(-1px); box-shadow: 0 6px 18px rgba(0,0,0,0.35); }
  .cell.selected { outline: 2px solid var(--accent); outline-offset: 1px; }
  .cell.bmu { box-shadow: 0 0 0 2px var(--warn); }
  .cell .id { font-size: 0.7rem; color: var(--muted); }
  .cell .size { font-size: 1.05rem; font-weight: 650; }
  .cell .fit { font-size: 0.68rem; color: #c9d7e8; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  #status { color: var(--muted); font-size: 0.8rem; margin-top: 0.6rem; text-align: center; }
  #genome-list { list-style: none; margin: 0; padding: 0; max-height: 28vh; overflow: auto; }
  #genome-list li {
    border: 1px solid var(--line); border-radius: 8px; padding: 0.55rem 0.65rem; margin-bottom: 0.45rem;
    cursor: pointer; background: #121821;
  }
  #genome-list li:hover, #genome-list li.active { border-color: var(--accent); }
  #genome-list .gid { font-weight: 650; }
  #genome-list .sub { color: var(--muted); font-size: 0.78rem; margin-top: 0.2rem; }
  #net-wrap {
    margin-top: 0.75rem; border: 1px solid var(--line); border-radius: 10px;
    background: #0d1218; min-height: 260px; overflow: auto;
  }
  #net-title { margin: 0.75rem 0 0.35rem; font-size: 0.85rem; color: var(--muted); }
  svg text { fill: #d7e3f2; font-size: 10px; font-family: inherit; }
</style>
</head>
<body>
<header>
  <h1>EXAMM SOM map</h1>
  <div class="meta" id="meta">loading…</div>
</header>
<main>
  <section class="panel">
    <h2>Self-organizing map</h2>
    <div id="grid"></div>
    <div id="status">Polling som.json every 1s</div>
  </section>
  <section class="panel">
    <h2 id="unit-title">Select a unit</h2>
    <ul id="genome-list"></ul>
    <div id="net-title">Network</div>
    <div id="net-wrap"><svg id="net" width="100%" height="320"></svg></div>
  </section>
</main>
<script>
let data = null;
let selectedUnit = null;
let selectedGenome = null;
const POLL_MS = 1000;

function fmt(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  if (!Number.isFinite(x)) return "∞";
  if (Math.abs(x) >= 1e6) return x.toExponential(2);
  return (Math.round(x * 1e6) / 1e6).toString();
}

function fitnessColor(fit, best, worst) {
  if (!Number.isFinite(fit) || fit >= 1e7) return "#15202b";
  const lo = Number.isFinite(best) ? best : fit;
  const hi = Number.isFinite(worst) && worst > lo ? worst : lo + 1;
  const t = Math.max(0, Math.min(1, (fit - lo) / (hi - lo)));
  // better (low) -> teal, worse -> slate
  const r = Math.round(21 + t * 40);
  const g = Math.round(90 - t * 50);
  const b = Math.round(110 - t * 40);
  return `rgb(${r},${g},${b})`;
}

function renderMeta() {
  if (!data) return;
  document.getElementById("meta").innerHTML = [
    `evaluated <strong>${data.evaluated}</strong>`,
    `generated <strong>${data.generated}</strong>`,
    `α <strong>${fmt(data.alpha)}</strong>`,
    `σ <strong>${fmt(data.sigma)}</strong>`,
    `best <strong>${fmt(data.best_fitness)}</strong>`,
    `vectors <strong>${data.node_vector_size}+${data.edge_vector_size}</strong>`,
    `last BMU <strong>${data.last_bmu}</strong>`
  ].join("");
}

function renderGrid() {
  if (!data) return;
  const grid = document.getElementById("grid");
  grid.style.gridTemplateColumns = `repeat(${data.width}, 1fr)`;
  let fits = data.units.map(u => u.best_fitness).filter(f => Number.isFinite(f) && f < 1e7);
  const best = fits.length ? Math.min(...fits) : 0;
  const worst = fits.length ? Math.max(...fits) : 1;
  grid.innerHTML = "";
  for (const u of data.units) {
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "cell";
    if (selectedUnit === u.id) cell.classList.add("selected");
    if (data.last_bmu === u.id) cell.classList.add("bmu");
    cell.style.background = u.size > 0 ? fitnessColor(u.best_fitness, best, worst) : "#10161d";
    cell.innerHTML = `<div class="id">U${u.id} · (${u.row},${u.col})</div>
      <div class="size">${u.size}/${u.capacity}</div>
      <div class="fit">${u.size ? fmt(u.best_fitness) : "empty"}</div>`;
    cell.onclick = () => { selectedUnit = u.id; selectedGenome = null; renderAll(); };
    grid.appendChild(cell);
  }
}

function renderUnitPanel() {
  const title = document.getElementById("unit-title");
  const list = document.getElementById("genome-list");
  list.innerHTML = "";
  if (selectedUnit === null || !data) {
    title.textContent = "Select a unit";
    drawNetwork(null);
    return;
  }
  const u = data.units.find(x => x.id === selectedUnit);
  if (!u) return;
  title.textContent = `Unit ${u.id} (row ${u.row}, col ${u.col}) — ${u.size} genome(s)`;
  if (!u.genomes.length) {
    list.innerHTML = `<li><div class="sub">No genomes in this niche yet.</div></li>`;
    drawNetwork(null);
    return;
  }
  for (const g of u.genomes) {
    const li = document.createElement("li");
    if (selectedGenome === g.generation_id) li.classList.add("active");
    li.innerHTML = `<div class="gid">gen ${g.generation_id} · fitness ${fmt(g.fitness)}</div>
      <div class="sub">nodes ${g.enabled_nodes} · edges ${g.enabled_edges} · rec ${g.enabled_rec_edges} · weights ${g.weights}
      · parents [${(g.parents||[]).join(", ")}]</div>`;
    li.onclick = () => { selectedGenome = g.generation_id; renderAll(); };
    list.appendChild(li);
  }
  const active = u.genomes.find(g => g.generation_id === selectedGenome) || u.genomes[0];
  selectedGenome = active.generation_id;
  drawNetwork(active);
}

function drawNetwork(g) {
  const svg = document.getElementById("net");
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  document.getElementById("net-title").textContent = g
    ? `Network · generation ${g.generation_id}`
    : "Network";
  if (!g || !g.nodes || !g.nodes.length) return;

  const width = Math.max(480, svg.clientWidth || 480);
  const height = 320;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const layers = {};
  for (const n of g.nodes) {
    const key = n.depth;
    if (!layers[key]) layers[key] = [];
    layers[key].push(n);
  }
  const depths = Object.keys(layers).map(Number).sort((a,b)=>a-b);
  const pos = {};
  depths.forEach((d, di) => {
    const col = layers[d];
    col.forEach((n, ni) => {
      const x = 60 + di * ((width - 120) / Math.max(1, depths.length - 1 || 1));
      const y = 40 + ni * ((height - 80) / Math.max(1, col.length - 1 || 1));
      pos[n.n] = {x, y, n};
    });
  });

  const ns = "http://www.w3.org/2000/svg";
  for (const e of (g.edges || [])) {
    if (!e.enabled) continue;
    const a = pos[e.in], b = pos[e.on];
    if (!a || !b) continue;
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", a.x); line.setAttribute("y1", a.y);
    line.setAttribute("x2", b.x); line.setAttribute("y2", b.y);
    line.setAttribute("stroke", e.recurrent ? "#f0a202" : "#5f7f9c");
    line.setAttribute("stroke-width", e.recurrent ? 1.5 : 1.2);
    if (e.recurrent) line.setAttribute("stroke-dasharray", "4 3");
    line.setAttribute("opacity", "0.85");
    svg.appendChild(line);
  }
  for (const n of g.nodes) {
    const p = pos[n.n];
    if (!p) continue;
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", p.x); c.setAttribute("cy", p.y); c.setAttribute("r", 12);
    const fill = n.layer === 0 ? "#3dd6c6" : (n.layer === 2 ? "#7aa2ff" : "#c4d0de");
    c.setAttribute("fill", n.enabled ? fill : "#334155");
    c.setAttribute("stroke", "#0b1016");
    c.setAttribute("stroke-width", "1.5");
    svg.appendChild(c);
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", p.x); t.setAttribute("y", p.y + 22);
    t.setAttribute("text-anchor", "middle");
    t.textContent = `${n.n}:${n.type}`;
    svg.appendChild(t);
  }
}

function renderAll() {
  renderMeta();
  renderGrid();
  renderUnitPanel();
}

async function poll() {
  try {
    const res = await fetch("som.json?ts=" + Date.now(), {cache: "no-store"});
    if (!res.ok) throw new Error("HTTP " + res.status);
    data = await res.json();
    document.getElementById("status").textContent =
      `Updated · evaluated ${data.evaluated} · ${new Date().toLocaleTimeString()}`;
    renderAll();
  } catch (err) {
    document.getElementById("status").textContent =
      `Waiting for som.json (${err.message}). Serve this folder over HTTP if needed.`;
  }
}

poll();
setInterval(poll, POLL_MS);
</script>
</body>
</html>
)HTML";
    out.close();
}

int32_t SomSpeciationStrategy::get_total_migrations() const {
    return total_migrations;
}

int32_t SomSpeciationStrategy::get_total_evictions() const {
    return total_evictions;
}

int32_t SomSpeciationStrategy::get_total_rejected() const {
    return total_rejected;
}

double SomSpeciationStrategy::get_som_insert_seconds() const {
    return som_insert_seconds;
}

double SomSpeciationStrategy::get_som_select_seconds() const {
    return som_select_seconds;
}

double SomSpeciationStrategy::get_som_health_seconds() const {
    return som_health_seconds;
}

void SomSpeciationStrategy::set_reassign_membership(bool reassign) {
    reassign_membership = reassign;
    Log::info(
        "SOM membership: %s\n", reassign_membership ? "re-assign to the current BMU after every insert"
                                                    : "sticky (genomes stay where inserted)"
    );
}

bool SomSpeciationStrategy::get_reassign_membership() const {
    return reassign_membership;
}

int32_t SomSpeciationStrategy::get_total_reassign_moves() const {
    return total_reassign_moves;
}

int32_t SomSpeciationStrategy::get_total_reassign_evictions() const {
    return total_reassign_evictions;
}

double SomSpeciationStrategy::get_som_reassign_seconds() const {
    return som_reassign_seconds;
}

void SomSpeciationStrategy::reassign(int32_t& moves, int32_t& evictions) {
    moves = 0;
    evictions = 0;

    // Current BMU of every living genome, unit by unit in stored order.
    vector<vector<int32_t>> new_unit(number_units);
    vector<bool> touched(number_units, false);
    vector<double> node_vector, edge_vector;
    for (int32_t u = 0; u < number_units; u++) {
        for (RNN_Genome* g : niches[u]->get_genomes()) {
            vector_space.encode_genome(g, node_vector, edge_vector);
            int32_t b = find_bmu(node_vector, edge_vector);
            new_unit[u].push_back(b);
            if (b != u) {
                moves++;
                touched[u] = true;
                touched[b] = true;
            }
        }
    }
    if (moves == 0) {
        return;
    }

    // Members of each touched unit after the move. Untouched units neither lose nor gain.
    vector<vector<RNN_Genome*>> members(number_units);
    vector<vector<RNN_Genome*>> old_genomes(number_units);
    for (int32_t u = 0; u < number_units; u++) {
        vector<RNN_Genome*> genomes = niches[u]->get_genomes();
        if (touched[u]) {
            old_genomes[u] = genomes;
        }
        for (size_t i = 0; i < genomes.size(); i++) {
            int32_t b = new_unit[u][i];
            if (touched[b]) {
                members[b].push_back(genomes[i]);
            }
        }
    }

    // Island has no remove, so a touched unit is rebuilt: a fresh Island filled best first, which
    // keeps the best `capacity` genomes and drops a worse exact duplicate, as Island always does.
    // Island::insert_genome stores copies, so the old genomes and Islands are freed afterwards
    // (Island has no destructor and never frees its genomes).
    vector<Island*> old_islands;
    for (int32_t t = 0; t < number_units; t++) {
        if (!touched[t]) {
            continue;
        }
        std::stable_sort(members[t].begin(), members[t].end(), [](RNN_Genome* a, RNN_Genome* b) {
            return a->get_fitness() < b->get_fitness();
        });
        Island* rebuilt = new Island(t, island_capacity(t));
        for (RNN_Genome* g : members[t]) {
            g->set_group_id(t);
            if (rebuilt->insert_genome(g) < 0) {
                evictions++;
            }
        }
        old_islands.push_back(niches[t]);
        niches[t] = rebuilt;
    }
    for (int32_t u = 0; u < number_units; u++) {
        for (RNN_Genome* g : old_genomes[u]) {
            delete g;
        }
    }
    for (Island* island : old_islands) {
        delete island;
    }
}

void SomSpeciationStrategy::set_borrow_capacity(bool borrow) {
    if (population_initialized) {
        Log::warning("SOM borrowing set after the population was initialised; ignored\n");
        return;
    }
    borrow_capacity = borrow;
    Log::info(
        "SOM empty-slot borrowing: %s\n", borrow_capacity
                                              ? "on (free slots of under-full units are shared, fittest first)"
                                              : "off (each unit holds at most its own capacity)"
    );
}

bool SomSpeciationStrategy::get_borrow_capacity() const {
    return borrow_capacity;
}

int32_t SomSpeciationStrategy::get_total_reclaims() const {
    return total_reclaims;
}

int32_t SomSpeciationStrategy::get_borrowed_slots() const {
    int32_t borrowed = 0;
    for (int32_t u = 0; u < (int32_t) niches.size(); u++) {
        borrowed += std::max(0, niches[u]->size() - unit_capacity[u]);
    }
    return borrowed;
}

int32_t SomSpeciationStrategy::island_capacity(int32_t unit) const {
    return borrow_capacity ? fill_size() : unit_capacity[unit];
}

vector<int32_t> SomSpeciationStrategy::borrow_keep_counts(
    const vector<vector<double>>& unit_fitness, const vector<int32_t>& capacity, int32_t population
) {
    size_t k = unit_fitness.size();
    vector<int32_t> keep(k, 0);
    int32_t guaranteed = 0;
    // (fitness, unit, rank) of every genome past its own unit's capacity.
    vector<std::tuple<double, int32_t, int32_t>> overflow;
    for (size_t u = 0; u < k; u++) {
        int32_t size = (int32_t) unit_fitness[u].size();
        int32_t own = std::min(size, std::max(0, capacity[u]));
        keep[u] = own;
        guaranteed += own;
        for (int32_t rank = own; rank < size; rank++) {
            overflow.emplace_back(unit_fitness[u][rank], (int32_t) u, rank);
        }
    }
    int32_t free_slots = std::max(0, population - guaranteed);
    if (overflow.empty() || free_slots == 0) {
        return keep;
    }
    // Tuple order: fitness, then unit, then rank. A unit's fitnesses are sorted, so the winners
    // of each unit are always its best overflow genomes and keep[u] stays a prefix.
    std::sort(overflow.begin(), overflow.end());
    int32_t winners = std::min(free_slots, (int32_t) overflow.size());
    for (int32_t i = 0; i < winners; i++) {
        keep[std::get<1>(overflow[i])]++;
    }
    return keep;
}

void SomSpeciationStrategy::enforce_population_cap(vector<std::pair<int32_t, int32_t>>& removed) {
    removed.clear();
    if (!borrow_capacity) {
        return;
    }
    int32_t living = number_living_genomes();
    if (living <= fill_size()) {
        return;
    }

    vector<vector<double>> unit_fitness(number_units);
    for (int32_t u = 0; u < number_units; u++) {
        for (RNN_Genome* g : niches[u]->get_genomes()) {  // Island keeps them best first
            unit_fitness[u].push_back(g->get_fitness());
        }
    }
    vector<int32_t> keep = borrow_keep_counts(unit_fitness, unit_capacity, fill_size());

    for (int32_t u = 0; u < number_units; u++) {
        vector<RNN_Genome*> genomes = niches[u]->get_genomes();
        if (keep[u] >= (int32_t) genomes.size()) {
            continue;
        }
        // Island has no remove: rebuild the unit with its kept prefix (insert stores copies).
        Island* rebuilt = new Island(u, island_capacity(u));
        for (int32_t i = 0; i < (int32_t) genomes.size(); i++) {
            if (i < keep[u]) {
                rebuilt->insert_genome(genomes[i]);
            } else {
                removed.push_back(std::make_pair(genomes[i]->get_generation_id(), u));
            }
        }
        for (RNN_Genome* g : genomes) {
            delete g;
        }
        delete niches[u];
        niches[u] = rebuilt;
    }
}

void SomSpeciationStrategy::write_population_snapshot() {
    if (population_log == NULL) {
        return;
    }
    for (int32_t u = 0; u < number_units; u++) {
        vector<RNN_Genome*> genomes = niches[u]->get_genomes();
        for (RNN_Genome* g : genomes) {
            (*population_log) << evaluated_genomes << "," << u << "," << genomes.size() << "," << unit_capacity[u]
                              << "," << g->get_generation_id() << "," << g->get_fitness() << ","
                              << g->get_number_weights() << "\n";
        }
    }
    population_log->flush();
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

namespace {

// Hop distance of every niche from `from` along the topology's out-edges (0 for from, -1 unreachable).
vector<int32_t> topology_hops_from(const NicheTopology& topology, int32_t from) {
    vector<int32_t> hops((size_t) topology.size(), -1);
    std::queue<int32_t> frontier;
    hops[from] = 0;
    frontier.push(from);
    while (!frontier.empty()) {
        int32_t u = frontier.front();
        frontier.pop();
        for (int32_t v : topology.neighbors(u)) {
            if (hops[v] < 0) {
                hops[v] = hops[u] + 1;
                frontier.push(v);
            }
        }
    }
    return hops;
}

// Grid of a "lattice w h r mode" topology, from its canonical name; false for any other topology.
bool parse_lattice_name(const string& name, int32_t& width, int32_t& height, int32_t& radius, bool& wrap) {
    istringstream in(name);
    string kind, mode;
    in >> kind;
    if (kind != "lattice") {
        return false;
    }
    in >> width >> height >> radius >> mode;
    wrap = mode != "bounded";
    return !in.fail();
}

}  // namespace

vector<int32_t> SomSpeciationStrategy::topology_pool_units(
    const NicheTopology& topology, int32_t target, const vector<int32_t>& unit_sizes, bool widen, bool* widened,
    vector<int32_t>* hops_from_target
) {
    int32_t k = topology.size();
    if (widened != NULL) {
        *widened = false;
    }
    vector<int32_t> hops = topology_hops_from(topology, target);
    if (hops_from_target != NULL) {
        *hops_from_target = hops;
    }
    auto occupied = [&unit_sizes](int32_t u) { return u < (int32_t) unit_sizes.size() && unit_sizes[u] > 0; };

    vector<int32_t> pool;
    for (int32_t u : topology.neighbors(target)) {
        if (occupied(u)) {
            pool.push_back(u);
        }
    }
    if (!pool.empty() || !widen) {
        return pool;
    }

    // Widen: the distance that orders the steps. A lattice steps its radius on the unit grid
    // (r+1, r+2, ..., as mating_pool_units), any other topology its own hops (2, 3, ...).
    vector<int32_t> step = hops;
    int32_t width = 0, height = 0, radius = 0;
    bool wrap = true;
    if (parse_lattice_name(topology.name(), width, height, radius, wrap) && width * height == k) {
        for (int32_t u = 0; u < k; u++) {
            step[u] = lattice_manhattan(target, u, width, height, wrap);
        }
    }
    // The smallest step holding an occupied unit; every occupied neighbour is already excluded.
    int32_t reach = -1;
    for (int32_t u = 0; u < k; u++) {
        if (u != target && occupied(u) && step[u] >= 1 && (reach < 0 || step[u] < reach)) {
            reach = step[u];
        }
    }
    if (reach < 0) {
        return pool;  // no occupied unit reachable
    }
    for (int32_t u = 0; u < k; u++) {
        if (u != target && occupied(u) && step[u] >= 1 && step[u] <= reach) {
            pool.push_back(u);
        }
    }
    if (widened != NULL) {
        *widened = true;
    }
    return pool;
}

int32_t SomSpeciationStrategy::lattice_diameter() const {
    return wraparound ? (grid_height / 2 + grid_width / 2) : (grid_height - 1 + grid_width - 1);
}

bool SomSpeciationStrategy::legacy_empty_pool() const {
    // The pre-T3 loop ran r = radius .. max(diameter, 1), so it never ran for a larger radius.
    return mating_radius > std::max(lattice_diameter(), 1);
}

void SomSpeciationStrategy::build_default_topology() {
    // lattice is width first, as units are (row = index / width).
    vector<string> spec = {
        "lattice", to_string(grid_width), to_string(grid_height), to_string(mating_radius),
        wraparound ? "wrap" : "bounded"
    };
    delete mating_topology;
    mating_topology = new NicheTopology(NicheTopology::build(spec, number_units));
    if (number_units > 1 && legacy_empty_pool()) {
        Log::warning(
            "SOM mating radius %d exceeds the lattice diameter %d: the mating pool is always empty, so every "
            "inter-unit draw takes the fallback (as before T3). --som_mating_topology lattice %d %d %d %s "
            "would pool every other unit instead.\n",
            mating_radius, lattice_diameter(), grid_width, grid_height, mating_radius, wraparound ? "wrap" : "bounded"
        );
    }
}

void SomSpeciationStrategy::set_parent_selection(int32_t radius, SomPartnerRule rule, bool wrap) {
    if (radius < 1) {
        Log::fatal("SOM mating radius must be >= 1 (got %d)\n", radius);
        exit(1);
    }
    mating_radius = radius;
    partner_rule = rule;
    wraparound = wrap;
    if (!explicit_topology) {
        build_default_topology();
    }
    Log::info(
        "SOM parent selection: mating radius %d, partner %s, lattice %s, mating topology %s\n", mating_radius,
        partner_rule == SOM_PARTNER_BEST ? "best of a random pool unit" : "random pool member",
        wraparound ? "torus" : "bounded grid", get_mating_topology().name().c_str()
    );
}

void SomSpeciationStrategy::set_mating_topology(const vector<string>& spec, uint32_t seed) {
    NicheTopology* topology = new NicheTopology(NicheTopology::build(spec, number_units, seed));
    delete mating_topology;
    mating_topology = topology;
    explicit_topology = true;
    Log::info(
        "SOM mating topology: %s (%d units, %ld directed edges%s)\n", mating_topology->name().c_str(), number_units,
        (long) mating_topology->edge_count(), mating_topology->name().compare(0, 6, "random") == 0
            ? (", seed " + to_string(seed)).c_str()
            : ""
    );
}

const NicheTopology& SomSpeciationStrategy::get_mating_topology() {
    if (mating_topology == NULL) {
        build_default_topology();
    }
    return *mating_topology;
}

void SomSpeciationStrategy::set_topology_fallback(SomTopologyFallback fallback) {
    topology_fallback = fallback;
    Log::info("SOM topology fallback: %s\n", topology_fallback_name(fallback));
}

SomTopologyFallback SomSpeciationStrategy::get_topology_fallback() const {
    return topology_fallback;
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

int32_t SomSpeciationStrategy::get_count_fallback_intra() const {
    return count_fallback_intra;
}

void SomSpeciationStrategy::initialize_population(function<void(int32_t, RNN_Genome*)>& /*mutate*/) {
    units.assign((size_t) number_units, SomUnit());
    niches.clear();
    niches.reserve((size_t) number_units);
    for (int32_t i = 0; i < number_units; i++) {
        niches.push_back(new Island(i, island_capacity(i)));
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
    start_time = som_clock::now();  // wall clock for the logs starts with the run

    Log::info(
        "SOM population initialized: %d niches, node_vector_size=%zu edge_vector_size=%zu, prototypes = seed "
        "+ U(-%f, %f), som_seed=%u (%s)\n",
        number_units, vector_space.get_node_vector_size(), vector_space.get_edge_vector_size(), prototype_noise,
        prototype_noise, som_seed, som_seed_source.c_str()
    );
}

void SomSpeciationStrategy::set_distance_mode(SomDistanceMode mode) {
    if (population_initialized) {
        Log::warning("SOM distance mode set after the population was initialised; ignored\n");
        return;
    }
    if (!vector_space.set_distance_mode(mode)) {
        return;
    }
    Log::info("SOM distance mode: %s\n", SomVectorSpace::distance_mode_name(mode));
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

string SomSpeciationStrategy::get_seed_information() const {
    return "som," + std::to_string(som_seed) + "," + som_seed_source + "\n";
}

void SomSpeciationStrategy::set_prototype_initialization(double noise, uint32_t seed, string source) {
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
    som_seed_source = source;
}

const vector<SomUnit>& SomSpeciationStrategy::get_units() const {
    return units;
}

int32_t SomSpeciationStrategy::get_unit_size(int32_t unit) const {
    return niches[unit]->size();
}

vector<RNN_Genome*> SomSpeciationStrategy::get_unit_genomes(int32_t unit) const {
    return niches[unit]->get_genomes();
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

double SomSpeciationStrategy::current_alpha() const {
    if (learning_rate_decay > 0.0) {
        return learning_rate * std::exp(-(double) evaluated_genomes * learning_rate_decay);
    }
    return learning_rate;
}

double SomSpeciationStrategy::current_sigma() const {
    double sigma = neighborhood_radius;
    if (radius_decay > 0.0) {
        sigma = neighborhood_radius * std::exp(-(double) evaluated_genomes * radius_decay);
    }
    return std::max(sigma, 1e-8);
}

void SomSpeciationStrategy::update_neighborhood(
    int32_t bmu, const vector<double>& node_vector, const vector<double>& edge_vector
) {
    double alpha = current_alpha();
    double sigma = current_sigma();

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
        Log::debug(
            "SOM catalog compressed at evaluated=%d (node_size=%zu edge_size=%zu)\n", evaluated_genomes,
            vector_space.get_node_vector_size(), vector_space.get_edge_vector_size()
        );
    }
}

SomMapHealth SomSpeciationStrategy::compute_map_health() const {
    SomMapHealth health = {0, 0, 0.0, 0.0, 0.0, 0.0};
    int32_t largest = 0;
    for (int32_t u = 0; u < number_units; u++) {
        int32_t size = niches[u]->size();
        health.living += size;
        if (size > 0) {
            health.occupied_units++;
        }
        largest = std::max(largest, size);
    }
    if (health.living == 0) {
        return health;
    }
    health.max_unit_share = (double) largest / health.living;

    int32_t topographic_errors = 0;
    int32_t misfiled = 0;
    vector<double> node_vector, edge_vector;
    for (int32_t u = 0; u < number_units; u++) {
        for (RNN_Genome* g : niches[u]->get_genomes()) {
            vector_space.encode_genome(g, node_vector, edge_vector);
            int32_t first = -1, second = -1;
            double first_distance = 0.0, second_distance = 0.0;
            for (int32_t i = 0; i < number_units; i++) {
                double d = vector_space.distance(units[i], node_vector, edge_vector);
                if (first < 0 || d < first_distance) {
                    second = first;
                    second_distance = first_distance;
                    first = i;
                    first_distance = d;
                } else if (second < 0 || d < second_distance) {
                    second = i;
                    second_distance = d;
                }
            }
            health.quantisation_error += first_distance;
            // Neighbours share an edge of the lattice (Manhattan 1), the same metric as the mating radius.
            if (second >= 0 && lattice_manhattan(first, second, grid_width, grid_height, wraparound) > 1) {
                topographic_errors++;
            }
            if (first != u) {
                misfiled++;
            }
        }
    }
    health.quantisation_error /= health.living;
    health.topographic_error = (double) topographic_errors / health.living;
    health.misfiled_share = (double) misfiled / health.living;
    return health;
}

void SomSpeciationStrategy::write_map_health() {
    som_clock::time_point started = som_clock::now();
    SomMapHealth health = compute_map_health();
    som_health_seconds += seconds_since(started);

    double wall = seconds_since(start_time);
    double som_seconds = som_insert_seconds + som_select_seconds + som_health_seconds + som_reassign_seconds;
    double mean_node = window_inserts > 0 ? window_node_distance / window_inserts : 0.0;
    double mean_edge = window_inserts > 0 ? window_edge_distance / window_inserts : 0.0;

    (*map_log) << evaluated_genomes << "," << wall << "," << health.living << "," << health.occupied_units << ","
               << health.max_unit_share << "," << health.quantisation_error << "," << health.topographic_error << ","
               << health.misfiled_share << "," << window_inserts << "," << window_migrations << ","
               << window_evictions << "," << window_rejected << "," << window_reassign_moves << ","
               << window_reassign_evictions << "," << mean_node << "," << mean_edge << ","
               << vector_space.get_node_vector_size() << ","
               << vector_space.get_edge_vector_size() << "," << current_alpha() << "," << current_sigma() << ","
               << som_insert_seconds << "," << som_select_seconds << "," << som_health_seconds << ","
               << som_reassign_seconds << "," << (wall > 0.0 ? som_seconds / wall : 0.0) << ","
               << get_borrowed_slots() << "," << window_reclaims << std::endl;
    write_population_snapshot();

    Log::info(
        "SOM map at %d inserts: %d of %d units occupied, largest unit %.0f%% of %d genomes, QE=%f TE=%f, "
        "SOM time %.1f%% of wall\n",
        evaluated_genomes, health.occupied_units, number_units, 100.0 * health.max_unit_share, health.living,
        health.quantisation_error, health.topographic_error, wall > 0.0 ? 100.0 * som_seconds / wall : 0.0
    );

    window_inserts = 0;
    window_migrations = 0;
    window_evictions = 0;
    window_rejected = 0;
    window_reassign_moves = 0;
    window_reassign_evictions = 0;
    window_reclaims = 0;
    window_node_distance = 0.0;
    window_edge_distance = 0.0;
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

    // How the genome was bred. Its group id still holds the unit it was bred for.
    SomGenerationRecord record = {SOM_OP_UNKNOWN, genome->get_group_id(), -1, -1, SOM_REASON_NONE};
    auto found = pending.find(genome->get_generation_id());
    if (found != pending.end()) {
        record = found->second;
        pending.erase(found);
    }

    // G15: the SOM's own work on insert (catalogue, encode, BMU, update; compress below).
    som_clock::time_point som_started = som_clock::now();
    bool grew = vector_space.expand_from_genome(genome, units);
    if (grew) {
        Log::debug(
            "SOM catalog grew on insert (node_size=%zu edge_size=%zu)\n", vector_space.get_node_vector_size(),
            vector_space.get_edge_vector_size()
        );
    }

    vector<double> node_vector, edge_vector;
    vector_space.encode_genome(genome, node_vector, edge_vector);

    int32_t bmu = find_bmu(node_vector, edge_vector);
    // Both blocks separately, to see how much of the distance each contributes.
    double bmu_node_distance = vector_space.node_distance(units[bmu].node_vector, node_vector);
    double bmu_edge_distance = vector_space.edge_distance(units[bmu].edge_vector, edge_vector);
    double bmu_distance = vector_space.combine(bmu_node_distance, bmu_edge_distance);

    update_neighborhood(bmu, node_vector, edge_vector);
    double insert_seconds = seconds_since(som_started);

    // G16: per-insert lines are debug only; the genome log replaces them.
    Log::debug(
        "SOM insert: BMU=%d (row=%d col=%d) distance=%f (node=%f edge=%f) fitness=%f\n", bmu, row_of(bmu),
        col_of(bmu), bmu_distance, bmu_node_distance, bmu_edge_distance, genome->get_fitness()
    );

    // What the unit holds before the insert, to tell evictions and duplicate replacements apart.
    Island* niche = niches[bmu];
    bool unit_was_full = niche->size() >= island_capacity(bmu);
    double worst_before = niche->size() > 0 ? niche->get_worst_fitness() : EXAMM_MAX_DOUBLE;
    vector<std::pair<int32_t, string>> before;
    for (RNN_Genome* g : niche->get_genomes()) {
        before.push_back(std::make_pair(g->get_generation_id(), g->get_structural_hash()));
    }

    genome->set_group_id(bmu);
    int32_t insert_position = niche->insert_genome(genome);
    Log::debug("SOM niche %d: insert position %d\n", bmu, insert_position);

    // Kept or not, and why.
    const char* reason = "kept";
    int32_t removed_id = -1;
    if (insert_position < 0) {
        reason = (unit_was_full && genome->get_fitness() >= worst_before) ? "rejected_worse" : "rejected_duplicate";
        total_rejected++;
        window_rejected++;
    } else {
        vector<RNN_Genome*> after = niche->get_genomes();
        for (const auto& entry : before) {
            bool present = false;
            for (RNN_Genome* g : after) {
                if (g->get_generation_id() == entry.first) {
                    present = true;
                    break;
                }
            }
            if (!present) {
                removed_id = entry.first;
                if (entry.second == genome->get_structural_hash()) {
                    reason = "kept_replaced_duplicate";
                } else {
                    reason = "kept_evicted";
                    total_evictions++;
                    window_evictions++;
                }
                break;
            }
        }
    }
    niche = NULL;  // enforce_population_cap() may rebuild the unit

    // G20: with borrowing, units hold up to N, so the total is capped here instead. The genome
    // dropped is the worst borrowed one: the new genome itself (not kept), one of its own unit
    // (an ordinary eviction), or one borrowing in another unit (a slot reclaimed).
    if (borrow_capacity && insert_position >= 0) {
        vector<std::pair<int32_t, int32_t>> trimmed;
        enforce_population_cap(trimmed);
        for (const auto& entry : trimmed) {
            if (entry.first == genome->get_generation_id()) {
                reason = "rejected_worse";
                insert_position = -1;
                removed_id = -1;
                total_rejected++;
                window_rejected++;
                break;
            }
        }
        if (insert_position >= 0 && !trimmed.empty() && removed_id < 0) {
            removed_id = trimmed[0].first;
            if (trimmed[0].second == bmu) {
                reason = "kept_evicted";
                total_evictions++;
                window_evictions++;
            } else {
                reason = "kept_reclaimed";
                total_reclaims++;
                window_reclaims++;
            }
        }
    }

    bool migrated = record.target_unit >= 0 && record.target_unit != bmu;
    if (migrated) {
        total_migrations++;
        window_migrations++;
    }
    window_inserts++;
    window_node_distance += bmu_node_distance;
    window_edge_distance += bmu_edge_distance;

    som_started = som_clock::now();
    maybe_compress();
    insert_seconds += seconds_since(som_started);
    som_insert_seconds += insert_seconds;

    // G8: the map has moved, so every genome goes to its current BMU (unless sticky).
    int32_t reassign_moves = 0, reassign_evictions = 0;
    double reassign_seconds = 0.0;
    if (reassign_membership) {
        som_started = som_clock::now();
        reassign(reassign_moves, reassign_evictions);
        reassign_seconds = seconds_since(som_started);
        som_reassign_seconds += reassign_seconds;
        total_reassign_moves += reassign_moves;
        total_reassign_evictions += reassign_evictions;
        window_reassign_moves += reassign_moves;
        window_reassign_evictions += reassign_evictions;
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
        (*genome_log) << evaluated_genomes << "," << genome->get_generation_id() << "," << parents << ","
                      << operator_name(record.op) << "," << generated_by << "," << record.target_unit << ","
                      << record.partner_unit << "," << bmu << "," << row_of(bmu) << "," << col_of(bmu) << ","
                      << (migrated ? 1 : 0) << "," << bmu_node_distance << "," << bmu_edge_distance << ","
                      << bmu_distance << "," << genome->get_bp_time_milliseconds() << ","
                      << genome->get_bp_iterations() << "," << genome->get_fitness() << ","
                      << genome->get_enabled_node_count() << "," << genome->get_enabled_edge_count() << ","
                      << genome->get_enabled_recurrent_edge_count() << "," << genome->get_number_weights() << ","
                      << insert_position << "," << (insert_position >= 0 ? 1 : 0) << "," << reason << ","
                      << removed_id << "," << (new_global_best ? 1 : 0) << ","
                      << (long) (1000.0 * seconds_since(start_time)) << "," << (long) (1e6 * insert_seconds)
                      << "," << reassign_moves << "," << reassign_evictions << "," << (long) (1e6 * reassign_seconds)
                      << "," << record.partner_hops << "," << fallback_reason_name(record.fallback) << "\n";
        genome_log->flush();
    }

    if (map_log != NULL && health_interval > 0 && evaluated_genomes % health_interval == 0) {
        write_map_health();
    }

    last_bmu = bmu;
    if (!viz_directory.empty() && viz_interval > 0 && evaluated_genomes % viz_interval == 0) {
        write_som_viz();
    }

    if (insert_position == 0) {
        return new_global_best ? 0 : 1;
    }
    return insert_position;
}

RNN_Genome* SomSpeciationStrategy::copy_partner(
    int32_t target_unit, uniform_real_distribution<double>& rng_0_1, minstd_rand0& generator, int32_t& partner_unit,
    int32_t& partner_hops, bool& widened
) {
    // G2, T3: the partner comes from the occupied neighbours of the target in the mating
    // topology; under the widen fallback the pool grows until a unit is occupied.
    partner_unit = -1;
    partner_hops = -1;
    widened = false;
    vector<int32_t> hops;
    som_clock::time_point started = som_clock::now();
    vector<int32_t> pool;
    if (explicit_topology || !legacy_empty_pool()) {
        pool = topology_pool_units(
            get_mating_topology(), target_unit, unit_sizes(), topology_fallback == SOM_FALLBACK_WIDEN, &widened, &hops
        );
    }
    som_select_seconds += seconds_since(started);
    if (pool.empty()) {
        return NULL;
    }
    if (widened) {
        count_pool_widened++;
    }

    if (partner_rule == SOM_PARTNER_BEST) {
        // Island rule (ablation): best genome of a random unit in the pool.
        int32_t unit = pool[std::min((int32_t) (rng_0_1(generator) * pool.size()), (int32_t) pool.size() - 1)];
        partner_unit = unit;
        partner_hops = hops[unit];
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
            partner_unit = unit;
            partner_hops = hops[unit];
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
    function<void(int32_t, RNN_Genome*)>& mutate, function<RNN_Genome*(RNN_Genome*, RNN_Genome*)>& crossover,
    SomGenerationRecord& record
) {
    // The target unit is occupied (next_occupied_unit). Units no longer need to be full to
    // breed (G3c): intra crossover needs two genomes in the unit, inter crossover one plus a
    // partner in the mating pool.
    enum { OP_MUTATION, OP_INTRA, OP_INTER } op;
    Island* niche = niches[target_unit];
    RNN_Genome* genome = NULL;
    bool no_partner = false;    // crossover drawn, no partner -> mutation
    bool fallback_intra = false;  // inter drawn, no partner -> intra crossover (intra fallback)
    double r = rng_0_1(generator);

    RNN_Genome* partner = NULL;
    int32_t partner_unit = -1, partner_hops = -1;
    bool widened = false;
    if (r < mutation_rate) {
        op = OP_MUTATION;
    } else if (r < intra_niche_crossover_rate && niche->size() >= 2) {
        op = OP_INTRA;
    } else {
        // Inter crossover, or intra drawn with only one genome at home (as in the toy).
        partner = copy_partner(target_unit, rng_0_1, generator, partner_unit, partner_hops, widened);
        if (partner != NULL) {
            op = OP_INTER;
        } else if (topology_fallback == SOM_FALLBACK_INTRA && niche->size() >= 2) {
            op = OP_INTRA;
            fallback_intra = true;
        } else {
            // widen found no occupied unit anywhere, the mutation fallback, or intra with one genome.
            op = OP_MUTATION;
            no_partner = true;
        }
    }

    record.target_unit = target_unit;
    record.partner_unit = partner_unit;
    record.partner_hops = partner_hops;
    if (op == OP_MUTATION) {
        record.op = no_partner ? SOM_OP_NO_PARTNER : SOM_OP_MUTATION;
    } else {
        record.op = op == OP_INTRA ? SOM_OP_INTRA : SOM_OP_INTER;
    }
    if (widened) {
        record.fallback = SOM_REASON_WIDENED;
    } else if (fallback_intra) {
        record.fallback = SOM_REASON_INTRA;
    } else if (no_partner) {
        record.fallback = SOM_REASON_MUTATION;
    } else {
        record.fallback = SOM_REASON_NONE;
    }

    if (op == OP_MUTATION) {
        Log::debug("SOM niche %d: mutation%s\n", target_unit, no_partner ? " (no crossover partner)" : "");
        niche->copy_random_genome(rng_0_1, generator, &genome);
        mutate(num_mutations, genome);
    } else if (op == OP_INTRA) {
        Log::debug("SOM niche %d: intra-niche crossover%s\n", target_unit, fallback_intra ? " (no crossover partner)" : "");
        RNN_Genome *parent1 = NULL, *parent2 = NULL;
        niche->copy_two_random_genomes(rng_0_1, generator, &parent1, &parent2);
        genome = crossover(parent1, parent2);
        delete parent1;
        delete parent2;
    } else {
        Log::debug("SOM niche %d: inter-niche crossover with unit %d\n", target_unit, partner_unit);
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
            if (fallback_intra) {
                count_fallback_intra++;
            }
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
    som_clock::time_point select_started = som_clock::now();
    int32_t target_unit = is_filling() ? -1 : next_occupied_unit();
    som_select_seconds += seconds_since(select_started);

    SomGenerationRecord record = {SOM_OP_FILL, -1, -1, -1, SOM_REASON_NONE};
    if (target_unit < 0) {
        new_genome = generate_for_filling(rng_0_1, generator, mutate);
    } else {
        new_genome = generate_for_unit(target_unit, rng_0_1, generator, mutate, crossover, record);
    }

    if (new_genome == NULL) {
        Log::debug("SOM niche %d: regenerate after null genome\n", target_unit);
        return generate_genome(rng_0_1, generator, mutate, crossover);
    }

    generated_genomes++;
    new_genome->set_generation_id(generated_genomes);
    if (target_unit >= 0) {
        niches[target_unit]->set_latest_generation_id(generated_genomes);
    }
    // The unit it was bred for (-1 while filling); insert_genome moves it to its BMU.
    new_genome->set_group_id(target_unit);
    // Kept until the genome comes back evaluated. Genomes still out at the end of the run
    // leave an entry each, at most one per worker.
    pending[generated_genomes] = record;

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

void SomSpeciationStrategy::log_run_summary() const {
    Log::info(
        "SOM Strategy: mating topology %s, fallback %s; mutations %d, intra crossovers %d (%d intra fallbacks), inter "
        "crossovers %d, no-partner mutations %d, widened pools %d\n",
        mating_topology != NULL ? mating_topology->name().c_str() : "(default lattice, not built)",
        topology_fallback_name(topology_fallback), count_mutation, count_intra_crossover, count_fallback_intra,
        count_inter_crossover, count_no_partner, count_pool_widened
    );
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
    header.append(",Mutations,Intra_Crossovers,Inter_Crossovers,No_Partner_Mutations,Pool_Widenings,Fallback_Intra");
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
                 to_string(count_pool_widened) + "," + to_string(count_fallback_intra));
    return value;
}

string SomSpeciationStrategy::get_size_information_headers() {
    string header;
    for (int32_t i = 0; i < number_units; i++) {
        append_genome_metric_headers(header, "Unit_" + to_string(i) + "_", possible_node_types);
        append_genome_metric_headers(header, "Unit_" + to_string(i) + "_Best_Genome_", possible_node_types);
    }
    append_genome_metric_headers(header, "Global_Best_Genome_", possible_node_types);
    return header;
}

string SomSpeciationStrategy::get_size_information_values() {
    ostringstream out;
    for (int32_t i = 0; i < number_units; i++) {
        append_group_metric_values(out, niches[i]->get_genomes(), possible_node_types);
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
        append_genome_metric_headers(header, "Unit_" + to_string(i) + "_Best_Genome_", possible_node_types);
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
    append_genome_metric_headers(header, "Global_Best_Genome_", possible_node_types);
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
    append_genome_metric_headers(header, "Generated_Genome_", possible_node_types);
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
