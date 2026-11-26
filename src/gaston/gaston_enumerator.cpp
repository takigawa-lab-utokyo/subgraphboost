// Pattern enumeration with GASTON.  The objective, the bound, the threshold
// search and the report are shared with the gSpan enumerator.
#include "subgraphboost/gaston_enumerator.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <istream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "subgraphboost/graph_reader.h"
#include "subgraphboost/packed_counts.h"
#include "subgraphboost/sample_stats.h"
#include "subgraphboost/split_search.h"
#include "database.h"
#include "graphstate.h"
#include "gspan.h"
#include "reset.h"
#include "path.h"
#include "patterngraph.h"
namespace subgraphboost {
namespace {
std::mutex gaston_mutex;
struct PatternRep {
  std::vector<int> labels;
  std::vector<int> edge_u, edge_v, edge_label;
};

struct Corpus {
  std::vector<InputGraph> graphs;  // GASTON input form
};

static Corpus make_corpus(const vector<Graph>& gdata) {
  Corpus corpus;
  corpus.graphs.resize(gdata.size());
  for (std::size_t gid = 0; gid < gdata.size(); ++gid) {
    const Graph& g = gdata[gid];
    InputGraph& out = corpus.graphs[gid];
    out.nodelabels.assign(g.label.begin(), g.label.begin() + g.size());
    std::vector<std::pair<int, InputEdge>> edges;
    for (std::size_t v = 0; v < g.size(); ++v) {
      if (out.nodelabels[v] < 0)
        throw std::runtime_error(
            "node labels must be nonnegative 32-bit integers");
      for (std::size_t k = 0; k < g[v].size(); ++k) {
        const Edge& e = g[v][k];
        if (e.id % 2 == 0) {
          if (e.labels.y < 0)
            throw std::runtime_error(
                "edge labels must be nonnegative 32-bit integers");
          if (e.to == static_cast<int>(v))
            throw std::runtime_error("self-loops are not supported");
          InputEdge ie;
          ie.from = static_cast<int>(v);
          ie.to = e.to;
          ie.label = e.labels.y;
          edges.push_back(std::make_pair(e.id, ie));
        }
      }
    }
    std::sort(
        edges.begin(), edges.end(),
        [](const std::pair<int, InputEdge>& a,
           const std::pair<int, InputEdge>& b) { return a.first < b.first; });
    for (std::size_t k = 0; k < edges.size(); ++k)
      out.edges.push_back(edges[k].second);
    // Simple graphs only: the count identifies an image by its node pairs.
    std::set<std::pair<int, int>> seen;
    for (std::size_t k = 0; k < out.edges.size(); ++k) {
      const int a = std::min(out.edges[k].from, out.edges[k].to);
      const int b = std::max(out.edges[k].from, out.edges[k].to);
      if (!seen.insert(std::make_pair(a, b)).second)
        throw std::runtime_error("parallel edges are not supported");
    }
  }
  return corpus;
}

static void scan_rm_path(const vector<DFSCode>& pat, vector<int>& idx) {
  int prev = -1;
  for (int i = static_cast<int>(pat.size()) - 1; i >= 0; --i) {
    if (pat[i].time.a < pat[i].time.b) {
      if (prev == pat[i].time.b || prev == -1) {
        idx.push_back(i);
        prev = pat[i].time.a;
      }
    }
  }
}

static void min_code_grow(vector<DFSCode>& comp, Graph& g, Tracers& tracers) {
  vector<int> rm_path_index;
  scan_rm_path(comp, rm_path_index);
  int minlabel = comp[0].labels.x;
  int maxtoc = comp[rm_path_index[0]].time.b;
  vector<VertexPair> vpairs(comp.size());
  map<Pair, Tracers> b_heap, f_heap;
  EdgeTracer* tracer;
  EdgeTracer cursor;
  Pair pkey;
  for (Tracers::iterator it = tracers.begin(); it != tracers.end(); ++it) {
    tracer = &(*it);
    vector<bool> discovered(g.size());
    vector<bool> tested(g.num_of_edges);
    for (int i = static_cast<int>(vpairs.size()) - 1; i >= 0;
         --i, tracer = tracer->predec) {
      vpairs[i] = tracer->vpair;
      tested[vpairs[i].id] = true;
      discovered[vpairs[i].a] = discovered[vpairs[i].b] = true;
    }
    Pair& rm_vpair = vpairs[rm_path_index[0]];
    for (unsigned int i = 0; i < g[rm_vpair.b].size(); ++i) {
      Edge& added_edge = g[rm_vpair.b][i];
      for (unsigned int j = 1; j < rm_path_index.size(); ++j) {
        int idx = rm_path_index[j];
        if (tested[added_edge.id]) continue;
        if (vpairs[idx].a != added_edge.to) continue;
        if (comp[idx].labels <= added_edge.labels.reverse()) {
          pkey.set(comp[idx].time.a, added_edge.labels.y);
          cursor.set(rm_vpair.b, added_edge.to, added_edge.id, &(*it));
          b_heap[pkey].push_back(cursor);
        }
      }
      if (minlabel > added_edge.labels.z || discovered[added_edge.to]) continue;
      pkey.set(added_edge.labels.y, added_edge.labels.z);
      cursor.set(rm_vpair.b, added_edge.to, added_edge.id, &(*it));
      f_heap[pkey].push_back(cursor);
    }
  }
  DFSCode dcode;
  map<Pair, Tracers>::iterator b_it = b_heap.begin();
  if (b_it != b_heap.end()) {
    dcode.labels = Triplet(-1, b_it->first.b, -1);
    dcode.time.set(maxtoc, b_it->first.a);
    comp.push_back(dcode);
    min_code_grow(comp, g, b_it->second);
    return;
  }
  map<Pair, Tracers>::iterator f_it = f_heap.begin();
  if (f_it != f_heap.end()) {
    dcode.labels = Triplet(-1, f_it->first.a, f_it->first.b);
    dcode.time.set(maxtoc, maxtoc + 1);
    comp.push_back(dcode);
    min_code_grow(comp, g, f_it->second);
    return;
  }
  map<Pair, Tracers> ff_heap;
  int from = -1;
  for (unsigned int j = 0; j < rm_path_index.size(); ++j) {
    int i = rm_path_index[j];
    for (Tracers::iterator it = tracers.begin(); it != tracers.end(); ++it) {
      tracer = &(*it);
      vector<bool> discovered(g.size());
      vector<bool> tested(g.num_of_edges);
      for (int k = static_cast<int>(vpairs.size()) - 1; k >= 0;
           --k, tracer = tracer->predec) {
        vpairs[k] = tracer->vpair;
        tested[vpairs[k].id] = true;
        discovered[vpairs[k].a] = discovered[vpairs[k].b] = true;
      }
      Pair& from_vpair = vpairs[i];
      for (unsigned int k = 0; k < g[from_vpair.a].size(); ++k) {
        Edge& added_edge = g[from_vpair.a][k];
        if (minlabel > added_edge.labels.z || discovered[added_edge.to])
          continue;
        if (comp[i].labels <= added_edge.labels) {
          from = comp[i].time.a;
          pkey.set(added_edge.labels.y, added_edge.labels.z);
          cursor.set(from_vpair.a, added_edge.to, added_edge.id, &(*it));
          ff_heap[pkey].push_back(cursor);
        }
      }
    }
    if (from != -1) break;
  }
  map<Pair, Tracers>::iterator ff_it = ff_heap.begin();
  if (ff_it != ff_heap.end()) {
    dcode.labels = Triplet(-1, ff_it->first.a, ff_it->first.b);
    dcode.time.set(from, maxtoc + 1);
    comp.push_back(dcode);
    min_code_grow(comp, g, ff_it->second);
  }
}

static vector<DFSCode> min_dfs_code(const PatternRep& rep) {
  Graph g;
  g.resize(rep.labels.size());
  for (std::size_t v = 0; v < rep.labels.size(); ++v)
    g.label[v] = rep.labels[v];
  Edge edge;
  int eid = 0;
  for (std::size_t k = 0; k < rep.edge_u.size(); ++k) {
    const int a = rep.edge_u[k], b = rep.edge_v[k];
    edge.to = b;
    edge.labels = Triplet(rep.labels[a], rep.edge_label[k], rep.labels[b]);
    edge.id = eid++;
    g[a].push_back(edge);
    edge.to = a;
    edge.labels = edge.labels.reverse();
    edge.id = eid++;
    g[b].push_back(edge);
  }
  g.num_of_edges = eid;
  map<Triplet, Tracers> heap;
  EdgeTracer cursor;
  for (unsigned int v = 0; v < g.size(); ++v)
    for (vector<Edge>::iterator e = g[v].begin(); e != g[v].end(); ++e)
      if (e->labels.x <= e->labels.z) {
        cursor.set(v, e->to, e->id, 0);
        heap[e->labels].push_back(cursor);
      }
  vector<DFSCode> comp(1);
  map<Triplet, Tracers>::iterator it = heap.begin();
  comp[0].labels = it->first;
  comp[0].time.set(0, 1);
  if (rep.edge_u.size() > 1) min_code_grow(comp, g, it->second);
  if (comp.size() != rep.edge_u.size())
    throw std::runtime_error("minimum DFS code does not cover the pattern");
  return comp;
}

// Order in which the gSpan enumerator visits canonical codes: the preorder of its
// search tree, i.e. DFS-lexicographic order.  Root edges by (x, y, z); among
// extensions of one prefix, backward edges (to smaller target first, then edge
// label) precede forward edges (deeper source first, then edge label, then
// node label); a prefix precedes its extensions.
static int extension_order(const DFSCode& x, const DFSCode& y, bool root) {
  if (root) {
    if (x.labels.x != y.labels.x) return x.labels.x < y.labels.x ? -1 : 1;
    if (x.labels.y != y.labels.y) return x.labels.y < y.labels.y ? -1 : 1;
    if (x.labels.z != y.labels.z) return x.labels.z < y.labels.z ? -1 : 1;
    return 0;
  }
  const bool xb = x.time.a > x.time.b, yb = y.time.a > y.time.b;
  if (xb != yb) return xb ? -1 : 1;
  if (xb) {
    if (x.time.b != y.time.b) return x.time.b < y.time.b ? -1 : 1;
    if (x.labels.y != y.labels.y) return x.labels.y < y.labels.y ? -1 : 1;
    return 0;
  }
  if (x.time.a != y.time.a) return x.time.a > y.time.a ? -1 : 1;
  if (x.labels.y != y.labels.y) return x.labels.y < y.labels.y ? -1 : 1;
  if (x.labels.z != y.labels.z) return x.labels.z < y.labels.z ? -1 : 1;
  return 0;
}

static bool gspan_visits_before(const vector<DFSCode>& a,
                                const vector<DFSCode>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    const int c = extension_order(a[i], b[i], i == 0);
    if (c) return c < 0;
  }
  return a.size() < b.size();
}

static PatternRep current_pattern() {
  PatternRep rep;
  for (std::size_t u = 0; u < graphstate.nodes.size(); ++u)
    rep.labels.push_back(
        database.nodelabels[graphstate.nodes[u].label].inputlabel);
  for (std::size_t u = 0; u < graphstate.nodes.size(); ++u)
    for (std::size_t k = 0; k < graphstate.nodes[u].edges.size(); ++k) {
      const GraphState::GSEdge& e = graphstate.nodes[u].edges[k];
      if (static_cast<int>(u) < e.tonode) {
        rep.edge_u.push_back(static_cast<int>(u));
        rep.edge_v.push_back(e.tonode);
        rep.edge_label.push_back(
            database.edgelabels[database.edgelabelsindexes[e.edgelabel]]
                .inputedgelabel);
      }
    }
  return rep;
}

// Number of label-preserving automorphisms of the current pattern.  Two
// embeddings of a connected pattern share their edge image exactly when they
// differ by an automorphism, so a graph with e embeddings has e / |Aut|
// distinct images.
static std::uint64_t pattern_automorphisms() {
  const int n = static_cast<int>(graphstate.nodes.size());
  std::vector<int> phi(n, -1), used(n, 0);
  // adjacency label lookup: lab[u * n + v] = edge label + 1, or 0
  std::vector<int> lab(static_cast<std::size_t>(n) * n, 0);
  for (int u = 0; u < n; ++u)
    for (const GraphState::GSEdge& e : graphstate.nodes[u].edges)
      lab[static_cast<std::size_t>(u) * n + e.tonode] = static_cast<int>(e.edgelabel) + 1;
  std::uint64_t total = 0;
  std::function<void(int)> rec = [&](int u) {
    if (u == n) { ++total; return; }
    for (int v = 0; v < n; ++v) {
      if (used[v] || graphstate.nodes[v].label != graphstate.nodes[u].label ||
          graphstate.nodes[v].edges.size() != graphstate.nodes[u].edges.size())
        continue;
      bool ok = true;
      for (int w = 0; w < u && ok; ++w)
        ok = lab[static_cast<std::size_t>(u) * n + w] ==
             lab[static_cast<std::size_t>(v) * n + phi[w]];
      if (!ok) continue;
      used[v] = 1; phi[u] = v;
      rec(u + 1);
      used[v] = 0; phi[u] = -1;
    }
  };
  rec(0);
  return total;
}

// Writes the number of distinct edge images of the current pattern into
// counts[g] for every graph g it occurs in; other entries are left untouched.
static void gaston_counts_into(LegOccurrences* treeoccs,
                               CloseLegOccurrences* closeoccs,
                               std::vector<std::uint64_t>& counts) {
  const std::uint64_t aut = pattern_automorphisms();
  const std::size_t embeddings =
      closeoccs ? closeoccs->elements.size() : treeoccs->elements.size();
  const auto tid_of = [&](std::size_t r) {
    return closeoccs ? treeoccs->elements[closeoccs->elements[r].occurrenceid].tid
                     : treeoccs->elements[r].tid;
  };
  std::size_t begin = 0;
  while (begin < embeddings) {
    const Tid tid = tid_of(begin);
    std::size_t end = begin + 1;
    while (end < embeddings && tid_of(end) == tid) ++end;
    // GASTON loads corpus graph i as transaction i.
    if (counts[tid])
      throw std::runtime_error("occurrence list is not grouped by graph");
    counts[tid] = (end - begin) / aut;
    begin = end;
  }
}

static std::vector<std::uint64_t> gaston_counts(
    LegOccurrences* treeoccs, CloseLegOccurrences* closeoccs,
    std::size_t total) {
  std::vector<std::uint64_t> counts(total, 0);
  gaston_counts_into(treeoccs, closeoccs, counts);
  return counts;
}

}  // namespace
#include "retained.inc"
struct GastonEnumerator::Impl {
  Corpus corpus;
  unsigned int maxpat;
  std::size_t budget = 0;
  unsigned long drops = 0;
  std::unordered_map<std::string, std::vector<DFSCode>> codes;
  std::unique_ptr<GastonRetained> retained;
  Impl(std::istream& input, unsigned int x)
      : corpus(make_corpus(read_graphs(input))), maxpat(x) {
    if (corpus.graphs.empty()) throw std::runtime_error("empty graph corpus");
    // The traversal compares pattern sizes with maxpat as an int.
    if (maxpat >= static_cast<unsigned int>(std::numeric_limits<int>::max()))
      throw std::runtime_error("max pattern edges too large for GASTON");
  }
};
GastonEnumerator::GastonEnumerator(std::istream& in, unsigned int x)
    : impl_(std::make_unique<Impl>(in, x)) {}
GastonEnumerator::~GastonEnumerator() = default;
std::size_t GastonEnumerator::corpus_size() const {
  return impl_->corpus.graphs.size();
}
void GastonEnumerator::prepare(const SampleStats& stats) {
  // The retained patterns are dropped between queries once it exceeds the
  // budget, never while a traversal still points into it.
  if (impl_->retained && impl_->retained->bytes > impl_->budget) {
    impl_->retained.reset();
    impl_->codes.clear();
    ++impl_->drops;
  }
  if (!impl_->retained)
    impl_->retained = std::make_unique<GastonRetained>(
        impl_->corpus, impl_->maxpat, impl_->codes);
  impl_->retained->training.update(stats);
}
void GastonEnumerator::enumerate(PatternConsumer& consumer) {
  std::lock_guard<std::mutex> lock(gaston_mutex);
  impl_->retained->enumerate(consumer);
}
unsigned long GastonEnumerator::cache_drops() const { return impl_->drops; }
void GastonEnumerator::configure(std::size_t budget) {
  if (budget == 0) throw std::runtime_error("the pattern cache budget must be positive");
  impl_->budget = budget;
}
}  // namespace subgraphboost
