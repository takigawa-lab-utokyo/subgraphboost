#include "subgraphboost/gspan_enumerator.h"

#include <algorithm>
#include <functional>
#include <istream>
#include <sstream>
#include <stdexcept>

#include "subgraphboost/edge_images.h"
#include "subgraphboost/graph_reader.h"
#include "subgraphboost/packed_counts.h"
#include "subgraphboost/sample_stats.h"
#include "subgraphboost/split_search.h"

// Access to the vendored gSpan state, which the access patch opens.
struct GspanAccess {
  // A modified copy of gSpan's scan_gspan: the same rightmost-extension rules,
  // with per-graph scratch reuse.
  static int scan(Gspan& gs, GraphToTracers& g2tracers, PairSorter& b_heap,
                  map<int, PairSorter, greater<int>>& f_heap) {
    auto& pattern = gs.pattern;
    auto& gdata = gs.gdata;
    // build right most path
    vector<int> rm_path_index;
    int previous = -1;
    for (int i = static_cast<int>(pattern.size()) - 1; i >= 0; --i)
      if (pattern[i].time.a < pattern[i].time.b &&
          (previous == -1 || previous == pattern[i].time.b)) {
        rm_path_index.push_back(i);
        previous = pattern[i].time.a;
      }

    int maxtoc = pattern[rm_path_index[0]].time.b;

    vector<VertexPair> vpairs(pattern.size());
    int minlabel = pattern[0].labels.x;
    EdgeTracer* tracer;

    Pair pkey;
    EdgeTracer cursor;

    struct Slot {
      int from, a, b;
      Tracers* tracers;
    };
    // An extension whose code is not minimal is never stored: its
    // canonicality is decided once, when it is first met, from the code alone.
    struct Verdict {
      int from, a, b;
      bool canonical;
    };
    std::vector<Verdict> verdicts;
    const auto admitted = [&](int from, const Pair& key, bool backward) {
      for (const auto& v : verdicts)
        if (v.from == from && v.a == key.a && v.b == key.b) return v.canonical;
      DFSCode d;
      if (backward) {
        d.labels = Triplet(-1, key.b, -1);
        d.time.set(maxtoc, key.a);
      } else {
        d.labels = Triplet(-1, key.a, key.b);
        d.time.set(from, maxtoc + 1);
      }
      pattern.push_back(d);
      const bool canonical = gs.is_min();
      pattern.pop_back();
      verdicts.push_back({from, key.a, key.b, canonical});
      return canonical;
    };
    std::vector<Slot> backward_slots, forward_slots;
    for (GraphToTracers::iterator x = g2tracers.begin(); x != g2tracers.end();
         ++x) {
      int gid = x->first;
      Graph& g = gdata[gid];
      std::vector<char> discovered(g.size(), 0), tested(g.num_of_edges, 0);
      backward_slots.clear();
      forward_slots.clear();
      // A null target marks an extension that is not stored.
      auto backward = [&](const Pair& key) -> Tracers* {
        for (const auto& slot : backward_slots)
          if (slot.a == key.a && slot.b == key.b) return slot.tracers;
        auto* target = admitted(-1, key, true) ? &b_heap[key][gid] : nullptr;
        backward_slots.push_back({0, key.a, key.b, target});
        return target;
      };
      auto forward = [&](int from, const Pair& key) -> Tracers* {
        for (const auto& slot : forward_slots)
          if (slot.from == from && slot.a == key.a && slot.b == key.b)
            return slot.tracers;
        auto* target =
            admitted(from, key, false) ? &f_heap[from][key][gid] : nullptr;
        forward_slots.push_back({from, key.a, key.b, target});
        return target;
      };
      for (vector<EdgeTracer>::iterator it = x->second.begin();
           it != x->second.end(); ++it) {
        // an instance (a sequence of vertex pairs) as vector "vpair"
        tracer = &(*it);

        for (int i = vpairs.size() - 1; i >= 0; --i, tracer = tracer->predec) {
          vpairs[i] = tracer->vpair;
          tested[vpairs[i].id] = true;
          discovered[vpairs[i].a] = discovered[vpairs[i].b] = true;
        }

        Pair& rm_vpair = vpairs[rm_path_index[0]];

        for (unsigned int i = 0; i < g[rm_vpair.b].size(); ++i) {
          Edge& added_edge = g[rm_vpair.b][i];
          // backward from the right most vertex
          for (unsigned int j = 1; j < rm_path_index.size(); ++j) {
            int idx = rm_path_index[j];
            if (tested[added_edge.id]) continue;
            if (vpairs[idx].a != added_edge.to) continue;
            if (pattern[idx].labels <= added_edge.labels.reverse()) {
              pkey.set(pattern[idx].time.a, added_edge.labels.y);
              cursor.set(rm_vpair.b, added_edge.to, added_edge.id, &(*it));
              if (Tracers* target = backward(pkey)) target->push_back(cursor);
            }
          }
          // forward from the right most vertex
          if (minlabel > added_edge.labels.z || discovered[added_edge.to]) {
            continue;
          }
          pkey.set(added_edge.labels.y, added_edge.labels.z);
          cursor.set(rm_vpair.b, added_edge.to, added_edge.id, &(*it));
          if (Tracers* target = forward(maxtoc, pkey)) target->push_back(cursor);
        }

        // forward from the other nodes on the right most path
        for (unsigned int j = 0; j < rm_path_index.size(); ++j) {
          int i = rm_path_index[j];
          Pair& from_vpair = vpairs[i];
          for (unsigned int k = 0; k < g[from_vpair.a].size(); ++k) {
            Edge& added_edge = g[from_vpair.a][k];
            if (minlabel > added_edge.labels.z || discovered[added_edge.to]) {
              continue;
            }

            if (pattern[i].labels <= added_edge.labels) {
              pkey.set(added_edge.labels.y, added_edge.labels.z);
              cursor.set(from_vpair.a, added_edge.to, added_edge.id, &(*it));
              if (Tracers* target = forward(pattern[i].time.a, pkey))
                target->push_back(cursor);
            }
          }
        }
        for (const auto& pair : vpairs) {
          tested[pair.id] = 0;
          discovered[pair.a] = 0;
          discovered[pair.b] = 0;
        }
      }
    }
    return maxtoc;
  }
};

namespace subgraphboost {
namespace {

// counts[g] = number of distinct edge images in graph g of the pattern of
// `edges` edges whose embeddings are `projected`.
void count_images(const GraphToTracers& projected, std::size_t edges,
                  std::size_t corpus_size, EdgeImageCounter& counter,
                  std::vector<std::uint64_t>& counts) {
  counts.assign(corpus_size, 0);
  std::size_t automorphisms = 1;
  if (!projected.empty()) {
    const auto smallest =
        std::min_element(projected.begin(), projected.end(),
                         [](const auto& a, const auto& b) {
                           return a.second.size() < b.second.size();
                         });
    const auto images = counter.count(smallest->second, edges);
    if (!images || smallest->second.size() % images)
      throw std::runtime_error("nonintegral embedding orbit size");
    automorphisms = smallest->second.size() / images;
  }
  for (GraphToTracers::const_iterator it = projected.begin();
       it != projected.end(); ++it) {
    const int graph_id = it->first;
    if (graph_id < 0 || static_cast<std::size_t>(graph_id) >= counts.size())
      throw std::runtime_error("projected graph_id out of range");
    if (it->second.size() % automorphisms)
      throw std::runtime_error(
          "embedding count not divisible by automorphism count");
    const std::uint64_t images = it->second.size() / automorphisms;
    if (images == 0)
      throw std::runtime_error(
          "positive projected support produced zero image count");
    counts[graph_id] = images;
  }
}

}  // namespace

struct GspanEnumerator::RetainedPatterns {
  struct Node {
    std::vector<DFSCode> code;
    GraphToTracers projected;
    std::vector<std::unique_ptr<Node>> children;
    std::vector<int> support;
    std::vector<std::uint64_t> support_bits;  // support as a corpus bitset
    PackedCounts counts;  // aligned with order
    std::vector<int> order;
    TrainingOrder training_order;
    std::string label;
    bool expanded = false;
  };
  std::vector<std::unique_ptr<Node>> roots;
  TrainingSet training;
  std::size_t bytes = 0, corpus_size = 0;
  bool initialized = false;

  std::unique_ptr<Node> node(std::vector<DFSCode> code, GraphToTracers p) {
    auto n = std::make_unique<Node>();
    n->code = std::move(code);
    n->projected = std::move(p);
    bytes += sizeof(Node) + n->code.capacity() * sizeof(DFSCode);
    for (const auto& part : n->projected) {
      n->support.push_back(part.first);
      bytes += sizeof(part) + part.second.capacity() * sizeof(EdgeTracer);
    }
    // Keep the bitset only when its storage is no larger than the sorted id
    // list. Sparse supports are cheaper to intersect by scanning their ids.
    const std::size_t words = (corpus_size + 63) / 64;
    if (words * sizeof(std::uint64_t) <= n->support.size() * sizeof(int)) {
      n->support_bits.assign(words, 0);
      for (int gid : n->support)
        n->support_bits[static_cast<std::size_t>(gid) / 64] |=
            std::uint64_t{1} << (static_cast<unsigned>(gid) % 64);
    }
    bytes += n->support.capacity() * sizeof(int) +
             n->support_bits.capacity() * sizeof(std::uint64_t);
    return n;
  }

  void initialize(Gspan& gs) {
    corpus_size = gs.gdata.size();
    std::map<Triplet, GraphToTracers> heap;
    for (unsigned gid = 0; gid < gs.gdata.size(); ++gid) {
      Graph& g = gs.gdata[gid];
      for (unsigned v = 0; v < g.size(); ++v)
        for (auto& e : g[v])
          if (e.labels.x <= e.labels.z) {
            EdgeTracer t;
            t.set(v, e.to, e.id, nullptr);
            heap[e.labels][gid].push_back(t);
          }
    }
    for (auto& p : heap)
      if (p.second.size() >= gs.minsup) {
        std::vector<DFSCode> code(1);
        code[0].labels = p.first;
        code[0].time.set(0, 1);
        roots.push_back(node(std::move(code), std::move(p.second)));
      }
    initialized = true;
  }

  // The embeddings serve to count the pattern and to extend it, and each
  // child's tracers point back into them.  A leaf of the enumeration tree whose
  // counts are stored needs them no more.
  void release(Gspan& gs, Node& n) {
    if (n.projected.empty() || n.counts.empty()) return;
    const bool leaf = n.code.size() >= gs.maxpat ||
                      (n.expanded && n.children.empty());
    if (!leaf) return;
    for (const auto& part : n.projected)
      bytes -= sizeof(part) + part.second.capacity() * sizeof(EdgeTracer);
    GraphToTracers().swap(n.projected);
  }

  void expand(Gspan& gs, Node& n) {
    if (n.expanded) return;
    n.expanded = true;
    if (n.code.size() >= gs.maxpat) return;
    gs.pattern = n.code;
    PairSorter b;
    map<int, PairSorter, greater<int>> f;
    // Only canonical extensions are stored by the scan.
    int last = GspanAccess::scan(gs, n.projected, b, f);
    auto add = [&](DFSCode d, GraphToTracers& p) {
      if (p.size() < gs.minsup) return;
      gs.pattern = n.code;
      gs.pattern.push_back(d);
      n.children.push_back(node(gs.pattern, std::move(p)));
    };
    for (auto& p : b) {
      DFSCode d;
      d.labels = Triplet(-1, p.first.b, -1);
      d.time.set(last, p.first.a);
      add(d, p.second);
    }
    for (auto& from : f)
      for (auto& p : from.second) {
        DFSCode d;
        d.labels = Triplet(-1, p.first.a, p.first.b);
        d.time.set(from.first, last + 1);
        add(d, p.second);
      }
  }

  class Occurrence final : public PatternOccurrence {
   public:
    Occurrence(Gspan& gs, Node& n, EdgeImageCounter& counter,
               std::size_t& bytes, const TrainingSet& training)
        : gs_(gs),
          n_(n),
          training_(training),
          counter_(counter),
          bytes_(bytes),
          support_(n.support) {}
    const std::vector<int>& support() const override { return support_; }
    const std::uint64_t* support_bits() const override {
      return n_.support_bits.empty() ? nullptr : n_.support_bits.data();
    }
    std::size_t edge_count() const override { return n_.code.size(); }
    std::string label() const override {
      if (n_.label.empty()) {
        std::ostringstream out;
        out << n_.code;
        n_.label = out.str();
        bytes_ += n_.label.capacity();
      }
      return n_.label;
    }
    void presence(std::vector<std::uint64_t>& out) const override {
      out.assign(gs_.gdata.size(), 0);
      for (int id : support_) out[id] = 1;
    }
    bool image_counts(std::vector<std::uint64_t>& out) const override {
      const bool hit = !n_.counts.empty();
      if (!hit) {
        count_images(n_.projected, n_.code.size(), gs_.gdata.size(), counter_,
                     out);
        n_.order = support_;
        std::sort(n_.order.begin(), n_.order.end(), [&out](int a, int b) {
          return out[a] != out[b] ? out[a] > out[b] : a < b;
        });
        // Kept in count order, so that the pair forms a CountOrderView.
        n_.counts.assign(n_.order, out);
        bytes_ += n_.counts.capacity_bytes() +
                  n_.order.capacity() * sizeof(int);
      } else {
        out.assign(gs_.gdata.size(), 0);
        n_.counts.scatter(n_.order, out);
      }
      return hit;
    }
    bool image_counts_into_zeroed(std::vector<std::uint64_t>& out) const override {
      if (n_.counts.empty()) return image_counts(out);
      n_.counts.scatter(n_.order, out);
      return true;
    }
    const std::vector<int>* count_order() const override { return &n_.order; }
    bool count_order_view(CountOrderView& view) const override {
      if (n_.counts.empty()) return false;
      const std::vector<int>* ids = &n_.order;
      const PackedCounts* counts = &n_.counts;
      if (training_.restricts) {
        bytes_ += n_.training_order.refresh(training_, n_.order, n_.counts);
        ids = &n_.training_order.ids;
        counts = &n_.training_order.counts;
      }
      view.ids = ids->data();
      view.counts = counts->data();
      view.width = counts->width();
      view.size = ids->size();
      return true;
    }

   private:
    Gspan& gs_;
    Node& n_;
    const TrainingSet& training_;
    EdgeImageCounter& counter_;
    std::size_t& bytes_;
    const std::vector<int>& support_;
  };

  void visit(Gspan& gs, Node& n, PatternConsumer& consumer,
             EdgeImageCounter& counter) {
    Occurrence pattern(gs, n, counter, bytes, training);
    if (consumer.accept(pattern) == Traversal::kPrune) {
      release(gs, n);
      return;
    }
    expand(gs, n);
    release(gs, n);
    for (auto& c : n.children) visit(gs, *c, consumer, counter);
  }
};

GspanEnumerator::~GspanEnumerator() = default;
void GspanEnumerator::configure(std::size_t budget) {
  if (budget == 0) throw std::runtime_error("the pattern cache budget must be positive");
  budget_ = budget;
}
void GspanEnumerator::prepare(const SampleStats& stats) {
  if (!retained_) retained_ = std::make_unique<RetainedPatterns>();
  retained_->training.update(stats);
}

GspanEnumerator::GspanEnumerator(std::istream& graphs, unsigned int maxpat) {
  // Every pattern occurring in the corpus is enumerated; the search prunes
  // patterns contained in fewer than min_child_size training examples.
  gspan_.minsup = 1;
  gspan_.maxpat = maxpat;
  gspan_.gdata = read_graphs(graphs);
  if (gspan_.gdata.empty())
    throw std::runtime_error(
        "graph file contains no blank-line-terminated graphs");
}

void GspanEnumerator::enumerate(PatternConsumer& consumer) {
  if (!retained_->initialized) retained_->initialize(gspan_);
  for (auto& root : retained_->roots)
    retained_->visit(gspan_, *root, consumer, image_counter_);
  // Keep pointers stable for the entire traversal. Evict between queries,
  // never mid-expansion.
  if (retained_->bytes > budget_) {
    retained_.reset();
    ++drops_;
  }
}

unsigned long GspanEnumerator::cache_drops() const { return drops_; }

}  // namespace subgraphboost
