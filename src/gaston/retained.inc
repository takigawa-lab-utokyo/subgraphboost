// Traversal of the retained patterns, derived from GASTON 1.1's path/tree/graph expansion.
// Original: Siegfried Nijssen (2004), adapted for deferred expansion.  GPL,
// version 2, like GASTON (see LICENSE.GPL-2.0 in this repository, a copy of LICENSE
// in the GASTON 1.1 archive).  Included inside namespace
// subgraphboost.
struct GastonRetained {
  enum Kind { kRoot, kPath, kTree, kGraph, kCycle };
  struct Node {
    Kind kind;
    Node* parent;
    unsigned leg;
    GraphState state{};
    LegOccurrences* occurrences = nullptr;
    CloseLegOccurrences* close = nullptr;
    std::unique_ptr<Path> path;
    std::unique_ptr<PatternTree> tree;
    std::unique_ptr<PatternGraph> graph;
    bool expanded = false, counted = false;
    std::vector<int> support, order;
    std::vector<std::uint64_t> support_bits;  // support as a corpus bitset
    std::vector<char> source_copy;
    PackedCounts counts;  // aligned with order
    TrainingOrder training_order;
    std::string label;
    std::vector<std::unique_ptr<Node>> children;
    // children must be destroyed before parent-owned legs/occurrence lists.
    Node(Kind k, Node* p, unsigned i) : kind(k), parent(p), leg(i) {}
  };
  Database parked;
  const Corpus& corpus;
  unsigned maxpat;
  std::size_t bytes = 0;
  bool initialized = false;
  TrainingSet training;
  std::vector<std::unique_ptr<Node>> roots;
  std::unordered_map<std::string, std::vector<DFSCode>>& codes;

  GastonRetained(const Corpus& c, unsigned x, decltype(codes) cs)
      : corpus(c), maxpat(x), codes(cs) {}
  ~GastonRetained() {
    roots.clear();
    parked.clear();
  }

  // Database has an owning destructor and no move constructor. Swap members,
  // not Database objects, to avoid shallow copying/double deletion of trees.
  void swap_database() {
    parked.trees.swap(database.trees);
    parked.nodelabels.swap(database.nodelabels);
    parked.edgelabels.swap(database.edgelabels);
    parked.nodelabelmap.swap(database.nodelabelmap);
    parked.edgelabelmap.swap(database.edgelabelmap);
    parked.edgelabelsindexes.swap(database.edgelabelsindexes);
  }
  // The node whose state graphstate holds, or null once graphstate has been
  // changed without being recorded. A visit restores the state only when the
  // pattern itself is needed (label, uncached counts, expansion).
  Node* current = nullptr;
  void restore(Node& n) {
    if (current == &n) return;
    graphstate = n.state;
    current = &n;
  }
  void record(Node& n) {
    n.state = graphstate;
    current = &n;
  }
  void support(Node& n) {
    bool ordered = true;
    const auto append = [&](unsigned tid) {
      const int gid = static_cast<int>(tid);
      if (!n.support.empty()) {
        if (gid < n.support.back()) ordered = false;
        if (gid == n.support.back()) return;
      }
      n.support.push_back(gid);
    };
    if (n.close)
      for (const auto& o : n.close->elements) append(o.tid);
    else
      for (const auto& o : n.occurrences->elements) append(o.tid);
    // GASTON normally groups occurrences by TID, the corpus graph id, so the
    // support comes out sorted and unique. Sort any list that is not.
    if (!ordered) {
      std::sort(n.support.begin(), n.support.end());
      n.support.erase(std::unique(n.support.begin(), n.support.end()),
                      n.support.end());
    }
    // Keep the bitset only when its storage is no larger than the sorted id
    // list. Sparse supports are cheaper to intersect by scanning their ids.
    const std::size_t words = (corpus.graphs.size() + 63) / 64;
    if (words * sizeof(std::uint64_t) <= n.support.size() * sizeof(int)) {
      n.support_bits.assign(words, 0);
      for (int gid : n.support)
        n.support_bits[static_cast<std::size_t>(gid) / 64] |=
            std::uint64_t{1} << (static_cast<unsigned>(gid) % 64);
    }
  }
  void account(Node& n) {
    bytes += sizeof(Node) + n.support.capacity() * sizeof(int) +
             n.support_bits.capacity() * sizeof(std::uint64_t);
    bytes += n.state.nodes.capacity() * sizeof(GraphState::GSNode);
    for (const auto& v : n.state.nodes)
      bytes += v.edges.capacity() * sizeof(GraphState::GSEdge);
  }
  template <class Legs>
  void account_legs(const Legs& legs) {
    bytes += legs.capacity() * sizeof(typename Legs::value_type);
    for (auto* l : legs)
      bytes +=
          sizeof(*l) +
          l->occurrences.elements.capacity() *
              sizeof(typename decltype(l->occurrences.elements)::value_type);
  }
  void add(Node& parent, Kind kind, unsigned i, LegOccurrences* occ,
           CloseLegOccurrences* close = nullptr) {
    auto n = std::make_unique<Node>(kind, &parent, i);
    n->occurrences = occ;
    n->close = close;
    // Cyclic canonicality affects the parent's later close-leg joins. Perform
    // this exactly once, in GASTON's original sibling order, before retention.
    if (kind == kGraph) {
      if (parent.tree)
        n->graph =
            std::make_unique<PatternGraph>(parent.tree->closelegs, i, occ);
      else
        n->graph = std::make_unique<PatternGraph>(*parent.graph, i);
      const int normal = graphstate.isnormal();
      if (normal) {
        if (normal == 2) (*n->graph->closelegssource)[i]->copy = false;
        return;
      }
      // Later siblings can mark their source legs noncanonical. The upstream
      // recursive traversal would have joined this node before those siblings
      // were examined; freeze that view for deferred expansion.
      for (auto* l : *n->graph->closelegssource)
        n->source_copy.push_back(l->copy);
    }
    record(*n);
    support(*n);
    account(*n);
    parent.children.push_back(std::move(n));
  }
  void initialize() {
    database.load(corpus.graphs);
    database.edgecount();
    database.reorder();
    initLegStatics();
    for (std::size_t i = 0; i < database.nodelabels.size(); ++i) {
      if (database.nodelabels[i].frequency < minfreq ||
          database.nodelabels[i].frequentedgelabels.empty())
        continue;
      graphstate = GraphState{};
      graphstate.init();
      current = nullptr;
      auto n = std::make_unique<Node>(kRoot, nullptr, 0);
      n->path = std::make_unique<Path>(i);
      account_legs(n->path->legs);
      account_legs(n->path->closelegs);
      record(*n);
      roots.push_back(std::move(n));
    }
    initialized = true;
  }
  // Child constructors compute outgoing occurrence lists. Defer them until
  // this node actually survives B&B, not when its parent is first expanded.
  void construct(Node& n) {
    restore(n);
    current = nullptr;  // the constructors below change graphstate
    if (n.kind == kPath && !n.path)
      n.path.reset(new Path(*n.parent->path, n.leg));
    if (n.kind == kTree && !n.tree) {
      if (n.parent->path)
        n.tree.reset(new PatternTree(*n.parent->path, n.leg));
      else
        n.tree.reset(new PatternTree(*n.parent->tree, n.leg));
    }
    if (n.kind == kPath) {
      account_legs(n.path->legs);
      account_legs(n.path->closelegs);
    } else if (n.kind == kTree) {
      account_legs(n.tree->legs);
      account_legs(n.tree->closelegs);
    }
    record(n);
  }
  void expand_path(Node& n) {
    auto& p = *n.path;
    if (n.kind != kRoot && !p.closelegs.empty() && phase > 2) {
      NodeId from = graphstate.nodes.size(), to = 0;
      while (graphstate.nodes[to].edges.size() == 2) ++to;
      ++to;
      for (unsigned i = 0; i < p.closelegs.size(); ++i) {
        restore(n);
        auto& leg = *p.closelegs[i];
        if (leg.tuple.from == from && leg.tuple.to == to &&
            p.isnormal(leg.tuple.label)) {
          graphstate.insertEdge(leg.tuple.from, leg.tuple.to, leg.tuple.label);
          current = nullptr;
          add(n, kCycle, i, p.occs, &leg.occurrences);
        }
      }
    }
    for (unsigned i = 0; i < p.legs.size(); ++i) {
      restore(n);
      auto& l = *p.legs[i];
      auto& t = l.tuple;
      bool accept = false;
      Kind kind = kPath;
      if (n.kind == kRoot)
        accept = t.nodelabel >= p.nodelabels[0];
      else if (t.depth == p.nodelabels.size() - 1)
        accept = t.nodelabel > p.nodelabels[0] ||
                 (t.nodelabel == p.nodelabels[0] &&
                  (t.edgelabel > p.edgelabels[0] ||
                   (t.edgelabel == p.edgelabels[0] && p.backsymmetry <= 0)));
      else if (t.depth == 0)
        accept =
            p.totalsymmetry &&
            (t.nodelabel > p.nodelabels.back() ||
             (t.nodelabel == p.nodelabels.back() &&
              (t.edgelabel > p.edgelabels.back() ||
               (t.edgelabel == p.edgelabels.back() && p.frontsymmetry >= 0))));
      else {
        kind = kTree;
        accept = (p.totalsymmetry || t.depth <= p.edgelabels.size() / 2) &&
                 (t.depth != 1 || t.edgelabel >= p.edgelabels[0]) &&
                 (t.depth != p.nodelabels.size() - 2 ||
                  t.edgelabel >= p.edgelabels.back()) &&
                 phase > 1;
      }
      if (accept) {
        graphstate.insertNode(t.connectingnode, t.edgelabel,
                              l.occurrences.maxdegree);
        current = nullptr;
        add(n, kind, i, &l.occurrences);
      }
    }
  }
  void expand_tree(Node& n) {
    auto& p = *n.tree;
    if (phase > 2)
      for (unsigned i = 0; i < p.closelegs.size(); ++i) {
        restore(n);
        auto& l = *p.closelegs[i];
        graphstate.insertEdge(l.tuple.from, l.tuple.to, l.tuple.label);
        current = nullptr;
        add(n, kGraph, i, p.occs, &l.occurrences);
      }
    for (int i = int(p.legs.size()) - 1; i >= 0; --i) {
      restore(n);
      auto& l = *p.legs[i];
      graphstate.insertNode(l.tuple.connectingnode, l.tuple.label,
                            l.occurrences.maxdegree);
      current = nullptr;
      add(n, kTree, i, &l.occurrences);
    }
  }
  void expand_graph(Node& n) {
    auto& p = *n.graph;
    for (unsigned k = p.legindex + 1; k < p.closelegssource->size(); ++k) {
      if (n.source_copy[k]) {
        auto* occ = join((*p.closelegssource)[p.legindex]->occurrences,
                         (*p.closelegssource)[k]->occurrences);
        if (occ) {
          auto* l = new CloseLeg;
          l->tuple = (*p.closelegssource)[k]->tuple;
          std::swap(*occ, l->occurrences);
          p.closelegs.push_back(l);
        }
      }
    }
    for (int k = int(p.closelegs.size()) - 1; k >= 0; --k) {
      restore(n);
      auto& l = *p.closelegs[k];
      graphstate.insertEdge(l.tuple.from, l.tuple.to, l.tuple.label);
      current = nullptr;
      add(n, kGraph, k, p.treeoccs, &l.occurrences);
    }
    account_legs(p.closelegs);
  }
  struct Occurrence final : PatternOccurrence {
    GastonRetained& owner;
    Node& node;
    Occurrence(GastonRetained& o, Node& n) : owner(o), node(n) {}
    const std::vector<int>& support() const override { return node.support; }
    const std::uint64_t* support_bits() const override {
      return node.support_bits.empty() ? nullptr : node.support_bits.data();
    }
    std::size_t edge_count() const override { return node.state.edgessize; }
    // The minimum DFS code of the pattern as text, computed once per node.
    const std::string& canonical() const {
      if (node.label.empty()) {
        owner.restore(node);
        std::ostringstream s;
        s << min_dfs_code(current_pattern());
        node.label = s.str();
        owner.bytes += node.label.capacity();
      }
      return node.label;
    }
    std::string label() const override {
      const std::string& text = canonical();
      if (!owner.codes.count(text)) {  // kept for precedes()
        owner.restore(node);
        owner.codes[text] = min_dfs_code(current_pattern());
      }
      return text;
    }
    bool precedes(const std::string& other) const override {
      return gspan_visits_before(owner.codes.at(label()),
                                 owner.codes.at(other));
    }
    void cache_counts(const std::vector<std::uint64_t>& full) const {
      node.order = node.support;
      std::sort(node.order.begin(), node.order.end(), [&](int a, int b) {
        return full[a] != full[b] ? full[a] > full[b] : a < b;
      });
      // Kept in count order, so that the pair forms a CountOrderView.
      node.counts.assign(node.order, full);
      node.counted = true;
      owner.bytes += node.counts.capacity_bytes() +
                     node.order.capacity() * sizeof(int);
    }
    void presence(std::vector<std::uint64_t>& out) const override {
      out.assign(owner.corpus.graphs.size(), 0);
      for (int id : node.support) out[id] = 1;
    }
    bool image_counts(std::vector<std::uint64_t>& out) const override {
      const bool cached = node.counted;
      if (!cached) {
        owner.restore(node);
        const auto full = gaston_counts(node.occurrences, node.close,
                                        owner.corpus.graphs.size());
        cache_counts(full);
      }
      out.assign(owner.corpus.graphs.size(), 0);
      node.counts.scatter(node.order, out);
      return cached;
    }
    bool image_counts_into_zeroed(std::vector<std::uint64_t>& out) const override {
      if (!node.counted) {
        owner.restore(node);
        gaston_counts_into(node.occurrences, node.close, out);
        cache_counts(out);
        return false;
      }
      node.counts.scatter(node.order, out);
      return true;
    }
    const std::vector<int>* count_order() const override {
      return node.counted ? &node.order : nullptr;
    }
    bool count_order_view(CountOrderView& view) const override {
      if (!node.counted) return false;
      const std::vector<int>* ids = &node.order;
      const PackedCounts* counts = &node.counts;
      if (owner.training.restricts) {
        owner.bytes +=
            node.training_order.refresh(owner.training, node.order, node.counts);
        ids = &node.training_order.ids;
        counts = &node.training_order.counts;
      }
      view.ids = ids->data();
      view.counts = counts->data();
      view.width = counts->width();
      view.size = ids->size();
      return true;
    }
  };
  // This traversal can reach a cyclic pattern from two spanning trees (e.g. a
  // triangle with a pendant edge), although unmodified GASTON 1.1 outputs each
  // such pattern once.  Within one enumeration the first copy is
  // offered to the consumer and every later copy takes its decision, so each
  // pattern is evaluated and counted once; the later copy's subtree is still
  // traversed when the first copy's was, so no pattern is lost.  A decision
  // to prune holds for the copy as well: it depends only on the support, and
  // the best gain never decreases.  Which copy comes first depends on what
  // was pruned before, so a copy is reported to the consumer's trace too
  // (PatternConsumer::repeat).
  struct Seen {
    Traversal decision;
    std::size_t record;  // the consumer's trace record of the first copy
  };
  static constexpr std::size_t kNoRecord = static_cast<std::size_t>(-1);
  std::unordered_map<std::string, Seen> cyclic_seen;
  Traversal offer(Node& n, PatternConsumer& consumer) {
    Occurrence p(*this, n);
    if (n.kind != kGraph && n.kind != kCycle) return consumer.accept(p);
    const auto entry =
        cyclic_seen.try_emplace(p.canonical(), Seen{Traversal::kExpand, kNoRecord});
    Seen& seen = entry.first->second;
    if (entry.second) {
      const std::size_t trace = consumer.trace_size();
      seen.decision = consumer.accept(p);
      if (consumer.trace_size() > trace) seen.record = trace;
    } else if (seen.record != kNoRecord) {
      consumer.repeat(seen.record);
    }
    return seen.decision;
  }
  void visit(Node& n, PatternConsumer& consumer) {
    if (n.kind != kRoot && (offer(n, consumer) == Traversal::kPrune ||
                            n.state.edgessize >= int(maxpat)))
      return;
    if (!n.expanded) {
      construct(n);  // restores n first
      if (n.path)
        expand_path(n);
      else if (n.tree)
        expand_tree(n);
      else if (n.graph)
        expand_graph(n);
      n.expanded = true;
    }
    for (auto& child : n.children) visit(*child, consumer);
  }
  void enumerate(PatternConsumer& consumer) {
    swap_database();
    current = nullptr;
    cyclic_seen.clear();
    try {
      resetGastonState();
      // Every pattern occurring in the corpus is enumerated; the search prunes
      // patterns contained in fewer than min_child_size training examples.
      minfreq = 1;
      if (!initialized)
        initialize();
      else
        initLegStatics();
      for (auto& root : roots) visit(*root, consumer);
    } catch (...) {
      swap_database();
      resetGastonState();
      current = nullptr;
      throw;
    }
    swap_database();
    resetGastonState();
    current = nullptr;
  }
};
