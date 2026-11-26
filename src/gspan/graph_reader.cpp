#include "subgraphboost/graph_reader.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <istream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace subgraphboost {

namespace {

int integer(const char*& cursor) {
  char* end = nullptr;
  errno = 0;
  const long value = std::strtol(cursor, &end, 10);
  if (end == cursor || errno || value < 0 || value > INT_MAX)
    throw std::runtime_error(
        "graph fields must be nonnegative 32-bit integers");
  cursor = end;
  return static_cast<int>(value);
}

}  // namespace

std::vector<Graph> read_graphs(std::istream& input) {
  std::vector<Graph> result;
  Graph graph;
  std::string line;
  std::set<std::pair<int, int>> seen;
  bool started = false;
  int edge_id = 0;
  while (std::getline(input, line)) {
    if (line.empty()) {
      if (started) {
        graph.num_of_edges = edge_id;
        result.push_back(graph);
        started = false;
      }
      continue;
    }
    const char* cursor = line.c_str() + 1;
    if (line[0] == 't') {
      graph = Graph();
      seen.clear();
      edge_id = 0;
      started = true;
    } else if (line[0] == 'v') {
      if (!started) throw std::runtime_error("vertex before graph header");
      const int id = integer(cursor), label = integer(cursor);
      if (static_cast<std::size_t>(id) != graph.size())
        throw std::runtime_error(
            "graph vertex ids must be contiguous from zero");
      graph.resize(graph.size() + 1);
      graph.label[id] = label;
    } else if (line[0] == 'e') {
      const int a = integer(cursor), b = integer(cursor),
                label = integer(cursor);
      if (!started || a == b || static_cast<std::size_t>(a) >= graph.size() ||
          static_cast<std::size_t>(b) >= graph.size())
        throw std::runtime_error("invalid graph edge");
      if (!seen.emplace(std::min(a, b), std::max(a, b)).second)
        throw std::runtime_error("parallel edges are unsupported");
      if (edge_id > INT_MAX - 2) throw std::runtime_error("too many edges");
      Edge e;
      e.to = b;
      e.id = edge_id++;
      e.labels = Triplet(graph.label[a], label, graph.label[b]);
      graph[a].push_back(e);
      e.to = a;
      e.id = edge_id++;
      e.labels = e.labels.reverse();
      graph[b].push_back(e);
    } else if (line[0] != '#')
      throw std::runtime_error("invalid graph record");
  }
  // A graph is emitted at the blank line that ends it; a final graph without
  // one is dropped.
  return result;
}

}  // namespace subgraphboost
