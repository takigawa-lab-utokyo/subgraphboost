// Stable C ABI: no C++ type or exception crosses the Python binding boundary.

#include <chrono>
#include <fstream>
#include <stdexcept>

#include "subgraphboost/session.h"

struct Session {
  subgraphboost::Options options;
  std::unique_ptr<subgraphboost::SplitObjective> objective;
  std::unique_ptr<subgraphboost::PatternSource> source;
  std::string result;
};

namespace {
thread_local std::string last_error;
}  // namespace

extern "C" {

const char* subgraphboost_last_error() { return last_error.c_str(); }

void* subgraphboost_create(int argc, char** argv) {
  try {
    auto session = std::make_unique<Session>();
    session->options = subgraphboost::parse_command_line(argc, argv, false);
    session->objective = subgraphboost::make_objective(session->options.objective);
    std::ifstream graphs(session->options.graph_file);
    if (!graphs) throw std::runtime_error("cannot open graph file");
    session->source = subgraphboost::make_source(session->options, graphs);
    last_error.clear();
    return session.release();
  } catch (const std::exception& e) {
    last_error = e.what();
    return nullptr;
  }
}

void subgraphboost_destroy(void* handle) { delete static_cast<Session*>(handle); }

const char* subgraphboost_query(void* handle, std::size_t n, const unsigned int* ids,
                               const double* gradients, const double* hessians) {
  try {
    if (!handle || !n || !ids || !gradients || !hessians)
      throw std::runtime_error("invalid native query arguments");
    auto& s = *static_cast<Session*>(handle);
    const auto started = std::chrono::steady_clock::now();
    const subgraphboost::SampleStats stats = subgraphboost::SampleStats::from_arrays(
        n, ids, gradients, hessians, s.source->corpus_size());
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
    s.result = subgraphboost::run_query(s.options, *s.objective, *s.source, stats, seconds);
    last_error.clear();
    return s.result.c_str();
  } catch (const std::exception& e) {
    last_error = e.what();
    return nullptr;
  }
}

}  // extern "C"
