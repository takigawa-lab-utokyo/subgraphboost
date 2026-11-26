#include "subgraphboost/sample_stats.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <cmath>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>


namespace subgraphboost {
namespace {

std::string to_string(unsigned int value) {
  std::ostringstream out;
  out << value;
  return out.str();
}

// A sample keyed by its gradient/Hessian ratio, divided once instead of in
// every comparison.  Equal ratios are ordered by gradient, so that over a
// constant Hessian the order is the gradient order even when the Hessian is
// zero and the ratios are infinite (SizeLimitedBound relies on this); further
// ties are broken by id so that the pruning bound is deterministic.  The order
// is total, so the sorted result is unique.
struct RatioKey {
  double ratio;
  double gradient;
  unsigned int id;
  bool operator<(const RatioKey& other) const {
    if (ratio != other.ratio) return ratio < other.ratio;
    if (gradient != other.gradient) return gradient < other.gradient;
    return id < other.id;
  }
};

// Parses `graph_id gradient hessian` separated by whitespace, with nothing
// else on the line.  strtod rounds correctly, so each value is the double
// nearest to its decimal text.
bool parse_row(const std::string& line, unsigned int& id, double& gradient,
               double& hessian) {
  const char* cursor = line.c_str();
  while (std::isspace(static_cast<unsigned char>(*cursor))) ++cursor;
  if (!std::isdigit(static_cast<unsigned char>(*cursor)) && *cursor != '+')
    return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long value = std::strtoul(cursor, &end, 10);
  if (end == cursor || errno == ERANGE ||
      value > std::numeric_limits<unsigned int>::max())
    return false;
  id = static_cast<unsigned int>(value);
  cursor = end;
  for (double* field : {&gradient, &hessian}) {
    if (!std::isspace(static_cast<unsigned char>(*cursor))) return false;
    *field = std::strtod(cursor, &end);
    if (end == cursor) return false;
    cursor = end;
  }
  while (std::isspace(static_cast<unsigned char>(*cursor))) ++cursor;
  if (*cursor != '\0') throw std::runtime_error("too many fields in stats row");
  return true;
}

}  // namespace

SampleStats SampleStats::load(std::istream& input, std::size_t corpus_size) {
  SampleStats stats(corpus_size);
  std::string line;
  unsigned int line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.empty() || line[0] == '#') continue;
    unsigned int id;
    double gradient, hessian;
    if (!parse_row(line, id, gradient, hessian))
      throw std::runtime_error("invalid stats row at line " +
                               to_string(line_number));
    stats.add_sample(id, gradient, hessian);
  }
  stats.finish();
  return stats;
}

void SampleStats::add_sample(unsigned int id, double gradient,
                             double hessian) {
  if (id >= active_.size())
    throw std::runtime_error("stats graph_id out of range");
  if (active_[id]) throw std::runtime_error("duplicate graph_id in stats");
  if (!std::isfinite(gradient) || !std::isfinite(hessian) || hessian < 0.0)
    throw std::runtime_error("gradients must be finite and Hessians nonnegative");
  active_[id] = 1;
  gradient_[id] = gradient;
  hessian_[id] = hessian;
}

SampleStats SampleStats::from_arrays(std::size_t rows, const unsigned int* ids,
                                     const double* gradients,
                                     const double* hessians,
                                     std::size_t corpus_size) {
  SampleStats stats(corpus_size);
  for (std::size_t k = 0; k < rows; ++k)
    stats.add_sample(ids[k], gradients[k], hessians[k]);
  stats.finish();
  return stats;
}

void SampleStats::finish() {
  SampleStats& stats = *this;
  const std::size_t corpus_size = active_.size();
  stats.active_bits_.assign((corpus_size + 63) / 64, 0);
  for (std::size_t id = 0; id < stats.active_.size(); ++id) {
    if (!stats.active_[id]) continue;
    stats.active_bits_[id / 64] |= std::uint64_t(1) << (id % 64);
    stats.active_ids_.push_back(static_cast<unsigned int>(id));
    stats.total_.add(stats.gradient_[id], stats.hessian_[id]);
  }
  if (stats.active_ids_.empty())
    throw std::runtime_error("stats file contains no active samples");

  std::vector<RatioKey> keys;
  keys.reserve(stats.active_ids_.size());
  for (unsigned int id : stats.active_ids_) {
    const double gradient = stats.gradient_[id];
    const double hessian = stats.hessian_[id];
    // For h=0, the ratio-order limit is -infinity for g<0 and +infinity
    // for g>0. A zero vector contributes nothing and can be placed anywhere.
    const double ratio = hessian > 0.0
        ? gradient / hessian
        : (gradient < 0.0 ? -std::numeric_limits<double>::infinity()
                          : gradient > 0.0
                                ? std::numeric_limits<double>::infinity()
                                : 0.0);
    keys.push_back({ratio, gradient, id});
  }
  std::sort(keys.begin(), keys.end());
  stats.ratio_order_.reserve(keys.size());
  stats.gradient_by_rank_.reserve(keys.size());
  stats.hessian_by_rank_.reserve(keys.size());
  for (const RatioKey& key : keys) {
    stats.ratio_order_.push_back(key.id);
    stats.gradient_by_rank_.push_back(stats.gradient_[key.id]);
    stats.hessian_by_rank_.push_back(stats.hessian_[key.id]);
  }
  stats.ratio_rank_.resize(corpus_size);
  for (unsigned rank = 0; rank < stats.ratio_order_.size(); ++rank)
    stats.ratio_rank_[stats.ratio_order_[rank]] = rank;
}

SampleStats::SampleStats(std::size_t corpus_size)
    : active_(corpus_size, 0),
      gradient_(corpus_size, 0.0),
      hessian_(corpus_size, 0.0) {}

}  // namespace subgraphboost
