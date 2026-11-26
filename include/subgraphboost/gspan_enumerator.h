#ifndef SUBGRAPHBOOST_GSPAN_ENUMERATOR_H_
#define SUBGRAPHBOOST_GSPAN_ENUMERATOR_H_

#include <cstddef>
#include <iosfwd>
#include <memory>

#include "subgraphboost/edge_images.h"
#include "subgraphboost/pattern_source.h"
#include "gspan.h"

namespace subgraphboost {

// Adapter around the vendored gSpan enumerator.
//
// It owns the Gspan instance, keeps the expanded part of the gSpan search tree
// across enumerations, and presents each canonical pattern to a
// PatternConsumer as a PatternOccurrence.  The vendored minimum DFS code check
// is used unchanged; rightmost extension is a modified copy of gSpan's
// scan_gspan (gspan_enumerator.cpp).
class GspanEnumerator final : public PatternSource {
 public:
  // Reads the corpus from `graphs` (gSpan .gsp format, each graph terminated by
  // a blank line).  Throws std::runtime_error when no graph could be read.
  GspanEnumerator(std::istream& graphs, unsigned int maxpat);
  ~GspanEnumerator();
  // Expanded patterns are retained across enumerations until they occupy more
  // than `budget` bytes; then they are dropped and expanded again.
  void configure(std::size_t budget);
  unsigned long cache_drops() const override;
  void prepare(const SampleStats& stats) override;

  std::size_t corpus_size() const override { return gspan_.gdata.size(); }
  void enumerate(PatternConsumer& consumer) override;

 private:
  struct RetainedPatterns;
  std::unique_ptr<RetainedPatterns> retained_;
  std::size_t budget_ = 0;
  unsigned long drops_ = 0;
  Gspan gspan_;
  EdgeImageCounter image_counter_;
};

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_GSPAN_ENUMERATOR_H_
