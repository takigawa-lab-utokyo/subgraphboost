#ifndef SUBGRAPHBOOST_GASTON_ENUMERATOR_H_
#define SUBGRAPHBOOST_GASTON_ENUMERATOR_H_

#include <iosfwd>
#include <memory>

#include "subgraphboost/pattern_source.h"

namespace subgraphboost {

// GASTON 1.1 owns global state. Instances are serialized inside this adapter;
// independent worker processes remain the unit of parallelism.
class GastonEnumerator final : public PatternSource {
 public:
  GastonEnumerator(std::istream&, unsigned int maxpat);
  ~GastonEnumerator();
  std::size_t corpus_size() const override;
  void prepare(const SampleStats&) override;
  void enumerate(PatternConsumer&) override;
  // Expanded patterns are retained across enumerations until they occupy more
  // than `budget` bytes; then they are dropped and expanded again.
  void configure(std::size_t budget);
  unsigned long cache_drops() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace subgraphboost

#endif  // SUBGRAPHBOOST_GASTON_ENUMERATOR_H_
