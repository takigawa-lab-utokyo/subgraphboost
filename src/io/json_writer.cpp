#include "subgraphboost/json_writer.h"

#include <ostream>
#include <sstream>

namespace subgraphboost {
namespace json {

std::string escape(const std::string& value) {
  std::ostringstream out;
  for (std::string::const_iterator it = value.begin(); it != value.end(); ++it) {
    const unsigned char c = static_cast<unsigned char>(*it);
    if (c == '"' || c == '\\') out << '\\' << c;
    else if (c == '\n') out << "\\n";
    else if (c == '\r') out << "\\r";
    else if (c == '\t') out << "\\t";
    else if (c < 0x20) out << "?";
    else out << c;
  }
  return out.str();
}

void write_uint_array(std::ostream& out, const std::vector<std::uint64_t>& values) {
  out << '[';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << ", ";
    out << values[i];
  }
  out << ']';
}

}  // namespace json
}  // namespace subgraphboost
