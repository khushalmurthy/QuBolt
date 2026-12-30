#pragma once

// Sampling from a probability vector, shared by the backends.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qubolt/detail/checks.hpp"

namespace qubolt::detail {

/// Draws `shots` indices with probability proportional to `probs`.
inline std::vector<std::uint64_t> sample_from_probabilities(std::vector<double> probs, int shots,
                                                            std::uint64_t seed) {
  std::vector<std::uint64_t> result;
  if (!check_shots(shots)) return result;

  // Inverse-CDF sampling: draw r in [0, total) and take the first index whose
  // cumulative probability exceeds r. A zero-probability state does not raise
  // the running sum, so it can never be the first to exceed r.
  std::vector<double> cdf = std::move(probs);
  for (std::size_t i = 1; i < cdf.size(); ++i) cdf[i] += cdf[i - 1];

  // Scaling r by the actual total absorbs rounding drift away from 1.
  const double total = cdf.back();
  if (!(total > 0.0) || !std::isfinite(total))
    throw std::runtime_error("cannot sample: total probability is zero or not finite");

  // r * total can still round up to total. `last` is the final index that raised
  // the sum, so capping the search there keeps the result valid.
  const auto last = std::lower_bound(cdf.begin(), cdf.end(), total);

  // The standard fixes mt19937_64's output but not the distributions', so the
  // conversion to [0, 1) is done by hand (top 53 bits) to be portable.
  std::mt19937_64 rng(seed);
  result.reserve(static_cast<std::size_t>(shots));
  for (int shot = 0; shot < shots; ++shot) {
    const double r = static_cast<double>(rng() >> 11) * 0x1.0p-53 * total;
    const auto it = std::upper_bound(cdf.begin(), last, r);
    result.push_back(static_cast<std::uint64_t>(it - cdf.begin()));
  }
  return result;
}

}  // namespace qubolt::detail
