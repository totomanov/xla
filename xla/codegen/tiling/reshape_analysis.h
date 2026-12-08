/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_CODEGEN_TILING_RESHAPE_ANALYSIS_H_
#define XLA_CODEGEN_TILING_RESHAPE_ANALYSIS_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/shape.h"

namespace xla::gpu {

// Categorizes a "minimal" reshape.
enum class MinimalReshapeCategory {
  kIdentity,       // E.g. [8] -> [8]
  kIncreaseRank,   // E.g. [8] -> [1, 8, 1]
  kDecreaseRank,   // E.g. [1, 8, 1] -> [8]
  kExpandShape,    // E.g. [8] -> [4, 2]
  kCollapseShape,  // E.g. [4, 2] -> [8]
  kGeneric,        // E.g. [2, 5, 7] -> [7, 5, 2] or [8, 16] -> [4, 32]
};

// Represents a contiguous range of dimension IDs.
struct DimensionRange {
  int64_t start;
  int64_t count;

  DimensionRange(int64_t start, int64_t count) : start(start), count(count) {}

  explicit DimensionRange(llvm::ArrayRef<int64_t> ids)
      : start(ids.empty() ? 0 : ids.front()),
        count(static_cast<int64_t>(ids.size())) {}

  bool operator==(const DimensionRange& other) const = default;

  int64_t end() const { return start + count - 1; }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const DimensionRange& range) {
    absl::Format(&sink, "[%d, %d]", range.start, range.count);
  }
};

// Represents a "minimal" reshape (subshape from reshape), i.e. a reshape that
// cannot be decomposed into a series of smaller reshapes.
// For example, [8, 4] -> [8, 2, 2] is not a minimal reshape; it has matching
// subshapes [8] -> [8] and [4] -> [2, 2].
struct MinimalReshape {
  DimensionRange input_dim_ids;
  DimensionRange output_dim_ids;
  MinimalReshapeCategory category;

  bool operator==(const MinimalReshape& other) const = default;

  std::string ToString() const;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const MinimalReshape& reshape) {
    sink.Append(reshape.ToString());
  }
};

// Returns the category for a single minimal reshape segment.
MinimalReshapeCategory GetMinimalReshapeCategory(
    const Shape& input_shape, const Shape& output_shape,
    llvm::ArrayRef<int64_t> input_ids, llvm::ArrayRef<int64_t> output_ids);

// Scans input and output shapes from left to right in an attempt to find
// subshapes with the same number of elements (minimal reshapes).
//
// For example, [4, 8, 12] -> [32, 3, 4] can be represented as a composition of
// two minimal reshapes:
// 1. [4, 8] -> [32] (CollapseShape)
// 2. [12] -> [3, 4] (ExpandShape)
//
// Size-1 dimension handling:
// Dimensions of size 1 are grouped with adjacent dimensions to form minimal
// reshapes. They are prioritized to be grouped with the subsequent dimension.
// If no subsequent dimension (e.g., they are trailing), they are grouped with
// the preceding dimension.
//
// Example: [8, 1, 8, 1] -> [8, 8] results in:
// 1. [8] -> [8]       (Category: kIdentity)
// 2. [1, 8, 1] -> [8] (Category: kDecreaseRank)
std::vector<MinimalReshape> GetMinimalReshapes(const Shape& input_shape,
                                               const Shape& output_shape);

// Extracts indices of non-trivial dimensions from a span of dimensions.
//
// For example, for shape [1,3,5,1,7,1,11], it returns [1, 2, 4, 6].
llvm::SmallVector<int64_t> PositionsOfNonTrivialDims(
    absl::Span<const int64_t> dimensions);

// Adds symbolic tile-size constraints for a minimal collapse reshape
// (`source_dims` -> 1D) into `tiling_space`.
//
// Matches the contiguous tiling pattern in `VerifyReshapeContiguity`:
// when all outer source strides are 1, the collapse is contiguous iff there
// exist `0 <= p <= q < n` such that:
//   - dims `0 .. p - 1` have tile size 1,
//   - dim `p` is arbitrary (the at-most-one partially tiled dimension),
//   - dims `p + 1 .. q` are fully covered (`size == dim`, or for the innermost
//     dim also `size * stride == dim`),
//   - dims `q + 1 .. n - 1` have tile size 1.
//
// Skips constraint emission (deferring to concrete `VerifyReshapeContiguity`)
// if any tile size is not a single tile-size variable or constant 1 (e.g.
// compound expressions, non-unit constants, or expressions depending on tile
// IDs or runtime variables), or if any outer stride is not constant 1.
void AddCollapseReshapeConstraint(TilingSpace& tiling_space,
                                  absl::Span<const int64_t> source_dims,
                                  absl::Span<const DimTile> source_tiles);

// Adds symbolic tile-size constraints for a minimal expand reshape
// (1D `source_dim_size` -> `target_dims`) into `tiling_space`.
//
// When the linear source tile has the canonical form
// `offset = tid_d * ts_d`, `size = ts_d`, `stride = 1` over an unconstrained
// dimension `d` of size `>= source_dim_size`, delinearizing `[L, L + ts_d - 1]`
// produces a contiguous multidim tile (at most one partially tiled dim `k`,
// dims `< k` having size 1, dims `> k` fully covered) iff for some
// `k in [0, n)`:
//   - `ts_d % F_k == 0` (so all dims `> k` are fully covered), and
//   - if `k > 0`, `F_{k-1} % ts_d == 0` (so no tile crosses a dim `k-1`
//     boundary, keeping all dims `< k` at size 1),
// where `F_k = prod_{m = k+1}^{n-1} target_dims[m]` is the flat stride of
// target dim `k`.
//
// Skips constraint emission (deferring to concrete `VerifyReshapeContiguity`)
// for non-canonical offsets, non-unit strides, peer-partitioned dimensions, or
// restricted tile-ID domains.
void AddExpandReshapeConstraint(
    TilingSpace& tiling_space, int64_t source_dim_size,
    const DimTile& source_dt,
    absl::Span<const std::pair<SymbolicExpr, Interval>> source_constraints,
    absl::Span<const int64_t> target_dims);

}  // namespace xla::gpu

namespace xla {
using ::xla::gpu::DimensionRange;
using ::xla::gpu::GetMinimalReshapes;
using ::xla::gpu::MinimalReshape;
using ::xla::gpu::MinimalReshapeCategory;
using ::xla::gpu::PositionsOfNonTrivialDims;
}  // namespace xla

#endif  // XLA_CODEGEN_TILING_RESHAPE_ANALYSIS_H_
