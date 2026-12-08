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

#include "xla/codegen/tiling/reshape_analysis.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/tiling/constraint_expression.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla::gpu {
namespace {

using ::llvm::SmallVector;

// Returns dimensions with size > 1.
llvm::SmallVector<int64_t> GetNonOneDimensions(const Shape& shape,
                                               llvm::ArrayRef<int64_t> ids) {
  llvm::SmallVector<int64_t> non_one_dims;
  for (int64_t id : ids) {
    if (shape.dimensions(id) > 1) {
      non_one_dims.push_back(shape.dimensions(id));
    }
  }
  return non_one_dims;
}

// Returns a string representation of the MinimalReshapeCategory.
absl::string_view ReshapeCategoryToString(MinimalReshapeCategory category) {
  switch (category) {
    case MinimalReshapeCategory::kIdentity:
      return "kIdentity";
    case MinimalReshapeCategory::kIncreaseRank:
      return "kIncreaseRank";
    case MinimalReshapeCategory::kDecreaseRank:
      return "kDecreaseRank";
    case MinimalReshapeCategory::kExpandShape:
      return "kExpandShape";
    case MinimalReshapeCategory::kCollapseShape:
      return "kCollapseShape";
    case MinimalReshapeCategory::kGeneric:
      return "kGeneric";
  }
}

std::optional<int64_t> TryGetConstantValue(const SymbolicExpr& expr) {
  auto canonical = expr.Canonicalize();
  if (canonical.GetType() == SymbolicExprType::kConstant) {
    return canonical.GetValue();
  }
  return std::nullopt;
}

bool IsConstantValue(const SymbolicExpr& expr, int64_t value) {
  auto val = TryGetConstantValue(expr);
  return val.has_value() && *val == value;
}

}  // namespace

MinimalReshapeCategory GetMinimalReshapeCategory(
    const Shape& input_shape, const Shape& output_shape,
    llvm::ArrayRef<int64_t> input_ids, llvm::ArrayRef<int64_t> output_ids) {
  llvm::SmallVector<int64_t> input_non_one =
      GetNonOneDimensions(input_shape, input_ids);
  llvm::SmallVector<int64_t> output_non_one =
      GetNonOneDimensions(output_shape, output_ids);

  if (input_non_one == output_non_one) {
    if (input_ids.size() < output_ids.size()) {
      return MinimalReshapeCategory::kIncreaseRank;
    }
    if (input_ids.size() > output_ids.size()) {
      return MinimalReshapeCategory::kDecreaseRank;
    }
    return MinimalReshapeCategory::kIdentity;
  }

  if (input_non_one.size() == 1 && output_non_one.size() > 1) {
    return MinimalReshapeCategory::kExpandShape;
  }

  if (input_non_one.size() > 1 && output_non_one.size() == 1) {
    return MinimalReshapeCategory::kCollapseShape;
  }

  return MinimalReshapeCategory::kGeneric;
}

std::vector<MinimalReshape> GetMinimalReshapes(const Shape& input_shape,
                                               const Shape& output_shape) {
  CHECK_EQ(ShapeUtil::ElementsIn(input_shape),
           ShapeUtil::ElementsIn(output_shape))
      << "Input and output shapes must have the same number of elements.";

  std::vector<MinimalReshape> reshapes;
  int64_t input_dim_id = 0;
  int64_t output_dim_id = 0;
  int64_t input_num_elements = 1;
  int64_t output_num_elements = 1;
  SmallVector<int64_t> input_ids;
  SmallVector<int64_t> output_ids;

  const int64_t input_rank = input_shape.dimensions().size();
  const int64_t output_rank = output_shape.dimensions().size();
  while (input_dim_id < input_rank || output_dim_id < output_rank ||
         !input_ids.empty() || !output_ids.empty()) {
    if (input_dim_id < input_rank &&
        (input_ids.empty() || input_num_elements < output_num_elements)) {
      input_num_elements *= input_shape.dimensions(input_dim_id);
      input_ids.push_back(input_dim_id++);
      continue;
    }

    if (output_dim_id < output_rank &&
        (output_ids.empty() || output_num_elements < input_num_elements)) {
      output_num_elements *= output_shape.dimensions(output_dim_id);
      output_ids.push_back(output_dim_id++);
      continue;
    }

    // Once one shape is fully processed, absorb any remaining size-1 dimensions
    // from the other into the current minimal reshape. This groups trivial
    // dimensions, e.g., [1, 8, 1] -> [8] is a single minimal reshape.
    if (input_dim_id == input_rank) {
      while (output_dim_id < output_rank &&
             output_shape.dimensions(output_dim_id) == 1) {
        output_ids.push_back(output_dim_id++);
      }
    }
    if (output_dim_id == output_rank) {
      while (input_dim_id < input_rank &&
             input_shape.dimensions(input_dim_id) == 1) {
        input_ids.push_back(input_dim_id++);
      }
    }

    MinimalReshapeCategory category = GetMinimalReshapeCategory(
        input_shape, output_shape, input_ids, output_ids);
    reshapes.push_back(
        {DimensionRange(input_ids), DimensionRange(output_ids), category});
    input_ids.clear();
    output_ids.clear();
    input_num_elements = 1;
    output_num_elements = 1;
  }

  return reshapes;
}

std::string MinimalReshape::ToString() const {
  return absl::StrFormat("%v -> %v (%s)", input_dim_ids, output_dim_ids,
                         ReshapeCategoryToString(category));
}

llvm::SmallVector<int64_t> PositionsOfNonTrivialDims(
    absl::Span<const int64_t> dimensions) {
  llvm::SmallVector<int64_t> positions;
  for (const auto& [i, dim] : llvm::enumerate(dimensions)) {
    if (dim != 1) {
      positions.push_back(i);
    }
  }

  return positions;
}

void AddCollapseReshapeConstraint(TilingSpace& tiling_space,
                                  absl::Span<const int64_t> source_dims,
                                  absl::Span<const DimTile> source_tiles) {
  const int n = static_cast<int>(source_tiles.size());
  CHECK_EQ(source_dims.size(), n);
  if (n < 2) {
    return;
  }

  mlir::MLIRContext* ctx = tiling_space.mlir_context();
  const int64_t num_dims = tiling_space.num_dimensions();
  SmallVector<SymbolicExpr, 4> tile_sizes;
  tile_sizes.reserve(n);
  for (int k = 0; k < n; ++k) {
    SymbolicExpr canonical_size = source_tiles[k].size.Canonicalize();
    if (canonical_size.GetType() == SymbolicExprType::kConstant &&
        canonical_size.GetValue() == 1) {
      tile_sizes.push_back(canonical_size);
      continue;
    }
    if (canonical_size.GetType() == SymbolicExprType::kVariable) {
      int64_t var_id = canonical_size.GetValue();
      if (var_id >= num_dims && var_id < 2 * num_dims) {
        tile_sizes.push_back(CreateSymbolicVariable(var_id - num_dims, ctx));
        continue;
      }
    }
    VLOG(2) << "Skipping symbolic collapse reshape constraint: tile size "
            << source_tiles[k].size.ToString()
            << " is not a single tile-size variable or constant 1.";
    return;
  }

  // Only emit constraints when all outer strides are constant 1. Non-unit outer
  // strides are rare and may normalize to 1 in concrete mode when a tile size
  // becomes 1 (e.g. from reduce-window or gather), so defer them to concrete
  // verification.
  for (int k = 0; k < n - 1; ++k) {
    if (!IsConstantValue(source_tiles[k].stride, 1)) {
      VLOG(2) << "Skipping symbolic collapse reshape constraint: outer dim "
              << k << " has non-unit stride "
              << source_tiles[k].stride.ToString();
      return;
    }
  }

  std::optional<int64_t> inner_stride =
      TryGetConstantValue(source_tiles[n - 1].stride);
  if (!inner_stride.has_value() || *inner_stride <= 0) {
    VLOG(2) << "Skipping symbolic collapse reshape constraint: inner stride "
            << source_tiles[n - 1].stride.ToString()
            << " is not a positive constant.";
    return;
  }

  SmallVector<ConstraintExpression, 4> is_full;
  is_full.reserve(n);
  for (int m = 0; m < n; ++m) {
    ConstraintExpression full(
        {tile_sizes[m], Interval{source_dims[m], source_dims[m]}});
    if (m == n - 1 && *inner_stride > 1 &&
        source_dims[m] % *inner_stride == 0) {
      int64_t strided_full = source_dims[m] / *inner_stride;
      full = full || ConstraintExpression(
                         {tile_sizes[m], Interval{strided_full, strided_full}});
    }
    is_full.push_back(std::move(full));
  }

  ConstraintExpression collapse_constraint =
      ConstraintExpression::GetUnsatisfiable();
  for (int p = 0; p < n; ++p) {
    for (int q = p; q < n; ++q) {
      ConstraintExpression conjunction =
          ConstraintExpression::GetAlwaysSatisfied();
      for (int m = 0; m < p; ++m) {
        conjunction = conjunction &&
                      ConstraintExpression({tile_sizes[m], Interval{1, 1}});
      }
      for (int m = p + 1; m <= q; ++m) {
        conjunction = conjunction && is_full[m];
      }
      for (int m = q + 1; m < n; ++m) {
        conjunction = conjunction &&
                      ConstraintExpression({tile_sizes[m], Interval{1, 1}});
      }
      collapse_constraint = collapse_constraint || conjunction;
    }
  }
  tiling_space.AddConstraint(collapse_constraint);
}

void AddExpandReshapeConstraint(
    TilingSpace& tiling_space, int64_t source_dim_size,
    const DimTile& source_dt,
    absl::Span<const std::pair<SymbolicExpr, Interval>> source_constraints,
    absl::Span<const int64_t> target_dims) {
  const int n = static_cast<int>(target_dims.size());
  if (n < 2 || !IsConstantValue(source_dt.stride, 1)) {
    return;
  }

  mlir::MLIRContext* ctx = tiling_space.mlir_context();
  const int64_t num_dims = tiling_space.num_dimensions();
  SymbolicExpr canonical_size = source_dt.size.Canonicalize();
  if (canonical_size.GetType() != SymbolicExprType::kVariable) {
    return;
  }
  int64_t var_id = canonical_size.GetValue();
  if (var_id < num_dims || var_id >= 2 * num_dims) {
    return;
  }
  int64_t dim_id = var_id - num_dims;

  SymbolicExpr expected_offset =
      (CreateDimExpr(dim_id, ctx) * canonical_size).Canonicalize();
  if (source_dt.offset.Canonicalize() != expected_offset) {
    return;
  }

  const TilingSpace::DimensionInfo dim_info = tiling_space.dimensions()[dim_id];
  if (dim_info.peer_dim.has_value() ||
      dim_info.dimension_size < source_dim_size) {
    return;
  }

  for (const auto& [expr, interval] : source_constraints) {
    if (!expr.IsFunctionOfVariable(dim_id)) {
      continue;
    }
    if (expr.Canonicalize() != expected_offset || interval.lower > 0 ||
        interval.upper < source_dim_size - 1) {
      return;
    }
  }

  SmallVector<int64_t, 4> flat_strides(n, 1);
  for (int i = n - 2; i >= 0; --i) {
    flat_strides[i] = flat_strides[i + 1] * target_dims[i + 1];
  }

  SymbolicExpr tile_size_var = CreateSymbolicVariable(dim_id, ctx);
  ConstraintExpression expand_constraint =
      ConstraintExpression::GetUnsatisfiable();
  for (int k = 0; k < n; ++k) {
    ConstraintExpression conjunction =
        ConstraintExpression::GetAlwaysSatisfied();
    if (flat_strides[k] > 1) {
      conjunction =
          conjunction && ConstraintExpression(
                             {tile_size_var % flat_strides[k], Interval{0, 0}});
    }
    if (k > 0) {
      conjunction =
          conjunction &&
          ConstraintExpression(
              {CreateSymbolicConstant(flat_strides[k - 1], ctx) % tile_size_var,
               Interval{0, 0}});
    }
    expand_constraint = expand_constraint || conjunction;
  }
  tiling_space.AddConstraint(expand_constraint);
}

}  // namespace xla::gpu
