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

#ifndef XLA_TSL_PLATFORM_LZ4_H_
#define XLA_TSL_PLATFORM_LZ4_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace tsl::lz4 {

// Compresses `input` into a raw LZ4 block (without a framing header or
// prepended size).
//
// Returns `absl::InvalidArgumentError` if `input` exceeds the maximum LZ4
// block input size (~2.11 GiB).
absl::StatusOr<std::vector<uint8_t>> CompressBlock(
    absl::Span<const uint8_t> input);

// Decompresses a raw LZ4 block (without a framing header or prepended size)
// into `output`, returning the number of bytes written.
//
// Returns `absl::InvalidArgumentError` if `compressed` is empty, malformed,
// truncated, or decompresses to more than `output.size()` bytes.
absl::StatusOr<size_t> DecompressBlock(absl::Span<const uint8_t> compressed,
                                       absl::Span<uint8_t> output);

}  // namespace tsl::lz4

#endif  // XLA_TSL_PLATFORM_LZ4_H_
