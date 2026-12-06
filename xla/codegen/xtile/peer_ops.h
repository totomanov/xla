/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#ifndef XLA_CODEGEN_XTILE_PEER_OPS_H_
#define XLA_CODEGEN_XTILE_PEER_OPS_H_

#include "absl/base/nullability.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla::xtile {

inline constexpr absl::string_view kPeerStoreCustomCallTarget =
    "__xtile$peer_store";
inline constexpr absl::string_view kPeerLoadCustomCallTarget =
    "__xtile$peer_load";

inline bool IsPeerStoreOp(const HloInstruction* absl_nullable instr) {
  return instr != nullptr && instr->IsCustomCall(kPeerStoreCustomCallTarget);
}

inline bool IsPeerLoadOp(const HloInstruction* absl_nullable instr) {
  return instr != nullptr && instr->IsCustomCall(kPeerLoadCustomCallTarget);
}

inline bool IsPeerOp(const HloInstruction* absl_nullable instr) {
  return IsPeerStoreOp(instr) || IsPeerLoadOp(instr);
}

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_PEER_OPS_H_
