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

// peer_store / peer_load move data between the GPUs of one replica group.
// Their operand and result shape is [W, ...], where W is the group size and
// dim 0 indexes the peer GPU. Dim 0 is a logical dim: the layout decides where
// it sits in memory (e.g. f32[2,128,64]{2,0,1} stores [row][gpu][col]).
// - peer_store(x): sends x[p] to GPU p, into scratch buffer `slot` on GPU p,
//   at the position for this GPU.
// - peer_load(st): reads this GPU's scratch buffer; result y[s] is what GPU s
//   sent. The operand must be the matching peer_store.
// The scratch buffer has the custom call's shape and layout.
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
