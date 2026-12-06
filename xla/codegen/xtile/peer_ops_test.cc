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

#include "xla/codegen/xtile/peer_ops.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::testing::ElementsAre;

TEST(PeerOpsTest, RoundTripsPeerOpConfigBackendConfig) {
  std::unique_ptr<HloInstruction> param = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 8}), "p");
  std::unique_ptr<HloInstruction> store = HloInstruction::CreateCustomCall(
      param->shape(), {param.get()}, kPeerStoreCustomCallTarget);
  PeerOpConfig config;
  config.set_slot(3);
  config.set_double_buffered(true);
  ReplicaGroup* group = config.add_replica_groups();
  group->add_replica_ids(0);
  group->add_replica_ids(1);
  config.set_group_mode(
      CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA);
  ASSERT_OK(store->set_backend_config(config));
  ASSERT_OK_AND_ASSIGN(PeerOpConfig parsed,
                       store->backend_config<PeerOpConfig>());
  EXPECT_EQ(parsed.slot(), 3);
  EXPECT_TRUE(parsed.double_buffered());
  ASSERT_EQ(parsed.replica_groups_size(), 1);
  EXPECT_THAT(parsed.replica_groups(0).replica_ids(), ElementsAre(0, 1));
  EXPECT_EQ(parsed.group_mode(),
            CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA);
}

TEST(PeerOpsTest, IdentifiesPeerOpCustomCalls) {
  std::unique_ptr<HloInstruction> param = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 8}), "p");
  std::unique_ptr<HloInstruction> store = HloInstruction::CreateCustomCall(
      param->shape(), {param.get()}, kPeerStoreCustomCallTarget, "");
  std::unique_ptr<HloInstruction> load = HloInstruction::CreateCustomCall(
      param->shape(), {store.get()}, kPeerLoadCustomCallTarget, "");
  std::unique_ptr<HloInstruction> other = HloInstruction::CreateCustomCall(
      param->shape(), {param.get()}, "other", "");
  EXPECT_TRUE(IsPeerStoreOp(store.get()));
  EXPECT_FALSE(IsPeerLoadOp(store.get()));
  EXPECT_TRUE(IsPeerOp(store.get()));
  EXPECT_TRUE(IsPeerLoadOp(load.get()));
  EXPECT_FALSE(IsPeerStoreOp(load.get()));
  EXPECT_TRUE(IsPeerOp(load.get()));
  EXPECT_FALSE(IsPeerOp(other.get()));
  EXPECT_FALSE(IsPeerOp(param.get()));
  EXPECT_FALSE(IsPeerOp(nullptr));
}

}  // namespace
}  // namespace xla::xtile
