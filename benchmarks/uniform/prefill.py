"""Prefill resident GMM + compact complementary GMM. No D2D assembly."""

import torch
import torch_npu
from vllm_ascend.distributed.expert_transfer.bf16_expert_pool import (
    BF16ExpertPool as Pool,
)
from vllm_ascend.ops.fused_moe.sync_expert_offload_method import (
    SyncExpertOffloadMoEMethod as Method,
)

original_allocate = Pool.allocate
original_apply = Method.apply


def allocate(self, layer):
    cap = layer.expert_offload_resident.capacity
    assert cap == 210
    assert self.num_experts == 256 and 128 <= cap < 256
    self.num_experts = 256 - cap
    try:
        original_allocate(self, layer)
    finally:
        self.num_experts = 256
    self.complement = {}


def copy_layer(self, layer, weights, *, selected=None):
    assert selected is None
    index = layer.expert_offload_layer
    table = layer.expert_offload_resident.slot_to_expert
    inverse = {x: s for s, x in table.items()}
    missing = sorted(set(range(256)) - inverse.keys())
    assert len(inverse) == len(table) and len(missing) <= weights[0].shape[0]
    loads = [(x, s) for s, x in enumerate(missing)]
    layer.expert_offload_store.copy_prepared(index, weights, loads)
    self.complement[index] = (inverse, dict(loads))
    self.host_by_layer[index] += len(loads)


def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
    store = layer.expert_offload_store
    graph = store.decode_graph
    if graph is not None and graph.capturing:
        return original_apply(
            self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
        )
    assert shared_experts is None and shared_experts_input is None
    tokens, ranks = topk_ids.shape
    assert tokens == x.shape[0] and ranks == 8 and topk_weights.shape == topk_ids.shape
    pool = store.full_pool
    stream = torch.npu.current_stream()
    dispatch = stream.record_event()
    resident = layer.expert_offload_resident
    resident.wait_for_reader(stream)
    scratch = pool.load_layer(layer, prefetch=True)
    hot, cold = pool.complement[layer.expert_offload_layer]
    assert hot == {e: s for s, e in resident.slot_to_expert.items()}
    try:
        rows = route_device(self, layer, x, topk_ids, hot, cold, scratch)
    finally:
        pool.release(layer, stream)
        resident.record_reader(stream)
    return self.combine(x, rows, tokens, ranks, topk_weights, dispatch, stream)


Pool.allocate = allocate
Pool.copy_layer = copy_layer
Method.apply = apply


def route_device(method, layer, x, ids, hot, cold, scratch):
    cap = len(hot)
    table = [-1] * 256
    for e, slot in hot.items():
        table[e] = slot
    for e, slot in cold.items():
        table[e] = slot + cap
    assert sorted(table) == list(range(256))
    mapping = torch.tensor(table, dtype=torch.int32, device=x.device)
    physical = mapping[ids.long()]
    gathered, expanded, counts, _ = torch_npu.npu_moe_init_routing_v2(
        x,
        physical,
        active_num=ids.numel(),
        expert_num=256,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, 256],
        quant_mode=-1,
    )
    groups = counts.long()
    split = int(groups[:cap].sum().item()) if cold else ids.numel()
    assert 0 <= split <= ids.numel() and gathered.shape[0] == ids.numel()
    if split:
        value = method.compute_grouped_experts(
            gathered[:split],
            groups[:cap],
            layer.expert_offload_w13,
            layer.expert_offload_w2,
        )
        gathered[:split].copy_(value)
        del value
    if split < ids.numel():
        value = method.compute_grouped_experts(
            gathered[split:], groups[cap:], *(t[: len(cold)] for t in scratch)
        )
        gathered[split:].copy_(value)
        del value
    return gathered.index_select(0, expanded.flatten().abs().long())


def swiglu15(gathered, group_list, w13, w2):
    def gmm(x, w):
        return torch_npu.npu_grouped_matmul(
            [x],
            [w],
            split_item=2,
            group_type=0,
            group_list_type=1,
            group_list=group_list,
        )[0]

    return gmm(torch_npu.npu_swiglu(gmm(gathered, w13), dim=-1), w2)


Method.compute_grouped_experts = staticmethod(swiglu15)
