# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.distributed.expert_transfer.bf16_decode_graph import BF16DecodeGraph, DecodeBinding


def test_padded_capacity_prunes_all_dispatch_tables():
    descs = [
        SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_tokens=n, num_reqs=n, uniform_token_count=1)
        for n in (1, 2, 4, 8, 16, 32)
    ]
    graph = SimpleNamespace(_capture_descs={0: descs}, _candidates={0: descs}, _decode_descs={0: descs})
    layers = {i: SimpleNamespace(expert_offload_resident=SimpleNamespace(capacity=n)) for i, n in enumerate((192, 96))}
    BF16DecodeGraph.filter_descriptors(graph, SimpleNamespace(full_pool=SimpleNamespace(bindings=layers)))
    assert graph._capture_descs == graph._candidates == graph._decode_descs == {0: descs[:4]}


def test_only_real_routes_are_loaded(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    monkeypatch.setattr(torch.npu, "set_device", lambda device: None)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext())
    binding = DecodeBinding.__new__(DecodeBinding)
    binding.owner = SimpleNamespace(capturing=False, store=SimpleNamespace(real_rows=3), device=None, load_stream=None)
    binding.owner.max_rows = 8
    binding.num_slots = 32
    ids = [list(range(8)), list(range(7, 15)), list(range(16, 24))]
    binding.ids = torch.tensor(ids + [list(range(248, 256))] * 5)
    binding.scores = torch.ones(8, 8)
    table = dict(enumerate(range(32)))
    resident = SimpleNamespace(prepare=Mock(return_value=table), slot_to_expert=table)
    binding.layer = SimpleNamespace(expert_offload_resident=resident)
    binding.mapping = Mock()
    binding.update(4)
    resident.prepare.assert_called_once_with(binding.layer, set(range(24)) - {15}, ids, [[1.0] * 8] * 3)
    binding.mapping.update.assert_called_once_with(tuple(range(32)))


def test_padding_reuses_first_route_and_zeroes_only_padding(monkeypatch):
    from vllm_ascend.distributed.expert_transfer import expert_offload_manager as manager

    mask = torch.zeros(5, dtype=torch.bool)
    monkeypatch.setattr(manager, "get_forward_context", lambda: SimpleNamespace(is_padding=mask))
    ids = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    weights = torch.arange(32, dtype=torch.float32).reshape(4, 8) + 1
    for real in (4, 3, 1, 0, 4):
        mask[:real] = False
        mask[real:] = True
        routed, scores = manager.mask_graph_padding(ids, weights)
        assert torch.equal(routed[:real], ids[:real])
        assert torch.equal(scores[:real], weights[:real])
        assert torch.equal(routed[real:], ids[:1].expand(4 - real, -1))
        assert not scores[real:].count_nonzero()
    assert ids[-1, -1] == 31 and weights[-1, -1] == 32


def test_gdn_ba_uses_real_batch_alignment(monkeypatch):
    from vllm_ascend.attention import gdn

    mask = torch.empty(24, dtype=torch.bool)
    monkeypatch.setattr(gdn, "get_forward_context", lambda: SimpleNamespace(is_padding=mask))

    # Distinguish the two projection paths even on CPU. The replay mask
    # changes in-place when a request finishes or the next one joins.
    def project(x):
        return x + int(x.shape[0] == 16), None

    layer = SimpleNamespace(in_proj_ba=project)
    for bucket, prefix in ((16, 15), (24, 16)):
        inputs = torch.arange(bucket * 2).view(bucket, 2)
        full, _ = project(inputs)
        for real in (16, 15, 9, bucket, 16, 1):
            mask[:real] = False
            mask[real:] = True
            actual = gdn._bf16_graph_ba(layer, inputs, full, prefix)
            expected, _ = project(inputs[:real])
            assert torch.equal(actual[:real], expected)
            assert actual.shape == full.shape


def test_single_row_map_invalidates_old_routes(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_ascend.distributed.expert_transfer.expert_offload_utils import ExpertMapBuffer

    monkeypatch.setattr(torch.npu, "set_device", lambda device: None)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext())
    binding = DecodeBinding.__new__(DecodeBinding)
    binding.owner = SimpleNamespace(
        capturing=False, store=SimpleNamespace(real_rows=1), device=None, load_stream=None, max_rows=1
    )
    binding.num_slots = 192
    binding.mapping = ExpertMapBuffer(256, torch.device("cpu"))
    table = dict(enumerate(reversed(range(192))))
    slots = {expert: slot for slot, expert in table.items()}
    resident = SimpleNamespace(prepare=Mock(return_value=slots), slot_to_expert=table)
    binding.layer = SimpleNamespace(expert_offload_resident=resident)
    binding.scores = torch.ones(1, 8)
    for start in (7, 99):
        row = list(range(start, start + 8))
        binding.ids = torch.tensor([row], dtype=torch.int32)
        binding.update(1)
        resident.prepare.assert_called_with(binding.layer, set(row), [row], [[1.0] * 8])
        assert binding.mapping.remap(binding.ids).tolist() == [[slots[e] for e in row]]
        assert (binding.mapping.host_map >= 0).sum().item() == 8
    assert binding.mapping.host_map[7].item() == -1
