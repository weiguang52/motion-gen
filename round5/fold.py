"""Fold the 12 motion projections on an inference-only copy. Never save the folded base."""
from contextlib import contextmanager

import torch

from round1.codec import check


def targets(model):
    return [layer for block in model.double_blocks
            for layer in (block.motion_qkv, block.motion_out_proj)]


@torch.no_grad()
def fold(model, adapter):
    layers = targets(model)
    check(len(layers) == len(adapter.lora) == 12 and adapter.current is None,
          "unexpected low-rank targets")
    for p, low in zip(layers, adapter.lora):
        check(not p.weight.requires_grad and p.weight.dtype == torch.float32
              and p.weight.shape == (low.up.out_features, low.down.in_features), "wrong frozen base")
        delta = low.up.weight @ low.down.weight
        check(torch.isfinite(delta).all().item() and delta.abs().max().item() > 0., "bad LoRA")
        p.weight.add_(delta)
    adapter.remove()
    return len(layers)


@contextmanager
def temporarily_fold(model, adapter):
    """For an offline parity probe only. Restore tensors by copy, not subtraction."""
    layers = targets(model)
    backup = [p.weight.detach().clone() for p in layers]
    try:
        fold(model, adapter)
        adapter.handles.append(model.input_encoder.register_forward_hook(adapter._in_hook))
        yield
    finally:
        adapter.remove()
        with torch.no_grad():
            for p, weight in zip(layers, backup):
                p.weight.copy_(weight)
                check(torch.equal(weight, p.weight), "weight restoration")
        adapter.handles.append(model.input_encoder.register_forward_hook(adapter._in_hook))
        for p, low in zip(layers, adapter.lora):
            adapter.handles.append(p.register_forward_hook(adapter._extra(low)))
