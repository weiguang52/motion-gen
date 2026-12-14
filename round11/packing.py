"""Remove masked computation while keeping the original 360-slot position convention."""
import torch
from torch import nn
from torch.nn.functional import pad

from round1.codec import check

HISTORY = 20
MAX_FUTURE = 180
COMPUTE = HISTORY+MAX_FUTURE
WIDTH = 360


def keep_positions(t, start):
    """Keep motion and any start token in place. Text never moves up to position 200."""
    cut = int(start)
    check(t.ndim >= 1 and len(t) >= WIDTH+cut, "short rotary table")
    return torch.cat((t[:COMPUTE+cut], t[WIDTH+cut:]), 0)


class Bias(nn.Module):
    """Keep the exact full input offset also available to the eager parity path."""
    def __init__(self, full):
        super().__init__()
        self.projection = full.projection
        self.register_buffer("offset", full.offset)

    def forward(self, x):
        return self.projection(x)+self.offset[:, :x.shape[1]]


def prepare(model):
    model.input_encoder = Bias(model.input_encoder)
    tables = []
    seen = set()
    for m in model.modules():
        rope = getattr(m, "rotary_emb", None)
        if rope is None or id(rope) in seen:
            continue
        seen.add(id(rope))
        full = rope.freqs_cis
        def reduce_table(t):
            return keep_positions(t, model.insert_start_token)
        short = tuple(map(reduce_table, full)) if isinstance(full, tuple) else reduce_table(full)
        tables.append((rope, full, short))
        rope.freqs_cis = short
    check(len(tables) > 0, "missing rotary embeddings")
    return tables


def packed(model):
    def call(*, x, x_mask_temporal, **kwargs):
        # The only public constructor admits at most 20+180 input frames.
        # Inactive motion keys are masked from both text and motion queries.
        y = model(x=x[:, :COMPUTE], x_mask_temporal=x_mask_temporal[:, :COMPUTE], **kwargs)
        return pad(y, (0, 0, 0, WIDTH-COMPUTE))
    return call
