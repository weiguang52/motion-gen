"""Offline A2: mask BEFORE the frozen linear map, gate all context and supervision."""
from contextlib import contextmanager

import torch
from torch import nn

from .codec import check

GROUPS = ("support", "torso", "head", "left_arm", "right_arm", "dependent_xyz")
JOINT_GROUPS = (0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2, 3, 4, 2, 3, 4, 3, 4, 3, 4)


def channels(dim):
    # Hide all redundant position/velocity groups on a partial observation.
    rot = [g for g in JOINT_GROUPS for _ in range(6)]
    if dim == 201:
        return torch.tensor([0]*3+rot+[5]*66)
    if dim == 272:
        return torch.tensor([0]*8+[5]*132+rot)
    raise ValueError("expected 201 or 272")


def known_mask(dim, parts):
    if not parts:
        return torch.ones(len(GROUPS), dtype=torch.bool)
    check(set(parts) <= {"left_arm", "right_arm", "head"}, "unapproved part")
    return torch.tensor([g in parts for g in GROUPS], dtype=torch.bool)


def inputs(x, xt, valid, groups, lengths, support, policy, *, external_support=None):
    """x = normalized clean observations. Future x values cannot enter the context.

    support is a one-hot prefix state (unknown/standing/floor). policy is a
    text-derived one-hot (unspecified/maintain/allow transition). Explicit target
    support may be supplied at inference from an independent approved reference.
    """
    b, t, d = x.shape
    check(x.shape == xt.shape and groups.shape == (b, t, len(GROUPS))
          and lengths.shape == (b,) and valid.shape == (b, t)
          and support.shape == policy.shape == (b, 3), "conditioning dimensions")
    check(groups.dtype == valid.dtype == torch.bool, "masks must be boolean")
    indices = channels(d).to(x.device)
    groups = groups & valid[..., None]
    # A partial frame never exposes any derivative or position channels.
    groups = groups.clone()
    groups[..., 5] &= groups[..., :5].all(-1)
    visible = groups.index_select(-1, indices)
    history = (torch.arange(t, device=x.device)[None] < lengths[:, None]) & valid
    clean = torch.where(visible & history[..., None], x, 0.)
    lower = (indices == 0)
    if d == 272:
        # Add local pelvis height, which is not in the rotation group.
        lower[9] = True
    last = torch.arange(b, device=x.device), (lengths-1).clamp(min=0)
    anchor = torch.where(lower, clean[last], 0.)
    has_support = history[last] & groups[last][:, 0]
    if external_support is not None:
        check(external_support.shape == (b, d) and torch.isfinite(external_support).all().item(),
              "invalid support reference")
        anchor = torch.where(lower, external_support, 0.)
        has_support = torch.ones_like(has_support)
    state = torch.where(has_support[:, None], support, 0.)
    if external_support is None:
        # A censored lower body cannot reveal the original posture through intent.
        policy = torch.where(groups[:, :, 0].any(1, keepdim=True), policy, 0.)
    ctx = torch.cat((clean, anchor[:, None].expand(-1, t, -1),
                     history[..., None], groups,
                     state[:, None].expand(-1, t, -1),
                     policy[:, None].expand(-1, t, -1)), dim=-1)
    future = valid & ~history
    return (torch.where(visible, xt, 0.), ctx, (~groups & valid[..., None]).float(),
            visible & future[..., None])


def masked_loss(prediction, target, mask):
    # Average per sample so partial labels have explicit weights independent of dimension.
    count = mask.sum((1, 2))
    if (count == 0).any():
        raise ValueError("no supervised future frames")
    err = torch.where(mask, prediction.float()-target.float(), 0.)
    return (err.square().sum((1, 2))/count).mean()


def flow_pair(clean, noise, time):
    t = time.reshape(-1, 1, 1)
    return (1-t)*noise + t*clean, clean-noise


class LowRank(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x))  # alpha = rank


class A2(nn.Module):
    """Training-only delta weights. No new parameters, hooks or buffers in saved base state."""
    def __init__(self, model, backend, rank=32, *, motion_double_only=False):
        super().__init__()
        check(backend in ("hy", "v2") and rank == 32, "unexpected arm or rank")
        self.backend = backend
        self.handles = []
        self.current = None
        if backend == "hy":
            first = model.input_encoder
            layers = [p for m in model.double_blocks for p in (m.motion_qkv, m.motion_out_proj)]
            check(len(model.double_blocks)+len(model.single_blocks) == 18 and first.in_features == 201,
                  "expected Lite 18 blocks")
            if not motion_double_only:
                layers += [p for m in model.single_blocks for p in (m.linear1, m.linear2)]
            check(len(layers) > 0, "no motion targets")
        else:
            first = model.input_process.poseEmbedding
            layers = [p for m in model.seqDiT.blocks for p in (m.mlp[0], m.mlp[3])]
            check(len(layers) == 16 and first.in_features == 272, "expected v2 8 blocks")
        self.missing = nn.Parameter(torch.zeros(len(GROUPS), first.out_features))
        self.prefix_support_encoder = nn.Sequential(
            nn.Linear(first.in_features*2+len(GROUPS)+7, 128), nn.SiLU(),
            nn.Linear(128, first.out_features, bias=False))
        nn.init.zeros_(self.prefix_support_encoder[-1].weight)
        self.lora = nn.ModuleList(LowRank(layer, rank) for layer in layers)
        self.handles.append(first.register_forward_hook(self._in_hook))
        for layer, mod in zip(layers, self.lora):
            self.handles.append(layer.register_forward_hook(self._extra(mod)))

    def _extra(self, mod):
        def hook(layer, args, output):
            if self.current is not None:
                return output + mod(args[0]).to(output.dtype)
        return hook

    def _in_hook(self, layer, args, output):
        if self.current is None:
            return None
        context, missing = self.current
        residual = self.prefix_support_encoder(context) + missing @ self.missing
        if self.backend == "v2":
            residual = residual.transpose(0, 1)
        check(output.shape == residual.shape, "motion embedding shape mismatch")
        return output + residual.to(output.dtype)

    @contextmanager
    def enabled(self, context, missing):
        if self.current is not None:
            raise RuntimeError("offline adapters are not reentrant")
        self.current = (context, missing)
        try:
            yield
        finally:
            self.current = None

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
