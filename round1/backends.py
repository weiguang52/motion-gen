"""Frozen source-specific text and noise adapters. Import upstream code only in its own process."""
from contextlib import nullcontext
import gc
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence

from .adapter import flow_pair
from .codec import check, sha256
from .prepare import load_json

WEIGHTS = {"v2": "a22586c1ca5fd9b16a89fb492cc5991f8315b6216e5f812cf44dcfe583baaa6f",
           "hy": "d83f118f8d74db76249db86dcf9982a8229f43ef4e9fa11f683019d6230dd486"}


def ddpm_model_time(indices, steps):
    """Indices select q(t). The frozen continuous time embedder consumes t / (T - 1)."""
    check(steps > 1 and indices.ndim == 1 and indices.dtype == torch.long,
          "v2 expects a vector of original DDPM indices, not normalized or respaced indices")
    check(bool(((indices >= 0) & (indices < steps)).all()), "DDPM index outside original schedule")
    return indices.to(dtype=torch.float32) / float(steps - 1)


def _freeze(model):
    model.eval()
    model.requires_grad_(False)
    model.cuda()
    check(not any(p.requires_grad for p in model.parameters()), "unfrozen backbone")


class Backend:
    def __init__(self, cfg, rows):
        self.arm = cfg.arm
        self.checkpoint = WEIGHTS[self.arm]
        self.precision = nullcontext
        self.stats = cfg.dataset
        self.text = []
        self.text_count = len(rows)
        prompts = [r["text"] for r in rows]
        self.root = cfg.weights
        if self.arm == "hy":
            self._hy(prompts)
        else:
            self._v2(prompts, cfg.dataset)
        check(len(self.text) == self.text_count, "text cache incomplete")
        print("cached", len(self.text), "source prompts, backbone frozen", flush=True)

    def _hy(self, prompts):
        import yaml
        from hymotion.utils.loaders import load_object
        path = self.root/"latest.ckpt"
        check(sha256(path) == self.checkpoint, "wrong Lite checkpoint")
        config = yaml.safe_load((self.root/"config.yml").read_text())
        self.config_sha = sha256(self.root/"config.yml")
        self.stats = Path.cwd()/"stats"
        opts = config["train_pipeline_args"]
        encoder = load_object(opts["text_encoder_module"], opts["text_encoder_cfg"])
        _freeze(encoder)
        # Cache only valid tokens in CPU memory. Never feed captions through another model.
        with torch.no_grad():
            for start in range(0, len(prompts), 4):
                g, c, length = encoder.encode(text=prompts[start:start+4])
                for i, n in enumerate(length.cpu().tolist()):
                    check(0 < n <= 128, "HY token count")
                    self.text.append((g[i].detach().cpu().clone(), c[i, :n].detach().cpu().clone()))
                if start % 128 == 0:
                    print("HY text", start, flush=True)
        del encoder, g, c
        gc.collect()
        torch.cuda.empty_cache()
        self.model = load_object(config["network_module"], config["network_module_args"])
        state = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
        tag = "motion_transformer."
        weights = {k[len(tag):]: v for k, v in state.items() if k.startswith(tag)}
        self.model.load_state_dict(weights, strict=True)
        self.branch = "Lite/motion_transformer"
        self.keys = len(weights)
        _freeze(self.model)

    def _v2(self, prompts, dataset):
        from utils.model_factory import create_model_and_diffusion
        from train.internal.issue6_controls import stable_precision
        path = self.root/"model000190000.pt"
        check(sha256(path) == self.checkpoint, "wrong 272 S_B checkpoint")
        args = SimpleNamespace(**load_json(self.root/"args.json"))
        self.config_sha = sha256(self.root/"args.json")
        check(args.dataset == "humanml272" and args.gen_type == "ddpm" and args.arch == "dit"
              and args.text_encoder_type == "bert_clip" and args.diffusion_steps == 1000
              and args.issue6_fp32_attention_layernorm, "wrong 272 run")
        args.data_dir = str(dataset.resolve())
        self.model, self.diffusion = create_model_and_diffusion(args, None)
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        check(int(bundle["step"]) == 190000, "wrong step")
        self.branch = "S_B/model_avg"
        weights = bundle["model_avg"]
        self.keys = len(weights)
        for k in ("sequence_pos_encoder.pe", "embed_timestep.sequence_pos_encoder.pe"):
            weights.pop(k, None)
        missing, unexpected = self.model.load_state_dict(weights, strict=False)
        allowed = ("text_conditioner.clip_text_model.", "text_conditioner.bert_text_model.",
                   "clip_text_model.", "clip_model.", "global_clip_model.")
        bad = [s for s in missing if not s.startswith(allowed) and "sequence_pos_encoder" not in s
               and "q_zero" not in s]
        check(not unexpected and not bad, f"unexpected v2 keys {unexpected[:2]} {bad[:2]}")
        del bundle, weights
        self.precision = lambda: stable_precision(True)
        _freeze(self.model)
        with torch.no_grad():
            for start in range(0, len(prompts), 32):
                batch = self.model.encode_text(prompts[start:start+32])
                for i, n in enumerate((~batch["ctxt_mask"]).sum(-1).cpu().tolist()):
                    check(n > 0, "invalid BERT token count")
                    self.text.append((batch["vtxt"][:, i].detach().cpu().clone(),
                                      batch["ctxt"][:n, i].detach().cpu().clone()))

    def embeddings(self, indices):
        g, c = zip(*(self.text[i] for i in indices))
        lengths = torch.tensor([len(v) for v in c])
        context = pad_sequence(c, batch_first=True)
        if self.arm == "hy":
            context = torch.nn.functional.pad(context, (0, 0, 0, 128-context.shape[1]))
        mask = torch.arange(context.shape[1])[None] < lengths[:, None]
        return (torch.stack(g).cuda(), context.cuda(), mask.cuda())

    def pair(self, x, noise, u):
        if self.arm == "hy":
            return (*flow_pair(x, noise, u), u)
        t = (u*self.diffusion.num_timesteps).long().clamp(max=self.diffusion.num_timesteps-1)
        return self.diffusion.q_sample(x, t, noise=noise), x, t

    def predict(self, x, time, valid, embeddings):
        g, c, mask = embeddings
        if self.arm == "hy":
            return self.model(x=x, timesteps=time, vtxt_input=g, ctxt_input=c,
                              x_mask_temporal=valid, ctxt_mask_temporal=mask)
        y = {"text_embed": {"ctxt": c.transpose(0, 1), "vtxt": g.transpose(0, 1),
                            "ctxt_mask": ~mask}, "mask": valid[:, None, None]}
        # Bypass SpacedDiffusion's wrapper only after reproducing its exact transformation.
        # The upstream embedder clamps to [0,1]. Passing integers collapses all t >= 1.
        normalized = ddpm_model_time(time, self.diffusion.num_timesteps)
        out = self.model(x.transpose(1, 2).unsqueeze(2), normalized, y=y)
        return out.squeeze(2).transpose(1, 2)
