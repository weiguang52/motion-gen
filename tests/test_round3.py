"""Asset-free CPU tests for the offline rematch."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from round1.adapter import A2, known_mask, channels
from round1.codec import body, encode272, yaw_matrix
from round3.batch import SLOTS
from round3.control import Controlled, condition, neutral
from round3.compose import branch, features, redact
from round3.intent import CHANGE, EXPRESS, GENERIC, QUIET, route
from round3.objective import fk272, losses
from round3.prepare import input_digest


def clip():
    rng = np.random.default_rng(31)
    rest = rng.normal(0, .15, size=(22, 3))
    r = np.tile(np.eye(3), (72, 22, 1, 1))
    r[:, 0] = yaw_matrix(np.linspace(1.3, 3., len(r)))
    r[:, 14] = yaw_matrix(np.linspace(.1, -.4, len(r)))
    trans = rng.normal(0, .02, (len(r), 3))+[.5, .9, 1.3]
    return body(r, trans, rest)


def toy():
    double = [SimpleNamespace(motion_qkv=nn.Linear(8, 24), motion_out_proj=nn.Linear(8, 8))
              for _ in range(6)]
    single = [SimpleNamespace(linear1=nn.Linear(8, 24), linear2=nn.Linear(8, 8))
              for _ in range(12)]
    return SimpleNamespace(input_encoder=nn.Linear(201, 8), double_blocks=double, single_blocks=single)


class TestPolicies(unittest.TestCase):
    def test_annotation_over_language(self):
        self.assertEqual(route("A person stands back up", seated=True, phase="prepare_rise"), EXPRESS)
        self.assertEqual(route("A person stays still", seated=True, phase="rising"), CHANGE)
        self.assertEqual(route("waves", seated=True, phase="quiet"), QUIET)
        with self.assertRaises(ValueError):
            route("waves", seated=True, phase="sit-ish")

    def test_minimal_pairs(self):
        self.assertEqual(route("in preparation to get up", seated=True), EXPRESS)
        self.assertEqual(route("stands back up", seated=True), CHANGE)
        self.assertEqual(route("prepares to stand up, then rises", seated=True), CHANGE)
        self.assertEqual(route("A person waves a hand.", seated=True), EXPRESS)
        self.assertEqual(route("A person waves a hand.", seated=False), GENERIC)
        self.assertEqual(route("A person stays still.", seated=True), QUIET)
        self.assertEqual(route("gets up from the floor", seated=True), CHANGE)
        self.assertEqual(sum(SLOTS.values()), 32)

    def test_double_only_and_legacy_paths(self):
        model = toy()
        a = Controlled(model, "hy")
        self.assertEqual(len(a.lora), 12)
        for b in model.single_blocks:
            self.assertFalse(b.linear1._forward_hooks or b.linear2._forward_hooks)
        self.assertTrue(model.double_blocks[0].motion_qkv._forward_hooks)
        a.remove()
        self.assertFalse(model.double_blocks[0].motion_qkv._forward_hooks)
        old = A2(model, "hy")
        self.assertEqual(len(old.lora), 36)
        old.remove()


class TestSupervision(unittest.TestCase):
    def test_future_cannot_set_prefix_floor(self):
        c = clip()
        out = features(c, 20)
        p = c["transl"].copy()
        p[20:, 1] -= 7.
        alt = features(body(c["pose_mats"], p, c["rest_joints"]), 20)
        self.assertEqual(input_digest(out), input_digest(alt))
        self.assertFalse(np.allclose(out["v2"][20:], alt["v2"][20:]))
        b = features(branch(c, 48), 20)
        self.assertEqual(input_digest(b), input_digest(out))
        np.testing.assert_allclose(b["v2"][20:, :2], 0., atol=1.e-6)
        np.testing.assert_allclose(b["v2"][20:, 74:140], 0., atol=1.e-6)

    def test_donor_cannot_replace_lower(self):
        c = clip()
        d = dict(pose_mats=c["pose_mats"][:30, [14, 17, 19, 21]],
                 joint_ids=np.array([14, 17, 19, 21]))
        masked = redact(d, ["right_arm"])
        for k, size in (("hy", 201), ("v2", 272)):
            allow = known_mask(size, ["right_arm"])[channels(size)].numpy()
            self.assertFalse(np.any(masked[k][:, ~allow]))
        v = branch(c, 48, d)
        np.testing.assert_array_equal(v["pose_mats"][:20], c["pose_mats"][:20])
        np.testing.assert_array_equal(v["pose_mats"][20:, :12],
                                      np.repeat(c["pose_mats"][19:20, :12], 48, axis=0))
        d["joint_ids"][0] = 0
        with self.assertRaises(ValueError):
            branch(c, 48, d)
        with self.assertRaises(ValueError):
            redact(d, ["right_arm"])

    def test_fk_272_reproduces_position_frame(self):
        c = clip()
        v, _ = encode272(c)
        x = torch.as_tensor(v).unsqueeze(0)
        fk = fk272(x, torch.as_tensor(c["rest_joints"], dtype=x.dtype))
        torch.testing.assert_close(fk.flatten(-2), x[..., 8:74], atol=1.e-5, rtol=1.e-5)
        st = neutral(x[:, 19], torch.zeros(272), torch.ones(272))
        torch.testing.assert_close(st[:, 74:140], torch.zeros(1, 66))
        torch.testing.assert_close(st[:, :8], torch.tensor([[0., 0., 1., 0., 0., 0., 1., 0.]]))

    def test_masks_and_gradient(self):
        torch.manual_seed(13)
        for d in (201, 272):
            x = torch.randn(3, 44, d)
            xt = torch.randn_like(x)
            groups = torch.ones(3, 44, 6, dtype=torch.bool)
            groups[2] = known_mask(d, ["head"])
            h = torch.tensor([20, 20, 0])
            states = torch.tensor([[0., 0., 1.]]).expand(3, -1)
            policies = torch.tensor([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
            valid = torch.arange(44)[None].expand(3, -1) < 40
            z, ctx, missing, mask = condition(x, xt, valid, groups, h, states, policies)
            self.assertTrue(torch.equal(z[:2, :20], x[:2, :20]))
            self.assertTrue(ctx[0, :, d:2*d].any())
            self.assertFalse(ctx[1:, :, d:2*d].any())
            self.assertFalse(z[:, 40:].any())
            alt = x.clone()
            alt[:2, 20:] += 1000
            alt[2, :, :20] -= 1000
            z2, ctx2, _, _ = condition(alt, xt, valid, groups, h, states, policies)
            self.assertTrue(torch.equal(ctx2, ctx) and torch.equal(z, z2))
            pred = torch.randn_like(x, requires_grad=True)
            stream = SimpleNamespace(active=torch.ones(d, dtype=torch.bool), mu=torch.zeros(d),
                                     std=torch.ones(d), rest=torch.randn(22, 3))
            total, aux = losses(pred, x, x, z, torch.full((3,), .5), mask, h, valid, stream)
            total.backward()
            self.assertTrue(torch.isfinite(aux).all() and torch.isfinite(pred.grad).all())
            self.assertFalse(pred.grad[~mask].any())
            self.assertTrue(pred.grad[mask].any())

    def test_anchor_release_abstention_and_padding(self):
        a = Controlled(toy(), "hy")
        n, b = 360, 4
        ids = torch.tensor([EXPRESS, CHANGE, QUIET, QUIET])
        groups = torch.ones(b, n, 6, dtype=torch.bool)
        groups[-1] = known_mask(201, ["head"])
        ctx = torch.ones(b, n, 415)
        lengths = torch.tensor([20, 20, 0, 20])
        state = torch.tensor([[0., 0., 1.]]).expand(b, -1)
        args = (ctx, lengths, ids, state, groups, torch.zeros(201), torch.ones(201))
        zero = a.reference(*args)
        self.assertFalse(zero[1].any())
        with torch.no_grad():
            a.skip.fill_(1.)
        ref, amount = a.reference(*args)
        self.assertGreater(amount[0, 119, 0], 0.)
        self.assertFalse(amount[1, 25:].any())
        self.assertFalse(amount[2:].any())
        self.assertFalse(amount[:, :20].any())
        sample = torch.zeros_like(amount)
        corrected = a.correct(sample, sample, torch.ones(b), (ref, amount))
        self.assertTrue(torch.isfinite(corrected).all())
        self.assertFalse(corrected.any())
        a.remove()


class PairedIntervalTests(unittest.TestCase):
    def test_ground_warnings_distinguish_air_and_low_ankles(self):
        from round3.ground import foot_ranges, summarize
        joints = np.zeros((10, 22, 3))
        joints[0, [7, 8, 10, 11], 1] = .20
        joints[1, 7, 1] = .20
        deep = joints.copy()
        deep[1, 8, 1] = -.20
        a, b = foot_ranges(joints), foot_ranges(deep)
        self.assertEqual(a[:2], [0., .1])
        self.assertEqual(b[:2], [.1, .1])
        self.assertEqual(summarize([a, b])["warning_gt_10pct"], 1)
        with self.assertRaisesRegex(ValueError, "invalid foot geometry"):
            foot_ranges(joints[:0])

    def test_scalar_output_is_finite_and_exclusive(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from round3.secondary import write
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"secondary.json"
            with self.assertRaises(ValueError):
                write(path, [np.float32(np.inf)])
            self.assertFalse(path.exists())
            with self.assertRaises(TypeError):
                write(path, np.zeros(1))
            self.assertFalse(path.exists())
            write(path, {"middle_frames": np.int64(7), "success": np.bool_(True)})
            self.assertEqual(json.loads(path.read_text()), {"middle_frames": 7, "success": True})
            with self.assertRaises(FileExistsError):
                write(path, {})

    def test_same_case_duration_swap(self):
        from round3.duration import merge
        rows = [dict(case_id=f"{c}-{n}", prefix_id="p", condition=c, future_frames=90 if n < 100 else 180)
                for c in ("express", "hold", "rise") for n in range(200)]
        sample = dict(continuous_success=True, success=True, seam_ok=True, floor=True,
                      high_tail=False, action_ok=True)
        a = {r["case_id"]: dict(sample, continuous_success=r["future_frames"] == 90) for r in rows}
        b = {r["case_id"]: dict(sample, continuous_success=r["future_frames"] == 180) for r in rows}
        d = merge(rows, a, b)
        for c in d.values():
            self.assertEqual((c["only_90"], c["only_180"], c["both"]), (200, 0, 0))
        with self.assertRaisesRegex(ValueError, "duplicate duration"):
            merge(rows+[rows[0]], a, b)

    def test_ranking_blocks_and_pairing(self):
        from round3.uncertainty import compute
        models = ["v2_base", "v2_2k", "hy_base", "hy_2k"]
        rows = [dict(case_id=f"{g}-{c}-{n}", group=g, prefix_id="p", condition=c)
                for g in range(8) for c in ("express", "hold", "rise") for n in range(25)]
        rows += [dict(case_id=f"n-{a}-{n}", action=a, prefix_id="")
                 for a in range(16) for n in range(10)]
        data = {m: {r["case_id"]: dict(continuous_success=r.get("group", 8) < 4,
                                         success=m.endswith("2k")) for r in rows} for m in models}
        protocol = dict(bootstrap=dict(seed=904, draws=100), models=models, rows=rows,
                        ranking=dict(continuous_expression=.5, continuous_still=.2,
                                     continuous_rise=.2, single_segment=.1))
        stats = dict(ranking=dict(zip(models, [.45, .55, .45, .55])))
        result = compute(protocol, data, stats)
        np.testing.assert_allclose(result["hy_minus_v2_2k"], 0.)
        np.testing.assert_allclose(result["v2_delta"], .1)
        self.assertGreater(result["hy_base"][2], result["hy_base"][1])
        self.assertEqual(result, compute(protocol, data, stats))
        stats["ranking"]["hy_base"] = 0.
        with self.assertRaisesRegex(ValueError, "ranking disagreement"):
            compute(protocol, data, stats)
        rows.pop()
        with self.assertRaisesRegex(ValueError, "unbalanced cells"):
            compute(protocol, data, stats)


if __name__ == "__main__":
    unittest.main()
