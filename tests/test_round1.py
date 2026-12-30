"""CPU-only regression tests. Synthetic fixtures only, no training data or model downloads."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from round1 import adapter as ad
from round1 import benchmark as bench
from round1 import codec
from round1 import contract as schema
from round1.audit import empirical
from round1.prepare import approved_extra
from round1.train import config


def clip():
    rng = np.random.default_rng(42)
    rest = rng.normal(0, .13, size=(22, 3))
    r = codec.rot6d_to_matrix(rng.normal(size=(41, 22, 6)))
    r[:, 0] = codec.yaw_matrix(np.linspace(1.3, 4., len(r))) @ np.array(
        [[1, 0, 0], [0, .8, -.6], [0, .6, .8]])
    trans = rng.normal(0, .2, (len(r), 3))+[.5, .9, 1.3]
    return codec.body(r, trans, rest)


class CodecTests(unittest.TestCase):
    def test_both_layouts_and_heading(self):
        c = clip()
        hy = codec.encode201(c)
        x, ctx = codec.encode272(c)
        np.testing.assert_array_equal(hy[:, 3:9], c["pose_mats"][:, 0, :, :2].reshape(-1, 6))
        np.testing.assert_array_equal(x[:, 146:152], c["pose_mats"][:, 1, :2, :].reshape(-1, 6))
        np.testing.assert_array_equal(hy[:, 135:138], np.zeros((len(hy), 3)))
        for restored in (codec.decode201(hy, c["rest_joints"]), codec.decode272(x, c["rest_joints"], ctx)):
            self.assertLess(codec.max_mm(c["joints"], restored["joints"]), .1)
            np.testing.assert_allclose(c["pose_mats"], restored["pose_mats"], atol=2e-5)
        self.assertGreater(codec.max_mm(c["joints"], codec.decode272(x, c["rest_joints"])["joints"]), 1.)

    def test_raw_tail_never_overrides_fk(self):
        c = clip()
        x = codec.encode201(c)
        stats = empirical(x[None], {"rig": c["rest_joints"]})["residual_mm"]["rig"]
        self.assertLess(stats["pelvis"]["mean"], .001)
        self.assertGreater(stats["remove_yaw"]["mean"], 10)
        x[:, -1] += .5
        restored = codec.decode201(x, c["rest_joints"])
        self.assertAlmostEqual(float(restored["position_residual"][:, -1, 2].mean()), .5, places=5)
        self.assertLess(codec.max_mm(c["joints"], restored["joints"]), .1)
        x[:, 3:9] = 0.
        with self.assertRaises(ValueError):
            codec.decode201(x, c["rest_joints"])

    def test_bad_frame_and_rotation(self):
        c = clip()
        x, _ = codec.encode272(c)
        x[:, 2:8] = 0.
        with self.assertRaises(ValueError):
            codec.decode272(x, c["rest_joints"])
        c["pose_mats"][:, 2, 0] *= -1
        with self.assertRaises(ValueError):
            codec.encode201(c)
        with self.assertRaises(ValueError):
            codec.check_canonical(dict(clip(), fps=np.array(20.)))


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"test"
        self.h = schema.human(clip())
        self.z = schema.contacts(self.h)
        self.lineage = dict(model_sha256="0"*64, statistics_sha256="1"*64, prompt="waving",
                            seed=5, sampler={"steps": 10})

    def write(self, r):
        return schema.write(self.path, self.h, self.z, r, source_provenance=self.lineage,
                            license_scope="unit", split="generated")

    def test_missing_robot_and_tamper(self):
        self.assertFalse(self.write(schema.unavailable())["robot_available"])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            schema.validate(self.path, require_robot=True)
        self.assertEqual(len(list(self.path.iterdir())), 4)
        with (self.path/"contacts.npz").open("ab") as f:
            f.write(b"tampering")
        with self.assertRaisesRegex(ValueError, "checksum"):
            schema.validate(self.path)

    def test_unknown_contact_and_lineage(self):
        self.z["valid"][0, 0] = True
        with self.assertRaisesRegex(ValueError, "label"):
            schema.check_contacts(self.h, self.z)
        obj = schema.contacts(self.h, [{"start_s": -1, "end_s": 5}])
        with self.assertRaisesRegex(ValueError, "event range"):
            schema.check_contacts(self.h, obj)
        self.z = schema.contacts(self.h)
        self.lineage["statistics_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "lineage"):
            self.write(schema.unavailable())

    def test_no_pickle(self):
        self.h["joint_names"] = np.array(codec.JOINTS, dtype=object)
        with self.assertRaisesRegex(ValueError, "object"):
            self.write(schema.unavailable())

    def test_robot_must_have_own_clock_sites_and_valid_quaternions(self):
        n = 121
        r = dict(available=np.array(True), urdf_sha256=np.array("a"*64), time_s=np.arange(n)/90.,
                 fps=np.array(90.), joint_names=np.array(["q1"]), body_names=np.array(["body"]),
                 foot_sites=np.array(["l1", "l2", "r1", "r2"]), base_pos_w=np.zeros((n, 3)),
                 base_quat_wxyz=np.tile([1., 0., 0., 0.], (n, 1)), q=np.zeros((n, 1)),
                 dq=np.zeros((n, 1)), body_pos_w=np.zeros((n, 1, 3)),
                 body_quat_wxyz=np.tile([1., 0., 0., 0.], (n, 1, 1)),
                 body_vel_w=np.zeros((n, 1, 3)), body_omega_w=np.zeros((n, 1, 3)),
                 foot_points_w=np.zeros((n, 4, 3)), foot_contact=np.full((n, 4), -1, np.int8),
                 foot_valid=np.zeros((n, 4), bool), tracking_weight=np.ones((n, 1)),
                 tracking_valid=np.ones((n, 1), bool))
        self.assertTrue(self.write(r)["robot_available"])
        schema.validate(self.path, require_robot=True)
        r["body_quat_wxyz"][1] *= -1
        with self.assertRaisesRegex(ValueError, "discontinuity"):
            schema.check_robot(r, self.h["time_s"][-1])


class ConditioningTests(unittest.TestCase):
    def test_local_mask_ignores_lower_noise_targets_state_and_redundant_xyz(self):
        for d in (201, 272):
            parts = ad.known_mask(d, ["right_arm"])
            g = parts.expand(2, 8, -1).clone()
            visible = g.index_select(-1, ad.channels(d))
            self.assertEqual(int(visible[0, 0].sum()), 24)
            x, y = torch.randn(2, 8, d), torch.randn(2, 8, d)
            valid = torch.ones((2, 8), dtype=torch.bool)
            valid[:, -1] = False
            args = (valid, g, torch.tensor([3, 3]))
            tag = torch.zeros(2, 3)
            a = ad.inputs(x, y, *args, tag, tag)
            alt = x.masked_fill(~visible, 47)
            b = ad.inputs(alt, y.masked_fill(~visible, -61), *args, tag+5, tag+12)
            for u, v in zip(a, b):
                self.assertTrue(torch.equal(u, v))
            mask = a[-1]
            self.assertEqual(int(mask.sum()), 2*4*24)
            self.assertTrue(torch.equal(ad.masked_loss(x, y, mask), ad.masked_loss(alt, y, mask)))
            self.assertEqual(float(ad.masked_loss(x, x.masked_fill(~mask, 12), mask)), 0.)
            with self.assertRaises(ValueError):
                ad.masked_loss(x, y, torch.zeros_like(mask))

    def test_future_not_context(self):
        x = torch.randn((2, 9, 272))
        tag = torch.zeros(2, 3)
        args = (torch.randn_like(x), torch.ones(2, 9, dtype=torch.bool),
                torch.ones(2, 9, 6, dtype=torch.bool), torch.tensor([3, 3]), tag, tag)
        a = ad.inputs(x, *args)
        x[:, 3:] = -123.
        b = ad.inputs(x, *args)
        self.assertTrue(torch.equal(a[1], b[1]))
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertFalse(a[-1][:, :3].any())

    def test_noise_and_zero_start(self):
        x = torch.randn((2, 9, 201))
        noise = torch.randn_like(x)
        xt, velocity = ad.flow_pair(x, noise, torch.tensor([0., 1.]))
        self.assertTrue(torch.equal(xt[0], noise[0]) and torch.equal(xt[1], x[1]))
        self.assertTrue(torch.equal(velocity, x-noise))
        a = ad.LowRank(torch.nn.Linear(201, 16), 32)
        out = a(x)
        self.assertEqual(float(out.abs().max()), 0.)
        out.sum().backward()
        self.assertGreater(float(a.up.weight.grad.abs().max()), 0.)

    def test_review_and_pilot_gate(self):
        with self.assertRaises(ValueError):
            ad.known_mask(201, ["legs"])
        with self.assertRaisesRegex(ValueError, "review"):
            list(approved_extra(None, {"x": {}}, {"records": [dict(id="x", reviewed=False)]}, None, set()))
        cli = "--arm hy --dataset d --pack p --out o --weights w --frozen f".split()
        self.assertEqual(config(cli).updates, 0)
        self.assertEqual(config(cli+["--mode", "check"]).updates, 200)
        with self.assertRaisesRegex(ValueError, "acceptance"):
            config(cli+["--mode", "pilot"])


class BenchmarkTests(unittest.TestCase):
    def test_cluster_resampling_and_missing_ratings(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = []
            for group in ("a", "b"):
                for kind in bench.CONDITIONS:
                    for i in range(1 if group == "a" else 5):
                        cases.append(dict(group=group, condition=kind, case_id=f"{group}-{kind}-{i}"))
            paths = [Path(folder)/f"{i}.csv" for i in range(2)]
            for i, path in enumerate(paths):
                with path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["case_id", *bench.GRADES])
                    for c in cases:
                        writer.writerow([c["case_id"]]+[int(i == 1 and c["group"] == "a")]*6)
            res = bench.paired(cases, *paths)
            self.assertEqual(res["all"]["joint"]["delta"], .5)
            self.assertEqual(res["rise"]["semantic"]["ci95"], [0., 1.])
            paths[0].write_text("case_id\n")
            with self.assertRaisesRegex(ValueError, "missing"):
                bench.paired(cases, *paths)


class ContinuousTimeTests(unittest.TestCase):
    def test_ddpm_time_grid_and_rejections(self):
        from round1.backends import ddpm_model_time

        grid = torch.arange(1000)
        normalized = ddpm_model_time(grid, 1000)
        self.assertEqual(normalized.dtype, torch.float32)
        self.assertEqual(len(normalized.unique()), 1000)
        torch.testing.assert_close(normalized.clamp(0., 1.) * 999, grid.float(), rtol=0, atol=1.e-4)
        self.assertEqual(normalized[0].item(), 0.)
        self.assertEqual(normalized[-1].item(), 1.)
        for bad in (torch.tensor([-1]), torch.tensor([1000]), torch.tensor([.5]), grid[None]):
            with self.assertRaises(ValueError):
                ddpm_model_time(bad, 1000)
        with self.assertRaises(ValueError):
            ddpm_model_time(grid, 1)

    def test_v2_noises_by_index_but_calls_network_with_normalized_original_time(self):
        from round1.backends import Backend
        from unittest.mock import Mock
        b = Backend.__new__(Backend)
        b.arm = "v2"
        b.diffusion = Mock(num_timesteps=1000)
        x, noise = torch.ones(4, 3, 272), torch.zeros(4, 3, 272)
        b.diffusion.q_sample.return_value = x
        b.model = Mock(return_value=x.transpose(1, 2).unsqueeze(2))
        t = torch.tensor([0., .123, .551, .99999])
        z, _, idx = b.pair(x, noise, t)
        torch.testing.assert_close(idx, torch.tensor([0, 123, 551, 999]))
        torch.testing.assert_close(b.diffusion.q_sample.call_args.args[1], idx)
        valid = torch.ones(4, 3, dtype=torch.bool)
        e = torch.zeros(4, 1, 8), torch.zeros(4, 3, 8), valid
        torch.testing.assert_close(b.predict(z, idx, valid, e), x)
        torch.testing.assert_close(b.model.call_args.args[1], idx.float() / 999)
        # Nonuniform original indices from respacing must never be divided by 49.
        b.predict(z, torch.tensor([0, 6, 870, 999]), valid, e)
        torch.testing.assert_close(b.model.call_args.args[1], torch.tensor([0., 6/999, 870/999, 1.]))

    def test_lite_continuous_clock_is_unchanged(self):
        from round1.backends import Backend
        from unittest.mock import Mock
        b = Backend.__new__(Backend)
        b.arm = "hy"
        x = torch.ones(3, 4, 201)
        t = torch.tensor([0., .25, 1.])
        valid = torch.ones(3, 4, dtype=torch.bool)
        b.model = Mock(return_value=x)
        z, _, time = b.pair(x, torch.zeros_like(x), t)
        torch.testing.assert_close(z, x*t[:, None, None])
        b.predict(z, time, valid, (x, x, valid))
        torch.testing.assert_close(b.model.call_args.kwargs["timesteps"], t)


if __name__ == "__main__":
    unittest.main()
