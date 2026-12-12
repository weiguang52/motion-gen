"""Small CPU invariants. All motions below are artificial."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from round3.control import bucket_map
from round3.intent import CHANGE, EXPRESS, QUIET
from round5.fold import temporarily_fold
from round5.clean import filtered, support_phases
from round5.objective import local_velocity, spectral_loss
from round5.phase import extrema
from round5.student import Articulation, Student, advance_upper
from round5.text import plan_text, word_features


class TextTests(unittest.TestCase):
    def test_ordinary_motion_verbatim(self):
        motion = "A person raises their left arm and rotates the wrist."
        clauses = ("A person stays seated on the floor and raises their left arm and rotates the wrist.",
                   "While sitting on the ground, a person raises their left arm and rotates the wrist.",
                   "A person raises their left arm and rotates the wrist while seated.", motion)
        for text in clauses:
            self.assertEqual(plan_text(text, True), (EXPRESS, motion, True))
        self.assertEqual(plan_text(clauses[0], False)[1], clauses[0])
        self.assertFalse(plan_text(clauses[0], False)[2])

    def test_switch_and_negation(self):
        for phrase in ("A person waves without standing up.", "A person does not get up.",
                       "A person waves left but not right.", "A person never rises.",
                       "A person nods once and then turns to the left."):
            self.assertEqual(plan_text(phrase, True), (EXPRESS, phrase, False))
        for phrase in ("A person stands up.", "A person first claps and then stands up.",
                       "A person rises from the floor.", "A person returns to standing."):
            self.assertEqual(plan_text(phrase, True), (CHANGE, phrase, False))
        self.assertEqual(plan_text("A person sits completely still.", True)[0], QUIET)
        self.assertRaises(ValueError, plan_text, "", True)

    def test_lexical_channel_separates_sides(self):
        x = word_features("a wave with the left hand")
        self.assertGreater(np.linalg.norm(x-word_features("a wave with the right hand")), .1)
        np.testing.assert_array_equal(x, word_features("A wave with the LEFT hand."))


class TrainingTests(unittest.TestCase):
    def test_quarantined_parent_rejected(self):
        rows = [dict(id=str(k), pool="low", parents=[]) for k in range(39)]
        audit = [dict(id=str(k), quarantine=k < 10) for k in range(39)]
        self.assertEqual(len(filtered(rows, audit)), 29)
        self.assertEqual(len(rows), 39)
        with self.assertRaises(ValueError):
            filtered(rows+[dict(id="other", pool="pair", parents=["1"])], audit)

    def test_contact_intervals_and_phase(self):
        x = np.zeros((28, 22, 3))
        x[12:, [8, 11], 1] = .3
        self.assertEqual(support_phases(x), [[0, 12, "LR"], [12, 28, "L"]])
        self.assertIsNone(extrema(np.arange(10.), np.arange(10) % 2 == 0))
        _, a, b = extrema(np.arange(16.))
        self.assertLess(a, b)

    def test_online_teacher_is_local_and_detached(self):
        raw = torch.ones((3, 4, 201), requires_grad=True)
        orig = torch.zeros_like(raw, requires_grad=True)
        mask = torch.ones_like(raw, dtype=torch.bool)
        mask[:, 2] = False
        express = torch.ones((3, 4), dtype=torch.bool)
        express[1] = False
        loss, use = local_velocity(raw, orig, mask, express, torch.tensor([True, True, False]),
                                   torch.tensor(bucket_map(201)))
        loss.backward()
        self.assertEqual(int(use.sum()), 180)
        self.assertEqual(int(torch.count_nonzero(raw.grad)), 180)
        self.assertFalse(use[..., :75].any() or use[..., 135:].any() or use[1:].any())
        self.assertIsNone(orig.grad)

    def test_exclude_unused_joint_from_phase_loss(self):
        pred = torch.ones(2, 3, 60, requires_grad=True)
        target = torch.zeros_like(pred)
        parts = torch.zeros(2, 10)
        parts[0, -1] = 1.
        a, b, n = spectral_loss(pred, parts, target, parts, torch.ones(2, 2, dtype=torch.bool),
                                torch.tensor([True, False]))
        (a+b).backward()
        self.assertEqual(int(n), 1)
        self.assertEqual(int(torch.count_nonzero(pred.grad)), 18)
        self.assertFalse(pred.grad[:, :, :-6].any())

    def test_single_flow_guide_cannot_touch_rest(self):
        orig = torch.zeros(2, 5, 201)
        guide = (torch.ones(2, 5, 60), torch.ones(2, 5, 60))
        out = advance_upper(orig, orig, torch.tensor([.5, .75]), guide,
                            torch.tensor([[True]*5, [False]*5]))
        self.assertEqual(int(torch.count_nonzero(out)), 300)
        self.assertFalse(out[1].any() or out[:, :, :75].any() or out[:, :, 135:].any())
        self.assertEqual(orig.sum().item(), 0.)

    def test_gate_disabled_on_complex_phrases(self):
        model = Articulation()
        keys = torch.eye(20, 768)
        model.set_keys(keys, keys)
        pose, weight = model.guide(keys[:2], keys[:2], torch.tensor([False, True]),
                 torch.arange(25)[None], torch.zeros(2, 25, 201), torch.zeros(201),
                 torch.ones(201), torch.ones(201, dtype=torch.bool))
        self.assertTrue(torch.isfinite(pose).all())
        self.assertFalse(weight[0].any() or weight[:, :4].any())
        self.assertGreater(weight[1, -1].max().item(), .2)


class MergingTests(unittest.TestCase):
    def toy(self):
        blocks = [SimpleNamespace(motion_qkv=torch.nn.Linear(8, 24).requires_grad_(False),
                                  motion_out_proj=torch.nn.Linear(8, 8).requires_grad_(False))
                  for _ in range(6)]
        return SimpleNamespace(input_encoder=torch.nn.Linear(201, 8).requires_grad_(False),
                               double_blocks=blocks, single_blocks=[None]*12)

    @torch.no_grad()
    def test_fold_and_restore_after_exception(self):
        model = self.toy()
        ad = Student(model).eval()
        for low in ad.lora:
            low.up.weight.uniform_(-.03, .03)
        x = torch.randn(4, 5, 8)
        layer = model.double_blocks[-1].motion_out_proj
        original = layer(x)
        with ad.enabled(None, None):
            expected = layer(x)
        self.assertFalse(torch.equal(original, expected))
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with temporarily_fold(model, ad):
                with ad.enabled(None, None):
                    torch.testing.assert_close(layer(x), expected)
                self.assertEqual(len(ad.handles), 1)
                raise RuntimeError("intentional")
        self.assertTrue(torch.equal(layer(x), original))
        with ad.enabled(None, None):
            self.assertTrue(torch.equal(layer(x), expected))
        ad.remove()

    def test_gain_is_bounded_near_endpoint_on_support_only(self):
        ad = Student(self.toy())
        ref = torch.ones(1, 1, 201)
        all_true = torch.ones(1, 3, dtype=torch.bool)
        raw = torch.zeros(1, 3, 201)
        blend = torch.ones_like(raw)
        on = (ref, blend, None, ~all_true, all_true, ~all_true)
        result, _ = ad.velocity(raw, raw, torch.tensor([.9375]), on, torch.zeros(201),
                                torch.ones(201), torch.ones(201, dtype=torch.bool), None)
        self.assertEqual(result[0, 1, 0].item(), 3.5)
        self.assertEqual(result[0, 1, 75].item(), 16.)
        ad.remove()


class ExportTests(unittest.TestCase):
    def fixture(self):
        from round1.codec import body, encode201
        rest = np.zeros((22, 3), np.float32)
        rest[:, 0] = np.arange(22)*.01
        rot = np.tile(np.eye(3, dtype=np.float32), (90, 22, 1, 1))
        translation = np.zeros((90, 3), np.float32)
        motion = body(rot, translation, rest)
        raw = encode201(motion)
        bias = np.array([0., .11, 0.], np.float32)
        chunk = dict(check_raw=raw, check_prefix=translation[:20]+bias,
                     motion=(motion["joints"]+bias).transpose(1, 2, 0), transl=translation+bias,
                     native_rot6d=rot[..., :2].reshape(90, 22, 6))
        return chunk, raw[:20].copy(), rest

    def test_one_global_shift_is_distinguished_from_raw(self):
        from round5.postcheck import to_motion
        chunk, prefix, rest = self.fixture()
        chunk["check_prefix"][-2:, 1] += .08
        out, shift, delta = to_motion(chunk, prefix, rest)
        self.assertAlmostEqual(shift, .11)
        self.assertLess(delta, .0001)
        np.testing.assert_allclose(out["relative"], out["raw"], atol=1.e-6)
        np.testing.assert_allclose(out["export"][:, 1], .11)
        np.testing.assert_array_equal(prefix, out["raw"][:20])

    def test_detect_wrong_export_rig_or_nan(self):
        from round5.postcheck import to_motion
        chunk, prefix, rest = self.fixture()
        chunk["motion"][2, 0, 5] += .001
        with self.assertRaisesRegex(ValueError, "FK mismatch"):
            to_motion(chunk, prefix, rest)
        chunk["check_prefix"][4, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            to_motion(chunk, prefix, rest)

    def test_two_rigs_keep_world_pelvis_and_native_rotations(self):
        from round5.postcheck import to_motion
        from round5.rig import rebase
        chunk, prefix, rest = self.fixture()
        display = rest * .8 + np.array([.033, .041, -.063], np.float32)
        raw = chunk["check_raw"]
        y, shown = rebase(raw, rest, display)
        z, back = rebase(y, display, rest)
        np.testing.assert_array_equal(y[:, 3:135], raw[:, 3:135])
        np.testing.assert_array_equal(z[:, 3:135], raw[:, 3:135])
        np.testing.assert_allclose(shown[:, 0], back[:, 0], atol=1.e-6)
        self.assertGreater(np.abs(shown[:, 21]-back[:, 21]).max(), .02)
        np.testing.assert_allclose(z, raw, atol=1.e-6)
        offset = np.array([0., .075, 0.], np.float32)
        chunk.update(check_prefix=y[:20, :3]+offset, transl=y[:, :3]+offset,
                     motion=(shown+offset).transpose(1, 2, 0))
        out, shift, error = to_motion(chunk, prefix, rest, display)
        self.assertAlmostEqual(shift, .075, places=6)
        self.assertLess(error, 1.e-5)
        np.testing.assert_allclose(out["native"][:, :3], y[:, :3]+offset, atol=1.e-6)
        np.testing.assert_allclose(out["export"][:, :3], raw[:, :3]+offset, atol=1.e-6)
        np.testing.assert_allclose(out["relative"], raw, atol=1.e-6)

    def test_reject_invalid_skeleton(self):
        from round5.rig import rebase
        chunk, prefix, rest = self.fixture()
        with self.assertRaisesRegex(ValueError, "invalid rig"):
            rebase(prefix, rest, rest[:-1])
        rest[9, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid rig"):
            rebase(prefix, rest, rest)

    def test_keep_origin_with_asymmetric_floor_pit(self):
        from round5.origin import anchored_translation
        _, prefix, rest = self.fixture()
        y = np.zeros((110, 3), np.float32)
        y[:, 1] = .13
        y[15:20, 1] += .07
        y[67, 1] = -.10
        floor = np.zeros(110, np.float32)
        floor[67] = -.22
        copy = y.copy()
        a, m = anchored_translation(y, prefix, rest, rest, floor)
        self.assertAlmostEqual(m["shift_m"], .13)
        self.assertAlmostEqual(m["future_mesh_min_m"], -.13)
        self.assertEqual(m["mesh_low_10"], 1)
        self.assertAlmostEqual(a[47, 1], -.23)
        self.assertEqual(a[0, 1], 0.)
        np.testing.assert_array_equal(y, copy)
        with self.assertRaisesRegex(ValueError, "per-frame"):
            anchored_translation(y, prefix, rest, rest, floor[:8])

    def test_read_exported_npy_and_check_robot_fields(self):
        from round1.codec import PARENTS
        from round5.recheck import from_npy, mesh_stats
        from round5.rig import WOOD, STUDY
        chunk, _, rest = self.fixture()
        rot = np.tile(np.eye(3, dtype=np.float32), (1, 90, 22, 1, 1))
        m = chunk["motion"][None]
        data = dict(source_metadata=dict(parents=PARENTS, history_rig_sha256=STUDY,
                    display_rig_sha256=WOOD, history_frames=20, rest_joints=rest.tolist()),
                    motion=m, lengths=[90], native_rot6d=chunk["native_rot6d"][None],
                    transl=chunk["transl"][None], global_orient=rot[:, :, 0], local_rot_mats=rot,
                    robot=dict(root_pos=m[:, 0].transpose(0, 2, 1).copy(), joints_xyz=m))
        x, d, y, e = from_npy(data, rest)
        np.testing.assert_allclose(x, y, atol=1.e-6)
        np.testing.assert_array_equal(d, rest)
        self.assertLess(e, 1.e-5)
        data["robot"]["root_pos"][0, -1, 1] += .01
        with self.assertRaisesRegex(ValueError, "out of date"):
            from_npy(data, rest)
        table = mesh_stats([dict(frames=90, future_mesh_min_m=-.09, past_mesh_min_m=0,
                    mesh_median_m=0., shift_m=.04, mesh_low_1=14, mesh_low_5=9, mesh_low_10=0)])
        self.assertEqual(table["clips_mesh_low_5"], 1)
        self.assertEqual(table["frequent_mesh_low_5"], 0)
        self.assertEqual(table["frequent_mesh_low_1"], 1)

    def test_surface_counts_separate_deepening_from_new_crossings(self):
        from round5.surface import region, summary
        self.assertEqual([region(i) for i in (0, 2, 11, 15, 19, 20, 51)],
                         ["trunk_head", "leg", "foot", "trunk_head", "arm", "hand", "hand"])
        common = dict(n=100, frames_by_part={"arm": 10}, below_five=10, region="arm")
        g = summary([dict(**common, id="a", initial_m=-.03, low_m=-.07, drop_m=.04),
                     dict(**common, id="b", initial_m=-.08, low_m=-.14, drop_m=.06)])
        self.assertEqual(g["worst"], "b")
        self.assertEqual(g["deeper"], 1)
        self.assertEqual(g["low_clips"], 2)
        self.assertEqual(g["sustained"], 0)
        self.assertEqual(g["newly_below"], 1)
        self.assertEqual(g["parts"], {"arm": 20})
