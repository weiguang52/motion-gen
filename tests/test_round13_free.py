"""Issue #12. Synthetic histories only, no model or private test cases needed."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from round3.intent import CHANGE, EXPRESS, GENERIC
from round4.control import keep_history
from round13.field import Controller, Endpoint
from round13.route import ASCEND, DESCEND, FLOOR, FREE, STAND, STAY, UNKNOWN, Plan, parse


def route(text, y=.94):
    j = np.zeros((20, 22, 3))
    j[:, 0, 1], j[:, 15, 1], j[:, 4:6, 1] = y, y+.56, .22
    return parse(text, j)


class Routing(unittest.TestCase):
    def test_dynamic(self):
        for text in ("She is jumping up and down.", "He squats, then stands back up.",
                     "They raise one bent knee.", "He is lifting his right foot.",
                     "The left leg rises slowly.", "She hops twice.", "Do leg raises.",
                     "She turns to her right.", "He spins in a circle.", "Kick a ball!",
                     "He takes two steps to the side.", "A man is running in a circle.",
                     "March on the spot.", "Pivot clockwise.", "Turn to the left.",
                     "A person walks backward.", "He lunges and points.",
                     "She stands on one leg.", "A person shifts their weight to one side.",
                     "He waves while stepping forward.", "She lifts her leg without turning."):
            with self.subTest(text=text):
                self.assertEqual(route(text), Plan(STAND, CHANGE, text, FREE, UNKNOWN))

    def test_stationary(self):
        for text in ("She waves while standing.", "He salutes.", "They clap their hands.",
                     "She turns her head to the right.", "His head turns left.",
                     "She rotates both wrists.", "A person raises both hands to knee height.",
                     "He raises his arm and keeps his feet still.",
                     "A person points at their left knee.", "She nods without jumping.",
                     "He waves without taking a step.", "Don't kick, just clap.",
                     "She points with each hand in turn.", "The hands take turns.",
                     "He turns his right wrist.", "He runs his hand through his hair.",
                     "She bounces a ball.", "His shoulders slowly rotate.",
                     "She claps without walking forward.", "He avoids moving his feet."):
            with self.subTest(text=text):
                self.assertEqual(route(text), Plan(STAND, EXPRESS, text, STAY, STAND))

    def test_transfer_priority_and_scope(self):
        self.assertEqual(route("Turn and sit on the floor.").direction, DESCEND)
        self.assertEqual(route("A person gets up and walks away.", .14).direction, ASCEND)
        self.assertEqual(route("He kicks his feet.", .14).direction, STAY)
        self.assertEqual(route("She raises her left knee.", .14).state, FLOOR)
        self.assertEqual(route("He sits on a chair.").direction, FREE)
        self.assertTrue(route("Stand up.").redundant)


class Masks(unittest.TestCase):
    def test_height_is_seated_release_only(self):
        state = torch.eye(3)[[STAND, FLOOR]]
        *_, release = keep_history(torch.tensor([20, 20]), torch.tensor([CHANGE, CHANGE]),
                                   state, torch.ones(2, 200, 5, dtype=torch.bool))
        self.assertFalse(release[0].any())
        self.assertTrue(release[1, 20:].all())

    def test_free_endpoint_is_live_without_height_release(self):
        # The old path reconstructed GENERIC for a standing CHANGE. Check that
        # FREE reaches the integrated endpoint and a real GENERIC still bypasses.
        b = 2
        x = torch.zeros(b, 180, 201)
        flag = torch.zeros(b, 180, dtype=torch.bool)
        off = flag[:, 0]
        target = torch.zeros(b, 4, dtype=torch.bool)
        target[0, 3] = True
        aux = (x[:, :1], None, None, flag, flag, flag, None, None, None, off,
               torch.full((b,), 180), off, target)
        endpoint = object.__new__(Endpoint)
        endpoint.trace = None

        def project(y, prev, n, standing, down, up, heading, kind, **kwargs):
            self.assertEqual(kind.tolist(), [CHANGE, GENERIC])
            self.assertEqual(kwargs["free_stand"].tolist(), [True, False])
            self.assertFalse((standing | down | up | kwargs["seated"]).any())
            return y+1

        endpoint.project = project
        with patch("round13.field.alignment", side_effect=lambda y, *a: y):
            v = endpoint.terminal(x, x, aux, torch.zeros(201), torch.ones(201),
                                  torch.ones(201, dtype=torch.bool))
        self.assertTrue((v[0] == 16.).all())
        self.assertTrue((v[1] == 0.).all())

    def test_free_support_does_not_select_stance_or_force_foot_contact(self):
        # Simulate a flight with a large initial vertical gap. The seam must
        # be bounded but the late apex must neither be pinned nor lowered.
        seq = torch.zeros(1, 180, 201)
        seq[..., 3:135] = torch.eye(3)[:, :2].reshape(-1).repeat(22)
        prev = seq[:, :1].clone()
        seq[..., 1] = .28
        off = torch.zeros(1, dtype=torch.bool)
        kind = torch.tensor([CHANGE])
        head = Mock(side_effect=lambda history, mode: history[:, 1:])
        head.plane.rest = torch.zeros(22, 3)
        default = Mock(side_effect=lambda x, *args: x)
        ep = object.__new__(Endpoint)
        ep.base = SimpleNamespace(head=head, sole=SimpleNamespace(project=default),
                                  fingers=SimpleNamespace(project=default))
        ep.body = Mock()
        zeros = torch.zeros(1, 180, 3)

        def surface(pos, *args, grounded, **kwargs):
            self.assertFalse(grounded.any())
            return pos

        with patch("round13.field.horizontal_constraint", side_effect=lambda x, out, *args: out) as reach, \
             patch("round13.field.window", side_effect=lambda x, *args: x) as wrists, \
             patch("round13.field.heading_control", side_effect=lambda x, *args: x), \
             patch("round13.field.stand", side_effect=lambda q, *args: (q, zeros)), \
             patch("round13.field.support", return_value=zeros), \
             patch("round13.field.smooth_transfer", side_effect=lambda q, p: q), \
             patch("round13.field.settle", side_effect=lambda q, *args: q), \
             patch("round13.field.residual", side_effect=surface):
            out = ep.project(seq, prev, torch.tensor([180]), off, off, off, off, kind,
                             seated=off, free_stand=~off)
        self.assertEqual(head.call_args.args[1].item(), EXPRESS)
        self.assertEqual(reach.call_args.args[2].item(), EXPRESS)
        self.assertEqual(wrists.call_args.args[2].item(), EXPRESS)
        self.assertEqual(default.call_count, 2)
        self.assertAlmostEqual(float(out[0, 0, 1]), .045, places=5)
        self.assertAlmostEqual(float(out[0, -1, 1]), .28, places=5)

    def test_standing_free_bit_is_per_request(self):
        ctrl = object.__new__(Controller)
        ctrl.mask = torch.ones(1, 180, 1, dtype=torch.bool)
        plans = [route("He jumps."), route("He waves."), route("He gets up.", .14),
                 route("They sit down."), route("She kicks.", .14)]
        flag = torch.zeros(len(plans), 180, dtype=torch.bool)
        active = torch.zeros(len(plans), dtype=torch.bool)
        active[1] = True
        blend = torch.ones(len(plans), 180, 201)
        cached = (None, blend, None, flag, flag, flag, None, None, None, active, None)
        ctrl.field = SimpleNamespace(conditions=lambda *a: (cached, None))
        aux, _ = ctrl.conditions(blend[:, :20], None, plans, None)
        self.assertEqual(aux[9].tolist(), [False, True, False, False, False])
        self.assertEqual(aux[12].tolist(), [[False, False, False, True], [False]*4,
                                           [False, True, False, False], [True, False, False, False],
                                           [False, False, True, False]])
