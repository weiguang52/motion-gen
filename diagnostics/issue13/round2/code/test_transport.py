import unittest, torch, numpy as np
from transport import bounded, log_shortest, rotation, RAD_PER_FRAME


class Bounds(unittest.TestCase):
    def test_single_spike(self):
        for idx in (19, 45, 66, 87):
            v = torch.zeros(2, 180, 22, 3)
            v[0, idx:, 16, 0] = np.pi - 0.002
            v[0, idx:, 21, 1] = 1.1
            v[1, idx:, 17, 1] = -2.9
            m = rotation(v)
            n = torch.tensor([90, 180])
            y = bounded(m, n, torch.tensor([True, False]))
            assert torch.equal(y[1], m[1]) and torch.equal(y[:, :18], m[:, :18])
            assert torch.equal(y[0, 89:], m[0, 89:]) and torch.equal(y[:, :, :16], m[:, :, :16])
            assert torch.isfinite(y).all()
            torch.testing.assert_close(
                y.transpose(-1, -2) @ y, torch.eye(3).expand_as(y), atol=1.0e-5, rtol=0
            )
            d = log_shortest(y[0, :89, 16].transpose(-1, -2) @ y[0, 1:90, 16])
            assert d.norm(dim=-1).max() <= RAD_PER_FRAME + 1.0e-5
            assert (d[:, 0] >= -1.0e-6).all()
            assert abs(float(d[:, 0].sum()) - (np.pi - 0.002)) < 1.0e-4

    def test_ordinary_and_padding(self):
        v = torch.zeros(2, 180, 22, 3)
        v[:, :, 16, 0] = torch.linspace(0, 5, 180)
        v[0, 90:, 16, 1] = 3.0
        m = rotation(v)
        y = bounded(m, torch.tensor([90, 180]), torch.tensor([True, True]))
        assert torch.equal(m, y)

    def test_both_sides(self):
        v = torch.zeros(2, 180, 22, 3)
        v[0, 57:, 16, 1] = 2.65
        v[1, 52:, 17, 0] = -2.8
        v[:, 61:, 17, 2] = 2.8
        m = rotation(v)
        y = bounded(m, torch.tensor([75, 180]), torch.tensor([True, True]))
        step = log_shortest(y[:, :-1, 16:18].transpose(-1, -2) @ y[:, 1:, 16:18])
        assert step.norm(dim=-1).max() <= RAD_PER_FRAME + 1.0e-5
        assert torch.equal(m[0, 74:], y[0, 74:]) and torch.equal(m[1, -1], y[1, -1])

    def test_decoded(self):
        from transport import transport_decoded
        from round4.geometry import matrices

        for n in (75, 90, 180):
            v = torch.zeros(1, 20 + n, 22, 3)
            v[:, 5:22, 16, 1] = 0.5
            x = rotation(v)[..., :2].flatten(-2)
            assert torch.equal(x, transport_decoded(x, n))
            v[:, n // 2 + 20 :, 17, 1] = 2.0
            x = rotation(v)[..., :2].flatten(-2)
            z = transport_decoded(x, n)
            assert torch.equal(x[:, :38], z[:, :38]) and torch.equal(x[:, -1], z[:, -1])
            assert torch.equal(x[:, :, :16], z[:, :, :16])
            y = matrices(z)
            d = log_shortest(y[:, 37:-1, 17].transpose(-1, -2) @ y[:, 38:, 17])
            assert d.norm(dim=-1).max() <= RAD_PER_FRAME + 1.0e-5
            assert not torch.equal(x, z)


if __name__ == "__main__":
    unittest.main()
