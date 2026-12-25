"""Tests for the SIGReg statistic and the probe / collapse metrics."""
import math

import torch

import common as C


def closed_form(x):
    """Exact N * integral over the whole real line, for 1-D samples x."""
    n = x.shape[0]
    d = x[:, None] - x[None, :]
    a = math.sqrt(2 * math.pi) * torch.exp(-d ** 2 / 2).sum() / n ** 2
    b = 2 * math.sqrt(math.pi) * torch.exp(-x ** 2 / 4).sum() / n
    c = math.sqrt(2 * math.pi / 3)
    return n * (a - b + c)


def test_epps_pulley_matches_closed_form():
    torch.manual_seed(0)
    for x in (torch.randn(200, dtype=torch.float64),
              3 * torch.rand(150, dtype=torch.float64) - 0.5,
              torch.zeros(50, dtype=torch.float64)):
        got = C.epps_pulley(x[:, None], knots=4001, t_max=8.0)[0]
        assert torch.allclose(got, closed_form(x), rtol=1e-5, atol=1e-8)


def test_default_quadrature_is_close_to_closed_form():
    torch.manual_seed(1)
    x = 0.3 * torch.randn(256, dtype=torch.float64) + 1.0
    got = C.epps_pulley(x[:, None])[0]
    assert abs(got / closed_form(x) - 1) < 0.02


def test_sigreg_prefers_isotropic_gaussian():
    torch.manual_seed(2)
    good = torch.randn(1024, 16)
    collapsed = torch.zeros(1024, 16)
    one_dim = torch.randn(1024, 1).repeat(1, 16)
    shifted = good + 1.0
    base = C.sigreg(good)
    for bad in (collapsed, one_dim, shifted, 3 * good):
        assert C.sigreg(bad) > 5 * base


def test_sigreg_gradient_spreads_a_collapsed_batch():
    torch.manual_seed(3)
    z = (0.05 * torch.randn(512, 8)).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        C.sigreg(z).backward()
        opt.step()
    assert (z.std(0) - 1).abs().max() < 0.25


def test_vicreg_terms():
    torch.manual_seed(4)
    var, cov = C.vicreg_terms(torch.zeros(100, 4))
    assert abs(var.item() - 0.99) < 1e-6 and cov.item() == 0
    x = torch.randn(100000, 1) * 2
    var, cov = C.vicreg_terms(x.repeat(1, 4))
    assert var.item() == 0
    assert abs(cov.item() - 3 * 16) < 1.0      # 12 pairs of 4^2, divided by 4


def test_ridge_probe_recovers_linear_map():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(3000, 10, generator=g, dtype=torch.float64)
    w = torch.randn(10, 2, generator=g, dtype=torch.float64)
    y = x @ w + 7
    pred, lam = C.ridge_probe(x[:2000], y[:2000], x[2000:2500], y[2000:2500], x[2500:])
    assert lam == 1e-6
    assert C.rmse_px(pred, y[2500:]) < 1e-6
    assert C.r2(pred, y[2500:]) > 1 - 1e-9


def test_ridge_probe_on_constant_features_predicts_the_mean():
    x = torch.ones(100, 5)
    y = torch.arange(200.0).reshape(100, 2)
    pred, _ = C.ridge_probe(x, y, x, y, x)
    assert torch.allclose(pred, y.double().mean(0).expand(100, 2))


def test_rmse_and_r2():
    y = torch.tensor([[0.0, 0.0], [2.0, 2.0]])
    assert abs(C.rmse_px(y + torch.tensor([3.0, 4.0]), y) - 5.0) < 1e-6
    assert C.r2(y.mean(0).expand(2, 2), y) == 0


def test_effective_rank():
    torch.manual_seed(6)
    assert abs(C.effective_rank(torch.randn(100000, 8)) - 8) < 0.05
    assert abs(C.effective_rank(torch.randn(100, 1).repeat(1, 8)) - 1) < 1e-4
    assert C.effective_rank(torch.ones(100, 8)) == 0


def test_matched_filter_finds_a_clean_dot():
    pos = torch.tensor([[10.0, 20.0], [2.0, 29.0], [29.0, 2.0]])
    for offset in (0.0, 0.7):
        assert torch.equal(C.matched_filter(C.render(pos) + offset), pos)


def test_render_and_noise_modes():
    pos = torch.tensor([[10.0, 20.0]])
    f = C.render(pos)
    assert f.shape == (1, 1, 32, 32)
    assert f[0, 0, 20, 10] == 1            # row is y, column is x
    shared = C.shared_noise(0)
    for mode in ("frozen", "fresh", "shared"):
        g = torch.Generator().manual_seed(7)
        x1, x2, a, p1, p2 = C.sample_batch(4, mode, 1.0, "cpu", g, shared)
        n1, n2 = x1 - C.render(p1), x2 - C.render(p2)
        assert torch.allclose(a * C.MAX_STEP, p2 - p1)
        assert torch.allclose(n1, n2, atol=1e-5) == (mode != "fresh")
        assert torch.allclose(n1[0], n1[1], atol=1e-5) == (mode == "shared")
