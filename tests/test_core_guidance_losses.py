"""Score-distillation gradients (escher/guidance/sd.py: compute_grad_sds, compute_grad_variant) checked against
their closed forms, with a fake U-Net: no Stable Diffusion weights, no GPU.

The fake U-Net predicts, for each chunk of the batch, a constant equal to the first value of the corresponding
text embedding, so eps_c, eps_u and eps_src are known exactly."""
import os
import sys
from types import SimpleNamespace

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import _core_helpers  # noqa: E402,F401

import pytest  # noqa: E402
import torch  # noqa: E402

from escher.guidance.sd import StableDiffusion  # noqa: E402

B = 2
EPS_C, EPS_U, EPS_SRC = 0.7, -0.2, 0.4


class FakeScheduler:
    def __init__(self, alphas):
        self.alphas = alphas

    def add_noise(self, latents, noise, t):
        a = self.alphas[t].view(-1, 1, 1, 1)
        return a.sqrt() * latents + (1 - a).sqrt() * noise


def fake_unet(latents, t, encoder_hidden_states):
    return torch.zeros_like(latents) + encoder_hidden_states[:, 0, 0].view(-1, 1, 1, 1)


def embeds(value):
    return torch.full((B, 77, 4), value)


@pytest.fixture
def guidance():
    alphas = torch.linspace(0.999, 0.01, 1000)
    return SimpleNamespace(
        scheduler=FakeScheduler(alphas),
        alphas=alphas,
        forward_unet=fake_unet,
        cfg=SimpleNamespace(guidance_scale=10.0, weighting_strategy="sds"),
    )


@pytest.fixture
def inputs():
    torch.manual_seed(0)
    latents = torch.randn(B, 4, 8, 8)
    t = torch.tensor([100, 600])
    text = torch.cat([embeds(EPS_C), embeds(EPS_U)])
    return latents, t, text


def run_variant(g, latents, t, text, loss, s=10.0, seed=1, **kw):
    torch.manual_seed(seed)
    grad = StableDiffusion.compute_grad_variant(g, latents, text, t, loss, s, src_embeddings=embeds(EPS_SRC), **kw)
    torch.manual_seed(seed)
    noise = torch.randn_like(latents)  # the first random draw of the call
    w = (1 - g.alphas[t]).view(-1, 1, 1, 1)
    return grad, noise, w


def test_sds_variant_matches_closed_form_and_compute_grad_sds(guidance, inputs):
    latents, t, text = inputs
    grad, noise, w = run_variant(guidance, latents, t, text, "sds")
    torch.testing.assert_close(grad, w * (EPS_C + 10.0 * (EPS_C - EPS_U) - noise))
    torch.manual_seed(1)
    original = StableDiffusion.compute_grad_sds(guidance, latents, text, t)
    torch.testing.assert_close(grad, original)


def test_csd_has_no_noise_term(guidance, inputs):
    latents, t, text = inputs
    grad, noise, w = run_variant(guidance, latents, t, text, "csd")
    torch.testing.assert_close(grad, (w * 10.0 * (EPS_C - EPS_U)).expand_as(grad))


def test_bridge(guidance, inputs):
    latents, t, text = inputs
    grad, noise, w = run_variant(guidance, latents, t, text, "bridge")
    torch.testing.assert_close(grad, (w * 10.0 * (EPS_C - EPS_SRC)).expand_as(grad))


def test_nfsd_switches_at_t_200(guidance, inputs):
    latents, t, text = inputs  # t = 100 (small) and 600 (large)
    grad, noise, w = run_variant(guidance, latents, t, text, "nfsd")
    cfg = 10.0 * (EPS_C - EPS_U)
    torch.testing.assert_close(grad[0], (w[0] * (EPS_U + cfg)).expand_as(grad[0]))
    torch.testing.assert_close(grad[1], (w[1] * (EPS_U - EPS_SRC + cfg)).expand_as(grad[1]))


def test_apg_with_eta_1_is_plain_cfg(guidance, inputs):
    """Keeping the parallel component (eta = 1) and no norm threshold gives back the usual CFG in eps space."""
    latents, t, text = inputs
    apg, noise, w = run_variant(guidance, latents, t, text, "apg", apg_eta=1.0)
    sds, *_ = run_variant(guidance, latents, t, text, "sds")
    torch.testing.assert_close(apg, sds, atol=1e-4, rtol=1e-4)


def test_apg_with_zero_scale_is_conditional_only(guidance, inputs):
    latents, t, text = inputs
    grad, noise, w = run_variant(guidance, latents, t, text, "apg", s=0.0)
    torch.testing.assert_close(grad, w * (EPS_C - noise), atol=1e-5, rtol=1e-5)


def test_apg_removes_parallel_component(guidance, inputs):
    """With eta = 0, the update added to D_c is orthogonal to D_c (per sample)."""
    latents, t, text = inputs
    s = 10.0
    grad, noise, w = run_variant(guidance, latents, t, text, "apg", s=s)
    a = guidance.alphas[t].view(-1, 1, 1, 1)
    x = a.sqrt() * latents + (1 - a).sqrt() * noise
    eps_hat = grad / w + noise
    d_hat = (x - (1 - a).sqrt() * eps_hat) / a.sqrt()
    d_c = (x - (1 - a).sqrt() * EPS_C) / a.sqrt()
    update = (d_hat - d_c).flatten(1)
    cos = (update * d_c.flatten(1)).sum(1) / (update.norm(dim=1) * d_c.flatten(1).norm(dim=1))
    torch.testing.assert_close(cos, torch.zeros(B), atol=1e-4, rtol=0)


def test_apg_norm_threshold_bounds_the_update(guidance, inputs):
    latents, t, text = inputs
    free, *_ = run_variant(guidance, latents, t, text, "apg", apg_eta=1.0)
    clipped, *_ = run_variant(guidance, latents, t, text, "apg", apg_eta=1.0, apg_norm_threshold=1e-3)
    assert not torch.allclose(free, clipped)


def test_variant_errors(guidance, inputs):
    latents, t, text = inputs
    with pytest.raises(ValueError):
        StableDiffusion.compute_grad_variant(guidance, latents, text, t, "nope", 1.0)
    with pytest.raises(AssertionError):
        StableDiffusion.compute_grad_variant(guidance, latents, text, t, "nfsd", 1.0, src_embeddings=None)


@pytest.mark.parametrize("strategy", ["uniform", "fantasia3d"])
def test_compute_grad_sds_weightings(guidance, inputs, strategy):
    latents, t, text = inputs
    guidance.cfg.weighting_strategy = strategy
    torch.manual_seed(1)
    grad = StableDiffusion.compute_grad_sds(guidance, latents, text, t)
    torch.manual_seed(1)
    noise = torch.randn_like(latents)
    a = guidance.alphas[t].view(-1, 1, 1, 1)
    w = 1 if strategy == "uniform" else a.sqrt() * (1 - a)
    torch.testing.assert_close(grad, w * (EPS_C + 10.0 * (EPS_C - EPS_U) - noise))


def test_compute_grad_sds_unknown_weighting(guidance, inputs):
    latents, t, text = inputs
    guidance.cfg.weighting_strategy = "nope"
    with pytest.raises(ValueError):
        StableDiffusion.compute_grad_sds(guidance, latents, text, t)
