"""Constrained latent optimization improves expert error through the real projection."""
import torch

from process.noise_inversion import refine_noise_batch
from process.noise_selection import WINDOW_DELTA_FORMAT
from process.prepare_actor_teachers import project_actor_noise


def test_reachable_direction_improves_without_relaxing_any_noise_coordinate():
    torch.set_num_threads(1)
    reference = torch.randn(2, 50, 32) * .1
    settings = dict(format=WINDOW_DELTA_FORMAT, edit_start=5, edit_end=13,
                    max_delta_rms=.35, max_delta_abs=.875, mask_critic_outside_edit_window=False)
    def decoder(z):
        return (project_actor_noise(z, reference, settings)[:, 5:13, :12]
                - reference[:, 5:13, :12]) * .5
    target = torch.ones(2, 8, 12) * .5  # Exact expert target exceeds this actor's budget.
    observed = torch.ones(2, 8, dtype=torch.bool)
    baseline = (decoder(reference)-target).square().mean()
    noise, _ = refine_noise_batch(decoder, reference, target, torch.ones(12), observed,
                                  iterations=16, learning_rate=.15,
                                  fit_thresholds=dict(max_rmse_rad=0., max_error_rad=0.))
    selected = project_actor_noise(noise, reference, settings)
    assert (decoder(selected)-target).square().mean() < baseline * .3
    delta = selected[:, 5:13] - reference[:, 5:13]
    assert delta.square().mean((1, 2)).sqrt().max() <= .350001
    assert delta.abs().max() <= .875001
    torch.testing.assert_close(selected[:, :5], reference[:, :5], atol=0, rtol=0)
    torch.testing.assert_close(selected[:, 13:], reference[:, 13:], atol=0, rtol=0)
