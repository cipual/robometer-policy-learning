"""Noise-only trust regions preserve decoding, factual replay and actor gradients."""
import copy
import json

import numpy as np
import pytest
import torch

from process.noise_selection import FORMAT, project_noise_numpy, project_noise_tensor
from process.r1lite_dsrl import R1LiteNoisePolicy, R1LiteDSRL
from tests.process.test_cost_event import cost_settings


def selection(tmp_path):
    path = tmp_path / 'noise_selection.json'
    path.write_text(json.dumps(dict(format=FORMAT, max_delta_rms=.02, max_delta_abs=.05)))
    return str(path)


def test_numpy_and_differentiable_projection_agree_and_bound_both_norms():
    rng = np.random.default_rng(42)
    for magnitude in [0., .001, 1., 1e4]:
        reference = rng.standard_normal((50, 32)).astype(np.float32)
        proposal = reference + magnitude * rng.standard_normal((50, 32)).astype(np.float32)
        actual = project_noise_numpy(proposal, reference, .02, .05)
        tensor = torch.tensor(proposal[None], requires_grad=True)
        expected = project_noise_tensor(tensor, torch.tensor(reference[None]), .02, .05)
        np.testing.assert_allclose(actual, expected.detach().numpy()[0], rtol=0, atol=5e-7)
        delta = actual - reference
        assert np.sqrt(np.mean(delta.astype(np.float64) ** 2)) <= .020001
        assert np.abs(delta).max() <= .050001
        expected.square().mean().backward()
        assert torch.isfinite(tensor.grad).all()
        if magnitude == 0:
            np.testing.assert_array_equal(actual, reference)


def test_rollout_decodes_selected_noise_once_without_clipping_decoded_actions(tmp_path):
    cfg = cost_settings(tmp_path)['learner']
    cfg['noise_selection_config'] = selection(tmp_path)
    calls = []
    def frozen(obs, *, noise, baseline_noise):
        # Deliberately nonlinear: the action is never clipped to a residual budget.
        actions = noise[:8, :14] ** 3
        baseline = baseline_noise[:8, :14] ** 3
        calls.append((noise.copy(), baseline_noise.copy(), actions.copy()))
        return dict(actions=actions, baseline_actions=baseline)
    policy = R1LiteNoisePolicy(frozen, cfg, 'cpu')
    features = {k: np.zeros(n, np.float32) for k, n in cfg['features'].items()}
    for warmup in [True, False]:
        actions, recorded, proposal = policy.select_chunk({}, features, warmup=warmup)
        selected, reference, decoded = calls[-1]
        np.testing.assert_array_equal(recorded * cfg['noise_bound'], selected)
        np.testing.assert_array_equal(proposal['selected_noise'], selected)
        np.testing.assert_array_equal(actions[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]],
                                      decoded[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]])
        np.testing.assert_array_equal(actions[:, [6, 13]], proposal['baseline_actions'][:, [6, 13]])
        assert proposal['noise_delta_rms'] <= .020001 and proposal['noise_delta_max'] <= .050001
        if warmup:
            np.testing.assert_array_equal(selected, reference)
    assert len(calls) == 2


def test_actor_trains_on_local_noise_and_resumes_both_replay_buffers_exactly(tmp_path, monkeypatch):
    cfg = cost_settings(tmp_path)['learner']
    cfg['noise_selection_config'] = selection(tmp_path)
    cfg['cost_event']['sampling'] = dict(kind='online_autonomous_success_1to1_v1', empty_success='online')
    torch.set_num_threads(1)
    from tests.process.test_cost_event_sampling import add
    from process import noise_selection
    calls = []
    original = noise_selection.project_noise_tensor
    def project(proposal, reference, rms_limit, coordinate_limit):
        result = original(proposal, reference, rms_limit, coordinate_limit)
        calls.append((result.detach().clone(), reference.detach().clone()))
        return result
    monkeypatch.setattr(noise_selection, 'project_noise_tensor', project)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        add(agent, 'ordinary', 2, False)
        add(agent, 'clean', 2, True)
        for buffer in [agent.buffer, agent.autonomous_success_buffer]:
            for row in buffer.get_all_transitions():
                row.info['noise_reference'] = row.action.copy() * cfg['noise_bound']
        metrics = agent.train_after_episode(4)
        assert metrics['cost_actor_updates'] == 1
        assert calls and torch.isfinite(calls[-1][0]).all()
        delta = calls[-1][0] - calls[-1][1]
        assert delta.square().mean((-2, -1)).sqrt().max() <= .020001
        assert delta.abs().max() <= .050001
        path = tmp_path / 'resume.pt'
        agent.save_checkpoint(path, environment_steps=32, episodes=2)
        expected = agent.train_after_episode(4)
        weights = copy.deepcopy(agent.actor.state_dict())
        with R1LiteDSRL(None, None, cfg, 'cpu') as restored:
            restored.load_checkpoint(path)
            assert restored.buffer.size() == 4 and restored.autonomous_success_buffer.size() == 2
            assert restored.train_after_episode(4) == expected
            for key, value in weights.items():
                torch.testing.assert_close(restored.actor.state_dict()[key], value, rtol=0, atol=0)


def test_projection_rejects_nonfinite_proposals():
    with pytest.raises(ValueError, match='Finite noise'):
        project_noise_numpy(np.full((50, 32), np.nan), np.zeros((50, 32)), .02, .05)
