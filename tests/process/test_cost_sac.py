"""SAC switching preserves Cost-event targets, local noise bounds and exact resume."""
import copy
import json

import numpy as np
import pytest
import torch

from process.r1lite_dsrl import R1LiteDSRL
from tests.process.test_cost_event import cost_settings
from tests.process.test_cost_event_sampling import add
from tests.process.test_noise_selection import selection


def settings(tmp_path, local_noise=True):
    cfg = cost_settings(tmp_path)['learner']
    cfg['cost_event'].update(algorithm='sac', actor_every=2,
        sampling=dict(kind='online_autonomous_success_1to1_v1', empty_success='online'))
    cfg['sac'].update(ent_coef='auto', train_actor_with_entropy=True)
    if local_noise:
        cfg['noise_selection_config'] = selection(tmp_path)
    return cfg


@pytest.mark.parametrize('local_noise', [False, True])
def test_td_uses_current_policy_and_respects_event_terminal_and_projection(tmp_path, monkeypatch, local_noise):
    torch.set_num_threads(1)
    cfg = settings(tmp_path, local_noise)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        algorithm = agent.algorithm
        proposal = torch.full((2, 50, 32), .3)
        monkeypatch.setattr(algorithm.actor, 'action_log_prob', lambda obs: (proposal, torch.zeros(2, 50)))
        monkeypatch.setattr(torch, 'randn_like', lambda value: torch.zeros_like(value))
        observed = []
        def values(network, obs, actions, *, reference=None):
            observed.append(actions.clone())
            return actions[:, :1, 0].repeat(1, 4)
        monkeypatch.setattr(algorithm, '_values', values)
        # The obsolete behavior next action is deliberately unrelated.
        info = [dict(cost_next_noise=np.full((50, 32), -99.), cost_reward=.1, cost_done=done)
                for done in [False, True]]
        target = algorithm.td_target({}, info)
        expected_noise = .01 if local_noise else .3
        torch.testing.assert_close(observed[0], torch.full_like(proposal, expected_noise))
        torch.testing.assert_close(target, torch.tensor([[.1 + expected_noise], [.1]]))
        assert not target.requires_grad


def test_entropy_temperature_cadence_two_buffers_diagnostics_and_exact_resume(tmp_path):
    torch.set_num_threads(1)
    cfg = settings(tmp_path)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        add(agent, 'ordinary', 2, False)
        add(agent, 'clean', 2, True)
        for buffer in [agent.buffer, agent.autonomous_success_buffer]:
            for row in buffer.get_all_transitions():
                row.info.update(noise_reference=np.zeros((50, 32), np.float32),
                                source_clock='a', source_step=row.step_in_episode * 8)
        algorithm = agent.algorithm
        agent.train_after_episode(4)
        assert agent.actor_updates == 0 and float(algorithm.log_ent_coef.detach()) == 0.
        metrics = agent.train_after_episode(4)
        assert agent.actor_updates == 1 and float(algorithm.log_ent_coef.detach()) != 0.
        assert metrics['cost_actor_sample_online'] == metrics['cost_actor_sample_autonomous_success'] == 1
        assert metrics['cost_actor_noise_delta_rms'] <= .020001
        assert metrics['cost_actor_noise_delta_max'] <= .050001
        assert metrics['cost_actor_loss'] == pytest.approx(
            metrics['cost_actor_c_value'] + metrics['cost_actor_entropy_loss'], abs=1e-5)
        assert metrics['cost_actor_entropy_loss'] == pytest.approx(
            -metrics['cost_ent_coef'] * metrics['cost_actor_entropy'], abs=1e-5)
        path = tmp_path/'resume.pt'
        agent.save_checkpoint(path, environment_steps=32, episodes=2)
        saved = torch.load(path, weights_only=False)
        assert saved['components']['ent_coef_optimizer']['state']
        expected = [agent.train_after_episode(4) for _ in range(2)]
        expected_actor = copy.deepcopy(agent.actor.state_dict())
        expected_alpha = algorithm.log_ent_coef.detach().clone()
        with R1LiteDSRL(None, None, cfg, 'cpu') as restored:
            restored.load_checkpoint(path)
            assert [restored.train_after_episode(4) for _ in range(2)] == expected
            torch.testing.assert_close(restored.algorithm.log_ent_coef, expected_alpha, rtol=0, atol=0)
            for key, value in expected_actor.items():
                torch.testing.assert_close(restored.actor.state_dict()[key], value, rtol=0, atol=0)
            from process.cost_event_diagnostics import render
            before = torch.get_rng_state().clone()
            render(restored, tmp_path, 'sac', 5)
            assert torch.equal(before, torch.get_rng_state())
            assert json.loads((tmp_path/'val/vis/sac.json').read_text())['td_policy'] == 'current_actor'
        del saved['components']['ent_coef_optimizer']
        torch.save(saved, tmp_path/'missing-alpha.pt')
        with pytest.raises(ValueError, match='temperature'):
            agent.load_checkpoint(tmp_path/'missing-alpha.pt')


def test_sac_mode_cannot_silently_disable_entropy_or_enable_other_losses(tmp_path):
    cfg = settings(tmp_path)
    cfg['sac']['train_actor_with_entropy'] = False
    with pytest.raises(ValueError, match='actor entropy'):
        R1LiteDSRL(None, None, cfg, 'cpu')
