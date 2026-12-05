"""Feasible imitation guides only actor, preserves factual costs and resumes exactly."""
import copy
import json

import numpy as np
import pytest
import torch

from process.r1lite_dsrl import R1LiteDSRL
from tests.process.test_hil_noise import configuration, add
from process.noise_selection import WINDOW_DELTA_FORMAT


def populated(tmp_path):
    cfg = configuration(tmp_path)
    path = tmp_path / 'window.json'
    path.write_text(json.dumps(dict(format=WINDOW_DELTA_FORMAT, edit_start=5, edit_end=13,
                                    max_delta_rms=.35, max_delta_abs=.875,
                                    mask_critic_outside_edit_window=False)))
    cfg['noise_selection_config'] = str(path)
    cfg['cost_event']['teacher_supervision'] = dict(
        kind='bounded_actor_imitation_target_v1', weight=.1, batch_size=4, seed=1042)
    return cfg


def fill(agent):
    add(agent, 'behavior', 4, False)
    add(agent, 'human', 4, True)
    for buffer in [agent.buffer, agent.demo_buffer]:
        for row in buffer.get_all_transitions():
            row.info['noise_reference'] = np.zeros((50, 32), np.float32)
            if row.info['human_intervention']:
                target = np.zeros((50, 32), np.float32)
                target[5:13] = .1
                row.info['actor_teacher'] = dict(kind='bounded_actor_imitation_target_v1',
                                                 noise=target, accepted=True)


def test_teacher_guidance_changes_actor_without_mutating_cost_or_sampling_rng(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(1042)
    cfg = populated(tmp_path)
    cfg['sac']['actor_optimizer_lr'] = 1e-4
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        fill(agent)
        algorithm = agent.algorithm
        costs = [(r.info['cost_reward'], r.info['cost_mc']) for r in agent.buffer.get_all_transitions()]
        critic = copy.deepcopy(algorithm.critic.state_dict())
        rng = torch.get_rng_state().clone()
        before, n = algorithm.teacher_loss()
        assert n == 4 and torch.equal(rng, torch.get_rng_state())
        algorithm.actor_optimizer.zero_grad(set_to_none=True)
        before.backward()
        algorithm.actor_optimizer.step()
        after, _ = algorithm.teacher_loss()
        assert float(after.detach()) < float(before.detach())
        assert costs == [(r.info['cost_reward'], r.info['cost_mc']) for r in agent.buffer.get_all_transitions()]
        for k, v in critic.items():
            torch.testing.assert_close(v, algorithm.critic.state_dict()[k], rtol=0, atol=0)
        row = agent.demo_buffer.get_all_transitions()[0]
        row.info['actor_teacher']['noise'][20] = 1
        with pytest.raises(ValueError, match='outside the edit window'):
            algorithm.teacher_loss()


def test_teacher_updates_and_next_sac_step_resume_exactly(tmp_path):
    torch.set_num_threads(1)
    cfg = populated(tmp_path)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        fill(agent)
        agent.train_after_episode(8)
        metrics = agent.train_after_episode(8)
        assert metrics['cost_actor_teacher_updates'] == 1
        assert metrics['cost_actor_teacher_samples'] == 4
        path = tmp_path / 'teacher.pt'
        agent.save_checkpoint(path, environment_steps=64, episodes=2)
        expected = [agent.train_after_episode(8) for _ in range(2)]
        weights = copy.deepcopy(agent.actor.state_dict())
        with R1LiteDSRL(None, None, cfg, 'cpu') as restored:
            restored.load_checkpoint(path)
            assert restored.algorithm.teacher_updates == 1
            assert [restored.train_after_episode(8) for _ in range(2)] == expected
            for k, v in weights.items():
                torch.testing.assert_close(v, restored.actor.state_dict()[k], rtol=0, atol=0)


def test_distribution_teacher_reduces_initial_sampling_variance(tmp_path):
    torch.set_num_threads(1)
    cfg = populated(tmp_path)
    cfg['cost_event']['teacher_supervision'].update(loss='proposal_gaussian_nll', teacher_std=.15)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        fill(agent)
        batch = agent.algorithm._sample()
        obs = agent.algorithm._condition(batch[1], agent.algorithm._reference(batch[0]))
        _, before, _ = agent.actor.get_action_dist_params(obs)
        loss, _ = agent.algorithm.teacher_loss()
        agent.algorithm.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        agent.algorithm.actor_optimizer.step()
        _, after, _ = agent.actor.get_action_dist_params(obs)
        assert float(after[:, 5:13].detach().mean()) < float(before[:, 5:13].detach().mean())


def test_selected_distribution_teacher_trains_sampling_head_without_advancing_rng(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(1042)
    cfg = populated(tmp_path)
    cfg['cost_event']['teacher_supervision'].update(
        loss='selected_noise_distribution_mse', stochastic_samples=2, stochastic_weight=1.)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        fill(agent)
        state = torch.get_rng_state().clone()
        loss, count = agent.algorithm.teacher_loss()
        assert count == 4 and torch.equal(state, torch.get_rng_state())
        loss.backward()
        assert agent.actor.mean_processor[-1].weight.grad.abs().sum() > 0
        assert agent.actor.log_std_processor[-1].weight.grad.abs().sum() > 0
