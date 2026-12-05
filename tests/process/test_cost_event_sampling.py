"""Balanced autonomous-success replay, factual admission and lossless restoration."""
import copy
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from process.r1lite_dsrl import NoiseTransition, R1LiteDSRL
from tests.process.test_cost_event import cost_settings


def configuration(tmp_path):
    cfg = cost_settings(tmp_path)['learner']
    cfg['cost_event']['sampling'] = dict(kind='online_autonomous_success_1to1_v1', empty_success='online')
    cfg['sac']['batch_size'] = 64
    cfg['capacity'] = 1000
    return cfg


def add(agent, episode, count, success):
    obs = {key: np.zeros(size, np.float32) for key, size in agent.config['features'].items()}
    for step in range(count):
        info = dict(cost_mc=.2, cost_reward=.1, cost_done=True, cost_td_valid=True, cost_full_h8=True,
                    cost_next_noise=np.zeros((50, 32), np.float32), cost_autonomous_success=success)
        row = NoiseTransition(obs, np.zeros((50, 32), np.float32), obs, list(range(1, 9)),
                              False, False, success, info)
        agent.add_transition(row, 0., episode_id=episode, step_in_episode=step)


def test_online_fallback_then_exact_32_32_actor_and_critic_and_unique_credit(tmp_path):
    torch.set_num_threads(1)
    with R1LiteDSRL(None, None, configuration(tmp_path), 'cpu') as agent:
        add(agent, 'ordinary', 64, False)
        sample = agent.algorithm._sample()
        assert sample[-1]['sample_online'] == 64 and sample[-1]['sample_autonomous_success'] == 0
        add(agent, 'clean', 1, True)
        assert agent.buffer.size() == 65 and agent.autonomous_success_buffer.size() == 1
        assert agent.admitted_h8_count == 65
        sample = agent.algorithm._sample()
        assert sample[-1]['sample_online'] == sample[-1]['sample_autonomous_success'] == 32
        assert sum(row.episode_id == 'clean' for row in sample[0]) >= 32
        metrics = agent.train_after_episode(65)
        assert metrics['cost_sample_online'] == metrics['cost_sample_autonomous_success'] == 32
        assert metrics['cost_actor_sample_online'] == metrics['cost_actor_sample_autonomous_success'] == 32


def test_each_pool_retains_episode_uniformity_and_success_survives_online_eviction(tmp_path):
    cfg = configuration(tmp_path)
    cfg['capacity'] = 70
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        add(agent, 'clean-short', 1, True)
        add(agent, 'clean-long', 60, True)
        counts = Counter()
        for _ in range(150):
            for row in agent.algorithm._sample()[0]:
                counts[row.episode_id] += 1
        assert .45 < counts['clean-short'] / sum(counts.values()) < .55
        add(agent, 'ordinary', 70, False)
        assert {row.episode_id for row in agent.buffer.get_all_transitions()} == {'ordinary'}
        assert agent.autonomous_success_buffer.size() == 61
        sample = agent.algorithm._sample()
        assert sum(row.episode_id.startswith('clean-') for row in sample[0]) == 32


def test_both_buffers_and_next_adam_update_restore_exactly(tmp_path):
    torch.set_num_threads(1)
    cfg = configuration(tmp_path)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        add(agent, 'ordinary', 64, False)
        add(agent, 'clean', 2, True)
        agent.train_after_episode(66)
        path = tmp_path / 'checkpoint.pt'
        agent.save_checkpoint(path, environment_steps=528, episodes=2)
        expected = agent.train_after_episode(66)
        weights = {name: copy.deepcopy(getattr(agent.algorithm, name).state_dict())
                   for name in ('actor', 'critic', 'critic_target')}
        with R1LiteDSRL(None, None, cfg, 'cpu') as restored:
            restored.load_checkpoint(path)
            assert restored.buffer.size() == 66 and restored.autonomous_success_buffer.size() == 2
            assert restored.admitted_h8_count == 66
            assert restored.train_after_episode(66) == expected
            for name, state in weights.items():
                for key, value in state.items():
                    torch.testing.assert_close(getattr(restored.algorithm, name).state_dict()[key], value,
                                               rtol=0, atol=0)


def test_worker_counts_new_H8_once_when_success_is_added_to_both_buffers(tmp_path, monkeypatch):
    from tests.process.test_update_budget import prepare, run
    monkeypatch.setattr('process.cost_event_diagnostics.render', lambda *args: {})
    cfg, jobs = prepare(tmp_path, 2)
    cfg['learner']['cost_event']['sampling'] = dict(kind='online_autonomous_success_1to1_v1', empty_success='online')
    for job in jobs:
        path = Path(job['directory']) / 'transitions.pt'
        rows = torch.load(path, weights_only=False)
        for row in rows:
            row.cost_info['cost_autonomous_success'] = True
        torch.save(rows, path)
    run(cfg, jobs)
    state = torch.load(tmp_path / 'ckpt/episode-0002.pt', weights_only=False)
    assert len(state['replay']) == len(state['autonomous_success_replay']) == 70
    assert state['metadata']['update_budget']['transitions'] == 80
    assert state['metadata']['update_budget']['updates'] == 2


@pytest.mark.parametrize('success,active,delta,expected', [
    (True, False, 0., True), (False, False, 0., False),
    (True, True, 0., False), (True, False, .1, False),
])
def test_admission_uses_whole_saved_episode_outcome_and_actual_intervention(
        tmp_path, success, active, delta, expected):
    from process.online_dsrl import OnlineDSRL
    cfg = cost_settings(tmp_path)
    raw = np.zeros(14, np.float32)
    raw[0] = delta
    for step in range(8):
        np.savez(tmp_path / f'cost-command-{step:06d}.npz', human_delta_raw=raw if step == 0 else raw * 0,
                 human_active=active if step == 0 else False, clock_id='clock', frame_index=step)
    obs = {key: np.zeros(size, np.float32) for key, size in cfg['learner']['features'].items()}
    transition = NoiseTransition(obs, np.zeros((50, 32), np.float32), obs, list(range(1, 9)),
                                 True, False, success)
    episode = SimpleNamespace(recording_index=0, published=8, score=dict(score=int(success), max_score=1),
                              transitions=[transition], frames=[])
    owner = SimpleNamespace(settings=cfg, _directory=lambda ep: tmp_path, _save_transitions=lambda ep: None)
    summary = OnlineDSRL._cost_episode(owner, episode)
    assert summary['autonomous_success'] is expected
    assert transition.cost_info['cost_autonomous_success'] is expected
    assert json.loads((tmp_path / 'cost-summary.json').read_text())['autonomous_success'] is expected
