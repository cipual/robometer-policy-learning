"""Recorded adaptation preserves credits and resumes exactly into the online learner."""
import copy
import json
import queue

import numpy as np
import pytest
import torch

from process.dsrl_learner import run_learner
from process.replay_cost_event import config_identity, run
from process.r1lite_dsrl import NoiseTransition, R1LiteDSRL
from process.update_budget import UpdateBudget
from tests.process.test_cost_event import cost_settings
from tests.process.test_cost_event_sampling import add
from tests.process.test_noise_selection import selection


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr('process.cost_event_diagnostics.render', lambda *args: {})
    cfg = cost_settings(tmp_path)
    cfg['inputs_sha256'] = {}
    cfg['learner']['noise_selection_config'] = selection(tmp_path)
    cfg['learner']['cost_event']['sampling'] = dict(kind='online_autonomous_success_1to1_v1', empty_success='online')
    cfg.update(trajectories=10)
    torch.set_num_threads(1)
    path = tmp_path/'online.json'
    path.write_text(json.dumps(cfg))
    with R1LiteDSRL(None, None, cfg['learner'], 'cpu') as agent:
        add(agent, 'old', 4, False)
        for row in agent.buffer.get_all_transitions():
            row.info['noise_reference'] = row.action.copy()
        agent.train_after_episode(4)
        ledger = UpdateBudget(1., transitions=4, updates=1).state_dict()
        agent.save_checkpoint(tmp_path/'parent.pt', environment_steps=32, episodes=1,
            metadata=dict(config_sha256=config_identity(cfg), update_budget=ledger,
                          learned_episode_ids=['old'], policy_version=1, wandb_run_id=None))
        torch.save(dict(environment_steps=40, prior_rng=agent.prior_rng.get_state(),
                        torch_rng=torch.get_rng_state()), tmp_path/'rollout-state.pt')
    replay = dict(online_config=str(path), source_online_config=str(path),
                  checkpoint=str(tmp_path/'parent.pt'), rollout_checkpoint=str(tmp_path/'rollout-state.pt'),
                  output=str(tmp_path/'adaptation'), updates=2, checkpoint_every=1,
                  device='cpu', physical_gpu=1, wandb_mode='disabled')
    return cfg, replay


def test_replay_preserves_credits_and_exactly_restores_adam_rng_and_policy(tmp_path, monkeypatch):
    cfg, replay = fixture(tmp_path, monkeypatch)
    summary = run(replay)
    expected = torch.load(summary['checkpoint'], weights_only=False)
    assert expected['updates'] == 3 and expected['cost_actor_updates'] == 3
    assert expected['metadata']['replay_critic_updates'] == 2
    assert expected['metadata']['update_budget'] == UpdateBudget(1., 4, 1).state_dict()
    assert expected['environment_steps'] == expected['rollout_state']['environment_steps'] == 40
    assert len(expected['replay']) == 4 and expected['autonomous_success_replay'] == []
    run(replay, tmp_path/'adaptation/ckpt/step0000002.pt')
    actual = torch.load(summary['checkpoint'], weights_only=False)
    for name in ['actor', 'critic', 'critic_target']:
        for key, value in expected['components'][name].items():
            torch.testing.assert_close(actual['components'][name][key], value, atol=0, rtol=0)
    assert torch.equal(actual['torch_rng'], expected['torch_rng'])
    with pytest.raises(ValueError, match='use --resume'):
        run(replay)


def test_replayed_checkpoint_continues_online_without_duplicate_earnings(tmp_path, monkeypatch):
    cfg, replay = fixture(tmp_path, monkeypatch)
    summary = run(replay)
    saved = torch.load(summary['checkpoint'], weights_only=False)
    row = saved['replay'][0]
    directory = tmp_path/'fresh'; directory.mkdir()
    transition = NoiseTransition(row.obs, row.action, row.next_obs, list(range(1, 9)),
                                 False, False, False, copy.deepcopy(row.info))
    torch.save([transition], directory/'transitions.pt')
    np.savez(directory/'rewards.npz', reward=np.zeros(1))
    commands, events = queue.Queue(), queue.Queue()
    commands.put(dict(directory=str(directory), episode_id='fresh', recording_index=1,
                      environment_steps=48, wandb_run_id=None))
    commands.put(None)
    run_learner(cfg, 'cpu', summary['checkpoint'], commands, events)
    result = torch.load(tmp_path/'ckpt/episode-0002.pt', weights_only=False)
    assert result['updates'] == 7  # 1 original + 2 replay + 4 actual online credits.
    assert result['metadata']['replay_critic_updates'] == 2
    assert result['metadata']['update_budget'] == UpdateBudget(1., 5, 5).state_dict()
    assert result['metadata']['learned_episode_ids'] == ['old', 'fresh']
    metrics = [e['values'] for e in events.queue if e['kind'] == 'metrics']
    assert metrics[-1]['replay_critic_updates'] == 2 and metrics[-1]['total_realized_utd'] == 7/5
    with pytest.raises(ValueError, match='optimizer steps'):
        UpdateBudget.restore(result['metadata']['update_budget'], utd=1., step=7)


def test_replay_rejects_wrong_parent_config_and_resume_config(tmp_path, monkeypatch):
    _, replay = fixture(tmp_path, monkeypatch)
    summary = run(replay)
    changed = dict(replay, updates=3)
    with pytest.raises(ValueError, match='Replay resume configuration changed'):
        run(changed, summary['checkpoint'])
