"""Lossless Cost-event credits through warmup, eviction and worker resume."""

import queue
import json

import numpy as np
import pytest
import torch

from process.dsrl_learner import run_learner
from process.r1lite_dsrl import NoiseTransition, R1LiteDSRL
from process.update_budget import UpdateBudget
from tests.process.test_cost_event import cost_settings


def test_fractional_credits_and_resume_validation():
    budget = UpdateBudget(.5)
    budget.ingest(1)
    with pytest.raises(ValueError, match='earned credit'):
        budget.consume()
    budget.ingest(2)
    budget.consume()
    restored = UpdateBudget.restore(budget.state_dict(), utd=.5, step=1)
    assert restored.credits == .5
    restored.ingest(1)
    assert restored.credits == 1
    with pytest.raises(ValueError, match='optimizer steps'):
        UpdateBudget.restore(budget.state_dict(), utd=.5, step=0)
    with pytest.raises(ValueError, match='UTD mismatch'):
        UpdateBudget.restore(budget.state_dict(), utd=1, step=1)


def prepare(tmp_path, cap):
    cfg = cost_settings(tmp_path)
    cfg.update(trajectories=3, critic_steps=cap)
    cfg['learner']['capacity'] = 70
    cfg['learner']['sac']['batch_size'] = 64
    cfg['learner']['cost_event']['actor_start_critic_steps'] = 500
    torch.save(dict(environment_steps=640), tmp_path/'rollout-state.pt')
    obs = {key: np.zeros(size, np.float32) for key, size in cfg['learner']['features'].items()}
    jobs = []
    for ep in range(2):
        directory = tmp_path/f'input-{ep}'
        directory.mkdir()
        transitions = []
        for index in range(42):
            info = dict(cost_mc=.2 if index != 41 else np.nan, cost_reward=.1,
                        cost_done=True, cost_td_valid=index != 41, cost_full_h8=index != 40,
                        cost_next_noise=np.zeros((50,32), np.float32))
            transitions.append(NoiseTransition(obs, np.zeros((50,32), np.float32), obs,
                               list(range(1,9)), False, False, False, info))
        torch.save(transitions, directory/'transitions.pt')
        np.savez(directory/'rewards.npz', reward=np.zeros(42))
        jobs.append(dict(directory=str(directory), episode_id=f'episode-{ep}',
                         recording_index=ep, environment_steps=(ep+1)*320))
    return cfg, jobs


def run(cfg, jobs, checkpoint=None):
    commands, events = queue.Queue(), queue.Queue()
    for job in jobs:
        commands.put(job)
    commands.put(None)
    run_learner(cfg, 'cpu', checkpoint, commands, events)
    return list(events.queue)


@pytest.mark.parametrize('cap', [80, 65])
def test_40_plus_40_carry_credit_and_restore_exactly_after_warmup(tmp_path, cap, monkeypatch):
    # Avoid final visualizations in this optimizer/credit regression.
    monkeypatch.setattr('process.cost_event_diagnostics.render', lambda *a: [])
    cfg, jobs = prepare(tmp_path, cap)
    events = run(cfg, jobs)
    first = torch.load(tmp_path/'ckpt/episode-0001.pt', weights_only=False)
    assert first['updates'] == 0
    assert first['metadata']['update_budget'] == dict(format='transition_update_budget_v1',
                                                     utd=1., transitions=40, updates=0)
    expected = torch.load(tmp_path/'ckpt/episode-0002.pt', weights_only=False)
    assert expected['updates'] == cap
    assert len(expected['replay']) == 70  # Eviction must not erase cumulative earnings.
    ledger = expected['metadata']['update_budget']
    assert ledger['transitions'] == 80 and ledger['updates'] == cap
    assert any(e['kind'] == 'metrics' and e['values'].get('update_credits') == 80-cap
               for e in events)
    rows = [json.loads(line) for line in (tmp_path/'metrics.jsonl').read_text().splitlines()]
    assert rows[0]['updates'] == 0 and rows[0]['update_credits'] == 40
    assert rows[-1]['update_credits'] == 80-cap
    run(cfg, jobs[1:], tmp_path/'ckpt/episode-0001.pt')
    actual = torch.load(tmp_path/'ckpt/episode-0002.pt', weights_only=False)
    assert actual['metadata']['update_budget'] == ledger
    assert torch.equal(actual['torch_rng'], expected['torch_rng'])
    for name in ('critic', 'critic_target', 'actor'):
        for key, value in expected['components'][name].items():
            torch.testing.assert_close(actual['components'][name][key], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match='cannot train twice'):
        run(cfg, jobs[1:], tmp_path/'ckpt/episode-0002.pt')


def test_empty_update_does_not_consume_credit(tmp_path, monkeypatch):
    cfg, jobs = prepare(tmp_path, 100)
    monkeypatch.setattr(R1LiteDSRL, 'train_after_episode', lambda *a: {})
    run(cfg, jobs)
    state = torch.load(tmp_path/'ckpt/episode-0002.pt', weights_only=False)
    assert state['updates'] == 0
    assert state['metadata']['update_budget']['transitions'] == 80
    assert state['metadata']['update_budget']['updates'] == 0
