"""Unlimited collection and completion checks preserve real update budgets."""
import torch

from process.online_dsrl import Episode, OnlineDSRL
from tests.process.test_cost_event import cost_settings
from tests.process.test_online_dsrl import Frozen, Reward


def test_unlimited_collection_can_begin_after_43_and_bounded_completion_counts_exclusions(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    cfg = cost_settings(tmp_path)
    cfg.update(trajectories=None, critic_steps=10000)
    session = OnlineDSRL(cfg, Frozen(), Reward(), device='cpu')
    try:
        session.episodes = {i: Episode(str(i), i, cfg['task'], closed=True,
                                     learned=i < 38, error=None if i < 38 else 'source discontinuity')
                            for i in range(43)}
        session.completed = 38
        session.learner_status['critic_updates'] = 5854
        assert not session._summary()['complete']
        session.settings['trajectories'] = 43
        assert session._summary()['complete']
        session.episodes[0].queued, session.episodes[0].learned = True, False
        assert not session._summary()['complete']
        session.episodes[0].learned = True
        session.settings['trajectories'] = None
        session.learner_status['critic_updates'] = 10000
        assert session._summary()['complete']
        session.learner_status['critic_updates'] = 5854
        monkeypatch.setattr(session, 'start', lambda: None)
        monkeypatch.setattr(session, '_refresh_actor', lambda: None)
        reply = session.request(dict(kind='begin', task=cfg['task'], recording_episode_index=43))
        assert reply['ok'] and len(session.episodes) == 44
        assert session._summary()['trajectory_budget'] is None
    finally:
        session.close()


def test_unlimited_worker_still_honors_critic_ceiling_and_retains_unused_credit(tmp_path, monkeypatch):
    from tests.process.test_update_budget import prepare, run
    images = []
    monkeypatch.setattr('process.cost_event_diagnostics.render', lambda *args: images.append(args[2]) or {})
    cfg, jobs = prepare(tmp_path, 2)
    cfg['trajectories'] = None
    run(cfg, jobs)
    state = torch.load(tmp_path/'ckpt/episode-0002.pt', weights_only=False)
    assert state['updates'] == 2 and state['metadata']['update_budget']['updates'] == 2
    assert state['metadata']['update_budget']['transitions'] == 80
    assert images == ['final']
