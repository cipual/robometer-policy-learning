"""Effort stays with its factual behavior; references are recovered, never invented."""
import json

import numpy as np
import pytest
import torch

from process.prepare_cost_replay import prepare
from process.replay_cost_event import config_identity
from process.r1lite_dsrl import NoiseTransition
from robometer_policy_learning.buffers.base_replay_buffer import Transition


def fixture(tmp_path):
    obs = {'state': np.zeros(2, np.float32)}
    reference = np.full((50, 32), .8, np.float32)
    behavior = np.full((50, 32), .3, np.float32)
    teacher = np.full((50, 32), .7, np.float32)
    info = dict(cost_mc=.2, cost_reward=.1, cost_done=False, cost_td_valid=True,
                cost_full_h8=True, noise_reference=reference, human_intervention=True,
                noise_inversion=dict(accepted=True, source_fit=dict(accepted=True),
                                     target_fit=dict(accepted=True), noise_projected=False))
    row = Transition(obs, teacher, 0., obs, False, episode_id='expert', step_in_episode=0, info=info)
    original = dict(learner=dict(features={'state': 2}, cost_event=dict(format='cost', quiet_steps=8, mc_weight=.5)),
                    cost_reference=dict(config='fixed-cost.json', sha256='fixed'))
    config_path = tmp_path/'online.json'
    config_path.write_text(json.dumps(original))
    source = tmp_path/'source.pt'
    torch.save(dict(config=original['learner'], replay=[row], demo_replay=[row], updates=2,
                    cost_actor_updates=1, metadata=dict(config_sha256=config_identity(original))), source)
    root = tmp_path/'replay'/'expert'
    root.mkdir(parents=True)
    raw_info = {k: v for k, v in info.items() if k not in ['noise_reference', 'human_intervention', 'noise_inversion']}
    raw = NoiseTransition(obs, behavior, obs, list(range(4, 12)), False, False, False, raw_info)
    torch.save([raw], root/'transitions.pt')
    np.savez(root/'chunk-actual.npz', source_step=3, noise=behavior, baseline_noise=reference)
    queue = tmp_path/'queues.json'
    queue.write_text(json.dumps(dict(queues=[dict(episode_id='expert', step_in_episode=0, human_intervention=True)])))
    cfg = dict(sources=[dict(checkpoint=str(source), online_config=str(config_path))],
               updates_per_transition=1, rl_action='recorded_behavior',
               recording_replay_roots=[str(root.parent)], legacy_queue_manifest=str(queue),
               output=str(tmp_path/'prepared'))
    return cfg, root, behavior, teacher, reference


def test_original_behavior_cost_pair_and_verified_expert_are_kept_separate(tmp_path):
    cfg, root, behavior, teacher, reference = fixture(tmp_path)
    result = prepare(cfg)
    data = torch.load(result['data_checkpoint'], map_location='cpu', weights_only=False)
    row = data['replay'][0]
    np.testing.assert_array_equal(row.action, behavior)
    np.testing.assert_array_equal(row.info['expert_noise'], teacher)
    np.testing.assert_array_equal(row.info['noise_reference'], reference)
    assert row.info['cost_reward'] == .1 and row.info['cost_mc'] == .2
    assert result['online_credit_earned'] == 0
    assert result['recovered_references'][0]['file'] == str(root/'chunk-actual.npz')
    assert data['format'] == 'dsrl_recorded_replay_dataset_v1' and 'components' not in data


def test_ambiguous_recorded_reference_is_rejected(tmp_path):
    cfg, root, behavior, _, reference = fixture(tmp_path)
    np.savez(root/'chunk-ambiguous.npz', source_step=3, noise=behavior, baseline_noise=reference + 1)
    with pytest.raises(ValueError, match='unique recorded Gaussian reference'):
        prepare(cfg)
