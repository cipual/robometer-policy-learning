"""Actor-only annotation keeps accepted/rejected HIL facts and source arrays intact."""
import copy

import numpy as np
import pytest

from process.actor_teacher_replay import attach_actor_teachers
from process.r1lite_dsrl import NoiseTransition
from process.runtime_checks import sha256


def test_actor_annotation_preserves_observed_transition_and_rejected_rl_row(tmp_path):
    reference = np.zeros((50, 32), np.float32)
    obs = dict(state=np.zeros(14, np.float32))
    info = dict(human_intervention=True, noise_reference=reference, cost_mc=.2,
                cost_reward=.1, cost_done=False, cost_full_h8=True, cost_td_valid=True)
    original = [NoiseTransition(copy.deepcopy(obs), np.full_like(reference, .2),
                copy.deepcopy(obs), list(range(1, 9)), False, False, False, copy.deepcopy(info))
                for _ in range(2)]
    target = tmp_path/'target.npz'
    noise = reference.copy()
    noise[5:13] = .1
    np.savez(target, noise=noise, reference=reference)
    cases = [dict(case_id=f'ep-{i}', step_in_episode=i, sha256=f'source-{i}',
                  features_sha256=f'features-{i}') for i in range(2)]
    results = [dict(case_id=c['case_id'], source_sha256=c['sha256'],
                   features_sha256=c['features_sha256'], accepted=i==0,
                   kind='bounded_actor_imitation_target_v1', actor_only=True,
                   C_target_eligible=False, config_sha256='bound-config',
                   file=str(target), sha256=sha256(target)) for i,c in enumerate(cases)]
    labeled = attach_actor_teachers(original, cases, results)
    assert len(labeled) == 2
    for a,b in zip(original, labeled, strict=True):
        np.testing.assert_array_equal(a.noise, b.noise)
        np.testing.assert_array_equal(a.observation['state'], b.observation['state'])
        np.testing.assert_array_equal(a.next_observation['state'], b.next_observation['state'])
        assert a.frame_indices == b.frame_indices
        assert a.cost_info['cost_mc'] == b.cost_info['cost_mc'] == .2
        assert not b.cost_info['hil_excluded']
        assert 'actor_teacher' not in a.cost_info
    assert labeled[0].cost_info['actor_teacher']['accepted']
    assert not labeled[1].cost_info['actor_teacher']['accepted']
    assert 'noise' not in labeled[1].cost_info['actor_teacher']
    results[0]['C_target_eligible'] = True
    with pytest.raises(ValueError, match='supervision role'):
        attach_actor_teachers(original, cases, results)
