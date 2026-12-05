"""Attach actor-only targets without relabeling observed RL actions or transitions."""
import copy

import numpy as np

from process.runtime_checks import sha256


def attach_actor_teachers(transitions, cases, results):
    """Return annotated copies, retaining RL rows even when an actor target is rejected."""
    if len(cases) != len(results) or len({c['step_in_episode'] for c in cases}) != len(cases):
        raise ValueError('Actor-teacher results must identify each source transition exactly once')
    labeled = copy.deepcopy(transitions)
    for case, result in zip(cases, results, strict=True):
        if (result['case_id'] != case['case_id'] or result['source_sha256'] != case['sha256']
                or result['features_sha256'] != case['features_sha256']
                or result['kind'] != 'bounded_actor_imitation_target_v1'
                or not result['actor_only'] or result['C_target_eligible']):
            raise ValueError('Actor-teacher identity or supervision role differs from the source')
        row = labeled[case['step_in_episode']]
        if not row.cost_info['human_intervention']:
            raise ValueError('Actor teacher must belong to a factually identified HIL window')
        target = dict(kind=result['kind'], accepted=bool(result['accepted']),
                      C_target_eligible=False, config_sha256=result['config_sha256'],
                      source_sha256=result['source_sha256'])
        if result['accepted']:
            if sha256(result['file']) != result['sha256']:
                raise ValueError('Accepted actor-teacher file changed')
            with np.load(result['file'], allow_pickle=False) as x:
                noise = x['noise'].copy()
                np.testing.assert_array_equal(x['reference'], row.cost_info['noise_reference'])
            if noise.shape != row.noise.shape or not np.isfinite(noise).all():
                raise ValueError('Actor teacher must contain finite complete noise')
            target.update(noise=noise, file=result['file'], sha256=result['sha256'])
        # Rejection removes only auxiliary actor supervision, never the factual
        # behavior action or its observed assisted transition from RL replay.
        row.cost_info = dict(row.cost_info, actor_teacher=target, hil_excluded=False,
                             rl_action_kind='recorded_behavior_with_human_assistance')
    return labeled
