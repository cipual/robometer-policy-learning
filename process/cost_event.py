"""Cost-event supervision on acknowledged commands, independent of noise policy models."""
from pathlib import Path
import json

import numpy as np

from process.runtime_checks import sha256

FORMAT = 'dsrl_global_cost_event_offline_max_v1'
REFERENCE_TARGET = 'dense_h8_global_percentile_cost_event_offline_max_normalized_v1'
CALIBRATION_FORMAT = 'dense_h8_global_arm_percentile_calibration_v1'


def load_reference(spec):
    """Reuse the pinned calibration and fixed divisor, never offline C weights."""
    path = Path(spec['config'])
    if sha256(path) != spec['sha256']:
        raise ValueError('Cost-event reference configuration changed')
    source = json.loads(path.read_text())
    if source['target_format'] != REFERENCE_TARGET or source['cost_event_boundary'] != {'quiet_steps': 8}:
        raise ValueError('Expected the normalized quiet-8 cost-event reference')
    if (source['model']['stage_conditioning'] is not False or
            {'stage_classifier', 'stage_classifier_sha256', 'teacher_checkpoint', 'q_source_checkpoint'} & source.keys()):
        raise ValueError('Cost-event reference must have no stage conditioning or inherited V/Q dependencies')
    for key in ('cost_calibration', 'offline_cost_normalization'):
        item = source[key]
        if sha256(item['path']) != item['sha256']:
            raise ValueError('Cost-event calibration or fixed maximum changed')
    calibration = json.loads(Path(source['cost_calibration']['path']).read_text())
    if (calibration['format'] != CALIBRATION_FORMAT or
            {'stages', 'stage_percentiles', 'stage_rates', 'reference_steps'} & calibration.keys() or
            'stage_classifier_sha256' in calibration['source_contract']):
        raise ValueError('One frozen global arm-percentile calibration without semantic stages required')
    maximum = json.loads(Path(source['offline_cost_normalization']['path']).read_text())
    totals = [e['raw_cost_total'] for e in maximum['episodes'] if e['complete']]
    if any(not np.isfinite(value) or value < 0 for value in totals):
        raise ValueError('Complete offline costs must be finite and nonnegative')
    value = max([0., *totals])
    if (not np.isfinite(value) or value <= 0 or maximum['maximum'] != value or
            maximum['cost_calibration_sha256'] != source['cost_calibration']['sha256']):
        raise ValueError('Expected a positive fixed complete-offline maximum')
    return source, calibration, float(value)


def request_cost(raw, calibration, maximum):
    """Per-arm L-infinity request, global percentile union, divided by fixed M."""
    raw = np.asarray(raw, np.float64)
    if raw.ndim != 2 or raw.shape[1:] != (14,) or not np.isfinite(raw).all():
        raise ValueError('Measured finite raw VR corrections [n,14] required')
    magnitude = np.abs(raw[:, [[0, 1, 2, 3, 4, 5], [7, 8, 9, 10, 11, 12]]]).max(2)
    curve = calibration['percentiles']
    percentile = np.interp(magnitude, curve['magnitude_rad'], curve['percentile'], left=0., right=1.)
    return (1 - np.prod(1 - percentile, axis=1)) / maximum


def command_returns(costs, clocks, source_steps, *, quiet_steps, outcome):
    """Deduplicated command stream -> event ends and undiscounted remaining MC.

    A source gap or unknown cost resets detector knowledge. Eight fully known
    quiet commands can restore knowledge but never fabricate an event boundary.
    """
    costs = np.asarray(costs, np.float64)
    clocks, source_steps = np.asarray(clocks), np.asarray(source_steps)
    if clocks.shape != costs.shape or source_steps.shape != costs.shape:
        raise ValueError('One source clock and step per acknowledged command required')
    if outcome not in ('success', 'failure', 'unknown'):
        raise ValueError('Explicit real outcome required')
    stops, valid = np.zeros(len(costs), bool), np.zeros(len(costs), bool)
    known, active, quiet = False, False, 0
    for i, cost in enumerate(costs):
        linked = i > 0 and clocks[i] == clocks[i-1] and source_steps[i] == source_steps[i-1] + 1
        if not linked:
            known, active, quiet = source_steps[i] == 0, False, 0
        if not np.isfinite(cost):
            known, active, quiet = False, False, 0
        elif cost > 0:
            known, active, quiet = True, True, 0
            valid[i] = True
        else:
            valid[i] = known
            quiet += 1
            if quiet >= quiet_steps:
                stops[i] = known and active
                known, active = True, False
    mc = np.full(len(costs), np.nan)
    terminal = {'success': 0., 'failure': 1., 'unknown': np.nan}[outcome]
    for i in range(len(costs)-1, -1, -1):
        if not valid[i]:
            continue
        if i == len(costs)-1:
            mc[i] = costs[i] + terminal
        elif stops[i]:
            mc[i] = costs[i]
        elif clocks[i] == clocks[i+1] and source_steps[i+1] == source_steps[i] + 1:
            mc[i] = costs[i] + mc[i+1]
    return dict(cost_step=costs, cost_mc=mc, event_end=stops, valid=valid,
                clock_id=clocks, source_step=source_steps)


def transition_targets(transitions, stream, *, outcome):
    """Fixed factual H8 SARSA targets; event endpoints never change task facts."""
    costs, mc = stream['cost_step'], stream['cost_mc']
    result = []
    for index, transition in enumerate(transitions):
        ids = np.asarray(transition.frame_indices, np.int64) - 1
        reward, done, valid = 0., False, True
        for step in ids:
            if not stream['valid'][step]:
                valid = False
                break
            reward += costs[step]
            if step == len(costs)-1 and outcome != 'unknown':
                reward += float(outcome == 'failure')
                done = True
                break
            if stream['event_end'][step]:
                done = True
                break
        following = transitions[index+1] if index+1 < len(transitions) else None
        linked = (following is not None and len(following.frame_indices) == 8
                  and following.frame_indices[0] == transition.frame_indices[-1] + 1
                  and stream['clock_id'][ids[-1]] == stream['clock_id'][following.frame_indices[0]-1]
                  and stream['valid'][following.frame_indices[0]-1])
        td_valid = valid and len(ids) == 8 and (done or linked)
        result.append(dict(cost_mc=float(mc[ids[0]]), cost_reward=float(reward),
            cost_done=done, cost_td_valid=bool(td_valid), cost_full_h8=len(ids)==8,
            source_clock=str(stream['clock_id'][ids[0]]), source_step=int(stream['source_step'][ids[0]]),
            cost_next_noise=(following.noise if linked else np.zeros_like(transition.noise))))
    return result
