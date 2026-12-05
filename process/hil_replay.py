"""Import verified human noise labels into factual replay, preserving observed costs."""
import copy
import json
from pathlib import Path

import numpy as np

from process.runtime_checks import sha256


def relabel(state, specification, checkpoint_sha256):
    path = Path(specification['manifest'])
    if sha256(path) != specification['sha256']:
        raise ValueError('HIL label manifest changed')
    labels = json.loads(path.read_text())
    if labels['format'] != 'dsrl_hil_noise_labels_v1' or labels['checkpoint_sha256'] != checkpoint_sha256:
        raise ValueError('Teacher labels must bind the exact factual replay checkpoint')
    source_path = Path(labels['source_manifest'])
    if sha256(source_path) != labels['source_manifest_sha256']:
        raise ValueError('Prepared HIL source manifest changed')
    sources = json.loads(source_path.read_text())
    from process.prepare_hil_noise import RTC_FORMAT
    if sources['rtc_reconstruction'] != RTC_FORMAT or sha256(sources['queue_file']) != sources['queue_sha256']:
        raise ValueError('Verified factual RTC queue reconstruction required')
    queue_rows = {(x['episode_id'],x['step_in_episode']): (i,x) for i,x in enumerate(sources['queues'])}
    with np.load(sources['queue_file'],allow_pickle=False) as data:
        current_rtc, next_rtc = data['current'].copy(), data['following'].copy()
    if len(queue_rows) != len(sources['queues']) or len(current_rtc) != len(queue_rows) or next_rtc.shape != current_rtc.shape:
        raise ValueError('RTC reconstruction must cover every legal row exactly once')
    source_rows = {(x['episode_id'], x['step_in_episode']): x for x in sources['cases']}
    rejected = {(x['episode_id'], x['step_in_episode']) for x in sources['rejected']}
    inverse = {(x['episode_id'], x['step_in_episode']): x for x in labels['cases']}
    if len(inverse) != len(labels['cases']) or inverse.keys() != source_rows.keys():
        raise ValueError('Inversion must account for every prepared human window exactly once')
    replay, demo, legal_count, observed_keys = [], [], 0, set()
    for row in state['replay']:
        info = row.info
        legal = info and info['cost_full_h8'] and (np.isfinite(info['cost_mc']) or info['cost_td_valid'])
        if not legal:
            continue
        legal_count += 1
        key = row.episode_id, row.step_in_episode
        observed_keys.add(key)
        queue_index, queue_info = queue_rows[key]
        if key in rejected:
            continue
        info = copy.deepcopy(info)
        info['human_intervention'] = queue_info['human_intervention']
        if bool(key in inverse) != info['human_intervention']:
            raise ValueError('Teacher labels must cover every affected RTC plan')
        obs = dict(row.obs,rtc_prefix=current_rtc[queue_index])
        following = dict(row.next_obs,rtc_prefix=next_rtc[queue_index])
        info['rtc_reconstruction'] = dict(kind=RTC_FORMAT,**queue_info)
        if key in inverse:
            result = inverse[key]
            if result['source_sha256'] != source_rows[key]['sha256']:
                raise ValueError('Inverse label and factual source disagree')
            if not result['accepted']:
                continue
            if (not result['source_fit']['accepted'] or not result['target_fit']['accepted']
                    or result['noise_projected']):
                raise ValueError('Accepted teacher noise requires an unprojected verified forward fit')
            if sha256(result['file']) != result['sha256']:
                raise ValueError('Teacher noise file changed')
            with np.load(result['file'], allow_pickle=False) as data:
                action = data['noise'].copy()/state['config']['noise_bound']
            if action.shape != row.action.shape or not np.isfinite(action).all():
                raise ValueError('Finite full-horizon teacher noise required')
            info['noise_inversion'] = {key: result[key] for key in
                ['accepted','source_fit','target_fit','noise_delta_rms','noise_delta_max','noise_projected']}
            corrected = row.replace(action=action, info=info,obs=obs,next_obs=following)
            replay.append(corrected); demo.append(corrected)
        else:
            replay.append(row.replace(info=info,obs=obs,next_obs=following))
    if (legal_count != sources['legal_h8'] or queue_rows.keys() != observed_keys
            or not (source_rows.keys() | rejected) <= observed_keys):
        raise ValueError('Prepared HIL coverage does not match factual replay')
    if not demo:
        raise ValueError('No verified HIL noise labels; cannot train a 1:1 demo mixture')
    derived = dict(state, replay=replay, demo_replay=demo)
    derived.pop('autonomous_success_replay', None)
    derived['metadata'] = copy.deepcopy(state['metadata'])
    proof = dict(manifest=str(path), sha256=specification['sha256'], source_legal_h8=legal_count,
                 online_h8=len(replay), demo_h8=len(demo), rejected_hil_h8=legal_count-len(replay),
                 observed_cost_targets_changed=False, teacher_noise_projected=False,
                 sampling='32 online + 32 demo; transition-uniform within pools')
    derived['metadata']['hil_relabeling'] = proof
    return derived, proof
