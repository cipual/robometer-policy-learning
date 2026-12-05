"""Merge admitted factual Cost-event replay for independent offline adaptation.

Preserve complete teacher noises, costs, queue observations and source identity;
deduplicate original transitions without creating new online update credit.
Input: --config with immutable source checkpoints and original online settings.
Output: a data-only replay artifact and provenance/coverage report, without weights.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from process.runtime_checks import load_settings, sha256


def prepare(cfg):
    import torch
    from process.dsrl_learner import atomic_save
    from process.replay_cost_event import config_identity
    from process.update_budget import UpdateBudget

    output = Path(cfg['output'])
    if (output / 'dataset.pt').exists():
        raise ValueError('Replay dataset already exists; retain it and use its manifest')
    rows, demos, sources, contracts = {}, {}, [], []
    first = None
    for spec in cfg['sources']:
        state = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False)
        original = json.loads(Path(spec['online_config']).read_text())
        if state['metadata']['config_sha256'] != config_identity(original):
            raise ValueError('Source checkpoint and original configuration disagree')
        # Optimization/architecture choices are not factual cost definitions.
        contract = {k: original['learner']['cost_event'][k] for k in
                    ['format', 'quiet_steps', 'mc_weight']}
        contract['cost_reference'] = original['cost_reference']
        contracts.append(contract)
        if contract != contracts[0]:
            raise ValueError('Source factual cost contracts differ')
        if first is None:
            first = state
        elif state['config']['features'] != first['config']['features']:
            raise ValueError('Replay observation representations differ')
        accepted, human = 0, 0
        source_human_keys = set()
        for row in state['replay']:
            info = row.info
            if not (info and info['cost_full_h8'] and
                    (np.isfinite(info['cost_mc']) or info['cost_td_valid'])):
                continue
            if info.get('hil_excluded'):
                raise ValueError('Excluded human transition was present in admitted replay')
            key = row.episode_id, row.step_in_episode
            if key in rows:
                raise ValueError(f'Duplicate factual transition across sources: {key}')
            if row.action.shape != (50, 32) or not np.isfinite(row.action).all():
                raise ValueError('Expected complete finite H50 teacher/behavior noise')
            if np.shape(info['noise_reference']) != (50, 32):
                raise ValueError('Reference noise must be factual and complete')
            if info.get('human_intervention'):
                inverse = info['noise_inversion']
                if (not inverse['accepted'] or not inverse['source_fit']['accepted']
                        or not inverse['target_fit']['accepted'] or inverse['noise_projected']):
                    raise ValueError('Every human row requires verified, unprojected noise')
                # Deliberately do not project or mask this validated action.
                demos[key] = row
                source_human_keys.add(key)
                human += 1
            rows[key] = row
            accepted += 1
        original_demos = {(r.episode_id, r.step_in_episode) for r in state['demo_replay']}
        if original_demos != source_human_keys:
            raise ValueError('Source demo membership differs from verified human replay')
        sources.append(dict(**spec, checkpoint_sha256=sha256(spec['checkpoint']),
                            admitted_h8=accepted, teacher_h8=human,
                            source_critic_updates=state['updates'],
                            source_actor_updates=state['cost_actor_updates']))
    teacher_rows = demos
    recovered_references = []
    if cfg['rl_action'] == 'recorded_behavior':
        # Intervention effort was measured against the proposed behavior, not
        # against the inverted expert action. Keep that factual action/cost pair.
        roots = {}
        for directory in cfg['recording_replay_roots']:
            for path in Path(directory).glob('*/transitions.pt'):
                if path.parent.name in roots:
                    raise ValueError('Ambiguous original episode directory')
                roots[path.parent.name] = path
        legacy = json.loads(Path(cfg['legacy_queue_manifest']).read_text())
        human_flags = {(q['episode_id'], q['step_in_episode']): q['human_intervention']
                       for q in legacy['queues']}
        recorded, recorded_demo = {}, {}
        for episode in sorted({k[0] for k in rows}):
            path = roots[episode]
            factual = torch.load(path, map_location='cpu', weights_only=False)
            hil_file = path.with_name('transitions-hil.pt')
            hil = torch.load(hil_file, map_location='cpu', weights_only=False) if hil_file.exists() else None
            chunk_references = None
            for index, transition in enumerate(factual):
                info = transition.cost_info
                if not (info and info['cost_full_h8'] and
                        (np.isfinite(info['cost_mc']) or info['cost_td_valid'])):
                    continue
                key = episode, index
                human = (human_flags[key] if key in human_flags
                         else hil[index].cost_info['human_intervention'])
                info = copy.deepcopy(info)
                if 'noise_reference' not in info:
                    if transition.reference_noise is not None:
                        info['noise_reference'] = transition.reference_noise.copy()
                    else:
                        if chunk_references is None:
                            chunk_references = {}
                            for chunk_path in path.parent.glob('chunk-*.npz'):
                                if chunk_path.name.startswith('chunk-obs-'):
                                    continue
                                with np.load(chunk_path, allow_pickle=False) as chunk:
                                    chunk_references.setdefault(int(chunk['source_step']), []).append(
                                        (chunk['noise'].copy(), chunk['baseline_noise'].copy(), chunk_path))
                        start = int(transition.frame_indices[0]) - 1
                        matches = [(ref, file) for noise, ref, file in chunk_references[start]
                                   if np.array_equal(noise, transition.noise)]
                        if not matches or any(not np.array_equal(ref, matches[0][0]) for ref, _ in matches):
                            raise ValueError('Original behavior does not identify a unique recorded Gaussian reference')
                        info['noise_reference'] = matches[0][0]
                        recovered_references.append(dict(episode_id=episode, step_in_episode=index,
                                                         file=str(matches[0][1]), sha256=sha256(matches[0][1])))
                info.update(human_intervention=bool(human), hil_excluded=False,
                            rl_action_kind='recorded_behavior_with_human_assistance')
                if key in teacher_rows:
                    teacher = teacher_rows[key]
                    info['expert_noise'] = teacher.action.copy()
                    info['expert_observation'] = teacher.obs
                    info['noise_inversion'] = teacher.info['noise_inversion']
                # Raw transitions can legitimately lack an inverse: they are
                # factual behavior samples, not claimed expert-noise labels.
                from robometer_policy_learning.buffers.base_replay_buffer import Transition
                row = Transition(transition.observation, transition.noise, 0.,
                                 transition.next_observation, transition.done, transition.truncated,
                                 episode_id=episode, step_in_episode=index, info=info)
                recorded[key] = row
                if human:
                    recorded_demo[key] = row
            sources.append(dict(factual_episode=str(path), sha256=sha256(path)))
        rows, demos = recorded, recorded_demo
    elif cfg['rl_action'] != 'inverted_teacher':
        raise ValueError('Expected explicit recorded_behavior or inverted_teacher action semantics')
    if not demos:
        raise ValueError('No usable human teachers in the fixed data')
    for row in rows.values():
        reference = row.info.get('noise_reference')
        if np.shape(reference) != (50, 32) or not np.isfinite(reference).all():
            raise ValueError('Every imported transition requires its actual finite Gaussian reference')
    metadata = copy.deepcopy(first['metadata'])
    metadata.update(update_budget=UpdateBudget(cfg['updates_per_transition']).state_dict(),
                    replay_critic_updates=0, learned_episode_ids=sorted({k[0] for k in rows}),
                    fixed_data_sources=sources, wandb_run_id=None)
    metadata.pop('replay_adaptation', None)
    dataset = dict(format='dsrl_recorded_replay_dataset_v1', config=first['config'],
                   replay=list(rows.values()), demo_replay=list(demos.values()),
                   updates=0, cost_actor_updates=0, metadata=metadata,
                   episodes=len({k[0] for k in rows}), environment_steps=0)
    output.mkdir(parents=True, exist_ok=True)
    atomic_save(dataset, output / 'dataset.pt')
    report = dict(sources=sources, online_h8=len(rows), demo_h8=len(demos),
                  original_episodes=dataset['episodes'],
                  cost_contract=contracts[0], full_teacher_noise_preserved=True,
                  rl_action_kind=cfg['rl_action'], verified_expert_h8=len(teacher_rows),
                  recovered_references=recovered_references,
                  data_checkpoint=str(output / 'dataset.pt'),
                  dataset_sha256=sha256(output / 'dataset.pt'),
                  network_updates=0, robot_commands=0, online_credit_earned=0,
                  training_data_not_holdout=True)
    (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('sources', 'recovered_references')}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    prepare(load_settings(parser.parse_args().config))


if __name__ == '__main__':
    main()
