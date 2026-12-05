"""Collect factual corrected H8 targets and recorded camera sources for noise inversion.

Read only admitted episodes from an immutable replay checkpoint. Preserve source
clocks, RTC prefixes and executed commands; camera reconstruction is explicitly
marked as lossy and its time error is checked.
Input: --config with the checkpoint and explicit recording/replay roots.
Output: HIL target NPZ files and a manifest; no learning or robot connection.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from process.runtime_checks import load_settings, sha256

RTC_FORMAT = 'dsrl_factual_teacher_rtc_queue_v1'
ARMS = [0,1,2,3,4,5,7,8,9,10,11,12]


def queue_view(row, factual, chunk, read_fact, published, norm):
    """Reconstruct a teacher plan on the original delayed decision clock.

    The first d commands are the current committed prefix; the next eight are
    the new noise's execution block. At s+8 its last d commands form the next
    prefix. Only contiguous same-clock executed commands replace recorded plans.
    """
    ids = np.asarray(factual.frame_indices, np.int64)-1
    start, delay = int(ids[0]), len(chunk['prefix'])
    if not np.array_equal(ids, np.arange(start,start+8)) or int(chunk['source_step']) != start:
        raise ValueError('Decision facts and noise source clock disagree')
    if not np.array_equal(chunk['noise'], row.action):
        raise ValueError('Recorded chunk is not the replay action')
    if any(not np.array_equal(chunk['feature_'+k], row.obs[k]) for k in row.obs):
        raise ValueError('Recorded source features disagree with replay')
    facts = []
    for step in range(start, min(published,start+delay+8)):
        fact = read_fact(step)
        if facts and str(fact['clock_id']) != str(facts[0]['clock_id']):
            break
        facts.append(fact)
    if len(facts) < 8:
        raise ValueError('A full H8 may not cross a factual source gap')
    executed = np.stack([f['executed_action'] for f in facts]).astype(np.float32)
    autonomous = np.stack([f['autonomous_action'] for f in facts])
    raw = np.stack([f['human_delta_raw'] for f in facts])
    if not np.allclose(executed[:,ARMS],(autonomous+raw)[:,ARMS],atol=1e-6,rtol=0):
        raise ValueError('Executed arm commands disagree with factual corrections')
    # Grippers retain their frozen-VLA branch/queue representation. Teacher
    # reconstruction, inversion and noise control concern the twelve arm axes.
    current = chunk['prefix'].copy()
    current[:,ARMS] = executed[:delay,ARMS]
    target = chunk['dsrl_actions'].copy()
    observed = len(facts)-delay
    target[:observed] = executed[delay:]
    observed_mask = np.arange(8) < observed
    q01, q99 = (np.asarray(norm[k],np.float32)[:14] for k in ['q01','q99'])
    def normalized(actions):
        return (actions-q01)/(q99-q01+1e-6)*2-1
    current_feature = row.obs['rtc_prefix'].copy()
    if delay:
        current_feature[:70].reshape(5,14)[:,ARMS] = normalized(current)[:,ARMS]
    next_feature = row.next_obs['rtc_prefix'].copy()
    next_count = max(0,min(5,len(facts)-8)) if next_feature[-1] == 1 else 0
    if next_count:
        target_prefix = next_feature[:70].reshape(5,14)
        target_prefix[:next_count,ARMS] = normalized(executed[8:8+next_count])[:,ARMS]
    human = any(bool(f['human_active']) or np.any(f['human_delta_raw']) for f in facts)
    return dict(prefix=current,original_prefix=chunk['prefix'].copy(),executed_actions=target,
                executed_mask=observed_mask,current_rtc=current_feature,next_rtc=next_feature,
                human_intervention=bool(human),observed_body_steps=observed,
                reconstructed_next_prefix_steps=next_count)


def prepare(cfg):
    import cv2
    import pyarrow.parquet as pq
    import torch
    from tqdm import tqdm

    torch.set_num_threads(cfg['cpu_threads'])
    cv2.setNumThreads(cfg['cpu_threads'])
    state = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
    if cfg['rtc_reconstruction'] != RTC_FORMAT:
        raise ValueError('Explicit factual teacher RTC queue reconstruction required')
    norm = json.loads(Path(cfg['norm_stats']).read_text())['norm_stats']['actions']
    output = Path(cfg['output'])
    if (output/'manifest.json').exists():
        raise ValueError('Prepared HIL manifest already exists')
    output.mkdir(parents=True, exist_ok=True)
    sources = {}
    for source in cfg['sources']:
        for path in Path(source['replay_root']).glob('*/episode.json'):
            metadata = json.loads(path.read_text())
            if metadata['episode_id'] in sources:
                raise ValueError('Duplicate source episode identity')
            sources[metadata['episode_id']] = (path.parent, metadata, Path(source['recording_root']))
    groups = {}
    for row in state['replay']:
        if row.info and row.info['cost_full_h8'] and (np.isfinite(row.info['cost_mc']) or row.info['cost_td_valid']):
            groups.setdefault(row.episode_id, []).append(row)
    cases, rejected, total, queues, current_features, next_features = [], [], 0, [], [], []
    cameras = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
    for episode, rows in tqdm(groups.items(), desc='Factual HIL sources', mininterval=10):
        root, metadata, raw = sources[episode]
        if not metadata['learned'] or metadata['error']:
            raise ValueError('Only admitted source episodes can seed HIL replay')
        original = torch.load(root/'transitions.pt', map_location='cpu', weights_only=False)
        chunks = {}
        for path in root.glob('chunk-*.npz'):
            with np.load(path, allow_pickle=False) as data:
                chunks[int(data['source_step'])] = path
        parquet = raw/f'data/chunk-000/episode_{metadata["recording_episode_index"]:06d}.parquet'
        table = None
        captures = {}
        facts_cache = {}
        def read_fact(step):
            if step not in facts_cache:
                with np.load(root/f'cost-command-{step:06d}.npz',allow_pickle=False) as fact:
                    facts_cache[step] = {k:fact[k].copy() for k in fact.files}
            return facts_cache[step]
        try:
            for row in rows:
                total += 1
                factual = original[row.step_in_episode]
                ids = np.asarray(factual.frame_indices, np.int64)-1
                chunk_path = chunks[int(ids[0])]
                with np.load(chunk_path, allow_pickle=False) as data:
                    chunk = {k: data[k].copy() for k in data.files}
                view = queue_view(row,factual,chunk,read_fact,metadata['published_steps'],norm)
                queue_index = len(queues)
                queues.append(dict(episode_id=episode,step_in_episode=row.step_in_episode,
                    human_intervention=view['human_intervention'],
                    observed_body_steps=view['observed_body_steps'],
                    reconstructed_next_prefix_steps=view['reconstructed_next_prefix_steps']))
                current_features.append(view['current_rtc']);next_features.append(view['next_rtc'])
                if not view['human_intervention']:
                    continue
                case_id = f'{episode}-{row.step_in_episode:06d}'
                if table is None:
                    table = pq.read_table(parquet).to_pydict()
                images, time_errors = {}, {}
                for camera in cameras:
                    times = np.asarray(table[f'observation.image_source_time.{camera}'])
                    delta = times-float(chunk['source_time'])
                    delta[~np.isfinite(delta)] = np.inf
                    index = int(np.argmin(np.abs(delta)))
                    time_errors[camera] = float(delta[index])
                    if abs(delta[index]) > cfg['max_image_time_error_s']:
                        break
                    if camera not in captures:
                        video = raw/f'videos/chunk-000/observation.images.{camera}/episode_{metadata["recording_episode_index"]:06d}.mp4'
                        captures[camera] = cv2.VideoCapture(str(video))
                    cap = captures[camera]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f'Cannot decode recorded source {case_id}/{camera}')
                    images[camera] = frame
                if len(images) != len(cameras):
                    rejected.append(dict(case_id=case_id, episode_id=episode,
                                         step_in_episode=row.step_in_episode,
                                         reason='camera_time_error', image_time_errors=time_errors))
                    continue
                path = output/f'{case_id}.npz'
                np.savez_compressed(path, state=chunk['feature_state'], prefix=view['prefix'],
                    original_prefix=view['original_prefix'],executed_mask=view['executed_mask'],
                    reference=chunk['baseline_noise'],
                    recorded_selected=chunk['noise']*state['config']['noise_bound'],
                    recorded_actions=chunk['dsrl_actions'], executed_actions=view['executed_actions'],
                    **images)
                cases.append(dict(case_id=case_id, episode_id=episode, step_in_episode=row.step_in_episode,
                                  queue_index=queue_index,
                                  file=str(path), sha256=sha256(path), chunk=str(chunk_path),
                                  chunk_sha256=sha256(chunk_path), image_time_errors=time_errors))
        finally:
            for cap in captures.values():
                cap.release()
    queue_file = output/'rtc_queues.npz'
    np.savez_compressed(queue_file,current=np.stack(current_features),following=np.stack(next_features))
    report = dict(format='dsrl_factual_hil_sources_v1', checkpoint=cfg['checkpoint'],
                  checkpoint_sha256=sha256(cfg['checkpoint']), episodes=len(groups), legal_h8=total,
                  cases=cases, rejected=rejected,
                  rtc_reconstruction=RTC_FORMAT,queues=queues,queue_file=str(queue_file),queue_sha256=sha256(queue_file),
                  reconstruction='offline reconstructed factual teacher queues; nearest timestamp lossy video; original state/DINO/VLM features retained',
                  source_scope='training_data_not_holdout', robot_actions_published=0)
    temporary = output/'manifest.tmp'
    temporary.write_text(json.dumps(report, indent=2)+'\n'); temporary.replace(output/'manifest.json')
    print(json.dumps(dict(episodes=len(groups), legal_h8=total, hil_cases=len(cases), rejected=len(rejected))), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    prepare(load_settings(args.config))


if __name__ == '__main__':
    main()
