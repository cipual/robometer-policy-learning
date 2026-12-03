"""Register recorded online episodes for independent milestone scoring and replay.

Reuse recorded actions/videos and copy metadata, preserving original learner labels.
Input: ordinary --config with explicit source identities and episode indices.
Output: independently scored evaluation metadata, provenance manifest and summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def import_recordings(config_path: Path) -> dict:
    config = json.loads(config_path.read_text())
    if config['review_only'] is not True:
        raise ValueError('Recorded evaluation import requires review_only=true')
    source = Path(config['source_dataset']).resolve()
    destination = Path(config['dataset_dir'])
    if destination.resolve() == source:
        raise ValueError('Scoring metadata must be independent of online training labels')
    for filename, expected in config['source_metadata_sha256'].items():
        if sha256(source/'meta'/filename) != expected:
            raise ValueError(f'Source metadata changed: {filename}')
    config_sha = sha256(config_path)
    manifest_path = destination/'review_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['config_sha256'] != config_sha:
            raise ValueError('Existing review belongs to another config; retain its scores')
        for name, record in manifest['artifacts'].items():
            if sha256(source/name) != record['sha256']:
                raise ValueError(f'Source artifact changed: {name}')
        return manifest  # Never reset existing operator ratings.
    if destination.exists():
        raise ValueError('Destination already exists without a completed import manifest')
    info = json.loads((source/'meta/info.json').read_text())
    rows = [json.loads(line) for line in (source/'meta/episodes.jsonl').read_text().splitlines() if line.strip()]
    indices = config['episode_indices']
    if len(set(indices)) != len(indices) or [r['episode_index'] for r in rows] != indices:
        raise ValueError('Import must name the exact complete recorded dataset, in order')
    tasks = {t['prompt_en']: t for t in config['eval_cfg']['tasks']}
    camera_keys = [k for k, feature in info['features'].items() if feature['dtype'] == 'video']
    artifacts = {}
    for trial, row in enumerate(rows, 1):
        index = row['episode_index']
        chunk = index // info['chunks_size']
        data = info['data_path'].format(episode_chunk=chunk, episode_index=index)
        if pq.read_metadata(source/data).num_rows != row['length']:
            raise ValueError(f'Parquet length mismatch: {index}')
        names = [data, row['raw_source_streams_path']]
        for key in camera_keys:
            name = info['video_path'].format(episode_chunk=chunk, episode_index=index, video_key=key)
            probe = json.loads(subprocess.check_output([
                'ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_entries', 'stream=width,height,nb_frames', '-of', 'json', str(source/name)]))
            stream = probe['streams'][0]
            if int(stream['nb_frames']) != row['length']:
                raise ValueError(f'Video length mismatch: {name}')
            names.append(name)
        for name in names:
            artifacts[name] = dict(bytes=(source/name).stat().st_size, sha256=sha256(source/name))
        prompt, = row['tasks']
        milestones = tasks[prompt]['milestones']
        original = {k: row.pop(k) for k in ('score','max_score','learner_score','task_outcome','scored_at') if k in row}
        row.update(clip_id=f"recorded-{config['model_name']}-{index:06d}", prompt=prompt,
                   trial=trial, score=None, max_score=len(milestones), milestones={},
                   duration_ms=round(row.get('duration_seconds',0)*1000),
                   source_online_labels=original, evaluation_kind='recorded_online_review',
                   source_dataset=str(source), fixed_policy_evaluation=False)
    destination.mkdir(parents=True)
    shutil.copytree(source/'meta', destination/'meta')
    for name in ('data','videos','raw_streams'):
        (destination/name).symlink_to(source/name, target_is_directory=True)
    (destination/'meta/episodes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    info['splits'] = {'review': f'0:{len(rows)}'}
    info['evaluation_kind'] = 'recorded_online_review'
    info['fixed_policy_evaluation'] = False
    (destination/'meta/info.json').write_text(json.dumps(info,indent=2)+'\n')
    manifest = dict(format='recorded_online_review_v1', config_sha256=config_sha,
                    source_dataset=str(source), source_metadata_sha256=config['source_metadata_sha256'],
                    episode_indices=indices, total_frames=sum(r['length'] for r in rows),
                    total_videos=len(camera_keys)*len(rows), artifacts=artifacts,
                    policy_versions=[r.get('policy_version') for r in rows],
                    evaluation_kind='recorded_online_review', fixed_policy_evaluation=False)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    summary = Path(config['summary_file'])
    summary.parent.mkdir(parents=True,exist_ok=True)
    summary.write_text(json.dumps(dict(total_trials=len(rows),scored_trials=0,total_score=0,
        scored_maximum=0,full_successes=0,review_complete=False,
        evaluation_kind='recorded_online_review',fixed_policy_evaluation=False),indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    result = import_recordings(parser.parse_args().config)
    print(json.dumps({k:v for k,v in result.items() if k != 'artifacts'},ensure_ascii=False,indent=2))
