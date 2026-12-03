"""Recorded evaluation labels remain independent of online training facts."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from process.import_recorded_eval import import_recordings, sha256


def test_import_preserves_online_labels_and_existing_review_scores(tmp_path, monkeypatch):
    source = tmp_path/'source'
    (source/'meta').mkdir(parents=True)
    (source/'data').mkdir()
    (source/'videos').mkdir()
    (source/'raw_streams').mkdir()
    row = dict(episode_index=0,length=2,tasks=['task'],score=1,max_score=1,
               learner_score=1,task_outcome='success',policy_version=12,
               raw_source_streams_path='raw_streams/episode.npz')
    (source/'meta/episodes.jsonl').write_text(json.dumps(row)+'\n')
    info = dict(chunks_size=1000,data_path='data/episode.parquet',
                video_path='videos/{video_key}.mp4',features={'cam':dict(dtype='video')})
    (source/'meta/info.json').write_text(json.dumps(info))
    pq.write_table(pa.table({'index':[0,1]}),source/'data/episode.parquet')
    (source/'videos/cam.mp4').write_bytes(b'video')
    (source/'raw_streams/episode.npz').write_bytes(b'raw')
    monkeypatch.setattr('process.import_recorded_eval.subprocess.check_output',
                        lambda *_: b'{"streams":[{"nb_frames":"2","width":640,"height":360}]}')
    destination = tmp_path/'review'
    config = dict(review_only=True,source_dataset=str(source),dataset_dir=str(destination),
        summary_file=str(tmp_path/'summary.json'),model_name='recorded',episode_indices=[0],
        source_metadata_sha256={p.name:sha256(p) for p in (source/'meta').iterdir()},
        eval_cfg=dict(tasks=[dict(prompt_en='task',milestones=[['one','One']])]))
    path = tmp_path/'config.json';path.write_text(json.dumps(config))
    before = (source/'meta/episodes.jsonl').read_bytes()
    manifest = import_recordings(path)
    metadata = destination/'meta/episodes.jsonl'
    imported = json.loads(metadata.read_text())
    assert imported['score'] is None and imported['source_online_labels']['score'] == 1
    assert (destination/'videos').is_symlink() and not metadata.is_symlink()
    assert manifest['policy_versions'] == [12] and manifest['total_videos'] == 1
    imported['score'] = 1;metadata.write_text(json.dumps(imported)+'\n')
    assert import_recordings(path) == manifest
    assert json.loads(metadata.read_text())['score'] == 1
    assert (source/'meta/episodes.jsonl').read_bytes() == before
    (source/'videos/cam.mp4').write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):
        import_recordings(path)


def test_import_refuses_training_metadata_as_destination(tmp_path):
    config = tmp_path/'config.json'
    config.write_text(json.dumps(dict(review_only=True,source_dataset=str(tmp_path),dataset_dir=str(tmp_path))))
    with pytest.raises(ValueError,match='independent'):
        import_recordings(config)
