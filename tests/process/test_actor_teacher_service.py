"""Persistent teacher RPC reuses the offline solver without changing factual sources."""
import json

import numpy as np
import pytest

from process.runtime_checks import sha256
from process.invert_hil_noise import identity, write_json
from process.serve_actor_teacher import ActorTeacherHandler


def test_persistent_backend_and_recorded_sources_are_explicit(tmp_path, monkeypatch):
    source = tmp_path/'source.npz'
    features = tmp_path/'features.npz'
    np.savez(source, original_prefix=np.zeros((5, 14)), state=np.zeros(14),
             executed_mask=np.ones(8, bool), reference=np.zeros((50, 32)))
    np.savez(features, state=np.zeros(14), human_mask=np.ones(8, bool))
    case = dict(case_id='episode-000003', episode_id='episode', step_in_episode=3,
                file=str(source), sha256=sha256(source), features=str(features),
                features_sha256=sha256(features))
    before = source.read_bytes(), features.read_bytes()
    backend = object()
    calls = []

    def solve(cfg, rank, *, backend):
        calls.append(backend)
        assert rank == 0 and cfg['physical_gpus'] == [1]
        prepared = json.loads((tmp_path/'targets/prepared/manifest.json').read_text())['cases'][0]
        assert prepared['source'] == str(source) and prepared['prefix_length'] == 5
        result_file = tmp_path/'targets/labels/episode-000003.npz'
        result_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(result_file, noise=np.zeros((50, 32)))
        write_json(result_file.with_suffix('.json'), dict(**prepared, accepted=True,
                   file=str(result_file), sha256=sha256(result_file), actor_only=True,
                   C_target_eligible=False, config_sha256=identity(cfg)))

    monkeypatch.setattr('process.serve_actor_teacher.solve', solve)
    handler = ActorTeacherHandler(dict(physical_gpu=1), backend)
    request = dict(hil_operation='invert_episode', cases=[case], output=str(tmp_path/'targets'))
    response = handler.handle(request)
    assert response['ok'] and response['accepted'] == 1 and calls == [backend]
    assert (source.read_bytes(), features.read_bytes()) == before
    summary = json.loads((tmp_path/'targets/manifest.json').read_text())
    assert summary['actor_only'] and not summary['C_target_eligible']
    assert summary['network_optimizer_updates'] == summary['robot_actions_published'] == 0
    np.savez(features, state=np.ones(14), human_mask=np.ones(8, bool))
    with pytest.raises(ValueError, match='features changed'):
        handler.handle(request)
