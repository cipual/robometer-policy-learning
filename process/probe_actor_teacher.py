"""Check the actor-only teacher service on bound factual HIL sources without motion.

Call the production post-episode RPC and verify target provenance, acceptance and
deployed noise constraints while leaving all source arrays unchanged.
Input: --config binding service identity, exact source windows and expected noise bounds.
Output: a numerical RPC/admission report; no C/actor updates or robot commands.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from process.runtime_checks import load_settings, sha256
from process.invert_hil_noise import write_json
from process.noise_selection import load_noise_selection, edit_window
from process.serve_hil_inverter import HILInverterClient


def probe(cfg):
    manifest = json.loads(Path(cfg['source_manifest']).read_text())
    selected = manifest['cases'][:cfg['max_windows']]
    if not selected:
        raise ValueError('Actor-teacher service probe requires actual source windows')
    cases = [dict(case_id=c['case_id'], episode_id=c['episode_id'],
                  step_in_episode=c['step_in_episode'], file=c['source'], sha256=c['source_sha256'],
                  features=c['features'], features_sha256=c['features_sha256']) for c in selected]
    for c in cases:
        assert sha256(c['file']) == c['sha256'] and sha256(c['features']) == c['features_sha256']
    selection = load_noise_selection(cfg['noise_selection_config'])
    start, end = edit_window(selection)
    client = HILInverterClient(cfg['host'], cfg['port'])
    try:
        m = client.metadata
        if (m['format'] != 'dsrl_actor_teacher_service_v1' or not m['actor_only']
                or m['C_target_eligible']
                or Path(m['vla_checkpoint']).resolve() != Path(cfg['vla_checkpoint']).resolve()):
            raise ValueError('Teacher service decoder identity or supervision role differs')
        results = client.invert_episode(cases, Path(cfg['output'])/'rpc')
    finally:
        client.close()
    if len(results) != len(cases):
        raise ValueError('Teacher RPC did not return every requested source window')
    for c, result in zip(cases, results, strict=True):
        if (c['case_id'] != result['case_id'] or c['sha256'] != result['source_sha256']
                or c['features_sha256'] != result['features_sha256']
                or not result['actor_only'] or result['C_target_eligible']
                or sha256(result['file']) != result['sha256']):
            raise ValueError('Teacher RPC target provenance changed')
        with np.load(result['file']) as x:
            z, reference = x['noise'], x['reference']
            np.testing.assert_array_equal(z[:start], reference[:start])
            np.testing.assert_array_equal(z[end:], reference[end:])
            delta = z[start:end]-reference[start:end]
            assert np.sqrt(np.mean(delta**2)) <= selection['max_delta_rms']+1e-5
            assert abs(delta).max() <= selection['max_delta_abs']+1e-5
        assert sha256(c['file']) == c['sha256'] and sha256(c['features']) == c['features_sha256']
    report = dict(windows=len(results), accepted=sum(r['accepted'] for r in results),
                  source_arrays_unchanged=True, actor_only=True, C_target_eligible=False,
                  solver_network_optimizer_updates=0, probe_robot_commands=0,
                  results=results)
    write_json(Path(cfg['output'])/'report.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'results'}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    probe(load_settings(args.config))


if __name__ == '__main__':
    main()
