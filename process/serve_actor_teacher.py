"""Serve feasible actor-only expert-noise targets using a persistent frozen VLA.

Reuse the offline bounded solver under recorded prefixes, including serving-batch1
source/admission checks. Targets guide only the noise actor; this service never
relabels a factual C action, cost, observation or successor.
Input: --config with the exact frozen decoder, deployed noise bounds and solve budget.
Output: loopback post-episode target RPC, atomic labels and provenance manifests.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

from process.runtime_checks import load_settings, sha256
from process.invert_hil_noise import identity, write_json
from process.prepare_actor_teachers import solve


class ActorTeacherHandler:
    def __init__(self, cfg, backend):
        self.cfg = cfg
        self.backend = backend
        self.lock = threading.Lock()

    def handle(self, request):
        if request.get('hil_operation') != 'invert_episode':
            raise ValueError('Expected an explicit post-episode target request')
        cases = request['cases']
        if len({c['case_id'] for c in cases}) != len(cases):
            raise ValueError('Duplicate actor-teacher window')
        output = Path(request['output'])
        run_cfg = dict(self.cfg, output=str(output), physical_gpus=[self.cfg['physical_gpu']])
        prepared = []
        for c in cases:
            if sha256(c['file']) != c['sha256'] or sha256(c['features']) != c['features_sha256']:
                raise ValueError('Actor-teacher factual source or features changed')
            with np.load(c['file'], allow_pickle=False) as x:
                delay = len(x['original_prefix'])
                with np.load(c['features'], allow_pickle=False) as f:
                    np.testing.assert_array_equal(f['state'], x['state'])
                    if f['human_mask'].shape != x['executed_mask'].shape:
                        raise ValueError('Actor-teacher human mask and factual H8 differ')
            prepared.append(dict(case_id=c['case_id'], episode_id=c['episode_id'],
                step_in_episode=c['step_in_episode'], source=c['file'], source_sha256=c['sha256'],
                features=c['features'], features_sha256=c['features_sha256'], prefix_length=delay))
        manifest = dict(config_sha256=identity(run_cfg), cases=prepared, actor_only=True,
                        robot_commands=0, network_updates=0)
        started = time.monotonic()
        with self.lock:
            path = output/'prepared/manifest.json'
            if path.exists() and json.loads(path.read_text()) != manifest:
                raise ValueError('Existing target request differs; retain its cached results')
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, manifest)
            solve(run_cfg, 0, backend=self.backend)
            results = [json.loads((output/'labels'/f'{c["case_id"]}.json').read_text()) for c in prepared]
            for c, result in zip(prepared, results, strict=True):
                if (result['source_sha256'] != c['source_sha256']
                        or result['features_sha256'] != c['features_sha256']
                        or result['config_sha256'] != identity(run_cfg)
                        or sha256(result['file']) != result['sha256']
                        or not result['actor_only'] or result['C_target_eligible']):
                    raise ValueError('Actor-teacher result identity or role changed')
            summary = dict(format='dsrl_bounded_actor_teacher_labels_v1', cases=results,
                accepted=sum(bool(r['accepted']) for r in results), total=len(results),
                physical_gpu=self.cfg['physical_gpu'], elapsed_seconds=time.monotonic()-started,
                actor_only=True, C_target_eligible=False, network_optimizer_updates=0,
                robot_actions_published=0)
            write_json(output/'manifest.json', summary)
        print(json.dumps(dict(event='episode_actor_targets', output=str(output),
                              **{k: summary[k] for k in ['accepted', 'total', 'elapsed_seconds']})), flush=True)
        return dict(ok=True, results=results, accepted=summary['accepted'],
                    rejected=summary['total']-summary['accepted'], manifest=str(output/'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = load_settings(args.config)
    if cfg['format'] != 'dsrl_actor_teacher_service_v1':
        raise ValueError('Expected dsrl_actor_teacher_service_v1')
    if Path(sys.executable).resolve() != Path(cfg['runtime_python']).resolve():
        os.execv(cfg['runtime_python'], [cfg['runtime_python'], '-m', 'process.serve_actor_teacher',
                                       '--config', str(args.config.resolve())])
    os.environ.update(CUDA_VISIBLE_DEVICES=str(cfg['physical_gpu']),
                      EXPO_COMPILE_MODE='', EXPO_COMPILE_PREFIX='0')
    os.sched_setaffinity(0, set(cfg['cpu_cpus']))
    sys.path[:0] = [str(Path(cfg['dense_root'])/'src'), str(Path(cfg['dense_root'])/'client/src')]
    import torch
    from denserl.training.torch_backend import TorchBackend
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve
    import traceback
    torch.set_num_threads(cfg['torch_num_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    backend = TorchBackend(cfg['vla_checkpoint'], assets_dir=cfg['assets_dir'], device='cuda:0',
                           delay=5, seed=cfg['seed'], denoise_steps=cfg['denoise_steps'])
    backend.actor.model.requires_grad_(False)
    handler = ActorTeacherHandler(cfg, backend)
    metadata = dict(server_name='robometer-dsrl-actor-teacher', format=cfg['format'],
                    vla_checkpoint=cfg['vla_checkpoint'], physical_gpu=cfg['physical_gpu'],
                    actor_only=True, C_target_eligible=False, config_path=str(args.config.resolve()))

    def connection_handler(connection):
        packer = msgpack_numpy.Packer()
        connection.send(packer.pack(metadata))
        for raw in connection:
            try:
                response = handler.handle(msgpack_numpy.unpackb(raw))
            except Exception as error:
                traceback.print_exc()
                response = dict(ok=False, error=str(error))
            connection.send(packer.pack(response))

    print(json.dumps(dict(event='actor_teacher_ready', **metadata)), flush=True)
    with serve(connection_handler, '127.0.0.1', int(cfg['port']), compression=None, max_size=None) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
