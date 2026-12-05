"""Serve batched HIL action-to-noise inversion on a dedicated GPU for online DSRL.

Loads FrozenBatchInverter once at startup and processes post-episode HIL windows
over loopback WebSocket with per-window atomic caching, avoiding contention with
real-time VLA serving and learner updates on the primary GPU.
Input: --config specifying frozen VLA checkpoint, assets, GPU, batch size and port.
Output: loopback inversion service writing atomic per-window labels and manifests.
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


class HILInverterClient:
    """Loopback client calling serve_hil_inverter without ping timeout on long batches."""

    def __init__(self, host, port):
        from openpi_client import msgpack_numpy
        import websockets.sync.client as ws_client

        self._uri = f'ws://{host}:{port}'
        self._packer = msgpack_numpy.Packer()
        self._unpackb = msgpack_numpy.unpackb
        self._lock = threading.Lock()
        self._ws = ws_client.connect(
            self._uri,
            compression=None,
            max_size=None,
            open_timeout=30,
            close_timeout=10,
        )
        self.metadata = self._unpackb(self._ws.recv())

    def invert_episode(self, cases, output_dir):
        if not cases:
            return []
        payload = dict(
            hil_operation='invert_episode',
            cases=cases,
            output=str(output_dir),
        )
        with self._lock:
            self._ws.send(self._packer.pack(payload))
            response = self._unpackb(self._ws.recv())
        if not response.get('ok'):
            raise RuntimeError(f"HIL inversion failed: {response.get('error')}")
        return response['results']

    def close(self):
        with self._lock:
            self._ws.close()


class HILInverterHandler:
    def __init__(self, cfg):
        from process.invert_hil_noise import FrozenBatchInverter

        self.base_cfg = dict(cfg)
        self.inverter = FrozenBatchInverter(cfg)
        self.lock = threading.Lock()

    def handle(self, request):
        from process.invert_hil_noise import identity, write_json

        if request.get('hil_operation') != 'invert_episode':
            raise ValueError(f"Unsupported HIL inverter operation: {request.get('hil_operation')}")
        cases = list(request['cases'])
        output = Path(request['output'])
        output.mkdir(parents=True, exist_ok=True)
        run_cfg = dict(self.base_cfg, output=str(output))
        run_identity = identity(run_cfg)
        started = time.monotonic()
        with self.lock:
            self.inverter.cfg = run_cfg
            cached, pending = {}, []
            for case in cases:
                label_json = output / (case['case_id'] + '.json')
                if label_json.exists():
                    prev = json.loads(label_json.read_text())
                    if (prev.get('config_sha256') == run_identity
                            and prev.get('source_sha256') == case['sha256']
                            and Path(prev['file']).exists()
                            and sha256(prev['file']) == prev['sha256']):
                        cached[case['case_id']] = prev
                        continue
                pending.append(case)
            groups = {}
            for case in pending:
                with np.load(case['file'], allow_pickle=False) as x:
                    delay = len(x['prefix'])
                groups.setdefault(delay, []).append(case)
            batch_size = int(run_cfg['batch_size'])
            for group in groups.values():
                for start in range(0, len(group), batch_size):
                    batch = group[start:start + batch_size]
                    for row in self.inverter.invert(batch):
                        cached[row['case_id']] = row
        ordered = [cached[case['case_id']] for case in cases]
        accepted = sum(bool(r['accepted']) for r in ordered)
        manifest = dict(
            format='dsrl_hil_noise_labels_v1',
            cases=ordered,
            accepted=accepted,
            rejected=len(ordered) - accepted,
            physical_gpu=run_cfg['physical_gpu'],
            elapsed_seconds=time.monotonic() - started,
            network_optimizer_updates=0,
            robot_actions_published=0,
        )
        manifest_path = output / 'manifest.json'
        write_json(manifest_path, manifest)
        print(json.dumps(dict(
            event='episode_inverted',
            output=str(output),
            cases=len(ordered),
            accepted=accepted,
            rejected=len(ordered) - accepted,
            elapsed_seconds=round(manifest['elapsed_seconds'], 2),
        )), flush=True)
        return dict(
            ok=True,
            results=ordered,
            accepted=accepted,
            rejected=len(ordered) - accepted,
            manifest=str(manifest_path),
            elapsed_seconds=manifest['elapsed_seconds'],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    cfg = load_settings(args.config)
    if cfg['format'] != 'dsrl_hil_inverter_service_v1':
        raise ValueError('Expected dsrl_hil_inverter_service_v1 configuration')
    if Path(sys.executable).resolve() != Path(cfg['runtime_python']).resolve():
        os.execv(cfg['runtime_python'], [
            cfg['runtime_python'], '-m', 'process.serve_hil_inverter',
            '--config', str(args.config.resolve()),
        ])
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg['physical_gpu'])
    sys.path[:0] = [str(Path(cfg['dense_root']) / 'src'), str(Path(cfg['dense_root']) / 'client/src')]

    import traceback
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve

    handler = HILInverterHandler(cfg)
    metadata = dict(
        server_name='robometer-dsrl-hil-inverter',
        format=cfg['format'],
        vla_checkpoint=cfg['checkpoint'],
        physical_gpu=cfg['physical_gpu'],
        batch_size=cfg['batch_size'],
        config_path=str(args.config.resolve()),
    )
    print(json.dumps(dict(event='hil_inverter_ready', **metadata)), flush=True)

    def connection_handler(connection):
        packer = msgpack_numpy.Packer()
        connection.send(packer.pack(metadata))
        for raw in connection:
            try:
                request = msgpack_numpy.unpackb(raw)
                response = handler.handle(request)
            except Exception as error:
                traceback.print_exc()
                response = dict(ok=False, error=str(error))
            connection.send(packer.pack(response))

    with serve(
        connection_handler,
        '127.0.0.1',
        int(cfg['port']),
        compression=None,
        max_size=None,
    ) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
