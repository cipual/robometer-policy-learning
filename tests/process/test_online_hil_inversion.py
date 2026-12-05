"""Plan C post-episode async HIL inversion into demo_buffer, exclusion, and resume."""
import json
from pathlib import Path

import numpy as np
import torch

from process.online_dsrl import OnlineDSRL
from process.runtime_checks import sha256
from tests.process.test_cost_event import reference as cost_reference
from tests.process.test_online_dsrl import Frozen, observation


def _cost_reference(root):
    ref_dir = root / 'cost_ref'
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref = cost_reference(ref_dir)
    norm = ref_dir / 'norm_stats.json'
    norm.write_text(json.dumps({
        'norm_stats': {
            'actions': {
                'q01': [-1.0] * 14,
                'q99': [1.0] * 14,
            }
        }
    }) + '\n')
    return ref, norm


def _hil_settings(tmp_path):
    ref, norm = _cost_reference(tmp_path)
    noise_cfg = tmp_path / 'noise_delta.json'
    noise_cfg.write_text(json.dumps({
        'format': 'dsrl_reference_conditioned_noise_delta_v1',
        'max_delta_rms': 0.05,
        'max_delta_abs': 0.125,
    }) + '\n')
    learner = dict(
        features=dict(state=14, vlm_features=16, rtc_prefix=71),
        capacity=64,
        noise_bound=2.0,
        noise_dim=32,
        chunk_size=8,
        model_horizon=50,
        warmup_seed=42,
        success_threshold=None,
        actor=dict(d_model=32, nhead=4, num_encoder_layers=1, feature_hidden_dims=[32], transformer_dropout=0.0),
        critic=dict(d_model=32, nhead=4, num_encoder_layers=1, feature_hidden_dims=[32],
                    action_embedding_dim=32, pooling_strategy='first', transformer_dropout=0.0),
        sac=dict(
            gamma=1.0, compute_chunked_gamma=False, learning_starts=0, batch_size=2,
            target_entropy=0, ent_coef='auto', tau=0.005, target_update_interval=1,
            num_critics=4, n_critics_to_sample=2, critic_reduction='mean',
            num_critic_updates_per_actor_update=1, num_updates_per_train_step=1,
            pooled_critic_features=True, train_actor_with_kl_divergence=False,
            train_actor_with_entropy=True, train_critic_with_entropy=False,
            actor_optimizer_lr=5e-5, critic_optimizer_lr=1e-4, ent_coef_lr=1e-4,
        ),
        cost_event=dict(
            quiet_steps=8, mc_weight=0.5, actor_start_critic_steps=1, actor_every=2,
            format='dsrl_global_cost_event_offline_max_v1',
            sampling=dict(kind='online_hil_demo_1to1_v1', within_pool='transition_uniform'),
            algorithm='sac',
        ),
        noise_selection_config=str(noise_cfg),
    )
    return dict(
        output=str(tmp_path / 'out'),
        learner=learner,
        seed=42,
        torch_num_threads=1,
        execution=dict(actor_publish_updates=1, learner_update_hz=None),
        task='test',
        max_episode_seconds=60,
        action_control=dict(gripper_source='frozen_vla'),
        outcome_max_score=1,
        trajectories=None,
        max_episode_steps=40,
        max_source_gap_s=0.25,
        gripper_threshold=80.0,
        save_timeout_s=2,
        recording_manifest=str(tmp_path / 'out' / 'native.jsonl'),
        updates_per_transition=1,
        log_every=1,
        critic_steps=100,
        cost_reference=ref,
        visualization=dict(every_critic_steps=100, max_originals=1),
        hil_inversion=dict(host='127.0.0.1', port=18112, norm_stats=str(norm)),
    )


class FakeInverter:
    def __init__(self, reject_indices=()):
        self.calls = []
        self.reject_indices = set(reject_indices)

    def invert_episode(self, cases, output_dir):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.calls.append([c['case_id'] for c in cases])
        results = []
        for idx, case in enumerate(cases):
            # Verify lossless exact images exist in prepared source npz
            with np.load(case['file'], allow_pickle=False) as src:
                assert all(k in src.files for k in ('cam_high', 'cam_left_wrist', 'cam_right_wrist', 'prefix', 'executed_actions'))
            accepted = idx not in self.reject_indices
            label_path = output / f"{case['case_id']}.npz"
            # Unbounded teacher noise exceeding actor 0.05/0.125 bounds
            teacher_noise = np.full((50, 32), 1.6, np.float32)
            np.savez_compressed(label_path, noise=teacher_noise)
            results.append(dict(
                case_id=case['case_id'],
                episode_id=case['episode_id'],
                step_in_episode=case['step_in_episode'],
                source_sha256=case['sha256'],
                accepted=accepted,
                source_fit=dict(accepted=True, rmse_rad=0.0005, max_error_rad=0.001),
                target_fit=dict(accepted=accepted, rmse_rad=0.002 if accepted else 0.008, max_error_rad=0.005),
                noise_delta_rms=1.6,
                noise_delta_max=1.6,
                noise_projected=False,
                file=str(label_path),
                sha256=sha256(label_path),
            ))
        return results


def _run_episode(session, rec_idx, *, total_steps=32, hil_steps=()):
    ep_id = session.request(dict(kind='begin', task='test', recording_episode_index=rec_idx))['episode_id']
    future = None
    chunk = None
    hil_set = set(hil_steps)
    for step in range(total_steps):
        obs = observation(step)
        session.request(dict(kind='observe', episode_id=ep_id, observation=obs))
        if step == 0:
            bundle = session.request(dict(kind='prefetch', episode_id=ep_id, source_step=0,
                                          source_time=obs['_residual_capture_time'],
                                          prefix=np.empty((0, 14), np.float32)))
            chunk = session.request(dict(kind='activate', episode_id=ep_id, proposal_id=bundle['proposal_id']))
        elif step % 8 == 0:
            chunk = session.request(dict(kind='activate', episode_id=ep_id, proposal_id=future['proposal_id']))
        if step % 8 == 3:
            future = session.request(dict(kind='prefetch', episode_id=ep_id, source_step=step,
                                          source_time=obs['_residual_capture_time'],
                                          prefix=chunk['actions'][3:8]))
        row = step % 8
        auton = chunk['actions'][row].copy()
        auton[[6, 13]] = 100.0
        delta = np.zeros(14, np.float32)
        human_active = step in hil_set
        if human_active:
            delta[0] = 0.05
        executed = auton + delta
        session.request(dict(
            kind='published', episode_id=ep_id, chunk_id=chunk['chunk_id'], row=row,
            source_time=obs['_residual_capture_time'], action=executed,
            publication_completed_at=obs['_residual_capture_time'] + 0.001,
            cost_feedback=dict(autonomous_action=auton, human_delta_raw=delta, human_active=human_active),
        ))
    session.request(dict(kind='end', episode_id=ep_id, observation=observation(total_steps),
                         prefix=[], reason='operator_stop'))
    session.request(dict(kind='score', recording_episode_index=rec_idx, fields=dict(score=1, max_score=1)))
    manifest = Path(session.settings['recording_manifest'])
    with manifest.open('a') as stream:
        stream.write(json.dumps(dict(episode_index=rec_idx, policy_episode_id=ep_id,
                                     length=total_steps, score=1, max_score=1)) + '\n')
    session.worker.result(30)
    return ep_id


def test_online_plan_c_hil_accepted_rejected_autonomous_and_resume(tmp_path):
    cfg = _hil_settings(tmp_path)
    # Reject the 2nd HIL window in episode 0 while accepting the 1st!
    inverter = FakeInverter(reject_indices={1})
    session = OnlineDSRL(cfg, Frozen(), None, device='cpu', inverter=inverter)
    try:
        # Episode 0 (32 steps -> decisions at 3, 11, 19, 27 -> 3 full H8 transitions:
        # idx 0 covers steps 3..15, idx 1 covers steps 11..23, idx 2 covers steps 19..31).
        # Put human intervention at step 10 (affects idx 0 ONLY) and step 22 (affects idx 1 & idx 2).
        # Wait: let's put human intervention at step 6 (affects idx 0 only -> accepted)
        # and step 20 (affects idx 1 and idx 2 -> idx 1 rejected, idx 2 accepted!).
        ep0 = _run_episode(session, 0, total_steps=32, hil_steps=(6, 20))
        assert session.training_error is None
        assert len(inverter.calls) == 1
        assert len(inverter.calls[0]) == 3  # idx 0 (step 6), idx 1 (step 20), idx 2 (step 20)
        # Temporary chunk-obs-*.npz cleaned up after episode learned
        assert not list((Path(cfg['output']) / 'replay' / ep0).glob('chunk-obs-*.npz'))
        # Raw transitions.pt preserved untouched; relabeled saved to transitions-hil.pt
        assert (Path(cfg['output']) / 'replay' / ep0 / 'transitions.pt').exists()
        assert (Path(cfg['output']) / 'replay' / ep0 / 'transitions-hil.pt').exists()

        ckpt1 = torch.load(Path(cfg['output']) / 'ckpt' / 'episode-0001.pt', map_location='cpu', weights_only=False)
        # 3 full H8 transitions total: 2 accepted HIL, 1 rejected HIL -> 2 online, 2 demo, 2 credits!
        assert len(ckpt1['replay']) == 2
        assert len(ckpt1['demo_replay']) == 2
        assert ckpt1['metadata']['update_budget']['transitions'] == 2
        assert ckpt1['updates'] == 2
        # Accepted teacher noise stored unprojected (1.6 / noise_bound=2.0 = 0.8)
        np.testing.assert_allclose(ckpt1['demo_replay'][0].action, np.full((50, 32), 0.8, np.float32))

        # Episode 1: purely autonomous (0 HIL steps) -> inverter NOT called, enters online ONLY!
        ep1 = _run_episode(session, 1, total_steps=32, hil_steps=())
        assert session.training_error is None
        assert len(inverter.calls) == 1  # still only 1 call from ep0!
        assert not list((Path(cfg['output']) / 'replay' / ep1).glob('chunk-obs-*.npz'))

        ckpt2 = torch.load(Path(cfg['output']) / 'ckpt' / 'episode-0002.pt', map_location='cpu', weights_only=False)
        # +3 autonomous full H8 -> 5 online, still 2 demo, 5 credits earned -> 5 updates!
        assert len(ckpt2['replay']) == 5
        assert len(ckpt2['demo_replay']) == 2
        assert ckpt2['metadata']['update_budget']['transitions'] == 5
        assert ckpt2['updates'] == 5

        # Resume preserves both pools, update_budget, and environment steps
        restored = OnlineDSRL(cfg, Frozen(), None, device='cpu', inverter=inverter)
        try:
            restored.resume(Path(cfg['output']) / 'ckpt' / 'episode-0002.pt')
            assert restored.completed == 2 and restored.environment_steps == 64
            assert restored.learner_status['replay_chunks'] == 5
            assert restored.learner_status['critic_updates'] == 5
        finally:
            restored.close()
    finally:
        session.close()


def test_hil_inverter_websocket_roundtrip_and_atomic_cache(tmp_path):
    import threading
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve
    from process.invert_hil_noise import identity, write_json
    from process.serve_hil_inverter import HILInverterClient, HILInverterHandler

    src = tmp_path / 'src-0.npz'
    np.savez_compressed(src, prefix=np.zeros((5, 14), np.float32))
    case = dict(case_id='ep-000000', episode_id='ep', step_in_episode=0, file=str(src), sha256=sha256(src))

    class StubBatchInverter:
        def __init__(self):
            self.cfg = None
            self.calls = 0

        def invert(self, batch):
            self.calls += 1
            out = Path(self.cfg['output'])
            rows = []
            for item in batch:
                lbl = out / f"{item['case_id']}.npz"
                np.savez_compressed(lbl, noise=np.ones((50, 32), np.float32))
                row = dict(
                    case_id=item['case_id'], episode_id=item['episode_id'],
                    step_in_episode=item['step_in_episode'], source_sha256=item['sha256'],
                    config_sha256=identity(self.cfg), accepted=True,
                    source_fit=dict(accepted=True, rmse_rad=0.0001, max_error_rad=0.0002),
                    target_fit=dict(accepted=True, rmse_rad=0.001, max_error_rad=0.002),
                    noise_delta_rms=0.5, noise_delta_max=1.0, noise_projected=False,
                    file=str(lbl), sha256=sha256(lbl),
                )
                write_json(out / f"{item['case_id']}.json", row)
                rows.append(row)
            return rows

    stub = StubBatchInverter()
    handler = HILInverterHandler.__new__(HILInverterHandler)
    handler.base_cfg = dict(batch_size=16, physical_gpu=0)
    handler.inverter = stub
    handler.lock = threading.Lock()
    meta = dict(server_name='stub', vla_checkpoint='/fake/vla.safetensors')

    def conn_handler(conn):
        packer = msgpack_numpy.Packer()
        conn.send(packer.pack(meta))
        for raw in conn:
            conn.send(packer.pack(handler.handle(msgpack_numpy.unpackb(raw))))

    server = serve(conn_handler, '127.0.0.1', 0, compression=None, max_size=None)
    port = server.socket.getsockname()[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = HILInverterClient('127.0.0.1', port)
        try:
            assert client.metadata['vla_checkpoint'] == '/fake/vla.safetensors'
            out_dir = tmp_path / 'labels'
            r1 = client.invert_episode([case], out_dir)
            assert len(r1) == 1 and r1[0]['accepted'] and stub.calls == 1
            # Repeat call hits atomic cache without re-running GPU inversion
            r2 = client.invert_episode([case], out_dir)
            assert len(r2) == 1 and r2[0]['sha256'] == r1[0]['sha256'] and stub.calls == 1
        finally:
            client.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_actor_only_hil_keeps_rejected_factual_rl_rows_and_restores(tmp_path):
    cfg = _hil_settings(tmp_path)
    noise_path = Path(cfg['learner']['noise_selection_config'])
    noise = json.loads(noise_path.read_text())
    noise.update(format='dsrl_reference_conditioned_window_noise_delta_v1', edit_start=5,
                 edit_end=13, mask_critic_outside_edit_window=False)
    noise_path.write_text(json.dumps(noise))
    cfg['hil_inversion']['role'] = 'actor_teacher'
    cfg['learner']['cost_event']['teacher_supervision'] = dict(
        kind='bounded_actor_imitation_target_v1', loss='selected_noise_mse',
        weight=.1, batch_size=2, seed=1042)

    class ActorTeacher:
        metadata = dict(format='dsrl_actor_teacher_service_v1', actor_only=True,
                        C_target_eligible=False)

        def invert_episode(self, cases, output_dir):
            output_dir.mkdir(parents=True, exist_ok=True)
            results = []
            for idx, case in enumerate(cases):
                with np.load(case['file'], allow_pickle=False) as src:
                    reference = src['reference'].copy()
                    np.testing.assert_array_equal(src['prefix'], src['original_prefix'])
                with np.load(case['features'], allow_pickle=False) as feat:
                    assert feat['human_mask'].shape == (8,)
                noise = reference.copy()
                noise[5:13] += .01
                target = output_dir/f"{case['case_id']}.npz"
                np.savez(target, noise=noise, reference=reference)
                results.append(dict(case_id=case['case_id'], source_sha256=case['sha256'],
                    features_sha256=case['features_sha256'], kind='bounded_actor_imitation_target_v1',
                    actor_only=True, C_target_eligible=False, accepted=idx != 1,
                    source_fit_passed=True, config_sha256='test-config',
                    file=str(target), sha256=sha256(target)))
            return results

    inverter = ActorTeacher()
    session = OnlineDSRL(cfg, Frozen(), None, device='cpu', inverter=inverter)
    try:
        ep = _run_episode(session, 0, hil_steps=(6, 20))
        assert session.training_error is None
        root = Path(cfg['output'])/'replay'/ep
        raw = torch.load(root/'transitions.pt', weights_only=False)
        annotated = torch.load(root/'transitions-actor-teacher.pt', weights_only=False)
        assert len(raw) == len(annotated) == 4  # includes the initial incomplete RTC window
        for before, after in zip(raw, annotated, strict=True):
            np.testing.assert_array_equal(before.noise, after.noise)
            for key in before.observation:
                np.testing.assert_array_equal(before.observation[key], after.observation[key])
                np.testing.assert_array_equal(before.next_observation[key], after.next_observation[key])
            for key in ('cost_mc', 'cost_reward', 'cost_done', 'cost_td_valid'):
                assert before.cost_info[key] == after.cost_info[key]
        assert sum(t.cost_info.get('actor_teacher', {}).get('accepted', False) for t in annotated) == 2
        saved = torch.load(Path(cfg['output'])/'ckpt/episode-0001.pt', weights_only=False)
        assert len(saved['replay']) == len(saved['demo_replay']) == 3
        assert saved['updates'] == saved['metadata']['update_budget']['transitions'] == 3
        _run_episode(session, 1)
        assert session.training_error is None
        final = Path(cfg['output'])/'ckpt/episode-0002.pt'
        saved = torch.load(final, weights_only=False)
        assert len(saved['replay']) == 6 and len(saved['demo_replay']) == 3
        assert saved['updates'] == saved['metadata']['update_budget']['transitions'] == 6
        restored = OnlineDSRL(cfg, Frozen(), None, device='cpu', inverter=inverter)
        try:
            restored.resume(final)
            assert restored.completed == 2 and restored.environment_steps == 64
            assert restored.learner_status['critic_updates'] == 6
        finally:
            restored.close()
    finally:
        session.close()
