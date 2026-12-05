"""Factual latent labels, HIL pool semantics, and exact SAC continuation."""
import copy
import json

import numpy as np
import pytest
import torch

from process.noise_inversion import inverse_euler, batch_fit
from process.r1lite_dsrl import NoiseTransition, R1LiteDSRL
from process.runtime_checks import sha256
from tests.process.test_cost_sac import settings


def configuration(tmp_path):
    cfg = settings(tmp_path, local_noise=False)
    cfg['cost_event']['sampling'] = dict(kind='online_hil_demo_1to1_v1', within_pool='transition_uniform')
    cfg['sac']['batch_size'] = 4
    return cfg


def add(agent, episode, count, human, accepted=True):
    obs = {key: np.zeros(size, np.float32) for key, size in agent.config['features'].items()}
    for step in range(count):
        info = dict(cost_mc=.2, cost_reward=.1, cost_done=True, cost_td_valid=True, cost_full_h8=True,
                    cost_next_noise=np.zeros((50, 32), np.float32), human_intervention=human,
                    noise_inversion=dict(accepted=accepted))
        row = NoiseTransition(obs, np.full((50, 32), .03 if human else 0., np.float32),
                              obs, list(range(1, 9)), False, False, False, info)
        agent.add_transition(row, 0., episode_id=episode, step_in_episode=step)


def test_hil_in_both_pools_success_irrelevant_and_unverified_rejected(tmp_path):
    torch.set_num_threads(1)
    with R1LiteDSRL(None, None, configuration(tmp_path), 'cpu') as agent:
        add(agent, 'autonomous', 4, False)
        assert agent.algorithm._sample() is None
        add(agent, 'failed-but-corrected', 2, True)
        assert agent.buffer.size() == 6 and agent.demo_buffer.size() == 2
        assert agent.admitted_h8_count == 6
        rows, *_, counts = agent.algorithm._sample()
        assert counts['sample_online'] == counts['sample_demo'] == 2
        assert all(row.info['human_intervention'] for row in rows[2:])
        np.testing.assert_array_equal(rows[-1].action, np.full((50, 32), .03, np.float32))
        with pytest.raises(ValueError, match='verified'):
            add(agent, 'bad-fit', 1, True, accepted=False)
        assert agent.buffer.size() == 6


def test_hil_checkpoint_preserves_both_pools_and_next_optimizer_update(tmp_path):
    torch.set_num_threads(1)
    cfg = configuration(tmp_path)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        add(agent, 'autonomous', 4, False)
        add(agent, 'corrected', 2, True)
        agent.train_after_episode(6)
        path = tmp_path/'hil.pt'
        agent.save_checkpoint(path, environment_steps=48, episodes=2)
        expected = agent.train_after_episode(6)
        weights = copy.deepcopy(agent.algorithm.actor.state_dict())
        with R1LiteDSRL(None, None, cfg, 'cpu') as restored:
            restored.load_checkpoint(path)
            assert restored.buffer.size() == 6 and restored.demo_buffer.size() == 2
            assert restored.train_after_episode(6) == expected
            for key, value in weights.items():
                torch.testing.assert_close(restored.actor.state_dict()[key], value, rtol=0, atol=0)


def test_inverse_euler_matches_affine_forward_and_keeps_unidentifiable_prefix():
    reference = torch.ones(1, 4, 2)
    prefix = torch.full((1, 2), .7)
    z = torch.full_like(reference, 2.)  # teacher exceeds autonomous .05 delta limit
    z[:, :1] = prefix
    terminal = z.clone()
    velocities = []
    for _ in range(10):
        v = .2*terminal+.3
        velocities.append(v.clone())
        terminal[:, 1:] -= .1 * v[:, 1:]
    recovered = inverse_euler(lambda x, time: .2*x+.3, terminal, steps=10,
                             fixed_point_iterations=8, prefix=prefix, reference=reference,
                             original_noise=z, forward_velocities=velocities)
    torch.testing.assert_close(recovered[:, 1:], z[:, 1:])
    torch.testing.assert_close(recovered[:, :1], reference[:, :1])
    assert float((recovered-reference).abs().max()) > .125
    thresholds = dict(max_rmse_rad=.001,max_error_rad=.002)
    observed = torch.ones(1,4,dtype=torch.bool)
    assert bool(batch_fit(terminal,terminal,torch.ones(2),observed,thresholds)[2][0])
    assert not bool(batch_fit(terminal+1,terminal,torch.ones(2),observed,thresholds)[2][0])


def test_hil_relabel_uses_unbounded_teacher_preserves_cost_and_excludes_bad_fit(tmp_path):
    from process.hil_replay import relabel
    from robometer_policy_learning.buffers.base_replay_buffer import Transition
    rows = [Transition({}, np.zeros((2,2), np.float32), 0., {}, False,
                       episode_id='e', step_in_episode=i,
                       info=dict(cost_mc=.3-i*.1,cost_full_h8=True,cost_td_valid=True)) for i in range(3)]
    cases = []
    for i in [0,1]:
        label = tmp_path/f'{i}.npz'
        np.savez(label, noise=np.full((2,2), 9., np.float32))
        cases.append(dict(case_id=str(i),episode_id='e',step_in_episode=i,accepted=i==0,
            source_sha256=f'source-{i}',source_fit=dict(accepted=True),target_fit=dict(accepted=i==0),
            noise_projected=False,noise_delta_rms=9.,noise_delta_max=9.,file=str(label),sha256=sha256(label)))
    source = tmp_path/'sources.json'
    queue = tmp_path/'queues.npz'
    current = np.zeros((3,71),np.float32); following = np.ones((3,71),np.float32)
    np.savez(queue,current=current,following=following)
    source.write_text(json.dumps(dict(cases=[dict(episode_id='e',step_in_episode=i,
        sha256=f'source-{i}') for i in [0,1]],rejected=[],legal_h8=3,
        rtc_reconstruction='dsrl_factual_teacher_rtc_queue_v1',queue_file=str(queue),queue_sha256=sha256(queue),
        queues=[dict(episode_id='e',step_in_episode=i,human_intervention=i<2) for i in range(3)])))
    manifest = tmp_path/'labels.json'
    manifest.write_text(json.dumps(dict(format='dsrl_hil_noise_labels_v1',checkpoint_sha256='parent',
        source_manifest=str(source),source_manifest_sha256=sha256(source),cases=cases)))
    state = dict(config=dict(noise_bound=2.),replay=rows,metadata={},autonomous_success_replay=[])
    result, proof = relabel(state,dict(manifest=str(manifest),sha256=sha256(manifest)),'parent')
    assert proof['online_h8']==2 and proof['demo_h8']==1 and proof['rejected_hil_h8']==1
    assert result['replay'][0].info['cost_mc']==rows[0].info['cost_mc']
    np.testing.assert_array_equal(result['demo_replay'][0].action, np.full((2,2),4.5,np.float32))
    assert 'human_intervention' not in rows[0].info  # raw checkpoint is immutable
    assert not result['replay'][-1].info['human_intervention']
    np.testing.assert_array_equal(result['replay'][0].next_obs['rtc_prefix'],following[0])
    with pytest.raises(ValueError,match='exact factual'):
        relabel(state,dict(manifest=str(manifest),sha256=sha256(manifest)),'different-parent')


def test_rtc_reconstruction_preserves_clock_and_adjacent_teacher_queue():
    from types import SimpleNamespace
    from process.prepare_hil_noise import queue_view, ARMS
    from robometer_policy_learning.buffers.base_replay_buffer import Transition
    facts = []
    for step in range(30):
        autonomous = np.full(14,step/100,np.float32)
        human = np.zeros(14,np.float32)
        if step in [5,12]:human[0] = .7
        facts.append(dict(executed_action=autonomous+human,autonomous_action=autonomous,
                          human_delta_raw=human,human_active=bool(np.any(human)),clock_id='one'))
    norm = dict(q01=[-1.]*14,q99=[1.]*14)
    def case(start,published=30):
        old_prefix = np.stack([facts[i]['autonomous_action'] for i in range(start,start+5)])
        next_prefix = np.stack([facts[i]['autonomous_action'] for i in range(start+8,start+13)])
        normalize = lambda value:(value+1)/(2+1e-6)*2-1
        obs = dict(rtc_prefix=np.r_[normalize(old_prefix).ravel(),np.float32(1)])
        following = dict(rtc_prefix=np.r_[normalize(next_prefix).ravel(),np.float32(1)])
        row = Transition(obs,np.zeros((50,32),np.float32),0.,following,False)
        chunk = dict(prefix=old_prefix,source_step=start,noise=row.action,
                     feature_rtc_prefix=obs['rtc_prefix'],dsrl_actions=np.stack([
                         facts[i]['autonomous_action'] for i in range(start+5,start+13)]))
        return queue_view(row,SimpleNamespace(frame_indices=list(range(start+1,start+9))),
                          chunk,facts.__getitem__,published,norm)
    first,second = case(3),case(11)
    assert first['human_intervention'] and second['human_intervention']
    np.testing.assert_array_equal(first['next_rtc'],second['current_rtc'])
    np.testing.assert_array_equal(first['executed_actions'][:,ARMS],np.stack([
        f['executed_action'][ARMS] for f in facts[8:16]]))
    assert first['prefix'][2,0] == facts[5]['executed_action'][0]
    partial = case(3,published=11)
    np.testing.assert_array_equal(partial['executed_mask'],[True]*3+[False]*5)
    assert partial['reconstructed_next_prefix_steps']==0


def test_batched_flow_has_independent_prefixes_and_matches_serial():
    from process.noise_inversion import decode_euler
    noise = torch.arange(48,dtype=torch.float32).reshape(3,4,4)/10
    prefix = torch.arange(12,dtype=torch.float32).reshape(3,1,4)
    velocity = lambda z,t:.2*z+.3*t[...,None]
    batch,velocities = decode_euler(velocity,noise,prefix,10,trace=True)
    for i in range(3):
        serial,_ = decode_euler(velocity,noise[i:i+1],prefix[i],10)
        torch.testing.assert_close(batch[i:i+1],serial,rtol=0,atol=0)
    recovered = inverse_euler(velocity,batch,steps=10,fixed_point_iterations=8,
        prefix=prefix,reference=noise,original_noise=noise,forward_velocities=velocities)
    torch.testing.assert_close(recovered,noise,rtol=0,atol=1e-6)


def test_batched_noise_adam_matches_each_serial_and_freezes_accepted_rows():
    from process.noise_inversion import refine_noise_batch
    initial = torch.zeros(3,2,2)
    target = torch.stack([torch.zeros(2,2),torch.full((2,2),.2),torch.full((2,2),-.3)])
    observed = torch.tensor([[True,True],[True,False],[False,True]])
    options = dict(iterations=8,learning_rate=.05,fit_thresholds=dict(max_rmse_rad=.01,max_error_rad=.02))
    together,steps = refine_noise_batch(lambda z:2*z,initial,target,torch.ones(2),observed,**options)
    assert not together[0].count_nonzero() and steps[0]==0
    for i in range(3):
        alone,_ = refine_noise_batch(lambda z:2*z,initial[i:i+1],target[i:i+1],torch.ones(2),
                                    observed[i:i+1],**options)
        torch.testing.assert_close(together[i:i+1],alone,rtol=0,atol=0)
