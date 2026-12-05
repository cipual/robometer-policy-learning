"""Portable event returns and C-only noise learning, with no hardware or GPU."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from process.cost_event import (FORMAT, REFERENCE_TARGET, CALIBRATION_FORMAT, load_reference, request_cost,
                                command_returns, transition_targets)
from process.runtime_checks import sha256


def reference(tmp_path):
    curve = dict(magnitude_rad=[0., .1, .2], percentile=[0., .5, 1.])
    calibration = tmp_path/'calibration.json'
    calibration.write_text(json.dumps(dict(format=CALIBRATION_FORMAT,percentiles=curve,source_contract={})))
    maximum = tmp_path/'maximum.json'
    maximum.write_text(json.dumps(dict(maximum=20., episodes=[dict(complete=True, raw_cost_total=20.)],
                                       cost_calibration_sha256=sha256(calibration))))
    source = tmp_path/'reference.json'
    source.write_text(json.dumps(dict(target_format=REFERENCE_TARGET, model=dict(stage_conditioning=False),
        cost_event_boundary={'quiet_steps':8},
        cost_calibration=dict(path=str(calibration),sha256=sha256(calibration)),
        offline_cost_normalization=dict(path=str(maximum),sha256=sha256(maximum)))))
    return dict(config=str(source),sha256=sha256(source))


def test_reference_reuses_only_frozen_curves_and_fixed_offline_divisor(tmp_path):
    spec=reference(tmp_path); _,calibration,maximum=load_reference(spec)
    raw=np.zeros((4,14));raw[0,0]=.1;raw[1,[0,7]]=.1;raw[2,[6,13]]=100
    np.testing.assert_allclose(request_cost(raw,calibration,maximum),[.5/20,.75/20,0,0])
    raw[0,0]=np.nan
    with pytest.raises(ValueError,match='finite raw'):request_cost(raw,calibration,maximum)
    Path(spec['config']).write_text('{}')
    with pytest.raises(ValueError,match='reference'):load_reference(spec)


def test_quiet8_boundaries_keep_quiet_commands_and_failure_in_its_final_segment():
    costs=np.zeros(48);costs[[0,24]]=[.1,.2]
    stream=command_returns(costs,['a']*48,np.arange(48),quiet_steps=8,outcome='failure')
    np.testing.assert_array_equal(np.flatnonzero(stream['event_end']),[8,32])
    transitions=[SimpleNamespace(frame_indices=list(range(i+1,i+9)),noise=np.full((50,32),i,np.float32))
                 for i in range(0,48,8)]
    labels=transition_targets(transitions,stream,outcome='failure')
    np.testing.assert_allclose([r['cost_mc'] for r in labels],[.1,0,.2,.2,0,1])
    np.testing.assert_allclose([r['cost_reward'] for r in labels],[.1,0,0,.2,0,1])
    assert [r['cost_done'] for r in labels]==[False,True,False,False,True,True]
    assert all(r['cost_td_valid'] for r in labels)


def test_unknown_cost_and_source_gaps_cannot_close_event_or_bootstrap_across_clocks():
    costs=np.zeros(24);costs[0]=1;costs[4]=np.nan
    stream=command_returns(costs,['a']*24,np.arange(24),quiet_steps=8,outcome='unknown')
    assert not stream['event_end'].any() and not stream['valid'][4:13].any()
    costs[:]=0;costs[0]=1
    stream=command_returns(costs,['a']*8+['b']*16,list(range(8))+list(range(16)),
                           quiet_steps=8,outcome='failure')
    assert np.isnan(stream['cost_mc'][:8]).all()
    transitions=[SimpleNamespace(frame_indices=list(range(i+1,i+9)),noise=np.zeros((50,32),np.float32))
                 for i in range(0,24,8)]
    assert not transition_targets(transitions,stream,outcome='failure')[0]['cost_td_valid']


def test_real_failure_coincident_with_event_end_and_partial_tail():
    costs=np.zeros(16);costs[7]=.1
    stream=command_returns(costs,['a']*16,np.arange(16),quiet_steps=8,outcome='failure')
    assert stream['event_end'][-1] and stream['cost_mc'][0]==pytest.approx(1.1)
    transitions=[SimpleNamespace(frame_indices=list(range(1,9)),noise=np.zeros((50,32))),
                 SimpleNamespace(frame_indices=list(range(9,17)),noise=np.zeros((50,32)))]
    assert transition_targets(transitions,stream,outcome='failure')[-1]['cost_reward']==1.
    transitions[-1].frame_indices=list(range(9,12))
    assert not transition_targets(transitions,stream,outcome='failure')[-1]['cost_td_valid']


def cost_settings(path):
    from tests.process.test_online_dsrl import settings
    cfg=settings(path)
    cfg.update(critic_steps=10,cost_reference=reference(path),
               visualization=dict(every_critic_steps=500,max_originals=5))
    cfg['learner']['cost_event']=dict(format=FORMAT,mc_weight=.5,quiet_steps=8,actor_start_critic_steps=1,actor_every=1)
    cfg['learner']['sac'].update(ent_coef=0.,train_actor_with_entropy=False,
        train_critic_with_entropy=False,train_actor_with_kl_divergence=False)
    return cfg


def test_global_reference_rejects_phase_and_inherited_stage_models(tmp_path):
    from process.r1lite_dsrl import R1LiteNoisePolicy
    cfg=cost_settings(tmp_path)['learner']
    cfg['features']['phase']=3
    with pytest.raises(ValueError,match='semantic phase'):
        R1LiteNoisePolicy(None,cfg,'cpu')
    spec=reference(tmp_path)
    source=Path(spec['config']);data=json.loads(source.read_text());data['teacher_checkpoint']='old-V'
    source.write_text(json.dumps(data));spec['sha256']=sha256(source)
    with pytest.raises(ValueError,match='inherited V/Q'):load_reference(spec)


def test_c_only_learner_restores_cost_replay_Adam_counters_rng_and_next_update(tmp_path):
    from process.r1lite_dsrl import R1LiteDSRL
    cfg=cost_settings(tmp_path)['learner']
    torch.set_num_threads(1); torch.manual_seed(42)
    agent=R1LiteDSRL(None,None,cfg,'cpu')
    try:
        obs={k:np.zeros(v,np.float32) for k,v in cfg['features'].items()}
        for i in range(2):
            agent.buffer.add(obs,np.zeros((50,32),np.float32),999.,obs,False,False,
                             episode_id='real',step_in_episode=i)
            agent.buffer.update_info('real',i,dict(cost_mc=.2,cost_reward=.1,cost_done=True,
                cost_td_valid=True,cost_full_h8=True,cost_next_noise=np.zeros((50,32),np.float32)))
        metrics=agent.train_after_episode(2)
        assert 'cost_loss' in metrics and agent.actor_updates==1
        from process.cost_event_diagnostics import render
        for row in agent.buffer.get_all_transitions():
            row.info.update(source_clock='a',source_step=row.step_in_episode*8)
        before=torch.get_rng_state().clone()
        images=render(agent,tmp_path,'step0000001',5)
        assert len(images)==1 and (tmp_path/'val/vis/step0000001.html').exists()
        assert torch.equal(before,torch.get_rng_state())
        path=tmp_path/'checkpoint.pt';agent.save_checkpoint(path,environment_steps=16,episodes=1)
        expected=agent.train_after_episode(2)
        expected_state=copy.deepcopy(agent.actor.state_dict())
        restored=R1LiteDSRL(None,None,cfg,'cpu')
        try:
            restored.load_checkpoint(path)
            assert restored.actor_updates==1 and restored.algorithm._n_updates==1
            assert restored.buffer.get_all_transitions()[0].info['cost_mc']==.2
            actual=restored.train_after_episode(2)
            assert expected==actual
            for key,value in expected_state.items():
                torch.testing.assert_close(restored.actor.state_dict()[key],value,rtol=0,atol=0)
        finally:restored.__exit__()
    finally:agent.__exit__()


def test_online_gaussian_warmup_waits_for_C_even_when_enough_noise_data_exist(tmp_path):
    from process.online_dsrl import OnlineDSRL
    from tests.process.test_online_dsrl import Frozen
    cfg=cost_settings(tmp_path)
    cfg['learner']['cost_event']['actor_start_critic_steps']=500
    cfg['learner']['sac']['learning_starts']=256
    session=OnlineDSRL(cfg,Frozen(),None,device='cpu')
    try:
        snapshot=dict(actor=session.agent.actor.state_dict(),replay_chunks=512,
            updates=0,critic_updates=499,policy_version=0)
        torch.save(snapshot,tmp_path/'actor-latest.pt');session._refresh_actor()
        assert session.rollout_warmup is True
        snapshot.update(critic_updates=500,updates=1)
        torch.save(snapshot,tmp_path/'actor-latest.pt');session._refresh_actor()
        assert session.rollout_warmup is False
    finally:session.close()


@pytest.mark.parametrize('local_noise', [False, True])
@pytest.mark.parametrize('sac_mode', [False, True])
def test_saved_scored_online_cost_facts_drive_noise_learner_without_robometer(tmp_path, local_noise, sac_mode):
    from process.online_dsrl import OnlineDSRL
    from tests.process.test_online_dsrl import Frozen,begin,observe,generate,activate
    class Stage:
        def phase(self,*a,**k):pytest.fail('Global Cost-event must never request semantic phases')
        def predict(self,*a,**k):pytest.fail('C-only must never request task rewards')
    cfg=cost_settings(tmp_path);cfg['max_episode_steps']=24
    if sac_mode:
        cfg['learner']['cost_event']['algorithm']='sac'
        cfg['learner']['sac'].update(ent_coef='auto',train_actor_with_entropy=True)
    if local_noise:
        path=tmp_path/'noise_selection.json'
        path.write_text(json.dumps(dict(format='dsrl_gaussian_local_noise_v1',max_delta_rms=.02,max_delta_abs=.05)))
        cfg['learner']['noise_selection_config']=str(path)
    session=OnlineDSRL(cfg,Frozen(),Stage(),device='cpu')
    try:
        episode=begin(session);future=None
        for step in range(24):
            observe(session,episode,step)
            if step==0:chunk=activate(session,episode,generate(session,episode,0,[]))
            elif step%8==0:chunk=activate(session,episode,future)
            if step%8==3:future=generate(session,episode,step,chunk['actions'][3:8])
            autonomous=chunk['actions'][step%8].copy();autonomous[[6,13]]=100
            delta=np.zeros(14,np.float32)
            if step==0:delta[0]=.1
            action=autonomous+delta
            raw=session.active.observations[step]
            session.request(dict(kind='published',episode_id=episode,chunk_id=chunk['chunk_id'],
                row=step%8,source_time=raw['_residual_capture_time'],publication_completed_at=1.,
                action=action,cost_feedback=dict(autonomous_action=autonomous,human_delta_raw=delta,
                                                human_active=bool(delta.any()))))
        from tests.process.test_online_dsrl import observation
        session.request(dict(kind='end',episode_id=episode,observation=observation(24),prefix=[],reason='operator_stop'))
        session.request(dict(kind='score',recording_episode_index=0,fields=dict(score=0,max_score=1)))
        Path(cfg['recording_manifest']).write_text(json.dumps(dict(episode_index=0,policy_episode_id=episode,
            length=24,score=0,max_score=1))+'\n')
        session.worker.result(40)
        assert session.training_error is None and session.completed==1
        assert session.learner_status==dict(replay_chunks=2,actor_updates=2,critic_updates=2)
        with np.load(tmp_path/'replay'/episode/'cost-labels.npz') as data:
            assert data['fixed_maximum']==20. and data['event_end'][8]
            assert 'phase' not in data.files
        saved=torch.load(tmp_path/'replay'/episode/'transitions.pt',weights_only=False)
        assert all(t.cost_info is not None for t in saved)
        if local_noise:
            for transition in saved:
                np.testing.assert_array_equal(transition.cost_info['noise_reference'], transition.reference_noise)
        assert all('phase' not in t.observation and 'phase' not in t.next_observation for t in saved)
        assert len(list((tmp_path/'replay'/episode).glob('cost-command-*.npz')))==24
        assert saved[-1].cost_info['cost_full_h8'] is False
    finally:session.close()
