"""Fixed-source evaluation covers factual data and both actor noise contracts without updates."""
import json
from types import SimpleNamespace

import numpy as np
import torch
import pytest

from process.cost_event_initialization import initialize_replay
from process.evaluate_noise_replay import run
from process.r1lite_dsrl import R1LiteDSRL
from process.runtime_checks import sha256
from tests.process.test_noise_delta import delta_settings
from tests.process.test_cost_sac import settings
from tests.process.test_cost_event_sampling import add


@pytest.mark.parametrize('target_mode',['residual_budget_proxy','recorded_human_executed'])
def test_full_buffer_and_fixed_direction_probe_evaluate_both_contracts(tmp_path,monkeypatch,target_mode):
    torch.set_num_threads(1);cfg=settings(tmp_path)
    with R1LiteDSRL(None,None,cfg,'cpu') as agent:
        add(agent,'a',4,False)
        for row in agent.buffer.get_all_transitions():row.info['noise_reference']=np.zeros((50,32),np.float32)
        path=tmp_path/'source.pt';agent.save_checkpoint(path,environment_steps=32,episodes=1)
        source=torch.load(path,weights_only=False)
    models={'control':dict(checkpoint=str(path),sha256=sha256(path))}
    delta=delta_settings(tmp_path)
    with R1LiteDSRL(None,None,delta,'cpu') as agent:
        derived,_=initialize_replay(source,agent,dict(kind='matched_cost_replay_v1',seed=1042,temperature=.001))
        other=tmp_path/'delta.pt';torch.save(derived,other)
        models['delta']=dict(checkpoint=str(other),sha256=sha256(other))
    row=source['replay'][0]
    np.savez(tmp_path/'chunk.npz',**{'feature_'+k:v for k,v in row.obs.items()})
    np.savez(tmp_path/'case.npz',state=row.obs['state'],reference=np.zeros((50,32),np.float32),
             prefix=np.zeros((0,14),np.float32),recorded_selected=np.zeros((50,32),np.float32),
             **{k:np.zeros((8,8,3),np.uint8) for k in ['cam_high','cam_left_wrist','cam_right_wrist']})
    np.savez(tmp_path/'case-decoded.npz',scale=np.ones(12),target=np.ones((8,12))*.005,
             delta_recorded=np.ones((8,12))*.2,full_target=np.ones((8,12))*.005,
             human=np.ones((8,12))*.005)
    for i in range(8):
        np.savez(tmp_path/f'cost-command-{i:06d}.npz',executed_action=np.ones(14)*.3,
                 human_active=i<2,human_delta_raw=np.ones(14)*99.)
    manifest=tmp_path/'probes.json';manifest.write_text(json.dumps(dict(cases=[dict(case_id='case',chunk=str(tmp_path/'chunk.npz'),start=0)])))
    config=tmp_path/'online.json';config.write_text(json.dumps(dict(task='test')))
    class Frozen:
        metadata=dict(vla_checkpoint=str(tmp_path/'frozen'))
        client=SimpleNamespace(_ws=SimpleNamespace(close=lambda:None))
        def __init__(self,*args):pass
        def prepare(self,*args,**kwargs):return {},'cached'
        def infer(self,*args,noise):return dict(actions=noise[:8,:14])
    monkeypatch.setattr('process.frozen_vla_client.FrozenVLAClient',Frozen)
    report=run(dict(output=str(tmp_path/'eval'),data_checkpoint=str(path),models=models,
        probe_manifest=str(manifest),source_online_config=str(config),vla_host='unused',vla_port=1,
        frozen_vla_checkpoint=str(tmp_path/'frozen'),decoder_replay_atol=1e-6,seed=42,device='cpu',
        torch_num_threads=1,batch_size=2,actor_samples=1,probe_scope='unit',
        action_target=target_mode,evaluate_mean_policy=True))
    assert report['legal_h8']==4 and report['network_optimizer_updates']==0
    for name,model in report['models'].items():
        assert model['full_buffer']['actor_C_count']==4
        assert model['probe_summary']['noise_delta_rms']<=.020001 if name=='control' else model['probe_summary']['noise_delta_rms']<=.050001
        assert sha256(models[name]['checkpoint'])==models[name]['sha256']
        assert model['mean_policy_summary']
        if target_mode=='recorded_human_executed':
            assert model['probes'][0]['human_active_steps']==2
            assert model['probe_summary']['gaussian_human_rmse_rad']==pytest.approx(.3)
