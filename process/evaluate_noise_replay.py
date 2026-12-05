"""Evaluate fixed-data noise actors against common C and recorded human-direction targets.

Input: --config binds immutable replay, model checkpoints and fixed recorded-source probes.
Output: full-buffer C/MC metrics and matched VLA action-direction comparisons; no robot or learning.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from process.runtime_checks import load_settings, sha256


def direction(edit, target):
    e,t=np.asarray(edit).ravel(),np.asarray(target).ravel()
    denominator=float(t@t)
    return dict(cosine=float(e@t/(np.linalg.norm(e)*np.linalg.norm(t)+1e-15)),
                target_fraction=float(e@t/(denominator+1e-15)),
                error_reduction=float(1-(e-t)@(e-t)/(denominator+1e-15)))


def action_target(case, baseline, scale, mode, cached):
    """Use factual human-executed commands only at recorded human-active steps."""
    if mode == 'residual_budget_proxy':
        return cached['target'], np.ones(len(baseline), dtype=bool), None
    if mode != 'recorded_human_executed':
        raise ValueError('Unknown action comparison target')
    root = Path(case['chunk']).parent
    facts = [dict(np.load(root/f'cost-command-{step:06d}.npz'))
             for step in range(case['start'], case['start']+len(baseline))]
    active = np.asarray([bool(f['human_active']) for f in facts])
    if not active.any():
        raise ValueError('Human action comparison requires factual active steps')
    arms = [0,1,2,3,4,5,7,8,9,10,11,12]
    executed = np.stack([f['executed_action'][arms] for f in facts])
    return (executed-baseline[:,arms])/scale, active, executed


def run(cfg):
    import torch
    from tqdm import tqdm
    from process.r1lite_dsrl import R1LiteDSRL
    from process.frozen_vla_client import FrozenVLAClient
    from process.noise_selection import condition_observation, edit_window, select_noise_numpy
    torch.set_num_threads(cfg['torch_num_threads'])
    output=Path(cfg['output']);output.mkdir(parents=True,exist_ok=True)
    source=torch.load(cfg['data_checkpoint'],map_location='cpu',weights_only=False)
    for name,spec in cfg['models'].items():
        if not spec['sha256'] or sha256(spec['checkpoint'])!=spec['sha256']:
            raise ValueError(f'Model identity is not bound: {name}')
    fixed=R1LiteDSRL(None,None,source['config'],cfg['device'])
    fixed.load_checkpoint(cfg['data_checkpoint']);fixed.actor.eval();fixed.algorithm.critic.eval()
    rows=[r for r in source['replay'] if r.info and r.info['cost_full_h8'] and
          (np.isfinite(r.info['cost_mc']) or r.info['cost_td_valid'])]
    cases=json.loads(Path(cfg['probe_manifest']).read_text())['cases']
    probe_root=Path(cfg['probe_manifest']).parent
    train=json.loads(Path(cfg['source_online_config']).read_text())
    frozen=FrozenVLAClient(cfg['vla_host'],cfg['vla_port'])
    if Path(frozen.metadata['vla_checkpoint']).resolve()!=Path(cfg['frozen_vla_checkpoint']).resolve():
        raise ValueError('Frozen VLA checkpoint differs from the evaluation configuration')
    report=dict(data_scope='training_data_not_holdout',robot_actions_published=0,network_optimizer_updates=0,
                action_target=cfg.get('action_target', 'residual_budget_proxy'),
                data_checkpoint=cfg['data_checkpoint'],legal_h8=len(rows),models={},probe_scope=cfg['probe_scope'])
    try:
        for name,spec in cfg['models'].items():
            saved=torch.load(spec['checkpoint'],map_location='cpu',weights_only=False)
            with R1LiteDSRL(None,None,saved['config'],cfg['device']) as agent:
                agent.load_checkpoint(spec['checkpoint']);agent.actor.eval();agent.algorithm.critic.eval()
                totals=dict(mc_squared_error=0.,mc_count=0,td_squared_error=0.,td_count=0,
                            fixed_C_actor_sum=0.,fixed_C_reference_sum=0.,actor_C_count=0)
                for start in tqdm(range(0,len(rows),cfg['batch_size']),desc=f'{name} full replay',mininterval=10):
                    batch=rows[start:start+cfg['batch_size']]
                    obs={k:torch.as_tensor(np.stack([r.obs[k] for r in batch]),device=agent.device) for k in batch[0].obs}
                    following={k:torch.as_tensor(np.stack([r.next_obs[k] for r in batch]),device=agent.device) for k in batch[0].next_obs}
                    reference=agent.algorithm._reference(batch)
                    actions=torch.as_tensor(np.stack([r.action for r in batch]),device=agent.device)
                    with torch.no_grad(),torch.random.fork_rng(devices=[agent.device] if agent.device.type=='cuda' else []):
                        torch.manual_seed(cfg['seed']+start)
                        prediction=agent.algorithm._values(agent.algorithm.critic,obs,actions,reference=reference).mean(1)
                        mc=torch.tensor([r.info['cost_mc'] for r in batch],device=agent.device)
                        valid=torch.isfinite(mc)
                        totals['mc_squared_error']+=float((prediction[valid]-mc[valid]).square().sum())
                        totals['mc_count']+=int(valid.sum())
                        td=agent.algorithm.td_target(following,[r.info for r in batch]).flatten()
                        valid=torch.tensor([r.info['cost_td_valid'] for r in batch],device=agent.device)
                        totals['td_squared_error']+=float((prediction[valid]-td[valid]).square().sum())
                        totals['td_count']+=int(valid.sum())
                        reference_cost=fixed.algorithm._values(fixed.algorithm.critic,obs,reference/agent.config['noise_bound'],reference=reference).mean(1)
                        for sample in range(cfg['actor_samples']):
                            torch.manual_seed(cfg['seed']+start+sample*100000)
                            proposal,_=agent.actor.action_log_prob(condition_observation(obs,reference,agent.noise_selection))
                            selected=agent.algorithm._selected_noise(proposal,reference)
                            values=fixed.algorithm._values(fixed.algorithm.critic,obs,selected,reference=reference).mean(1)
                            totals['fixed_C_actor_sum']+=float(values.sum())
                            totals['fixed_C_reference_sum']+=float(reference_cost.sum())
                            totals['actor_C_count']+=len(batch)
                full=dict(mc_rmse=float(np.sqrt(totals['mc_squared_error']/max(1,totals['mc_count']))),
                          td_rmse=float(np.sqrt(totals['td_squared_error']/max(1,totals['td_count']))),
                          fixed_C_actor_mean=totals['fixed_C_actor_sum']/totals['actor_C_count'],
                          fixed_C_reference_mean=totals['fixed_C_reference_sum']/totals['actor_C_count'],**totals)
                probes=[]
                for i,case in enumerate(tqdm(cases,desc=f'{name} fixed action probes',mininterval=10)):
                    x=dict(np.load(probe_root/(case['case_id']+'.npz')))
                    cached=dict(np.load(probe_root/(case['case_id']+'-decoded.npz')))
                    chunk=dict(np.load(case['chunk']))
                    obs={k:torch.tensor(chunk['feature_'+k][None],device=agent.device) for k in agent.config['features']}
                    raw=dict(state=x['state'],images={k:dict(encoding='array',data=x[k]) for k in
                             ['cam_high','cam_left_wrist','cam_right_wrist']},prompt=train['task'],
                             _reference_image_transform=dict(convert_bgr_to_rgb=True,height=360,width=640,resize_pad=False,image_layout='hwc'))
                    def decode(noise):
                        _,token=frozen.prepare(raw,prefix=x['prefix'])
                        return np.asarray(frozen.infer(dict(dsrl_context_id=token),noise=noise)['actions'])
                    baseline=decode(x['reference'])
                    samples=[];arms=[0,1,2,3,4,5,7,8,9,10,11,12]
                    recorded_delta=(decode(x['recorded_selected'])-baseline)[:,arms]/cached['scale']
                    # full_target was built from the saved executed noise; delta_recorded
                    # was a separately reprojected proposal and can differ after BF16 decode.
                    recorded_reference=cached['full_target']-cached['human']
                    decoder_error=float(np.max(np.abs(recorded_delta-recorded_reference)))
                    if decoder_error>cfg['decoder_replay_atol']:
                        raise ValueError('Frozen decoder differs from the bound recorded-source probe')
                    target,active,human=action_target(case,baseline,cached['scale'],report['action_target'],cached)
                    reference=torch.tensor(x['reference'][None],device=agent.device)
                    mean_policy=None
                    draws=list(range(cfg['actor_samples']))
                    if cfg.get('evaluate_mean_policy', False): draws.append(None)
                    for sample in draws:
                        with torch.inference_mode(),torch.random.fork_rng(devices=[agent.device] if agent.device.type=='cuda' else []):
                            torch.manual_seed(cfg['seed']+i+(sample or 0)*100000)
                            proposal=agent.actor.act(condition_observation(obs,reference,agent.noise_selection),
                                                     deterministic=sample is None)[0][0].cpu().numpy()
                        selected=select_noise_numpy(proposal,x['reference'],agent.noise_selection,agent.config['noise_bound'])
                        action=decode(selected)
                        delta=(action-baseline)[:,arms]/cached['scale']
                        edit=selected-x['reference']
                        window=edit_window(agent.noise_selection)
                        active_edit=edit[window[0]:window[1]] if window is not None else edit
                        score=dict(**direction(delta[active],target[active]),
                            noise_delta_rms=float(np.sqrt(np.mean(active_edit**2))),noise_delta_abs=float(abs(edit).max()),
                            action_delta_rms_rad=float(np.sqrt(np.mean((action-baseline)[:,arms]**2))),
                            action_delta_max_rad=float(np.abs((action-baseline)[:,arms]).max()))
                        if human is not None:
                            score.update(human_action_rmse_rad=float(np.sqrt(np.mean((action[:,arms][active]-human[active])**2))),
                                human_action_normalized_rmse=float(np.sqrt(np.mean((delta[active]-target[active])**2))),
                                gaussian_human_rmse_rad=float(np.sqrt(np.mean((baseline[:,arms][active]-human[active])**2))))
                        if sample is None: mean_policy=score
                        else: samples.append(score)
                    probes.append(dict(case_id=case['case_id'],decoder_replay_error=decoder_error,samples=samples,
                        mean_policy=mean_policy,human_active_steps=int(active.sum()),
                        mean={key:float(np.mean([s[key] for s in samples])) for key in samples[0]}))
                summary={key:float(np.mean([p['mean'][key] for p in probes])) for key in probes[0]['mean']}
                summary['positive_error_reduction_windows']=sum(p['mean']['error_reduction']>0 for p in probes)
                summary['action_delta_max_rad_observed']=max(s['action_delta_max_rad'] for p in probes for s in p['samples'])
                summary['noise_delta_rms_max_observed']=max(s['noise_delta_rms'] for p in probes for s in p['samples'])
                summary['noise_delta_abs_max_observed']=max(s['noise_delta_abs'] for p in probes for s in p['samples'])
                report['models'][name]=dict(checkpoint=spec,critic_updates=saved['updates'],actor_updates=saved['cost_actor_updates'],
                    full_buffer=full,probe_summary=summary,probes=probes)
                if cfg.get('evaluate_mean_policy', False):
                    report['models'][name]['mean_policy_summary']={
                        key:float(np.mean([p['mean_policy'][key] for p in probes])) for key in probes[0]['mean_policy']}
                (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
                print(json.dumps(dict(model=name,full_buffer=full,probe_summary=summary)),flush=True)
    finally:
        fixed.executor.shutdown();frozen.client._ws.close()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    cfg=load_settings(parser.parse_args().config)
    os.environ['CUDA_VISIBLE_DEVICES']=str(cfg['physical_gpu']) if cfg['device'].startswith('cuda') else ''
    run(cfg)


if __name__=='__main__':main()
