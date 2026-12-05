"""Validate teacher scope, physical policy corrections and failure-target coverage.

Freeze recorded checkpoints and factual HIL windows. CPU preparation scores
matched controls; isolated frozen-VLA workers compare decoded actions and test
scope-only inversion. This entry never publishes commands or trains RL weights.
Input: --config with immutable data/models, decoder and finite validation budget.
Output: per-window NPZ/JSON, failure audit and a training-data diagnostic report.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from process.runtime_checks import load_settings, sha256

ARMS = [0,1,2,3,4,5,7,8,9,10,11,12]


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def identity(cfg):return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()


def normalize(a,norm):
    low,high=(np.asarray(norm[k],np.float32)[:14] for k in ['q01','q99'])
    return (a-low)/(high-low+1e-6)*2-1


def controls(reference,delta,rng,count,absolute_limit=None):
    result=[];rms=float(np.sqrt(np.mean(delta[5:13].astype(np.float64)**2)))
    for _ in range(count):
        for attempt in range(10000):
            d=rng.standard_normal((8,32)).astype(np.float32)
            d*=rms/max(float(np.sqrt(np.mean(d.astype(np.float64)**2))),1e-20)
            if absolute_limit is None or float(abs(d).max())<=absolute_limit+1e-6:break
        else:raise ValueError('Cannot sample a feasible matched-RMS control')
        z=reference.copy();z[5:13]+=d;result.append(z)
    return result


def prepare(cfg):
    import torch
    from process.r1lite_dsrl import R1LiteDSRL
    from process.noise_selection import condition_observation,select_noise_tensor
    torch.set_num_threads(cfg['cpu_threads'])
    os.sched_setaffinity(0,set(cfg['cpu_cpus']))
    out=Path(cfg['output']);path=out/'prepared/manifest.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['config_sha256']!=identity(cfg):raise ValueError('Validation configuration changed')
        return saved
    state=torch.load(cfg['data_checkpoint'],map_location='cpu',weights_only=False)
    rows=state['demo_replay'];selected=rows
    if cfg['max_windows'] is not None and len(rows)>cfg['max_windows']:
        # Chronological quantiles, independent of model scores and errors.
        selected=[rows[i] for i in np.unique(np.rint(np.linspace(0,len(rows)-1,cfg['max_windows'])).astype(int))]
    norm=json.loads(Path(cfg['norm_stats']).read_text())['norm_stats']['actions']
    cases=[];observations=[]
    for i,row in enumerate(selected):
        ep=Path(cfg['data_replay_root'])/row.episode_id
        case_id=f'{row.episode_id}-{row.step_in_episode:06d}'
        src=ep/'hil-inversion/sources'/f'{case_id}.npz'
        label=ep/'hil-inversion/labels'/f'{case_id}.npz'
        result=json.loads(label.with_suffix('.json').read_text())
        assert result['accepted'] and sha256(src)==result['source_sha256'] and sha256(label)==result['sha256']
        with np.load(src,allow_pickle=False) as x:prefix=x['original_prefix'].copy();ref=x['reference'].copy()
        with np.load(label,allow_pickle=False) as x:teacher=x['noise'].copy()
        np.testing.assert_allclose(teacher,row.action*state['config']['noise_bound'],rtol=1e-6,atol=1e-6)
        recorded=dict(row.obs);rtc=row.obs['rtc_prefix'].copy()
        if len(prefix):rtc[:70]=normalize(prefix,norm).ravel()
        recorded['rtc_prefix']=rtc
        observations.extend([row.obs,recorded])
        cases.append(dict(case_id=case_id,episode_id=row.episode_id,step_in_episode=row.step_in_episode,
            source=str(src),source_sha256=sha256(src),teacher_file=str(label),teacher_sha256=sha256(label),
            reference=ref,teacher=teacher))
    features={key:np.stack([obs[key] for obs in observations]).astype(np.float32) for key in observations[0]}
    references=np.stack([c['reference'] for c in cases for _ in range(2)])
    proposals={};critics={};rng=np.random.default_rng(cfg['seed'])
    for name,spec in cfg['models'].items():
        saved=torch.load(spec['checkpoint'],map_location='cpu',weights_only=False)
        if sha256(spec['checkpoint'])!=spec['sha256']:raise ValueError('Model checkpoint changed')
        with R1LiteDSRL(None,None,saved['config'],'cpu') as agent:
            agent.load_checkpoint(spec['checkpoint']);agent.actor.eval();agent.algorithm.critic.eval()
            generated=[]
            with torch.inference_mode(),torch.random.fork_rng():
                for start in range(0,len(observations),cfg['cpu_batch_size']):
                    obs={k:torch.tensor(v[start:start+cfg['cpu_batch_size']]) for k,v in features.items()}
                    ref=torch.tensor(references[start:start+cfg['cpu_batch_size']])
                    condition=condition_observation(obs,ref,agent.noise_selection)
                    values=[]
                    torch.manual_seed(cfg['seed']+start)
                    raw=agent.actor.act(condition,deterministic=True)[0]/agent.config['noise_bound']
                    values.append(select_noise_tensor(raw,ref,agent.noise_selection,agent.config['noise_bound'])*agent.config['noise_bound'])
                    for _ in range(cfg['actor_samples']):
                        raw=agent.actor.action_log_prob(condition)[0]
                        values.append(select_noise_tensor(raw,ref,agent.noise_selection,agent.config['noise_bound'])*agent.config['noise_bound'])
                    generated.append(torch.stack(values,dim=1).numpy())
            proposals[name]=np.concatenate(generated)
            critics[name]=saved['config']
    prepared=[]
    for i,c in enumerate(cases):
        reference,teacher=c.pop('reference'),c.pop('teacher');scoped=reference.copy();scoped[5:13]=teacher[5:13]
        names=['reference','teacher_full','teacher_scoped']
        arrays=[np.stack([reference]*2),np.stack([teacher]*2),np.stack([scoped]*2)]
        randoms=controls(reference,teacher-reference,rng,cfg['random_samples'])
        for j,z in enumerate(randoms):names.append(f'random_teacher_{j}');arrays.append(np.stack([z]*2))
        for name,value in proposals.items():
            for j in range(1+cfg['actor_samples']):
                names.append(f'{name}_mean' if j==0 else f'{name}_sample{j-1}');arrays.append(value[2*i:2*i+2,j])
            pair=[controls(reference,value[2*i+view,0]-reference,rng,cfg['random_samples'],cfg['actor_abs_limit']) for view in range(2)]
            for j in range(cfg['random_samples']):names.append(f'{name}_random_{j}');arrays.append(np.stack([pair[0][j],pair[1][j]]))
        noises=np.stack(arrays,axis=1) # [queue view, noise variant, H50, 32]
        target=out/'prepared'/f'{c["case_id"]}.npz';target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,noises=noises,**{k:v[2*i:2*i+2] for k,v in features.items()})
        prepared.append(dict(**c,file=str(target),sha256=sha256(target)))
    q_values={}
    for name,spec in cfg['models'].items():
        with R1LiteDSRL(None,None,critics[name],'cpu') as agent:
            agent.load_checkpoint(spec['checkpoint']);agent.algorithm.critic.eval();scores=[]
            with torch.inference_mode():
                for i,c in enumerate(prepared):
                    with np.load(c['file']) as x:
                        z=x['noises'];obs={k:torch.tensor(np.repeat(x[k],len(names),axis=0)) for k in features}
                    ref=torch.tensor(np.repeat(references[2*i:2*i+2],len(names),axis=0))
                    values=agent.algorithm._values(agent.algorithm.critic,obs,torch.tensor(z.reshape(-1,50,32))/agent.config['noise_bound'],reference=ref).mean(1)
                    scores.append(values.reshape(2,len(names)).numpy())
            q_values[name]=np.stack(scores).tolist()
    failure=[]
    for scope in cfg['failure_replay_roots']:
        for p in Path(scope).glob('*/cost-summary.json'):
            summary=json.loads(p.read_text())
            if summary['operator_success']:continue
            with np.load(p.parent/'cost-labels.npz') as x:
                mc=x['cost_mc'];valid=np.isfinite(mc);count=int((mc[valid]>=1-1e-7).sum())
                failure.append(dict(source=str(p.parent),steps=len(mc),failure_reached_steps=count,
                    reached_fraction=count/max(int(valid.sum()),1),event_ends=int(x['event_end'].sum())))
    manifest=dict(config_sha256=identity(cfg),cases=prepared,variants=names,views=['teacher_queue','recorded_queue'],
        critic_values=q_values,failure_coverage=failure,training_data_not_holdout=True,
        data_checkpoint_sha256=sha256(cfg['data_checkpoint']),network_updates=0,robot_commands=0)
    write(path,manifest)
    print(json.dumps(dict(event='CPU_prepared',windows=len(cases),variants=len(names),failure_episodes=len(failure))),flush=True)
    return manifest


def decode_worker(cfg,rank):
    import torch
    from denserl.training.torch_backend import TorchBackend
    from denserl.training.online_runtime import FrozenOnlineInputs
    from core.app.handlers.imaging import prepare_reference_observation
    from process.noise_inversion import refine_noise_batch
    out=Path(cfg['output']);manifest=json.loads((out/'prepared/manifest.json').read_text())
    torch.set_num_threads(cfg['decoder_threads'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    backend=TorchBackend(cfg['vla_checkpoint'],assets_dir=cfg['assets_dir'],device='cuda:0',delay=5,seed=cfg['seed'],denoise_steps=cfg['denoise_steps'])
    backend.actor.model.requires_grad_(False)
    write(out/f'worker-{rank}-ready.json',dict(pid=os.getpid()))
    norm=json.loads(Path(cfg['norm_stats']).read_text())['norm_stats']['actions']
    scale=torch.tensor((np.asarray(norm['q99'])[ARMS]-np.asarray(norm['q01'])[ARMS]+1e-6)/2,device='cuda:0',dtype=torch.float32)
    failed_refits=0;results=[]
    for index in range(rank,len(manifest['cases']),len(cfg['physical_gpus'])):
        c=manifest['cases'][index];target_file=out/'decoded'/f'{c["case_id"]}.npz'
        if target_file.exists():
            with np.load(target_file,allow_pickle=False) as cached:
                if str(cached['config_sha256']) != identity(cfg):raise ValueError('Decoded cache configuration changed')
            continue
        if sha256(c['source']) != c['source_sha256'] or sha256(c['file']) != c['sha256']:raise ValueError('Validation window changed')
        with np.load(c['source'],allow_pickle=False) as x:data={k:x[k].copy() for k in x.files}
        with np.load(c['file'],allow_pickle=False) as x:noises=x['noises'].copy()
        raw=dict(state=data['state'],prompt=cfg['task'],images={k:dict(encoding='array',data=data[k]) for k in ['cam_high','cam_left_wrist','cam_right_wrist']},_reference_image_transform=dict(convert_bgr_to_rgb=True,height=360,width=640,resize_pad=False,image_layout='hwc'))
        obs,_=backend._transform_obs(FrozenOnlineInputs.flat(prepare_reference_observation(raw)))
        with torch.no_grad():_,mask,kv,_=backend.actor.prepare_observation(obs)
        predictions=[];prefixes=[]
        for view,key in enumerate(['prefix','original_prefix']):
            d=len(data[key]);prefix=None
            if d:
                prefix=torch.zeros(d,32,device='cuda:0');prefix[:,:14]=torch.tensor(backend.normalize_actions(data[key]),device='cuda:0')
            prefixes.append(prefix)
            decoded=[]
            with torch.no_grad():
                for start in range(0,len(noises[view]),cfg['decode_batch_size']):
                    z=torch.tensor(noises[view,start:start+cfg['decode_batch_size']],device='cuda:0');n=len(z)
                    cache=type(kv).from_batch_splits([kv]*n)
                    plan=backend.actor.sample_prepared(z,prefix,mask.expand(n,-1),cache,cfg['denoise_steps'])
                    decoded.append(plan[:,d:d+8,ARMS].float().cpu().numpy())
            predictions.append(np.concatenate(decoded))
        # Full/scoped teacher admission uses exact serving batch1.
        exact=[]
        with torch.no_grad():
            for name in ['teacher_full','teacher_scoped']:
                z=torch.tensor(noises[0,manifest['variants'].index(name)][None],device='cuda:0');prefix=prefixes[0];d=0 if prefix is None else len(prefix)
                exact.append(backend.actor.sample_prepared(z,prefix,mask,kv,cfg['denoise_steps'])[0,d:d+8,ARMS].float().cpu().numpy())
        target=torch.tensor(backend.normalize_actions(data['executed_actions'])[:,ARMS],device='cuda:0')
        valid=torch.tensor(data['executed_mask'],device='cuda:0',dtype=torch.bool)
        error=(torch.tensor(exact[1],device='cuda:0')-target)*scale
        bad=float(error[valid].square().mean().sqrt())>cfg['qc_rmse_rad'] or float(error[valid].abs().max())>cfg['qc_max_rad']
        refit=np.full_like(exact[1],np.nan);refit_steps=0
        if bad and failed_refits<cfg['refit_windows_per_gpu']:
            reference=torch.tensor(data['reference'][None],device='cuda:0');initial=torch.tensor(noises[0,manifest['variants'].index('teacher_scoped')][None],device='cuda:0')
            edit=torch.zeros_like(reference);edit[:,5:13]=1
            def grad_decode(z):
                selected=reference+edit*(z-reference)
                plan=backend.actor._sample_cached.__wrapped__(backend.actor,selected,prefixes[0],mask,kv,cfg['denoise_steps'])
                d=0 if prefixes[0] is None else len(prefixes[0]);return plan[:,d:d+8,ARMS]
            z,counts=refine_noise_batch(grad_decode,initial,target[None],scale,valid[None],iterations=cfg['refit_steps'],learning_rate=cfg['refit_lr'],fit_thresholds=dict(max_rmse_rad=cfg['qc_rmse_rad'],max_error_rad=cfg['qc_max_rad']))
            with torch.no_grad():refit=grad_decode(z)[0].float().cpu().numpy()
            refit_steps=int(counts[0]);failed_refits+=1
        target_file.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target_file,config_sha256=identity(cfg),predictions=np.stack(predictions),exact_teacher=np.stack(exact),target_normalized=target.cpu().numpy(),observed=data['executed_mask'],scale=scale.cpu().numpy(),refit=refit,refit_steps=refit_steps)
        print(json.dumps(dict(gpu=cfg['physical_gpus'][rank],case=index,masked_failed=bad,refit_steps=refit_steps)),flush=True)
    write(out/f'worker-{rank}-done.json',dict(done=True,refits=failed_refits))


def analyze(cfg):
    out=Path(cfg['output']);m=json.loads((out/'prepared/manifest.json').read_text());stats=[];errors={}
    for c in m['cases']:
        with np.load(out/'decoded'/f'{c["case_id"]}.npz') as x:
            target=x['target_normalized'];mask=x['observed'];scale=x['scale']
            exact=(x['exact_teacher']-target)*scale
            rms=np.sqrt(np.mean(exact[:,mask]**2,axis=(1,2)));maximum=np.max(abs(exact[:,mask]),axis=(1,2))
            entry=dict(case_id=c['case_id'],full_rmse=float(rms[0]),scoped_rmse=float(rms[1]),full_pass=bool(rms[0]<=cfg['qc_rmse_rad'] and maximum[0]<=cfg['qc_max_rad']),scoped_pass=bool(rms[1]<=cfg['qc_rmse_rad'] and maximum[1]<=cfg['qc_max_rad']),refit_steps=int(x['refit_steps']))
            if np.isfinite(x['refit']).all():
                e=(x['refit']-target)*scale;entry['refit_rmse']=float(np.sqrt(np.mean(e[mask]**2)));entry['refit_pass']=bool(entry['refit_rmse']<=cfg['qc_rmse_rad'] and abs(e[mask]).max()<=cfg['qc_max_rad'])
            stats.append(entry)
            for view,label in enumerate(m['views']):
                e=(x['predictions'][view]-target)*scale;h=(target-x['predictions'][view,0])*scale
                for j,name in enumerate(m['variants']):
                    residual=e[j,mask];delta=(x['predictions'][view,j]-x['predictions'][view,0])*scale;hv=h[mask].ravel();dv=delta[mask].ravel()
                    errors.setdefault(label,{}).setdefault(name,[]).append(dict(episode=c['episode_id'],sse=float((residual**2).sum()),n=int(residual.size),cos=float(hv@dv/(np.linalg.norm(hv)*np.linalg.norm(dv)+1e-15))))
    aggregates={}
    for view,variants in errors.items():
        aggregates[view]={}
        baseline=sum(x['sse'] for x in variants['reference'])
        for name,values in variants.items():
            sse=sum(x['sse'] for x in values);count=sum(x['n'] for x in values)
            aggregates[view][name]=dict(pooled_rmse_rad=float(np.sqrt(sse/count)),pooled_mse_improvement_pct=100*(1-sse/max(baseline,1e-30)),mean_cosine=float(np.mean([x['cos'] for x in values])))
    rankings={}
    names=m['variants'];teacher=names.index('teacher_full');scoped=names.index('teacher_scoped');ref=names.index('reference');random=[i for i,k in enumerate(names) if k.startswith('random_teacher_')]
    for model,values in m['critic_values'].items():
        v=np.array(values);rankings[model]={}
        for i,view in enumerate(m['views']):
            q=v[:,i];rankings[model][view]=dict(teacher_lt_reference=float((q[:,teacher]<q[:,ref]).mean()),teacher_lt_matched_random=float((q[:,teacher,None]<q[:,random]).mean()),teacher_full_scoped_max_difference=float(abs(q[:,teacher]-q[:,scoped]).max()))
            for actor_name in cfg['models']:
                mean=names.index(f'{actor_name}_mean');randoms=[j for j,k in enumerate(names) if k.startswith(f'{actor_name}_random_')]
                rankings[model][view][f'{actor_name}_lt_matched_random']=float((q[:,mean,None]<q[:,randoms]).mean())
    report=dict(scope='training_data_not_holdout; local action error is not autonomous success',windows=len(stats),teacher_scope=dict(full_pass=sum(x['full_pass'] for x in stats),masked_pass=sum(x['scoped_pass'] for x in stats),full_rmse_mean=float(np.mean([x['full_rmse'] for x in stats])),masked_rmse_mean=float(np.mean([x['scoped_rmse'] for x in stats])),refits=sum('refit_pass' in x for x in stats),refits_pass=sum(x.get('refit_pass',False) for x in stats)),critic_rankings=rankings,physical_action_errors=aggregates,failure_coverage=m['failure_coverage'],per_window=stats,network_updates=0,robot_commands=0)
    write(out/'per_window_errors.json',errors)
    write(out/'report.json',report);return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True,type=Path);parser.add_argument('--cpu-only',action='store_true');parser.add_argument('--worker-rank',type=int)
    args=parser.parse_args();cfg=load_settings(args.config)
    if args.worker_rank is not None:
        rank=args.worker_rank;os.environ.update(CUDA_VISIBLE_DEVICES=str(cfg['physical_gpus'][rank]),EXPO_COMPILE_MODE='',EXPO_COMPILE_PREFIX='0');os.sched_setaffinity(0,set(cfg['worker_cpus'][rank]));sys.path[:0]=[str(Path(cfg['dense_root'])/'src'),str(Path(cfg['dense_root'])/'client/src')];decode_worker(cfg,rank);return
    prepare(cfg)
    if args.cpu_only:return
    workers=[];out=Path(cfg['output'])
    for rank,gpu in enumerate(cfg['physical_gpus']):
        worker=subprocess.Popen([cfg['runtime_python'],'-m','process.validate_hil_policy','--config',str(args.config.resolve()),'--worker-rank',str(rank)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)));workers.append(worker)
        marker=out/f'worker-{rank}-ready.json'
        while True:
            if marker.exists() and json.loads(marker.read_text())['pid']==worker.pid:break
            if worker.poll() is not None:raise RuntimeError('Validation worker exited during startup')
            time.sleep(.2)
    codes=[w.wait() for w in workers]
    if any(codes):raise RuntimeError(f'Decoder validation failed: {codes}')
    analyze(cfg)


if __name__=='__main__':main()
