"""Recover human teacher noise in parallel batches through the frozen RTC decoder.

Each GPU owns a disjoint shard. Batched contexts retain independent observations,
RTC prefixes, masks and noise-Adam states; forward error controls admission.
Input: --config with prepared factual sources, physical GPUs and finite budgets.
Output: atomic per-window labels, worker reports and one merged manifest; no robot.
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


def write_json(path,value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n'); temporary.replace(path)


def fit_dict(rmse,maximum,accepted,thresholds):
    return dict(accepted=bool(accepted),rmse_rad=float(rmse),max_error_rad=float(maximum),
                max_rmse_rad=thresholds['max_rmse_rad'],max_allowed_error_rad=thresholds['max_error_rad'])


class FrozenBatchInverter:
    def __init__(self,cfg):
        import torch
        from denserl.training.torch_backend import TorchBackend
        self.cfg = cfg
        torch.set_num_threads(cfg['torch_num_threads'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.backend = TorchBackend(cfg['checkpoint'],assets_dir=cfg['assets_dir'],device='cuda:0',
            delay=5,seed=cfg['seed'],denoise_steps=cfg['denoise_steps'])
        self.backend.actor.model.requires_grad_(False)
        self.arms = [0,1,2,3,4,5,7,8,9,10,11,12]
        norm = json.loads((Path(cfg['assets_dir'])/'norm_stats.json').read_text())['norm_stats']['actions']
        self.scale = torch.tensor((np.asarray(norm['q99'])[self.arms]-np.asarray(norm['q01'])[self.arms]+1e-6)/2,
                                  device='cuda:0',dtype=torch.float32)

    def invert(self,cases):
        import torch
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
        from denserl.training.online_runtime import FrozenOnlineInputs
        from core.app.handlers.imaging import prepare_reference_observation
        from process.noise_inversion import inverse_euler,decode_euler,batch_fit,refine_noise_batch
        cfg,backend,arms = self.cfg,self.backend,self.arms
        began = time.monotonic()
        sources,observations = [],[]
        for case in cases:
            if sha256(case['file']) != case['sha256']:
                raise ValueError('Prepared factual source changed')
            with np.load(case['file'],allow_pickle=False) as source:
                x = {key:source[key].copy() for key in source.files}
            sources.append(x)
            raw = dict(state=x['state'],prompt=cfg['task'],images={key:dict(encoding='array',data=x[key])
                for key in ['cam_high','cam_left_wrist','cam_right_wrist']},
                _reference_image_transform=dict(convert_bgr_to_rgb=True,height=360,width=640,
                                               resize_pad=False,image_layout='hwc'))
            obs,_ = backend._transform_obs(FrozenOnlineInputs.flat(prepare_reference_observation(raw)))
            observations.append(obs)
        delay = len(sources[0]['prefix'])
        if any(len(x['prefix']) != delay for x in sources):
            raise ValueError('A batch must share the RTC prefix length')
        batch = len(cases)
        with torch.no_grad():
            # Prefill at serving's batch1 for both numerical identity and low
            # activation memory, then merge only its immutable KV cache.
            contexts = [backend.actor.prepare_observation(obs) for obs in observations]
            masks = [value[1] for value in contexts]
            caches = [value[2] for value in contexts]
            mask = torch.cat(masks,dim=0)
            kv = type(caches[0]).from_batch_splits(caches)
            # These are exactly the step-invariant attention tensors used by
            # serving, prepared once per batch rather than once per flow step.
            horizon = cfg['model_horizon']
            suffix_pad = torch.ones(batch,horizon,device='cuda:0',dtype=torch.bool)
            suffix_att = torch.zeros(batch,horizon,device='cuda:0',dtype=torch.int64)
            suffix_att[:,0] = 1
            attention = torch.cat([mask[:,None,:].expand(batch,horizon,-1),
                                   make_att_2d_masks(suffix_pad,suffix_att)],dim=2)
            attention = backend.actor.model._prepare_attention_masks_4d(attention)
            positions = mask.sum(-1)[:,None]+suffix_pad.cumsum(-1)-1
            def velocity(z,t):
                return backend.actor._denoise_step_traced(z,t,kv,attention,positions)
            def padded_prefix(key):
                if not delay:return None
                value = torch.zeros(batch,delay,32,device='cuda:0')
                value[:,:,:14] = torch.as_tensor(backend.normalize_actions(np.stack([x[key] for x in sources])),device='cuda:0')
                return value
            recorded = torch.as_tensor(np.stack([x['recorded_selected'] for x in sources]),device='cuda:0')
            reference = torch.as_tensor(np.stack([x['reference'] for x in sources]),device='cuda:0')
            original_prefix = padded_prefix('original_prefix')
            prefix = padded_prefix('prefix')
            recorded_target = torch.as_tensor(backend.normalize_actions(np.stack([
                x['recorded_actions'] for x in sources]))[:,:,arms],device='cuda:0')
            full = torch.ones(batch,8,device='cuda:0',dtype=torch.bool)
            def serial_predictions(noises,prefixes):
                return torch.cat([backend.actor.sample_prepared(noises[i:i+1],
                    None if prefixes is None else prefixes[i],masks[i],caches[i],cfg['denoise_steps'])
                    for i in range(batch)],dim=0)[:,delay:delay+8,arms]
            original = serial_predictions(recorded,original_prefix)
            source_fit = batch_fit(original,recorded_target,self.scale,full,cfg['source_fit'])
            baseline,velocities = decode_euler(velocity,recorded,prefix,cfg['denoise_steps'],trace=True)
            target = torch.as_tensor(backend.normalize_actions(np.stack([
                x['executed_actions'] for x in sources]))[:,:,arms],device='cuda:0')
            observed = torch.as_tensor(np.stack([x['executed_mask'] for x in sources]),device='cuda:0',dtype=torch.bool)
            if not observed.any(1).all():raise ValueError('Every teacher needs observed new-block actions')
            terminal = baseline.clone()
            terminal[:,delay:delay+8,arms] = torch.where(observed[...,None],target,baseline[:,delay:delay+8,arms])
            best = recorded.clone()
            best_rmse = torch.full((batch,),float('inf'),device='cuda:0')
            pending = torch.ones(batch,device='cuda:0',dtype=torch.bool)
            attempts = [[] for _ in cases]
            for iterations in cfg['fixed_point_iterations']:
                noise = inverse_euler(velocity,terminal,steps=cfg['denoise_steps'],
                    fixed_point_iterations=iterations,prefix=prefix,reference=reference,
                    original_noise=recorded,forward_velocities=velocities)
                prediction,_ = decode_euler(velocity,noise,prefix,cfg['denoise_steps'])
                fit = batch_fit(prediction[:,delay:delay+8,arms],target,self.scale,observed,cfg['optimization_fit'])
                values = [x.cpu().numpy() for x in fit]
                for index in np.flatnonzero(pending.cpu().numpy()):
                    attempts[index].append(dict(fixed_point_iterations=iterations,
                        **fit_dict(*(x[index] for x in values),cfg['optimization_fit'])))
                better = pending & ((fit[0] < best_rmse) | fit[2])
                best[better] = noise[better]; best_rmse[better] = fit[0][better]
                pending &= ~fit[2]
                if not pending.any():break
            refinement_steps = torch.zeros(batch,device='cuda:0',dtype=torch.long)
            if pending.any():
                def differentiable_decode(z):
                    plan,_ = decode_euler(velocity,z,prefix,cfg['denoise_steps'])
                    return plan[:,delay:delay+8,arms]
                with torch.enable_grad():
                    best,refinement_steps = refine_noise_batch(differentiable_decode,best,target,self.scale,observed,
                        iterations=cfg['refinement']['iterations'],learning_rate=cfg['refinement']['learning_rate'],
                        fit_thresholds=cfg['optimization_fit'])
            # Admission always uses the actual serving batch1 decoder, so GEMM
            # rounding under a larger optimization batch cannot falsify a label.
            prediction = serial_predictions(best,prefix)
            fit = batch_fit(prediction,target,self.scale,observed,cfg['target_fit'])
            source_values,target_values = [[x.cpu().numpy() for x in value] for value in [source_fit,fit]]
            delta = best-reference
            noises,predictions,targets,scales = [x.cpu().numpy() for x in [best,prediction,target,self.scale]]
            rms = delta.square().mean((1,2)).sqrt().cpu().numpy()
            maxima = delta.abs().amax((1,2)).cpu().numpy()
            counts = refinement_steps.cpu().numpy()
        results = []
        for index,(case,x) in enumerate(zip(cases,sources,strict=True)):
            output = Path(cfg['output']); label = output/(case['case_id']+'.npz')
            np.savez_compressed(label,noise=noises[index],predicted_normalized=predictions[index],
                                target_normalized=targets[index],observed=x['executed_mask'],scale=scales)
            result = dict(case_id=case['case_id'],episode_id=case['episode_id'],step_in_episode=case['step_in_episode'],
                source_sha256=case['sha256'],config_sha256=identity(cfg),
                accepted=bool(source_values[2][index] and target_values[2][index]),
                source_fit=fit_dict(*(v[index] for v in source_values),cfg['source_fit']),
                target_fit=fit_dict(*(v[index] for v in target_values),cfg['target_fit']),
                attempts=attempts[index],refinement_steps=int(counts[index]),noise_delta_rms=float(rms[index]),
                noise_delta_max=float(maxima[index]),noise_projected=False,file=str(label),sha256=sha256(label),
                seconds=(time.monotonic()-began)/batch,batch_size=batch,batch_seconds=time.monotonic()-began)
            write_json(output/(case['case_id']+'.json'),result); results.append(result)
        return results


def identity(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()


def source_manifest(cfg):
    manifest = json.loads(Path(cfg['source_manifest']).read_text())
    if manifest['checkpoint_sha256'] != cfg['source_checkpoint_sha256']:
        raise ValueError('Prepared sources differ from the approved factual checkpoint')
    return manifest


def run_worker(cfg,rank):
    import torch
    from tqdm import tqdm
    manifest = source_manifest(cfg)
    output = Path(cfg['output']); output.mkdir(parents=True,exist_ok=True)
    assigned = manifest['cases'][rank::len(cfg['physical_gpus'])]
    results,pending = [],[]
    for case in assigned:
        path = output/(case['case_id']+'.json')
        if path.exists():
            result = json.loads(path.read_text())
            if result['config_sha256'] != identity(cfg) or result['source_sha256'] != case['sha256']:
                raise ValueError('Cached inversion configuration/source changed')
            if sha256(result['file']) != result['sha256']:raise ValueError('Cached noise changed')
            results.append(result)
        else:pending.append(case)
    inverter = FrozenBatchInverter(cfg) if pending else None
    write_json(output/f'worker-{rank:03d}-ready.json',dict(pid=os.getpid(),config_sha256=identity(cfg)))
    groups = {}
    for case in pending:
        with np.load(case['file'],allow_pickle=False) as x:delay=len(x['prefix'])
        groups.setdefault(delay,[]).append(case)
    for cases in groups.values():
        for start in tqdm(range(0,len(cases),cfg['batch_size']),desc=f'GPU{cfg["physical_gpus"][rank]} inversion',mininterval=10):
            batch = cases[start:start+cfg['batch_size']]
            rows = inverter.invert(batch); results.extend(rows)
            print(json.dumps(dict(physical_gpu=cfg['physical_gpus'][rank],completed=len(results),total=len(assigned),
                batch_size=len(rows),batch_seconds=rows[0]['batch_seconds'],accepted=sum(x['accepted'] for x in rows))),flush=True)
    report = dict(physical_gpu=cfg['physical_gpus'][rank],cases=results,
                  peak_memory_bytes=torch.cuda.max_memory_allocated() if pending else 0)
    write_json(output/f'worker-{rank:03d}.json',report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--worker-rank',type=int)
    args = parser.parse_args();cfg=load_settings(args.config)
    if cfg['format'] != 'dsrl_frozen_hil_noise_inversion_v2' or cfg['batch_size'] < 1:
        raise ValueError('Explicit batched inversion configuration required')
    if args.worker_rank is None:
        manifest = source_manifest(cfg)
        output = Path(cfg['output']);output.mkdir(parents=True,exist_ok=True)
        processes = []
        for rank,gpu in enumerate(cfg['physical_gpus']):
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
            command = [cfg['runtime_python'],'-m','process.invert_hil_noise','--config',str(args.config.resolve()),'--worker-rank',str(rank)]
            print(json.dumps(dict(event='worker_loading',physical_gpu=gpu)),flush=True)
            processes.append(subprocess.Popen(command,env=env))
            # A CPU FP32 model plus loading state can temporarily use ~15 GiB.
            # Stagger that phase; GPU computation overlaps the next GPU's load.
            ready = output/f'worker-{rank:03d}-ready.json'
            while True:
                if ready.exists():
                    value = json.loads(ready.read_text())
                    if value['pid'] == processes[-1].pid and value['config_sha256'] == identity(cfg):break
                if processes[-1].poll() is not None:
                    if processes[-1].returncode:raise RuntimeError('GPU worker failed during loading')
                    break
                time.sleep(.2)
            print(json.dumps(dict(event='worker_ready',physical_gpu=gpu)),flush=True)
        codes = [process.wait() for process in processes]
        if any(codes):raise RuntimeError(f'Inversion workers failed: {codes}')
        reports = [json.loads((output/f'worker-{rank:03d}.json').read_text()) for rank in range(len(processes))]
        cases = {row['case_id']:row for report in reports for row in report['cases']}
        if len(cases) != len(manifest['cases']):raise ValueError('Incomplete/duplicate inversion shards')
        ordered = [cases[row['case_id']] for row in manifest['cases']]
        write_json(output/'manifest.json',dict(format='dsrl_hil_noise_labels_v1',source_manifest=cfg['source_manifest'],
            source_manifest_sha256=sha256(cfg['source_manifest']),checkpoint_sha256=manifest['checkpoint_sha256'],
            cases=ordered,accepted=sum(row['accepted'] for row in ordered),physical_gpus=cfg['physical_gpus'],
            worker_peak_memory_bytes=[r['peak_memory_bytes'] for r in reports],network_optimizer_updates=0,robot_actions_published=0))
        return
    rank = args.worker_rank
    gpu = cfg['physical_gpus'][rank]
    if os.environ.get('CUDA_VISIBLE_DEVICES',str(gpu)) != str(gpu):raise ValueError('Worker GPU mismatch')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),EXPO_COMPILE_MODE='',EXPO_COMPILE_PREFIX='0')
    if cfg.get('worker_cpus'):os.sched_setaffinity(0,set(cfg['worker_cpus'][rank]))
    sys.path[:0] = [str(Path(cfg['dense_root'])/'src'),str(Path(cfg['dense_root'])/'client/src')]
    run_worker(cfg,rank)


if __name__ == '__main__':main()
