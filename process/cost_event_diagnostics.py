"""Read-only C and noise-actor diagnostics on the first admitted online originals."""
import html
import json
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def render(agent, output, tag, max_originals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = {}
    for row in agent.buffer.get_all_transitions():
        if row.info is not None:
            groups.setdefault(row.episode_id, []).append(row)
    output = Path(output)
    directory = output/'val/vis'
    directory.mkdir(parents=True, exist_ok=True)
    algorithm = agent.algorithm
    modes = agent.actor.training, algorithm.critic.training, algorithm.critic_target.training
    agent.actor.eval(); algorithm.critic.eval(); algorithm.critic_target.eval()
    images, links = {}, []
    try:
        for original, rows in list(groups.items())[:max_originals]:
            device = algorithm.device
            obs = {k:torch.as_tensor(np.stack([r.obs[k] for r in rows]),device=device) for k in rows[0].obs}
            next_obs = {k:torch.as_tensor(np.stack([r.next_obs[k] for r in rows]),device=device) for k in rows[0].next_obs}
            noise = torch.as_tensor(np.stack([r.action for r in rows]),device=device)
            reference = algorithm._reference(rows) if algorithm.noise_selection is not None else None
            prediction = algorithm._values(algorithm.critic,obs,noise,reference=reference).mean(1).cpu().numpy()
            # SAC TD sampling in a diagnostic must not advance training RNG.
            devices = [device] if device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                td = algorithm.td_target(next_obs, [r.info for r in rows]).flatten().cpu().numpy()
            td[~np.array([r.info['cost_td_valid'] for r in rows])] = np.nan
            mc = np.array([r.info['cost_mc'] for r in rows])
            mean, log_std, kwargs = agent.actor.get_action_dist_params(algorithm._condition(obs, reference))
            current = agent.actor.action_dist.actions_from_params(mean,log_std,deterministic=True,**kwargs)
            if algorithm.noise_selection is not None:
                reference = torch.as_tensor(np.stack([r.info['noise_reference'] for r in rows]),
                                            device=device,dtype=current.dtype)
                current = algorithm._selected_noise(current,reference)
            difference = (current-noise).square().mean((1,2)).sqrt().cpu().numpy()
            rms = current.square().mean((1,2)).sqrt().cpu().numpy()
            steps = np.array([r.info['source_step'] for r in rows])
            clocks = np.array([r.info['source_clock'] for r in rows])
            unique = list(dict.fromkeys(clocks))
            figure, axes = plt.subplots(2*len(unique),1,figsize=(12,6*len(unique)),squeeze=False)
            for i, clock in enumerate(unique):
                ids = np.flatnonzero(clocks==clock)
                # Separate both source clocks and missing decision intervals.
                chunks = np.split(ids,np.flatnonzero(np.diff(steps[ids])!=8)+1)
                for n,selected in enumerate(chunks):
                    td_label = 'H8 current-policy TD target' if algorithm.sac_enabled else 'H8 SARSA target'
                    for values,label,color in ((prediction,'C prediction','tab:blue'),(mc,'MC target','tab:orange'),(td,td_label,'tab:green')):
                        axes[2*i,0].plot(steps[selected],values[selected],color=color,label=label if n==0 else None)
                    behavior = all(r.info.get('rl_action_kind') == 'recorded_behavior_with_human_assistance'
                                   for r in rows)
                    replay_label = ('actor vs factual behavior normalized noise RMS' if behavior else
                                    'actor vs replay normalized noise RMS (HIL teachers unbounded)'
                                    if agent.demo_buffer is not None else 'actor vs recorded normalized noise RMS')
                    axes[2*i+1,0].plot(steps[selected],difference[selected],label=replay_label if n==0 else None)
                    axes[2*i+1,0].plot(steps[selected],rms[selected],label='deterministic actor normalized noise RMS' if n==0 else None)
                for ax in axes[2*i:2*i+2,0]:
                    ax.legend();ax.grid(alpha=.2);ax.set_xlabel('actual source control step')
            figure.suptitle(f'{original} / critic {algorithm._n_updates} / actor {agent.actor_updates}\ntraining_data_not_holdout; noise curves are not physical-action residuals')
            figure.tight_layout()
            stem=f'{tag}_{original}'
            path=directory/(stem+'.png');figure.savefig(path,dpi=110);plt.close(figure)
            np.savez_compressed(directory/(stem+'.npz'),source_step=steps,clock_id=clocks,C=prediction,MC=mc,TD=td,
                                actor_noise_difference_rms=difference,actor_noise_rms=rms)
            images[original]=str(path);links.append(f'<li><a href="{path.name}">{html.escape(original)}</a></li>')
        (directory/(tag+'.html')).write_text('<!doctype html><meta charset="utf-8"><h1>training_data_not_holdout</h1><ul>'+''.join(links)+'</ul>')
        (directory/(tag+'.json')).write_text(json.dumps(dict(critic_step=algorithm._n_updates,
            actor_updates=agent.actor_updates,originals=list(images),data_scope='training_data_not_holdout',
            td_policy='current_actor' if algorithm.sac_enabled else 'behavior_sarsa'),indent=2)+'\n')
    finally:
        agent.actor.train(modes[0]);algorithm.critic.train(modes[1]);algorithm.critic_target.train(modes[2])
    return images
