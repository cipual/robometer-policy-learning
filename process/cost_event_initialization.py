"""Explicit model initialization for matched or independently restarted fixed-data replay."""
import copy
import math
import random

import numpy as np
import torch


def initialize_replay(state, agent, specification):
    """Derive a new configuration checkpoint, never pretend it is an unchanged resume."""
    if specification['kind'] == 'recorded_cost_replay_from_scratch_v1':
        return initialize_from_scratch(state, agent, specification)
    if specification['kind'] == 'actor_teacher_objective_adaptation_v1':
        return adapt_actor_teacher_objective(state, agent)
    if specification['kind'] != 'matched_cost_replay_v1':
        raise ValueError('Expected explicit matched replay initialization')
    previous, current = copy.deepcopy(state['config']), copy.deepcopy(agent.config)
    previous.pop('noise_selection_config', None); current.pop('noise_selection_config', None)
    if previous != current:
        raise ValueError('Matched replay may only change the noise selection contract')
    if not agent.algorithm.sac_enabled:
        raise ValueError('Matched noise replay requires SAC')
    actor_initialization = specification.get('actor_initialization', 'preserve')
    if actor_initialization not in ('preserve', 'fresh'):
        raise ValueError('Expected preserve or fresh actor initialization')
    fresh_actor = actor_initialization == 'fresh'
    temperature = specification['temperature']
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive initial temperature required')
    derived = dict(state, config=copy.deepcopy(agent.config), components=copy.deepcopy(state['components']))
    changed = []
    for name in ['actor', 'critic', 'critic_target']:
        target = getattr(agent.algorithm, name).state_dict()
        source = state['components'][name]
        if set(source)-set(target):
            raise ValueError('Existing checkpoint parameters were removed')
        weights = {}
        for key, value in target.items():
            if key not in source:
                if not key.endswith('reference_projection.weight'):
                    raise ValueError(f'Only reference projections can be added: {key}')
                changed.append(f'{name}.{key}')
                weights[key] = torch.zeros_like(value, device='cpu')
            else:
                if source[key].shape != value.shape:
                    raise ValueError(f'Existing checkpoint tensor shape changed: {key}')
                weights[key] = source[key].clone()
        derived['components'][name] = weights

    # Filter newly added projections, preserving the original parameter order and Adam moments.
    for name in ['actor', 'critic']:
        optimizer = derived['components'][name+'_optimizer']
        target_optimizer = getattr(agent.algorithm, name+'_optimizer')
        names = {id(p): k for k,p in getattr(agent.algorithm, name).named_parameters()}
        target_groups = target_optimizer.state_dict()['param_groups']
        groups, moments = [], {}
        for saved_group, target_group, target_ids in zip(optimizer['param_groups'], target_optimizer.param_groups,
                                                       target_groups, strict=True):
            existing = [p for p in target_group['params'] if names[id(p)] in state['components'][name]]
            if len(saved_group['params']) != len(existing):
                raise ValueError('Existing optimizer parameter count changed')
            ids = {id(p): key for p,key in zip(target_group['params'],target_ids['params'],strict=True)}
            for old_id, parameter in zip(saved_group['params'],existing,strict=True):
                if old_id in optimizer['state']:
                    moments[ids[id(parameter)]] = optimizer['state'][old_id]
            groups.append(dict(saved_group,params=target_ids['params']))
        derived['components'][name+'_optimizer'] = dict(state=moments,param_groups=groups)

    if fresh_actor:
        from process.r1lite_dsrl import R1LiteNoisePolicy
        devices = [agent.device] if agent.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(specification['seed'])
            policy = R1LiteNoisePolicy(None, agent.config, 'cpu')
        derived['components']['actor'] = policy.actor.state_dict()
        derived['components']['actor_optimizer'] = copy.deepcopy(agent.algorithm.actor_optimizer.state_dict())
        derived['components']['actor_optimizer']['state'] = {}
        derived['cost_actor_updates'] = 0

    derived['components']['log_ent_coef'] = torch.tensor(math.log(temperature), dtype=torch.float32)
    derived['components']['ent_coef_optimizer']['state'] = {}
    seed = specification['seed']
    derived.update(python_rng=random.Random(seed).getstate(), numpy_rng=np.random.RandomState(seed).get_state(),
                   torch_rng=torch.Generator().manual_seed(seed).get_state())
    if agent.device.type == 'cuda':
        derived['cuda_rng'] = torch.Generator(device=agent.device).manual_seed(seed).get_state()
    proof = dict(kind=specification['kind'], seed=seed, temperature=temperature,
                 added_zero_reference_projections=changed, preserved_actor_critic_weights=not fresh_actor,
                 preserved_actor_critic_adam=not fresh_actor, preserved_critic_weights=True,
                 preserved_critic_adam=True, actor_initialization=actor_initialization,
                 actor_optimizer_reset=fresh_actor, replay_mutated=False,
                 initial_critic_updates=state['updates'], initial_actor_updates=derived['cost_actor_updates'],
                 source_actor_updates=state['cost_actor_updates'],
                 source_config=state['config'], target_config=agent.config)
    return derived, proof


def adapt_actor_teacher_objective(state, agent):
    """Change only actor auxiliary supervision, preserving learned state and all RNG."""
    previous, current = copy.deepcopy(state['config']), copy.deepcopy(agent.config)
    old_teacher = previous['cost_event'].pop('teacher_supervision')
    new_teacher = current['cost_event'].pop('teacher_supervision')
    if previous != current or not old_teacher or not new_teacher:
        raise ValueError('Teacher adaptation may only change the actor auxiliary objective')
    if state['format'] != 'r1lite_dsrl_checkpoint_v1' or not agent.algorithm.sac_enabled:
        raise ValueError('Actor teacher adaptation requires an existing SAC checkpoint')
    derived = dict(state, config=copy.deepcopy(agent.config))
    proof = dict(kind='actor_teacher_objective_adaptation_v1',
                 source_teacher=old_teacher, target_teacher=new_teacher,
                 preserved_actor_critic_weights=True, preserved_actor_critic_adam=True,
                 preserved_temperature_and_Adam=True, preserved_training_RNG=True,
                 replay_mutated=False, initial_critic_updates=state['updates'],
                 initial_actor_updates=state['cost_actor_updates'])
    return derived, proof


def initialize_from_scratch(state, agent, specification):
    """Import facts, with independently seeded fresh C/target/actor and empty Adam."""
    from process.r1lite_dsrl import R1LiteDSRL

    if not agent.algorithm.sac_enabled:
        raise ValueError('Scratch cost replay requires SAC')
    if specification['actor_initialization'] != 'zero_delta_mean':
        raise ValueError('Scratch replay requires explicit zero delta mean initialization')
    temperature = specification['temperature']
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive initial temperature required')
    devices = [agent.device] if agent.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(specification['seed'])
        with R1LiteDSRL(None, None, agent.config, 'cpu') as fresh:
            # Zero policy mean, preserving the original finite SAC sampling variance.
            torch.nn.init.zeros_(fresh.actor.mean_processor[-1].weight)
            torch.nn.init.zeros_(fresh.actor.mean_processor[-1].bias)
            components = {}
            for name in fresh.algorithm.component_names:
                component = getattr(fresh.algorithm, name)
                components[name] = (component.detach().clone() if torch.is_tensor(component)
                                    else copy.deepcopy(component.state_dict()))
            fresh_prior_rng = fresh.prior_rng.get_state().clone()
    components['log_ent_coef'] = torch.tensor(math.log(temperature), dtype=torch.float32)
    components['ent_coef_optimizer']['state'] = {}
    derived = dict(state, format='r1lite_dsrl_checkpoint_v1',
                   config=copy.deepcopy(agent.config), components=components,
                   updates=0, cost_actor_updates=0,
                   prior_rng=state.get('prior_rng', fresh_prior_rng))
    if agent.algorithm.teacher_supervision is not None:
        derived['cost_teacher_updates'] = 0
    seed = specification['seed']
    derived.update(python_rng=random.Random(seed).getstate(), numpy_rng=np.random.RandomState(seed).get_state(),
                   torch_rng=torch.Generator().manual_seed(seed).get_state())
    if agent.device.type == 'cuda':
        derived['cuda_rng'] = torch.Generator(device=agent.device).manual_seed(seed).get_state()
    proof = dict(kind=specification['kind'], seed=seed, temperature=temperature,
                 preserved_critic_weights=False, preserved_critic_adam=False,
                 preserved_actor_critic_weights=False, preserved_actor_critic_adam=False,
                 actor_optimizer_reset=True, critic_optimizer_reset=True,
                 actor_initialization='zero_delta_mean',
                 log_std_init=agent.config['actor'].get('log_std_init', 0.),
                 stochastic_delta_zero=False, deterministic_delta_zero=True,
                 initial_critic_updates=0, initial_actor_updates=0,
                 source_training_state=state.get('metadata', {}).get('replay_source_training_state'),
                 replay_mutated=False, source_config=state['config'], target_config=agent.config)
    return derived, proof
