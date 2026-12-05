"""Fixed replay can train new models without inheriting parameters or online credit."""
import copy
import json

import torch

from process.cost_event_initialization import initialize_replay
from process.replay_cost_event import config_identity, run
from process.update_budget import UpdateBudget
from process.r1lite_dsrl import R1LiteDSRL
from tests.process.test_fresh_noise_actor import parent
from tests.process.test_cost_event import cost_settings


def test_new_C_target_and_both_optimizers_are_independent_of_parent(tmp_path):
    cfg, state = parent(tmp_path)
    specification = dict(kind='recorded_cost_replay_from_scratch_v1', actor_initialization='zero_delta_mean', seed=1042, temperature=.001)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        derived, proof = initialize_replay(state, agent, specification)
        assert derived['updates'] == derived['cost_actor_updates'] == 0
        assert not proof['preserved_critic_weights'] and not proof['replay_mutated']
        assert derived['replay'] is state['replay']
        zero_path=tmp_path/'zero_mean.pt';torch.save(derived,zero_path);agent.load_checkpoint(zero_path)
        _,obs,_,_,_=agent.algorithm._sample()
        reference=torch.randn((next(iter(obs.values())).shape[0],50,32))
        conditioned=agent.algorithm._condition(obs,reference)
        mean,log_std,_=agent.actor.get_action_dist_params(conditioned)
        assert not mean.count_nonzero()
        assert torch.equal(log_std,torch.zeros_like(log_std))
        from process.noise_selection import select_noise_tensor
        deterministic=agent.actor.act(conditioned,deterministic=True)[0]/agent.config['noise_bound']
        torch.testing.assert_close(select_noise_tensor(deterministic,reference,agent.noise_selection,2.)*2,
                                   reference,atol=0,rtol=0)
        stochastic,log_prob=agent.actor.action_log_prob(conditioned)
        assert stochastic.count_nonzero() and torch.isfinite(log_prob).all()
        agent.train_after_episode(4);agent.train_after_episode(4)
        assert agent.actor.mean_processor[-1].weight.count_nonzero()
        for optimizer in ['actor_optimizer', 'critic_optimizer', 'ent_coef_optimizer']:
            assert not derived['components'][optimizer]['state']
        for name in ['actor', 'critic']:
            assert any(not torch.equal(value, derived['components'][name][key])
                       for key, value in state['components'][name].items())
        for key, value in derived['components']['critic'].items():
            torch.testing.assert_close(value, derived['components']['critic_target'][key], atol=0, rtol=0)
        altered = dict(state, components=copy.deepcopy(state['components']))
        for name in ['actor', 'critic', 'critic_target']:
            for value in altered['components'][name].values():
                if torch.is_floating_point(value): value.add_(100)
        repeated, _ = initialize_replay(altered, agent, specification)
        for name in ['actor', 'critic', 'critic_target']:
            for key, value in derived['components'][name].items():
                torch.testing.assert_close(value, repeated['components'][name][key], atol=0, rtol=0)


def test_data_only_artifact_becomes_a_loadable_fresh_checkpoint(tmp_path):
    cfg, state = parent(tmp_path)
    data = {k: state[k] for k in ['config', 'replay', 'updates', 'cost_actor_updates',
                                'environment_steps', 'episodes', 'autonomous_success_replay']}
    data['format'] = 'dsrl_recorded_replay_dataset_v1'
    spec = dict(kind='recorded_cost_replay_from_scratch_v1', actor_initialization='zero_delta_mean',
                seed=1042, temperature=.001)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        derived, _ = initialize_replay(data, agent, spec)
        assert derived['format'] == 'r1lite_dsrl_checkpoint_v1'
        assert 'prior_rng' in derived and derived['updates'] == 0
        path = tmp_path / 'initialized.pt'
        torch.save(derived, path)
        agent.load_checkpoint(path)
        assert agent.train_after_episode(4)


def test_native_scratch_replay_has_zero_online_credits_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr('process.cost_event_diagnostics.render', lambda *args: {})
    learner, state = parent(tmp_path)
    online = cost_settings(tmp_path)
    online.update(learner=learner, inputs_sha256={})
    source = tmp_path/'online.json'; source.write_text(json.dumps(online))
    state['metadata'] = dict(config_sha256=config_identity(online),
                             update_budget=UpdateBudget(1., 4, state['updates']).state_dict())
    source_checkpoint = tmp_path/'trained.pt';torch.save(state, source_checkpoint)
    rollout_state = dict(environment_steps=32, isolated_rollout_rng='preserved fixture')
    rollout = tmp_path/'rollout.pt';torch.save(rollout_state, rollout)
    cfg = dict(online_config=str(source), source_online_config=str(source),
               checkpoint=str(source_checkpoint), rollout_checkpoint=str(rollout),
               output=str(tmp_path/'scratch'), updates=2, checkpoint_every=1,
               device='cpu', wandb_mode='disabled',
               initialization=dict(kind='recorded_cost_replay_from_scratch_v1', actor_initialization='zero_delta_mean', seed=1042, temperature=.001))
    summary = run(cfg)
    saved = torch.load(summary['checkpoint'], weights_only=False)
    assert saved['updates'] == 2 and saved['cost_actor_updates'] == 1
    assert saved['metadata']['update_budget'] == UpdateBudget(1.).state_dict()
    assert saved['metadata']['replay_critic_updates'] == 2
    assert saved['rollout_state'] == dict(rollout_state, config_sha256=config_identity(online))
    assert saved['metadata']['replay_source_training_state']['critic_updates'] == state['updates']
    run(cfg, tmp_path/'scratch/ckpt/step0000001.pt')
    resumed = torch.load(summary['checkpoint'], weights_only=False)
    for name in ['actor', 'critic', 'critic_target']:
        for key, value in saved['components'][name].items():
            torch.testing.assert_close(value, resumed['components'][name][key], atol=0, rtol=0)
    assert torch.equal(saved['torch_rng'], resumed['torch_rng'])
