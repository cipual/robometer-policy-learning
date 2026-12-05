"""Reference-conditioned noise increments preserve facts, exact zeros and SAC state."""
import copy
import json

import numpy as np
import pytest
import torch

from process.noise_selection import (DELTA_FORMAT, WINDOW_DELTA_FORMAT, condition_observation,
                                     load_noise_selection, mask_critic_actions_tensor,
                                     select_noise_numpy, select_noise_tensor)
from process.r1lite_dsrl import R1LiteNoisePolicy, R1LiteDSRL
from tests.process.test_cost_sac import settings
from tests.process.test_cost_event_sampling import add


def delta_settings(tmp_path):
    cfg = settings(tmp_path)
    path = tmp_path/'delta.json'
    path.write_text(json.dumps(dict(format=DELTA_FORMAT, max_delta_rms=.05, max_delta_abs=.125)))
    cfg['noise_selection_config'] = str(path)
    return cfg


@pytest.mark.parametrize('delta', [False, True])
def test_actor_warmup_preserves_rng_and_supplies_complete_input_contract(tmp_path, delta):
    torch.set_num_threads(1)
    cfg = delta_settings(tmp_path) if delta else settings(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('Actor kernel warmup must not decode or publish actions')
    policy = R1LiteNoisePolicy(forbidden, cfg, 'cpu')
    rng = torch.get_rng_state().clone();prior = policy.prior_rng.get_state().clone()
    policy.warm_actor()
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(policy.prior_rng.get_state(), prior)


def test_zero_increment_is_exact_base_and_tensor_numpy_agree():
    selection = dict(format=DELTA_FORMAT, max_delta_rms=.05, max_delta_abs=.125)
    ref = np.random.default_rng(42).standard_normal((50,32)).astype(np.float32)
    for raw in [np.zeros_like(ref),np.ones_like(ref)*2,np.linspace(-2,2,1600,dtype=np.float32).reshape(50,32)]:
        actual = select_noise_numpy(raw,ref,selection,2.)
        proposal = torch.tensor(raw[None]/2,requires_grad=True)
        tensor = select_noise_tensor(proposal,torch.tensor(ref[None]),selection,2.)*2
        np.testing.assert_allclose(actual,tensor.detach().numpy()[0],rtol=0,atol=5e-7)
        edit = actual-ref
        assert np.sqrt(np.mean(edit.astype(np.float64)**2)) <= .050001
        assert abs(edit).max() <= .125001
        tensor.square().mean().backward()
        assert torch.isfinite(proposal.grad).all()
        if not raw.any():np.testing.assert_array_equal(actual,ref)


def test_rollout_actor_sees_same_reference_that_is_used_for_projection_and_grippers(tmp_path,monkeypatch):
    cfg = delta_settings(tmp_path)
    seen=[]
    def frozen(obs,*,noise,baseline_noise):
        seen.append((noise.copy(),baseline_noise.copy()))
        return dict(actions=noise[:8,:14]**3,baseline_actions=baseline_noise[:8,:14]**3)
    policy = R1LiteNoisePolicy(frozen,cfg,'cpu')
    inputs=[]
    def act(obs,**kwargs):
        inputs.append(obs['noise_reference'].clone())
        return torch.zeros((1,50,32)),None
    monkeypatch.setattr(policy.actor,'act',act)
    features={k:np.zeros(n,np.float32) for k,n in cfg['features'].items()}
    for warmup in [True,False]:
        actions,noise,info=policy.select_chunk({},features,warmup=warmup)
        np.testing.assert_array_equal(seen[-1][0],seen[-1][1])
        np.testing.assert_array_equal(info['actor_proposed_delta'],np.zeros((50,32),np.float32))
        np.testing.assert_array_equal(noise*2,seen[-1][0])
        if not warmup:np.testing.assert_array_equal(inputs[-1][0].numpy(),seen[-1][1])


def test_td_actor_projection_and_critic_use_identical_new_reference(tmp_path,monkeypatch):
    cfg=delta_settings(tmp_path);torch.set_num_threads(1)
    with R1LiteDSRL(None,None,cfg,'cpu') as agent:
        algorithm=agent.algorithm;seen=[]
        def actor(obs):
            seen.append(obs['noise_reference'].clone())
            return torch.zeros((2,50,32)),torch.zeros((2,50))
        monkeypatch.setattr(algorithm.actor,'action_log_prob',actor)
        def values(network,obs,actions,*,reference=None):
            torch.testing.assert_close(reference,seen[0])
            torch.testing.assert_close(actions*2,reference)
            return torch.ones((2,4))*.2
        monkeypatch.setattr(algorithm,'_values',values)
        obs={k:torch.zeros((2,n)) for k,n in cfg['features'].items()}
        info=[dict(noise_reference=np.zeros((50,32),np.float32),cost_reward=.1,cost_done=done) for done in [False,True]]
        torch.testing.assert_close(algorithm.td_target(obs,info),torch.tensor([[.3],[.1]]))


def test_delta_sac_updates_and_resume_preserve_original_replay_observations(tmp_path):
    cfg=delta_settings(tmp_path);torch.set_num_threads(1)
    with R1LiteDSRL(None,None,cfg,'cpu') as agent:
        add(agent,'ordinary',4,False)
        for row in agent.buffer.get_all_transitions():
            row.info['noise_reference']=np.random.default_rng(row.step_in_episode).standard_normal((50,32)).astype(np.float32)
        before=copy.deepcopy(agent.buffer.get_all_transitions()[0].obs)
        agent.train_after_episode(4);metrics=agent.train_after_episode(4)
        assert metrics['cost_actor_noise_delta_rms'] <= .050001
        assert metrics['cost_actor_noise_delta_max'] <= .125001
        for k,v in before.items():np.testing.assert_array_equal(agent.buffer.get_all_transitions()[0].obs[k],v)
        state=agent.buffer.get_all_transitions()[0].obs['state']
        conditioned=condition_observation({'state':torch.tensor(state[None])},torch.ones(1,50,32),agent.noise_selection)
        assert conditioned['state'].shape[-1]==state.size
        assert conditioned['noise_reference'].shape==(1,50,32)
        path=tmp_path/'delta.pt';agent.save_checkpoint(path,environment_steps=32,episodes=1)
        expected=[agent.train_after_episode(4) for _ in range(2)]
        weights=copy.deepcopy(agent.actor.state_dict())
        with R1LiteDSRL(None,None,cfg,'cpu') as restored:
            restored.load_checkpoint(path)
            assert [restored.train_after_episode(4) for _ in range(2)]==expected
            for k,v in weights.items():torch.testing.assert_close(restored.actor.state_dict()[k],v,rtol=0,atol=0)


def test_parent_initialization_adds_only_reference_projections_and_preserves_c_and_adam(tmp_path):
    from process.cost_event_initialization import initialize_replay
    cfg=settings(tmp_path);torch.set_num_threads(1)
    with R1LiteDSRL(None,None,cfg,'cpu') as parent:
        add(parent,'ordinary',4,False)
        for row in parent.buffer.get_all_transitions():
            row.info['noise_reference']=np.random.default_rng(row.step_in_episode).standard_normal((50,32)).astype(np.float32)
        parent.train_after_episode(4);parent.train_after_episode(4)
        path=tmp_path/'parent.pt';parent.save_checkpoint(path,environment_steps=32,episodes=1)
        state=torch.load(path,weights_only=False)
        rows,obs,_,actions,_=parent.algorithm._sample()
        expected=parent.algorithm._values(parent.algorithm.critic,obs,actions).detach()
        delta=delta_settings(tmp_path)
        with R1LiteDSRL(None,None,delta,'cpu') as agent:
            derived,proof=initialize_replay(state,agent,dict(kind='matched_cost_replay_v1',seed=1042,temperature=.001))
            assert proof['added_zero_reference_projections']
            torch.save(derived,tmp_path/'derived.pt');agent.load_checkpoint(tmp_path/'derived.pt')
            ref=torch.randn((len(rows),50,32))
            actual=agent.algorithm._values(agent.algorithm.critic,obs,actions,reference=ref)
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5)
            assert agent.algorithm.log_ent_coef.exp().item()==pytest.approx(.001)
            for key,value in state['components']['actor'].items():
                torch.testing.assert_close(value,agent.actor.state_dict()[key],atol=0,rtol=0)
            assert not agent.actor.reference_projection.weight.count_nonzero()
            assert agent.algorithm.critic.critics[0].reference_projection is agent.algorithm.critic.critics[1].reference_projection
            for network in ['actor','critic']:
                original=getattr(parent.algorithm,network)
                restored=getattr(agent.algorithm,network)
                original_optimizer=getattr(parent.algorithm,network+'_optimizer')
                restored_optimizer=getattr(agent.algorithm,network+'_optimizer')
                parameters=dict(restored.named_parameters())
                for key,parameter in original.named_parameters():
                    for slot,value in original_optimizer.state.get(parameter,{}).items():
                        torch.testing.assert_close(value,restored_optimizer.state[parameters[key]][slot],rtol=0,atol=0)
            agent.train_after_episode(4);metrics=agent.train_after_episode(4)
            assert metrics['cost_actor_updates']==state['cost_actor_updates']+1
            assert agent.actor.reference_projection.weight.grad.count_nonzero()


def window_delta_settings(tmp_path):
    cfg = settings(tmp_path)
    path = tmp_path/'window_delta.json'
    path.write_text(json.dumps(dict(
        format=WINDOW_DELTA_FORMAT, max_delta_rms=.35, max_delta_abs=.875,
        edit_start=5, edit_end=13, mask_critic_outside_edit_window=True)))
    cfg['noise_selection_config'] = str(path)
    return cfg


def test_window_delta_scopes_edits_and_gradients_strictly_to_exec_5_13(tmp_path):
    selection = dict(
        format=WINDOW_DELTA_FORMAT, max_delta_rms=.35, max_delta_abs=.875,
        edit_start=5, edit_end=13, mask_critic_outside_edit_window=True)
    ref = np.random.default_rng(7).standard_normal((50, 32)).astype(np.float32)
    for raw in [np.zeros_like(ref), np.ones_like(ref)*2, np.linspace(-2, 2, 1600, dtype=np.float32).reshape(50, 32)]:
        actual = select_noise_numpy(raw, ref, selection, 2.)
        proposal = torch.tensor(raw[None]/2, requires_grad=True)
        tensor = select_noise_tensor(proposal, torch.tensor(ref[None]), selection, 2.)*2
        np.testing.assert_allclose(actual, tensor.detach().numpy()[0], rtol=0, atol=5e-7)
        edit = actual - ref
        np.testing.assert_array_equal(edit[:5], 0.)
        np.testing.assert_array_equal(edit[13:], 0.)
        active = edit[5:13]
        assert np.sqrt(np.mean(active.astype(np.float64)**2)) <= .350001
        assert abs(active).max() <= .875001
        tensor.square().mean().backward()
        assert torch.isfinite(proposal.grad).all()
        assert proposal.grad[:, :5].abs().max().item() == 0.
        assert proposal.grad[:, 13:].abs().max().item() == 0.
        if raw[5:13].any():
            assert proposal.grad[:, 5:13].abs().max().item() > 0.
    bad = tmp_path/'bad_window.json'
    bad.write_text(json.dumps(dict(format=WINDOW_DELTA_FORMAT, max_delta_rms=.35, max_delta_abs=.875,
                                   edit_start=13, edit_end=5, mask_critic_outside_edit_window=True)))
    with pytest.raises(ValueError):
        load_noise_selection(bad)


def test_window_delta_blocks_critic_unexecuted_shortcut_and_scopes_sac_entropy(tmp_path, monkeypatch):
    cfg = window_delta_settings(tmp_path); torch.set_num_threads(1)
    with R1LiteDSRL(None, None, cfg, 'cpu') as agent:
        add(agent, 'ordinary', 4, False)
        for row in agent.buffer.get_all_transitions():
            row.info['noise_reference'] = np.random.default_rng(row.step_in_episode).standard_normal((50, 32)).astype(np.float32)
        rows, obs, _, actions, _ = agent.algorithm._sample()
        reference = agent.algorithm._reference(rows)
        perturbed = actions.clone()
        perturbed[:, :5] = 1.0
        perturbed[:, 13:] = -1.0
        v_orig = agent.algorithm._values(agent.algorithm.critic, obs, actions, reference=reference)
        v_pert = agent.algorithm._values(agent.algorithm.critic, obs, perturbed, reference=reference)
        torch.testing.assert_close(v_orig, v_pert, rtol=0, atol=0)
        # Mutating inside [5:13] DOES change critic output
        inside = actions.clone()
        inside[:, 5:13] = inside[:, 5:13] + 0.5
        v_inside = agent.algorithm._values(agent.algorithm.critic, obs, inside, reference=reference)
        assert not torch.allclose(v_orig, v_inside)
        # Verify SAC log_prob ignores dead positions outside [5:13]
        orig_alp = agent.algorithm.actor.action_log_prob
        def poisoned_alp(o):
            a, lp = orig_alp(o)
            poisoned = lp.clone()
            poisoned[:, :5] = 1e6
            poisoned[:, 13:] = -1e6
            return a, poisoned
        monkeypatch.setattr(agent.algorithm.actor, 'action_log_prob', poisoned_alp)
        agent.train_after_episode(4)
        metrics = agent.train_after_episode(4)
        assert np.isfinite(metrics['cost_actor_entropy']) and abs(metrics['cost_actor_entropy']) < 1e3
        assert metrics['cost_actor_noise_delta_rms'] <= .350001
        assert metrics['cost_actor_noise_delta_max'] <= .875001
        monkeypatch.setattr(agent.algorithm.actor, 'action_log_prob', orig_alp)
        # Bit-exact checkpoint save/resume
        path = tmp_path/'window_delta.pt'
        agent.save_checkpoint(path, environment_steps=32, episodes=1)
        expected = [agent.train_after_episode(4) for _ in range(2)]
        with R1LiteDSRL(None, None, cfg, 'cpu') as restored:
            restored.load_checkpoint(path)
            assert [restored.train_after_episode(4) for _ in range(2)] == expected
