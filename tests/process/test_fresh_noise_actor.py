"""Fresh actors reset learned state while preserving the current conditioned C and factual replay."""
import copy

import numpy as np
import torch

from process.cost_event_initialization import initialize_replay
from process.r1lite_dsrl import R1LiteDSRL
from tests.process.test_noise_delta import delta_settings
from tests.process.test_cost_event_sampling import add


def parent(tmp_path):
    cfg=delta_settings(tmp_path);torch.set_num_threads(1)
    with R1LiteDSRL(None,None,cfg,'cpu') as agent:
        add(agent,'recorded',4,False)
        for row in agent.buffer.get_all_transitions():
            row.info['noise_reference']=np.random.default_rng(row.step_in_episode).standard_normal((50,32)).astype(np.float32)
        agent.train_after_episode(4);agent.train_after_episode(4)
        path=tmp_path/'parent.pt';agent.save_checkpoint(path,environment_steps=32,episodes=1)
    return cfg,torch.load(path,weights_only=False)


def test_current_conditioned_parent_preserves_all_optimizer_moments(tmp_path):
    cfg,state=parent(tmp_path)
    with R1LiteDSRL(None,None,cfg,'cpu') as agent:
        derived,proof=initialize_replay(state,agent,dict(kind='matched_cost_replay_v1',seed=1042,temperature=.001))
        assert not proof['added_zero_reference_projections']
        for network in ['actor','critic','critic_target']:
            for key,value in state['components'][network].items():
                torch.testing.assert_close(value,derived['components'][network][key],atol=0,rtol=0)
        for name in ['actor_optimizer','critic_optimizer']:
            for key,moments in state['components'][name]['state'].items():
                for slot,value in moments.items():
                    torch.testing.assert_close(value,derived['components'][name]['state'][key][slot],atol=0,rtol=0)


def test_fresh_actor_is_reproducible_and_c_target_adam_facts_remain_unchanged(tmp_path):
    cfg,state=parent(tmp_path)
    spec=dict(kind='matched_cost_replay_v1',actor_initialization='fresh',seed=1042,temperature=.001)
    with R1LiteDSRL(None,None,cfg,'cpu') as agent:
        derived,proof=initialize_replay(state,agent,spec)
        assert proof['initial_actor_updates']==0 and proof['source_actor_updates']==state['cost_actor_updates']
        assert not derived['components']['actor_optimizer']['state']
        assert derived['updates']==state['updates'] and derived['replay'] is state['replay']
        assert any(not torch.equal(value,derived['components']['actor'][key])
                   for key,value in state['components']['actor'].items())
        assert not derived['components']['actor']['reference_projection.weight'].count_nonzero()
        for name in ['critic','critic_target']:
            for key,value in state['components'][name].items():
                torch.testing.assert_close(value,derived['components'][name][key],atol=0,rtol=0)
        for key,moments in state['components']['critic_optimizer']['state'].items():
            for slot,value in moments.items():
                torch.testing.assert_close(value,derived['components']['critic_optimizer']['state'][key][slot],atol=0,rtol=0)
        torch.manual_seed(9)
        repeated,_=initialize_replay(state,agent,spec)
        for key,value in derived['components']['actor'].items():
            torch.testing.assert_close(value,repeated['components']['actor'][key],atol=0,rtol=0)
        path=tmp_path/'fresh.pt';torch.save(derived,path);agent.load_checkpoint(path)
        agent.train_after_episode(4);metrics=agent.train_after_episode(4)
        assert metrics['cost_actor_updates']==1
        agent.save_checkpoint(tmp_path/'resume.pt',environment_steps=32,episodes=1)
        expected=[agent.train_after_episode(4) for _ in range(2)]
        weights=copy.deepcopy(agent.actor.state_dict())
        with R1LiteDSRL(None,None,cfg,'cpu') as restored:
            restored.load_checkpoint(tmp_path/'resume.pt')
            assert [restored.train_after_episode(4) for _ in range(2)]==expected
            for key,value in weights.items():
                torch.testing.assert_close(value,restored.actor.state_dict()[key],atol=0,rtol=0)
