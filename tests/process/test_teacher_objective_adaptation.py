"""An auxiliary-loss change preserves learned SAC state and every random stream."""
import copy

import pytest
import torch

from process.cost_event_initialization import initialize_replay
from process.r1lite_dsrl import R1LiteDSRL
from tests.process.test_actor_teacher import populated, fill


def test_auxiliary_objective_adaptation_preserves_state_and_rejects_other_changes(tmp_path):
    torch.set_num_threads(1)
    cfg = populated(tmp_path)
    with R1LiteDSRL(None, None, cfg, 'cpu') as parent:
        fill(parent)
        parent.train_after_episode(8)
        parent.train_after_episode(8)
        path = tmp_path/'parent.pt'
        parent.save_checkpoint(path, environment_steps=64, episodes=2)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    new_cfg = copy.deepcopy(cfg)
    new_cfg['cost_event']['teacher_supervision'].update(weight=1., loss='selected_noise_distribution_mse',
                                                      stochastic_samples=2, stochastic_weight=1.)
    spec = dict(kind='actor_teacher_objective_adaptation_v1')
    with R1LiteDSRL(None, None, new_cfg, 'cpu') as agent:
        derived, proof = initialize_replay(saved, agent, spec)
        assert derived['components'] is saved['components']
        assert derived['replay'] is saved['replay']
        assert derived['updates'] == 2 and derived['cost_actor_updates'] == 1
        assert torch.equal(derived['torch_rng'], saved['torch_rng'])
        assert proof['preserved_training_RNG'] and proof['preserved_temperature_and_Adam']
        assert cfg['cost_event']['teacher_supervision']['weight'] == .1
        adapted = tmp_path/'adapted.pt'
        torch.save(derived, adapted)
        agent.load_checkpoint(adapted)
        agent.train_after_episode(8)
        agent.train_after_episode(8)
        assert agent.algorithm._n_updates == 4 and agent.algorithm.teacher_updates == 2
    bad = copy.deepcopy(new_cfg)
    bad['sac']['actor_optimizer_lr'] = 1e-2
    with R1LiteDSRL(None, None, bad, 'cpu') as agent:
        with pytest.raises(ValueError, match='only change the actor auxiliary'):
            initialize_replay(saved, agent, spec)
