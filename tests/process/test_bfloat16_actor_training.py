"""A no-grad TD actor forward must not detach the subsequent BF16 actor update."""
import pytest
import torch

from process.r1lite_dsrl import R1LiteDSRL
from tests.process.test_actor_teacher import populated, fill


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA BF16 autocast regression')
@pytest.mark.parametrize('teacher', [None, 'selected_noise_mse', 'proposal_gaussian_nll',
                                   'selected_noise_distribution_mse'])
def test_bfloat16_updates_zero_mean_and_variance_heads(tmp_path, teacher):
    torch.set_num_threads(1)
    cfg = populated(tmp_path)
    cfg['cost_event']['precision'] = 'bfloat16'
    if teacher is None:
        cfg['cost_event'].pop('teacher_supervision')
    else:
        cfg['cost_event']['teacher_supervision'].update(loss=teacher, teacher_std=.15)
        if teacher == 'selected_noise_distribution_mse':
            cfg['cost_event']['teacher_supervision'].update(stochastic_samples=2, stochastic_weight=1.)
    with R1LiteDSRL(None, None, cfg, 'cuda:0') as agent:
        fill(agent)
        with torch.no_grad():
            agent.actor.mean_processor[-1].weight.zero_()
            agent.actor.mean_processor[-1].bias.zero_()
        before_mean = agent.actor.mean_processor[-1].weight.detach().clone()
        before_std = agent.actor.log_std_processor[-1].weight.detach().clone()
        agent.train_after_episode(8)
        metrics = agent.train_after_episode(8)
        assert metrics['cost_actor_updates'] == 1
        assert not torch.equal(before_mean, agent.actor.mean_processor[-1].weight)
        assert not torch.equal(before_std, agent.actor.log_std_processor[-1].weight)
