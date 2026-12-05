"""Cost-event DSRL with optional SAC entropy and current-policy TD backup."""
import random

import numpy as np
import torch
import torch.nn.functional as F

from robometer_policy_learning.algorithms.sac.modeling_sac import SAC
from robometer_policy_learning.utils.network_utils import polyak_update
from process.cost_event import FORMAT


class CostEventSAC(SAC):
    """Reuse DSRL networks and optimizers; the critic represents positive cost."""

    def __init__(self, config, settings, autonomous_success_buffer=None, *, demo_buffer=None,
                 noise_selection=None, noise_bound=None):
        if settings['format'] != FORMAT or settings['quiet_steps'] != 8 or settings['mc_weight'] != .5:
            raise ValueError('This transfer keeps quiet-8 and the reviewed 0.5 MC/H8 SARSA mixture')
        mode = settings.get('algorithm', 'c_only')
        if mode not in ('c_only', 'sac'):
            raise ValueError('Expected Cost-event algorithm c_only or sac')
        self.sac_enabled = mode == 'sac'
        if self.sac_enabled:
            if (not config.train_actor_with_entropy or config.ent_coef != 'auto'
                    or config.train_critic_with_entropy or config.train_actor_with_kl_divergence):
                raise ValueError('Cost SAC requires actor entropy and auto alpha, without target entropy or KL')
        elif (config.train_actor_with_entropy or config.train_critic_with_entropy
              or config.train_actor_with_kl_divergence or config.ent_coef != 0.):
            raise ValueError('C-only noise learning requires no task Q, entropy or actor KL objective')
        super().__init__(config)
        self.settings = settings
        self.autonomous_success_buffer = autonomous_success_buffer
        self.demo_buffer = demo_buffer
        self.noise_selection, self.noise_bound = noise_selection, noise_bound
        from process.noise_selection import uses_noise_delta
        if uses_noise_delta(noise_selection) and not self.sac_enabled:
            raise ValueError('Reference-conditioned noise delta requires current-policy SAC TD')
        if settings.get('sampling') is not None:
            if settings['sampling'] not in (
                    {'kind': 'online_autonomous_success_1to1_v1', 'empty_success': 'online'},
                    {'kind': 'online_hil_demo_1to1_v1', 'within_pool': 'transition_uniform'}):
                raise ValueError('Unknown Cost-event replay sampling contract')
            if self.batch_size % 2:
                raise ValueError('Equal buffer sampling requires an even batch size')
        self.actor_updates = 0
        self.teacher_updates = 0
        self.teacher_supervision = settings.get('teacher_supervision')
        self.precision = settings.get('precision', 'float32')
        if self.precision not in ('float32', 'bfloat16'):
            raise ValueError('Cost-event precision must be float32 or bfloat16')
        if self.teacher_supervision is not None:
            spec = self.teacher_supervision
            if (not self.sac_enabled or self.demo_buffer is None
                    or spec['kind'] != 'bounded_actor_imitation_target_v1'
                    or spec['weight'] <= 0 or spec['batch_size'] <= 0):
                raise ValueError('Teacher supervision requires explicit feasible targets and HIL SAC')
            mode = spec.get('loss', 'selected_noise_mse')
            if mode not in ('selected_noise_mse', 'selected_noise_distribution_mse', 'proposal_gaussian_nll'):
                raise ValueError('Unknown actor teacher objective')
            if mode == 'proposal_gaussian_nll' and spec['teacher_std'] <= 0:
                raise ValueError('Teacher distribution must have a positive variance floor')
            if mode == 'selected_noise_distribution_mse' and (
                    not isinstance(spec['stochastic_samples'], int) or spec['stochastic_samples'] < 1
                    or spec['stochastic_weight'] <= 0):
                raise ValueError('Selected-noise distribution supervision needs positive sample budget/weight')
        self.component_names = ['actor', 'critic', 'critic_target', 'actor_optimizer', 'critic_optimizer']
        if self.sac_enabled:
            self.component_names += ['log_ent_coef', 'ent_coef_optimizer']

    @staticmethod
    def _groups(buffer):
        groups = {}
        for transition in buffer.get_all_transitions():
            info = transition.info
            if info and info['cost_full_h8'] and (np.isfinite(info['cost_mc']) or info['cost_td_valid']):
                groups.setdefault(transition.episode_id, []).append(transition)
        return groups

    def _sample(self):
        groups = self._groups(self.buffer)
        if not groups:
            return None
        if self.demo_buffer is not None:
            demo = self._groups(self.demo_buffer)
            if not demo:
                return None
            # HIL-SERL samples uniformly over transitions in each pool. A
            # corrected transition belongs to both pools, without extra credit.
            half = self.batch_size // 2
            rows = []
            for pool in (groups, demo):
                flat = [row for episode in pool.values() for row in episode]
                rows.extend(random.choices(flat, k=half))
            counts = dict(sample_online=half, sample_demo=half,
                          buffer_online_episodes=len(groups), buffer_demo_episodes=len(demo),
                          buffer_online_h8=sum(map(len, groups.values())),
                          buffer_demo_h8=sum(map(len, demo.values())))
            return self._batch(rows, counts)
        success = (self._groups(self.autonomous_success_buffer)
                   if self.autonomous_success_buffer is not None else {})
        success_count = self.batch_size // 2 if success else 0
        online_count = self.batch_size - success_count
        rows = []
        for pool, count in ((groups, online_count), (success, success_count)):
            originals = list(pool)
            rows.extend(random.choice(pool[random.choice(originals)]) for _ in range(count))
        if success_count:
            random.shuffle(rows)
        counts = dict(sample_online=online_count, sample_autonomous_success=success_count,
                      buffer_online_episodes=len(groups), buffer_autonomous_success_episodes=len(success),
                      buffer_online_h8=sum(map(len, groups.values())),
                      buffer_autonomous_success_h8=sum(map(len, success.values())))
        return self._batch(rows, counts)

    def _batch(self, rows, counts):
        obs = {key: torch.as_tensor(np.stack([r.obs[key] for r in rows]), device=self.device)
               for key in rows[0].obs}
        following = {key: torch.as_tensor(np.stack([r.next_obs[key] for r in rows]), device=self.device)
                     for key in rows[0].next_obs}
        actions = torch.as_tensor(np.stack([r.action for r in rows]), device=self.device)
        return rows, obs, following, actions, counts

    def _condition(self, obs, reference):
        from process.noise_selection import condition_observation
        return condition_observation(obs, reference, self.noise_selection)

    def _reference(self, rows):
        return torch.as_tensor(np.stack([row.info['noise_reference'] for row in rows]),
                               device=self.device, dtype=torch.float32)

    def _values(self, network, obs, actions, *, reference=None):
        from process.noise_selection import mask_critic_actions_tensor
        actions = mask_critic_actions_tensor(actions, reference, self.noise_selection, self.noise_bound)
        obs = self._condition(obs, reference)
        if self.pooled_critic_features:
            pooled = network.critics[0].compute_pooled(obs, actions)
            return torch.cat([c.value_head(pooled) for c in network.critics], dim=1)
        return torch.cat(network(obs, actions), dim=1)

    def _selected_noise(self, proposal, reference):
        if self.noise_selection is None:
            return proposal
        from process.noise_selection import select_noise_tensor
        return select_noise_tensor(proposal, reference, self.noise_selection, self.noise_bound)

    def teacher_loss(self):
        """Imitate separately verified feasible noises, never relabel factual C targets."""
        if self.teacher_supervision is None:
            return None, 0
        rows = [r for r in self.demo_buffer.get_all_transitions()
                if r.info.get('actor_teacher', {}).get('accepted', False)]
        if not rows:
            return None, 0
        spec = self.teacher_supervision
        rng = np.random.default_rng(spec['seed'] + self.actor_updates)
        batch = [rows[i] for i in rng.integers(len(rows), size=spec['batch_size'])]
        obs = {k: torch.as_tensor(np.stack([r.info['actor_teacher'].get('observation', r.obs)[k]
                                          for r in batch]), device=self.device)
               for k in batch[0].obs}
        reference = self._reference(batch)
        target = torch.as_tensor(np.stack([r.info['actor_teacher']['noise'] for r in batch]),
                                 device=self.device, dtype=torch.float32)
        from process.noise_selection import edit_window
        window = edit_window(self.noise_selection)
        if window is None:
            raise ValueError('Feasible teacher targets require the declared actor edit window')
        for r in batch:
            if r.info['actor_teacher']['kind'] != spec['kind']:
                raise ValueError('Teacher target semantics changed')
        start, end = window
        if (not torch.equal(target[:, :start], reference[:, :start])
                or not torch.equal(target[:, end:], reference[:, end:])):
            raise ValueError('Actor teacher changed fixed reference noise outside the edit window')
        delta = target[:, start:end] - reference[:, start:end]
        if (delta.square().mean((1, 2)).sqrt().max() > self.noise_selection['max_delta_rms'] + 1e-5
                or delta.abs().max() > self.noise_selection['max_delta_abs'] + 1e-5):
            raise ValueError('Actor imitation teacher exceeds the execution noise budget')
        # Separate sampling/forward RNG so this branch cannot change which
        # factual rows, references or SAC exploration samples are drawn next.
        devices = [self.device] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(spec['seed'] + self.actor_updates)
            mean, log_std, _ = self.actor.get_action_dist_params(self._condition(obs, reference))
            proposal = torch.tanh(mean) if self.actor.config.use_tanh_output else mean
            selected = self._selected_noise(proposal, reference) * self.noise_bound
            mode = spec.get('loss', 'selected_noise_mse')
            if mode in ('selected_noise_mse', 'selected_noise_distribution_mse'):
                loss = F.mse_loss(selected[:, start:end], target[:, start:end])
                if mode == 'selected_noise_distribution_mse':
                    draws = []
                    for _ in range(spec['stochastic_samples']):
                        sample = self.actor.action_dist.actions_from_params(
                            mean.float(), log_std.float(), deterministic=False)
                        executed = self._selected_noise(sample, reference) * self.noise_bound
                        draws.append(F.mse_loss(executed[:, start:end], target[:, start:end]))
                    loss = loss + spec['stochastic_weight'] * torch.stack(draws).mean()
            else:
                # The feasible target has an exact interior proposal preimage.
                # A finite teacher variance teaches stochastic behavior without
                # requiring log_std to collapse to its numerical lower bound.
                raw_target = delta / self.noise_selection['max_delta_abs']
                if self.actor.config.use_tanh_output:
                    raw_target = torch.atanh(raw_target.clamp(-1 + 1e-5, 1 - 1e-5))
                mu, ls = mean[:, start:end].float(), log_std[:, start:end].float()
                loss = (.5 * ((mu - raw_target).square() + spec['teacher_std'] ** 2)
                        * (-2 * ls).exp() + ls).mean()
        return loss, len(batch)

    @torch.no_grad()
    def td_target(self, following, info):
        dtype = dict(device=self.device, dtype=torch.float32)
        reference = None
        if self.sac_enabled:
            from process.noise_selection import uses_noise_delta
            if uses_noise_delta(self.noise_selection):
                reference = torch.randn_like(torch.as_tensor(np.stack([x['noise_reference'] for x in info]), **dtype))
            proposal, _ = self.actor.action_log_prob(self._condition(following, reference))
            # The next reference is an independent draw of the same Gaussian
            # prior used by rollout, rather than the behavior's next action.
            if reference is None and self.noise_selection is not None:
                reference = torch.randn_like(proposal)
            next_noise = (self._selected_noise(proposal, reference)
                          if self.noise_selection is not None else proposal)
        else:
            next_noise = torch.as_tensor(np.stack([x['cost_next_noise'] for x in info]), **dtype)
        next_cost = self._values(self.critic_target, following, next_noise, reference=reference).mean(1, keepdim=True)
        done = torch.tensor([x['cost_done'] for x in info], **dtype)[:, None]
        return torch.tensor([x['cost_reward'] for x in info], **dtype)[:, None] + (1-done)*next_cost

    def train_step(self, logging_prefix='online', rollout_step=None):
        # TD evaluates this same actor under no_grad before its gradient forward.
        # Autocast's weight cache would otherwise reuse detached BF16 linear
        # weights, silently preventing the policy heads from learning.
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == 'cuda' and self.precision == 'bfloat16',
                            cache_enabled=False):
            return self._train_step(logging_prefix, rollout_step)

    def _train_step(self, logging_prefix='online', rollout_step=None):
        sample = self._sample()
        if sample is None:
            return {}
        rows, obs, following, actions, counts = sample
        info = [row.info for row in rows]
        dtype = dict(device=self.device, dtype=torch.float32)
        mc = torch.tensor([x['cost_mc'] for x in info], **dtype)[:, None]
        td_valid = torch.tensor([x['cost_td_valid'] for x in info], device=self.device)[:, None]
        mc_valid = torch.isfinite(mc)
        with torch.no_grad():
            td = self.td_target(following, info)
            weight = self.settings['mc_weight']
            target = torch.where(mc_valid & td_valid, weight*mc+(1-weight)*td,
                                 torch.where(mc_valid, mc, td))
        self.critic.train()
        reference = self._reference(rows) if self.noise_selection is not None else None
        values = self._values(self.critic, obs, actions, reference=reference)
        loss = F.mse_loss(values, target.expand_as(values))
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite Cost-event critic loss')
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()
        self._n_updates += 1
        polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
        metrics = dict(cost_loss=float(loss.detach()), cost_target_mean=float(target.mean()),
                       cost_prediction_mean=float(values.detach().mean()),
                       cost_mc_known_fraction=float(mc_valid.float().mean()),
                       cost_td_known_fraction=float(td_valid.float().mean()),
                       cost_actor_updates=self.actor_updates,
                       cost_training_bfloat16=float(self.precision == 'bfloat16' and self.device.type == 'cuda'),
                       **{f'cost_{key}': value for key, value in counts.items()})
        if self.sac_enabled:
            metrics['cost_sac_enabled'] = 1.
        if (self._n_updates >= self.settings['actor_start_critic_steps'] and
                self._n_updates % self.settings['actor_every'] == 0 and
                (rollout_step is None or rollout_step >= self.learning_starts)):
            actor_rows, actor_obs, _, _, actor_counts = self._sample()
            for parameter in self.critic.parameters():
                parameter.requires_grad_(False)
            try:
                reference = self._reference(actor_rows) if self.noise_selection is not None else None
                noise, log_prob = self.actor.action_log_prob(self._condition(actor_obs, reference))
                if self.noise_selection is not None:
                    from process.noise_selection import edit_window
                    noise = self._selected_noise(noise, reference)
                    edit = noise.detach() * self.noise_bound - reference
                    window = edit_window(self.noise_selection)
                    active_edit = edit[:, window[0]:window[1]] if window is not None else edit
                    metrics.update(cost_actor_noise_delta_rms=float(active_edit.square().mean().sqrt()),
                                   cost_actor_noise_delta_max=float(active_edit.abs().max()))
                cost_values = self._values(self.critic, actor_obs, noise, reference=reference)
                actor_loss = cost_values.mean()
                if self.sac_enabled:
                    from process.noise_selection import edit_window
                    actor_cost = cost_values.mean(1, keepdim=True)
                    # SAC controls the normalized proposal. Projection is its
                    # downstream action mapping, so log_prob belongs to the
                    # proposal, not to the non-invertible projected noise.
                    # Keep the existing DSRL SAC chunk-mean entropy convention,
                    # restricted to active edit-window positions when windowed.
                    window = edit_window(self.noise_selection)
                    if window is not None:
                        log_prob = log_prob[:, window[0]:window[1]]
                    log_prob = log_prob.mean(dim=1, keepdim=True).reshape(-1, 1).float()
                    alpha = self.log_ent_coef.detach().exp()
                    alpha_loss = -(self.log_ent_coef * (log_prob.detach() + self.target_entropy)).mean()
                    if not torch.isfinite(alpha_loss):
                        raise ValueError('Nonfinite SAC temperature loss')
                    self.ent_coef_optimizer.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    self.ent_coef_optimizer.step()
                    entropy_loss = alpha * log_prob
                    actor_loss = (actor_cost + entropy_loss).mean()
                    metrics.update(cost_ent_coef=float(alpha), cost_ent_coef_loss=float(alpha_loss.detach()),
                                   cost_actor_entropy=float(-log_prob.detach().mean()),
                                   cost_actor_c_value=float(actor_cost.detach().mean()),
                                   cost_actor_entropy_loss=float(entropy_loss.detach().mean()))
                if not torch.isfinite(actor_loss):
                    raise ValueError('Nonfinite Cost-event noise actor loss')
                teacher_loss, teacher_samples = self.teacher_loss()
                if teacher_loss is not None:
                    actor_loss = actor_loss + self.teacher_supervision['weight'] * teacher_loss
                    metrics.update(cost_actor_teacher_loss=float(teacher_loss.detach()),
                                   cost_actor_teacher_samples=teacher_samples)
                if not torch.isfinite(actor_loss):
                    raise ValueError('Nonfinite combined actor objective')
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_optimizer.step()
                if teacher_loss is not None:
                    self.teacher_updates += 1
                    metrics['cost_actor_teacher_updates'] = self.teacher_updates
            finally:
                for parameter in self.critic.parameters():
                    parameter.requires_grad_(True)
            self.actor_updates += 1
            metrics.update(cost_actor_loss=float(actor_loss.detach()), cost_actor_updates=self.actor_updates,
                           **{f'cost_actor_{key}': value for key, value in actor_counts.items()
                              if key.startswith('sample_')})
        return metrics
