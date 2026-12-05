"""Bound learned VLA noise edits around an advancing Gaussian reference."""
import json
from pathlib import Path

import numpy as np

FORMAT = 'dsrl_gaussian_local_noise_v1'
DELTA_FORMAT = 'dsrl_reference_conditioned_noise_delta_v1'
WINDOW_DELTA_FORMAT = 'dsrl_reference_conditioned_window_noise_delta_v1'


def load_noise_selection(path):
    settings = json.loads(Path(path).read_text())
    if (settings['format'] not in (FORMAT, DELTA_FORMAT, WINDOW_DELTA_FORMAT)
            or not 0 < settings['max_delta_rms'] <= settings['max_delta_abs'] <= 1):
        raise ValueError('Expected positive local Gaussian noise RMS and coordinate limits')
    if settings['format'] == WINDOW_DELTA_FORMAT:
        start, end = settings.get('edit_start'), settings.get('edit_end')
        if (isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, int) or not isinstance(end, int)
                or not 0 <= start < end):
            raise ValueError('Window noise delta requires integer edit_start < edit_end')
        if not isinstance(settings.get('mask_critic_outside_edit_window'), bool):
            raise ValueError('Window noise delta requires explicit boolean mask_critic_outside_edit_window')
    return settings


def uses_noise_delta(settings):
    return settings is not None and settings['format'] in (DELTA_FORMAT, WINDOW_DELTA_FORMAT)


def edit_window(settings):
    if settings is not None and settings['format'] == WINDOW_DELTA_FORMAT:
        return int(settings['edit_start']), int(settings['edit_end'])
    return None


def masks_critic_outside_edit_window(settings):
    return (settings is not None and settings['format'] == WINDOW_DELTA_FORMAT
            and bool(settings['mask_critic_outside_edit_window']))


def condition_observation(observation, reference, settings):
    """Pass the known reference explicitly to the per-position model input."""
    if not uses_noise_delta(settings):
        return observation
    if reference is None:
        raise ValueError('Reference-conditioned noise requires the Gaussian reference')
    return {**observation, 'noise_reference': reference}


def select_noise_numpy(proposal, reference, settings, noise_bound):
    """Map actor-space output to the executed noise under the selected contract."""
    window = edit_window(settings)
    if window is not None:
        start, end = window
        ref = np.asarray(reference, np.float32)
        if end > ref.shape[-2]:
            raise ValueError('Edit window exceeds noise horizon')
        raw_delta = np.asarray(proposal, np.float32) / noise_bound * settings['max_delta_abs']
        sub_ref = ref[..., start:end, :]
        projected = project_noise_numpy(
            sub_ref + raw_delta[..., start:end, :], sub_ref,
            settings['max_delta_rms'], settings['max_delta_abs'])
        selected = ref.copy()
        selected[..., start:end, :] = projected
        return selected
    if uses_noise_delta(settings):
        proposal = reference + proposal / noise_bound * settings['max_delta_abs']
    return project_noise_numpy(proposal, reference, settings['max_delta_rms'], settings['max_delta_abs'])


def select_noise_tensor(proposal, reference, settings, noise_bound):
    """The tensor proposal uses SAC's normalized [-1,1] action coordinates."""
    window = edit_window(settings)
    if window is not None:
        import torch
        start, end = window
        ref = reference.float()
        if end > ref.shape[-2]:
            raise ValueError('Edit window exceeds noise horizon')
        sub_ref = ref[..., start:end, :]
        sub_proposal = sub_ref + proposal[..., start:end, :].float() * settings['max_delta_abs']
        projected = project_noise_tensor(
            sub_proposal, sub_ref, settings['max_delta_rms'], settings['max_delta_abs'])
        parts = []
        if start > 0:
            parts.append(ref[..., :start, :])
        parts.append(projected)
        if end < ref.shape[-2]:
            parts.append(ref[..., end:, :])
        return torch.cat(parts, dim=-2) / noise_bound
    absolute = (reference + proposal * settings['max_delta_abs'] if uses_noise_delta(settings)
                else proposal * noise_bound)
    return project_noise_tensor(absolute, reference, settings['max_delta_rms'], settings['max_delta_abs']) / noise_bound


def mask_critic_actions_tensor(actions, reference, settings, noise_bound):
    """Replace unexecuted horizon positions with reference noise before critic evaluation."""
    if not masks_critic_outside_edit_window(settings):
        return actions
    if reference is None:
        raise ValueError('Window-masked critic requires the Gaussian reference')
    import torch
    start, end = edit_window(settings)
    if end > actions.shape[-2]:
        raise ValueError('Edit window exceeds noise horizon')
    ref_norm = reference.to(device=actions.device, dtype=actions.dtype) / noise_bound
    parts = []
    if start > 0:
        parts.append(ref_norm[..., :start, :])
    parts.append(actions[..., start:end, :])
    if end < actions.shape[-2]:
        parts.append(ref_norm[..., end:, :])
    return torch.cat(parts, dim=-2)


def project_noise_numpy(proposal, reference, rms_limit, coordinate_limit):
    delta = np.asarray(proposal, np.float32) - np.asarray(reference, np.float32)
    if not np.isfinite(delta).all():
        raise ValueError('Finite noise proposal and Gaussian reference required')
    rms = np.sqrt(np.mean(delta.astype(np.float64) ** 2) + 1e-12)
    scale = min(1., rms_limit / rms, coordinate_limit / max(float(np.abs(delta).max()), 1e-12))
    return np.asarray(reference + scale * delta, np.float32)


def project_noise_tensor(proposal, reference, rms_limit, coordinate_limit):
    delta = proposal.float() - reference.float()
    rms = (delta.square().mean(dim=(-2, -1), keepdim=True) + 1e-12).sqrt()
    maximum = delta.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    scale = (rms_limit / rms).minimum(coordinate_limit / maximum).clamp(max=1.)
    return reference.float() + scale * delta
