"""Invert a frozen Euler flow without imposing the autonomous actor's noise limits."""
import torch


@torch.no_grad()
def inverse_euler(velocity, terminal, *, steps, fixed_point_iterations, prefix, reference,
                  original_noise, forward_velocities):
    """Reverse the serving Euler clock; committed RTC rows remain immutable.

    velocity(x, per_position_time) is the frozen serving velocity function.
    Unobserved action coordinates are completed by the original decoder before
    this call. Their completion is not additional human supervision. The prefix
    noise is unidentifiable and is restored from the recorded reference.
    """
    if steps < 1 or fixed_point_iterations < 1:
        raise ValueError('Positive Euler and fixed-point budgets required')
    if not torch.isfinite(terminal).all():
        raise ValueError('Finite factual target required')
    batch, horizon, _ = terminal.shape
    delay = 0 if prefix is None else prefix.shape[-2]
    postfix = torch.arange(horizon, device=terminal.device)[None, :] >= delay
    postfix = postfix.expand(batch, -1)
    committed = torch.zeros_like(terminal)
    if delay:
        committed[:, :delay] = prefix
    dt = -1. / steps
    if len(forward_velocities) != steps:
        raise ValueError('The exact serving velocity trace is required')
    original_states = [torch.where(postfix[..., None], original_noise, committed)]
    for value in forward_velocities:
        original_states.append(torch.where(postfix[..., None], original_states[-1]+dt*value, committed))
    # Preserve serving's float32 incremental clock, including its rounding.
    time = torch.ones(batch, 1, device=terminal.device, dtype=torch.float32)
    times = []
    for _ in range(steps):
        times.append(time)
        time = time + dt
    state = terminal.clone()
    for index in reversed(range(steps)):
        time = times[index]
        output = state
        # Invert the change around the actual serving trajectory. This leaves
        # the original sample exactly unchanged for a zero correction and avoids
        # introducing inversion drift into unobserved tail coordinates.
        change = output-original_states[index+1]
        estimate = original_states[index]+change
        for _ in range(fixed_point_iterations):
            difference = (velocity(estimate, time * postfix.float()).to(output.dtype)
                          - forward_velocities[index])
            estimate = original_states[index]+change-dt*difference
            estimate = torch.where(postfix[..., None], estimate, committed)
        state = estimate
        if not torch.isfinite(state).all():
            raise ValueError('Divergent frozen-flow inversion')
    return torch.where(postfix[..., None], state, reference)


def decode_euler(velocity, noise, prefix, steps, *, trace=False):
    """Batched serving-equivalent Euler decoding with a separate RTC prefix per row."""
    batch,horizon,_ = noise.shape
    delay = 0 if prefix is None else prefix.shape[-2]
    postfix = (torch.arange(horizon,device=noise.device)[None,:] >= delay).expand(batch,-1)
    committed = torch.zeros_like(noise)
    if delay:
        committed[:,:delay] = prefix
    state = torch.where(postfix[...,None],noise,committed)
    time = torch.ones(batch,1,device=noise.device,dtype=torch.float32)
    dt,velocities = -1./steps,[]
    for _ in range(steps):
        value = velocity(state,time*postfix.float()).to(state.dtype)
        if trace:
            velocities.append(value.detach().clone())
        state = torch.where(postfix[...,None],state+dt*value,committed)
        time = time+dt
    return state,velocities


def batch_fit(prediction,target,scale,observed,thresholds):
    error = (prediction-target)*scale
    valid = observed[...,None].expand_as(error)
    count = valid.sum((1,2)).clamp_min(1)
    squared = torch.where(valid,error.square(),0).sum((1,2))/count
    maximum = torch.where(valid,error.abs(),0).amax((1,2))
    finite = torch.where(valid,torch.isfinite(error),True).all((1,2))
    accepted = (finite & (squared.sqrt() <= thresholds['max_rmse_rad'])
                & (maximum <= thresholds['max_error_rad']))
    return squared.sqrt(),maximum,accepted


def refine_noise_batch(decode,initial,target,scale,observed,*,iterations,learning_rate,fit_thresholds):
    """Independent per-row Adam objectives, moments, acceptance, and frozen finished rows."""
    proposal = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([proposal],lr=learning_rate)
    best = proposal.detach().clone()
    best_loss = torch.full((len(initial),),float('inf'),device=initial.device)
    active = torch.ones(len(initial),device=initial.device,dtype=torch.bool)
    completed = torch.zeros(len(initial),device=initial.device,dtype=torch.long)
    mask = observed[...,None]
    denominator = (observed.sum(1)*target.shape[-1]).clamp_min(1)
    for step in range(iterations+1):
        prediction = decode(proposal)
        losses = torch.where(mask,(prediction-target).square(),0).sum((1,2))/denominator
        if not torch.isfinite(losses).all():
            raise ValueError('Nonfinite batched teacher-noise loss')
        _,_,accepted = batch_fit(prediction.detach(),target,scale,observed,fit_thresholds)
        better = active & ((losses.detach() < best_loss) | accepted)
        best[better] = proposal.detach()[better]
        best_loss[better] = losses.detach()[better]
        active &= ~accepted
        if not active.any() or step == iterations:
            break
        gradient = torch.autograd.grad(losses[active].sum(),proposal)[0]
        if not torch.isfinite(gradient).all():
            raise ValueError('Nonfinite batched teacher-noise gradient')
        optimizer.zero_grad(set_to_none=True)
        proposal.grad = gradient
        optimizer.step()
        completed += active.long()
        with torch.no_grad():
            proposal[~active] = best[~active]
    return best,completed
