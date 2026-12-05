"""Persistent transition credits, following DenseRL's lossless update budget."""

import math


class UpdateBudget:
    """One earned credit purchases one critic minibatch update."""

    def __init__(self, utd, transitions=0, updates=0):
        self.utd = float(utd)
        if not math.isfinite(self.utd) or self.utd <= 0:
            raise ValueError('Finite positive updates_per_transition required')
        if any(type(value) is not int or value < 0 for value in (transitions, updates)):
            raise ValueError('Nonnegative integer transition/update counters required')
        self.transitions, self.updates = transitions, updates
        if self.credits < 0:
            raise ValueError('Updates exceed earned transition credit')

    @property
    def credits(self):
        return self.transitions * self.utd - self.updates

    def ingest(self, count):
        if type(count) is not int or count < 0:
            raise ValueError('Nonnegative integer fresh-transition count required')
        self.transitions += count

    def consume(self):
        if self.credits < 1:
            raise ValueError('A critic update requires one earned credit')
        self.updates += 1

    def state_dict(self):
        return dict(format='transition_update_budget_v1', utd=self.utd,
                    transitions=self.transitions, updates=self.updates)

    @classmethod
    def restore(cls, state, *, utd, step, replay_updates=0):
        if state['format'] != 'transition_update_budget_v1' or state['utd'] != utd:
            raise ValueError('Update-budget format/UTD mismatch')
        budget = cls(state['utd'], state['transitions'], state['updates'])
        if type(replay_updates) is not int or replay_updates < 0:
            raise ValueError('Nonnegative integer replay update count required')
        if budget.updates + replay_updates != step:
            raise ValueError('Budget consumption differs from critic optimizer steps')
        return budget

    def metrics(self):
        return dict(update_credits=self.credits, update_credits_earned=self.transitions * self.utd,
                    update_credits_consumed=self.updates, total_train_transitions=self.transitions,
                    realized_utd=self.updates / self.transitions if self.transitions else 0.)
