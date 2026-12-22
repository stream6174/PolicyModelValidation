"""Reward-driven policy-gradient baseline for the Go/No-go task.

Run from the task directory:
    python src/policy-model.py

The model is deliberately compatible with q-model.py:
- trials[:, 0]: cue code (1=Go, 2=No-go)
- trials[:, 1]: action code (1=lick, 2=no-lick)
- fit(trials) fits one mouse and returns trial-aligned signals.

Unlike the supplied tabular Q-learning model, this model maintains a
Bernoulli policy for each cue and updates its policy logits online using a
REINFORCE-style score-function update. A cue-specific learned reward baseline
reduces the scale of the policy update.

Reward coding follows q-model.py:
    Go + lick       : +1
    Go + no-lick    :  0
    No-go + lick    : -penalty
    No-go + no-lick :  0

The model is fitted by minimizing the exact sequential action-choice NLL.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
TASK = ROOT.parent
DATA = TASK / "data" / "behavior_full_data.mat"
DEMO_MOUSE = 1  # 1-based mouse index for the demo printout

# Six fitted parameters:
# policy_lr, initial_logit_go, initial_logit_nogo,
# baseline_lr, temperature, false_alarm_penalty
START = (0.05, 1.0, -1.0, 0.05, 1.0, 0.84)
BOUNDS = (
    (0.001, 0.5),   # policy learning rate
    (-6.0, 6.0),    # initial Go policy logit
    (-6.0, 6.0),    # initial No-go policy logit
    (0.001, 0.5),   # reward-baseline learning rate
    (0.1, 5.0),     # policy temperature
    (0.0, 1.0),     # false-alarm penalty
)


def prepare_trials(trials):
    """Convert the task's 1-based cue/action codes to zero-based tensors."""
    trials = np.asarray(trials)
    if trials.ndim != 2 or trials.shape[1] < 2:
        raise ValueError("trials must be a 2-D array with cue and action columns")

    states_np = trials[:, 0].astype(int) - 1
    actions_np = trials[:, 1].astype(int) - 1
    if not np.isin(states_np, (0, 1)).all():
        raise ValueError("Cue codes must be 1=Go or 2=No-go")
    if not np.isin(actions_np, (0, 1)).all():
        raise ValueError("Action codes must be 1=lick or 2=no-lick")

    states = torch.as_tensor(states_np, dtype=torch.long)
    actions = torch.as_tensor(actions_np, dtype=torch.long)
    return states, actions


class PolicyGradient(nn.Module):
    """Cue-specific Bernoulli policy with a learned state-specific baseline."""

    def __init__(self):
        super().__init__()
        bounds = torch.tensor(BOUNDS, dtype=torch.float64)
        low, high = bounds.T
        start = torch.tensor(START, dtype=torch.float64)
        self.register_buffer("low", low)
        self.register_buffer("span", high - low)

        # Optimize unconstrained raw parameters, then map them into bounds.
        fraction = ((start - low) / (high - low)).clamp(1e-8, 1 - 1e-8)
        self.raw = nn.Parameter(torch.logit(fraction))

    def values(self):
        return self.low + self.span * self.raw.sigmoid()

    def forward(self, states, actions):
        """Return summed NLL and all trialwise latent/model signals.

        All updates are causal: the probability for trial t is computed from
        parameters carried over from earlier trials. The outcome on trial t
        updates the policy and baseline used on trial t+1.
        """
        policy_lr, init_go, init_nogo, baseline_lr, temperature, penalty = (
            self.values()
        )

        # The policy is represented by one logit per cue. Dividing by
        # temperature gives a controllable degree of choice stochasticity.
        logits = torch.stack((init_go, init_nogo))
        # A cue-specific baseline starts at zero, matching the neutral
        # initial outcome expectation before discrimination feedback.
        baselines = torch.zeros(2, dtype=torch.float64)

        nll_terms = []
        p_licks = []
        logits_used = []
        baseline_used = []
        rewards = []
        advantages = []
        policy_updates = []

        for state, action in zip(states, actions):
            logit = logits[state] / temperature
            p_lick = torch.sigmoid(logit)
            action_float = action.to(torch.float64)
            # The stored action code is 0=lick, 1=no-lick, whereas the
            # Bernoulli probability parameter is P(lick). Convert the
            # observed action to a lick indicator for the likelihood.
            lick_indicator = 1.0 - action_float

            # Bernoulli negative log-likelihood for the observed lick choice.
            nll_terms.append(
                F.binary_cross_entropy(
                    p_lick, lick_indicator, reduction="sum"
                )
            )

            # Record the pre-outcome signals used to predict this trial.
            p_licks.append(p_lick)
            logits_used.append(logits[state])
            baseline_used.append(baselines[state])

            # Match the reward/penalty convention of q-model.py.
            # action=0 is lick; action=1 is no-lick.
            reward = torch.where(
                state == 0,
                torch.where(action == 0, torch.ones_like(p_lick),
                            torch.zeros_like(p_lick)),
                torch.where(action == 0, -penalty, torch.zeros_like(p_lick)),
            )
            advantage = reward - baselines[state]

            # For a Bernoulli-logit policy, d log pi(a|s) / d logit = a-p
            # when a=1 denotes lick. Here action code 0 denotes lick, so
            # the score is (1-p) for lick and -p for no-lick.
            score = lick_indicator - p_lick
            update = policy_lr * advantage * score / temperature

            rewards.append(reward)
            advantages.append(advantage)
            policy_updates.append(update)

            # Online policy update; only the selected cue's policy changes.
            next_logits = logits.clone()
            next_logits[state] = logits[state] + update
            logits = next_logits

            # Update the cue-specific reward baseline after computing the
            # current trial's advantage.
            next_baselines = baselines.clone()
            next_baselines[state] = (
                baselines[state] + baseline_lr * advantage
            )
            baselines = next_baselines

        stack = lambda xs: torch.stack(xs) if xs else torch.empty(0, dtype=torch.float64)
        return (
            torch.stack(nll_terms).sum(),
            stack(p_licks),
            stack(logits_used),
            stack(baseline_used),
            stack(rewards),
            stack(advantages),
            stack(policy_updates),
        )


def fit(trials, max_iter=500):
    """Fit one mouse.

    Returns:
        params: [policy_lr, init_logit_go, init_logit_nogo,
                 baseline_lr, temperature, penalty]
        nll: summed action-choice negative log-likelihood
        p_lick: P(lick) immediately before each trial's outcome
        policy_logit: cue-specific policy logit before each trial
        baseline: cue-specific expected-outcome baseline before each trial
        reward: modeled outcome on each trial
        advantage: reward minus pre-update baseline
        policy_update: trial-specific change to the selected cue's logit
    """
    states, actions = prepare_trials(trials)
    model = PolicyGradient()
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1,
        max_iter=max_iter,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = model(states, actions)[0]
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        nll, p_lick, logits, baseline, reward, advantage, update = model(
            states, actions
        )
        return (
            model.values().cpu().numpy(),
            nll.item(),
            p_lick.cpu().numpy(),
            logits.cpu().numpy(),
            baseline.cpu().numpy(),
            reward.cpu().numpy(),
            advantage.cpu().numpy(),
            update.cpu().numpy(),
        )


def chosen_signals(trials, *signals):
    """Extract signal values for the observed cue on each trial.

    This helper is mainly useful if a future model exports both cue values
    per trial. The current fit() already returns the selected-cue signals.
    It is retained as a small convenience for analysis scripts.
    """
    return tuple(np.asarray(signal) for signal in signals)


def main():
    torch.set_default_dtype(torch.float64)
    mat = loadmat(DATA, simplify_cells=True)
    animals = np.atleast_1d(mat["Animal"])
    animal = animals[DEMO_MOUSE - 1]

    (
        params, nll, p_lick, policy_logit, baseline,
        reward, advantage, policy_update,
    ) = fit(animal["data"])

    names = (
        "policy_lr", "init_logit_go", "init_logit_nogo",
        "baseline_lr", "temperature", "penalty",
    )
    print(f"Mouse {DEMO_MOUSE}: {len(animal['data'])} trials")
    for name, value in zip(names, params):
        print(f"  {name:18s} = {value:.6g}")
    print(f"  NLL                = {nll:.4f}")
    print(f"  mean P(lick)       = {p_lick.mean():.4f}")
    print(f"  mean baseline      = {baseline.mean():.4f}")
    print(f"  mean reward        = {reward.mean():.4f}")
    print(f"  mean advantage     = {advantage.mean():.4f}")
    print(f"  mean policy update = {policy_update.mean():.6g}")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    main()
