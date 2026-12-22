"""Fit all mice with the policy-gradient alternative and plot behavioral fits.

Run from the task directory:
    python src/fit-policy.py

This script expects policy-model.py and fit-policy.py to be in the same
folder (normally ``src/``), and behavior_full_data.mat under ``data/``.
"""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/interview_task_matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parent
TASK = ROOT.parent
DATA = TASK / "data" / "behavior_full_data.mat"
ARTIFACTS = TASK / "artifacts"
PLOTS = TASK / "plots"
TRACE_MOUSE = 6  # 1-based mouse index for the trialwise signal plots
COLORS = {"HIT": "#0645e5", "FA": "#ff2a1a", "CR": "#f5b51b", "MISS": "#9b59b6"}


def load_policy_model():
    """Load policy-model.py (hyphenated filename) from this script's folder."""
    path = ROOT / "policy-model.py"
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Put policy-model.py beside fit-policy.py."
        )
    spec = importlib.util.spec_from_file_location("policy_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load policy model from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def session_fit(animal, p_lick):
    """Session HIT/FA rates and model P(lick) at the last HIT/FA trial."""
    trials = np.asarray(animal["data"])
    sessions_data = np.atleast_1d(animal["session"])
    observed = np.full((2, len(sessions_data)), np.nan, dtype=float)
    predicted = np.full_like(observed, np.nan)

    for session_index, session in enumerate(sessions_data, 1):
        for row, (state, key) in enumerate(((1, "hit_perf"), (2, "fa_perf"))):
            observed[row, session_index - 1] = float(session[key])
            indices = np.flatnonzero(
                (trials[:, 4] == session_index)
                & (trials[:, 0] == state)
                & (trials[:, 1] == 1)
            )
            if indices.size:
                predicted[row, session_index - 1] = p_lick[indices[-1]]
    return observed, predicted


def paper_r_squared(observed, predicted):
    """Hoang Methods: R² = 1 − SS_res / SS_tot across sessions."""
    valid = np.isfinite(observed) & np.isfinite(predicted)
    if valid.sum() < 2:
        return np.nan
    obs = observed[valid]
    pred = predicted[valid]
    total = np.square(obs - obs.mean()).sum()
    if total == 0:
        return np.nan
    residual = np.square(obs - pred).sum()
    return 1.0 - residual / total


def plot_population(observed, predicted, output):
    n_sessions = observed.shape[2]
    sessions = np.arange(1, n_sessions + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    for row, (label, color) in enumerate(
        (("Go: correct", COLORS["HIT"]), ("No-go: incorrect", COLORS["FA"]))
    ):
        values = observed[:, row, :]
        count = np.sum(np.isfinite(values), axis=0)
        mean = np.nanmean(values, axis=0)
        sem = np.full(n_sessions, np.nan)
        for j in range(n_sessions):
            sample = values[:, j]
            sample = sample[np.isfinite(sample)]
            if sample.size > 1:
                sem[j] = sample.std(ddof=1) / np.sqrt(sample.size)
        ax.errorbar(
            sessions, mean, sem, color=color, marker="o", label=f"{label} (data)"
        )
        with np.errstate(invalid="ignore"):
            model_mean = np.nanmean(predicted[:, row, :], axis=0)
        ax.plot(
            sessions, model_mean, "--", color=color, marker="o",
            label=f"{label} (policy gradient)",
        )
    ax.set(
        xlabel="Session", ylabel="Fraction", xlim=(0.7, n_sessions + 0.3),
        ylim=(0, 1.03), xticks=sessions,
    )
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("A Population session curves", loc="left")
    fig.tight_layout()
    fig.savefig(output / "policy_session_population_curves.png", dpi=200)
    plt.close(fig)


def plot_individual(observed, predicted, output):
    n_mice = observed.shape[0]
    fig, axes = plt.subplots(4, 5, figsize=(11, 7), sharex=True, sharey=True)
    for mouse, ax in enumerate(axes.flat):
        if mouse >= n_mice:
            ax.axis("off")
            continue
        sessions = np.arange(1, observed[mouse].shape[1] + 1)
        for row, color in enumerate((COLORS["HIT"], COLORS["FA"])):
            ax.plot(sessions, observed[mouse, row], color=color)
            ax.plot(sessions, predicted[mouse, row], "--", color=color)
        ax.set(
            title=f"Mouse {mouse + 1}", xlim=(1, max(7, observed.shape[2])),
            ylim=(0, 1.03), xticks=(1, 4, 7),
        )
    fig.supxlabel("Session")
    fig.supylabel("Fraction (blue: Go correct; red: No-go incorrect)")
    fig.suptitle("B Individual mice", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output / "policy_individual_mouse_curves.png", dpi=200)
    plt.close(fig)


def plot_parameters(parameters, output):
    titles = (
        r"Policy learning rate $\eta$",
        r"Initial policy logit (Go)",
        r"Initial policy logit (No-go)",
        r"Baseline learning rate $\beta$",
        r"Policy temperature $\tau$",
        r"False-alarm penalty $\xi$",
    )
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for column, ax, title in zip(parameters.T, axes.flat, titles):
        ax.bar(np.arange(1, len(column) + 1), column, color="#0788c9")
        ax.set(title=title, xlabel="Mouse", xlim=(0.3, len(column) + 0.7))
    fig.suptitle("C Fitted policy-model parameters", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output / "policy_fitted_parameters.png", dpi=200)
    plt.close(fig)


def plot_policy_signals(policy_logit, baseline, advantage, policy_update, output):
    """Plot trialwise policy and learning signals for one representative mouse."""
    traces = (
        (policy_logit, "Policy logit"),
        (baseline, "Reward baseline"),
        (advantage, "Advantage"),
        (policy_update, "Policy update"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for ax, (trace, ylabel) in zip(axes.flat, traces):
        ax.plot(np.arange(1, len(trace) + 1), trace, linewidth=0.8)
        ax.set(xlabel="Trial", ylabel=ylabel)
    fig.suptitle("D Trialwise policy-learning signals", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output / "policy_learning_signals.png", dpi=200)
    plt.close(fig)


def main():
    if not DATA.exists():
        raise FileNotFoundError(
            f"Behavior data not found at {DATA}. Check the task folder layout."
        )

    torch.set_default_dtype(torch.float64)
    policy_model = load_policy_model()
    animals = loadmat(DATA, simplify_cells=True)["Animal"]
    if len(animals) != 17:
        print(f"Warning: expected 17 mice, found {len(animals)}; fitting all available mice.")

    # The current policy-model.fit() returns exactly eight items:
    # (params, nll, p_lick, policy_logit, baseline, reward,
    #  advantage, policy_update). Keep this contract explicit so a stale
    # policy-model.py cannot silently produce misaligned saved signals.
    fits = []
    for mouse_index, animal in enumerate(animals, start=1):
        result = policy_model.fit(animal["data"])
        if len(result) != 8:
            raise RuntimeError(
                "Incompatible policy-model.fit() return signature for "
                f"Mouse {mouse_index}: expected 8 values, got {len(result)}. "
                "Use the latest policy-model.py alongside this script."
            )
        params, mouse_nll, *signals = result
        params = np.asarray(params, dtype=float).reshape(-1)
        if params.size != 6:
            raise RuntimeError(
                f"Mouse {mouse_index}: expected 6 fitted parameters, "
                f"got {params.size}."
            )
        n_trials_mouse = len(np.asarray(animal["data"]))
        #print(n_trials_mouse)
        signal_names = (
            "p_lick", "policy_logit", "baseline", "reward",
            "advantage", "policy_update",
        )
        for signal_name, signal in zip(signal_names, signals):
            if np.asarray(signal).reshape(-1).size != n_trials_mouse:
                raise RuntimeError(
                    f"Mouse {mouse_index}: {signal_name} has "
                    f"{np.asarray(signal).size} values for "
                    f"{n_trials_mouse} trials."
                )
        fits.append((params, float(mouse_nll), *signals))

    parameters = np.asarray([result[0] for result in fits], dtype=float)
    nll = np.asarray([result[1] for result in fits], dtype=float)
    n_trials = np.asarray([len(animal["data"]) for animal in animals], dtype=int)
    n_parameters = parameters.shape[1]
    bic = n_parameters * np.log(n_trials) + 2.0 * nll

    max_sessions = max(len(np.atleast_1d(animal["session"])) for animal in animals)
    observed = np.full((len(animals), 2, max_sessions), np.nan)
    predicted = np.full_like(observed, np.nan)
    r_squared = np.full((len(animals), 2), np.nan)

    for mouse, (animal, result) in enumerate(zip(animals, fits)):
        obs, pred = session_fit(animal, result[2])
        observed[mouse, :, : obs.shape[1]] = obs
        predicted[mouse, :, : pred.shape[1]] = pred
        r_squared[mouse] = [
            paper_r_squared(obs[row], pred[row]) for row in range(2)
        ]

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    # Keep the trialwise arrays for every mouse, padded with NaN where needed.
    max_trials = int(n_trials.max())
    p_lick_all = np.full((len(animals), max_trials), np.nan)
    policy_logit_all = np.full_like(p_lick_all, np.nan)
    baseline_all = np.full_like(p_lick_all, np.nan)
    reward_all = np.full_like(p_lick_all, np.nan)
    advantage_all = np.full_like(p_lick_all, np.nan)
    policy_update_all = np.full_like(p_lick_all, np.nan)
    for mouse, result in enumerate(fits):
        signals = result[2:]
        for destination, signal in zip(
            (p_lick_all, policy_logit_all, baseline_all, reward_all,
             advantage_all, policy_update_all),
            signals,
        ):
            destination[mouse, : len(signal)] = signal

    if len(animals) == 0:
        raise RuntimeError("No animals were found in behavior_full_data.mat")
    trace_index = min(max(TRACE_MOUSE - 1, 0), len(animals) - 1)
    np.savez(
        ARTIFACTS / "fit_policy_results.npz",
        parameters=parameters, observed=observed, predicted=predicted,
        r_squared=r_squared, nll=nll, bic=bic, n_trials=n_trials,
        p_lick=p_lick_all, policy_logit=policy_logit_all,
        baseline=baseline_all, reward=reward_all, advantage=advantage_all,
        policy_update=policy_update_all, trace_mouse=trace_index + 1,
    )

    table = np.column_stack(
        (np.arange(1, len(animals) + 1), parameters, nll, bic, r_squared)
    )
    header = (
        "mouse,policy_lr,init_logit_go,init_logit_nogo,baseline_lr,"
        "temperature,penalty,nll,bic,r2_go,r2_nogo"
    )
    np.savetxt(
        ARTIFACTS / "fit_policy_summary.csv", table, delimiter=",",
        fmt="%.8g", header=header, comments="",
    )

    plot_population(observed, predicted, PLOTS)
    plot_individual(observed, predicted, PLOTS)
    plot_parameters(parameters, PLOTS)
    plot_policy_signals(
        fits[trace_index][3], fits[trace_index][4], fits[trace_index][6],
        fits[trace_index][7], PLOTS,
    )

    names = (
        "policy_lr", "init_logit_go", "init_logit_nogo", "baseline_lr",
        "temperature", "penalty",
    )
    print(
        f"Mice: {len(animals)}; trials: {n_trials.sum():,}; "
        f"total BIC: {bic.sum():.2f}"
    )
    for name, mean, std in zip(names, parameters.mean(0), parameters.std(0)):
        print(f"{name:18s} = {mean:.4f} +/- {std:.4f}")
    print(
        "R^2     =",
        " / ".join(
            f"{mean:.2f} +/- {std:.2f}"
            for mean, std in zip(np.nanmean(r_squared, axis=0),
                                 np.nanstd(r_squared, axis=0))
        ),
        "(Go / No-go)",
    )
    print(f"Saved {ARTIFACTS / 'fit_policy_results.npz'}")
    print(f"Saved {ARTIFACTS / 'fit_policy_summary.csv'}")
    print(f"Saved policy plots under {PLOTS}")


if __name__ == "__main__":
    main()
