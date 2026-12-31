"""ODE and SDE inference utilities for two-dimensional cell trajectories."""

from __future__ import annotations

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import scprep
import seaborn as sns
import torch
import torchsde
from anndata import AnnData
from torch import Tensor
from torch.nn import Module
from torchdyn.core import NeuralODE

from torchcfm.utils import torch_wrapper


class SingleCellSDE(torch.nn.Module):
    """Ito SDE used by the SF2M single-cell example."""

    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(
        self,
        drift: Module,
        score: Module,
        sigma: float,
        time_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.drift = drift
        self.score = score
        self.sigma = sigma
        self.time_scale = time_scale

    def f(self, time: Tensor, state: Tensor) -> Tensor:
        time_batch = time.expand(state.shape[0]) if time.ndim == 0 else time.reshape(-1)
        features = torch.cat((state, time_batch[:, None]), dim=-1)
        # The flow model already predicts velocity in normalized global time.
        # Rescale the score drift for the same change of time units.
        return self.drift(features) + self.time_scale * self.score(features)

    def g(self, time: Tensor, state: Tensor) -> Tensor:
        del time
        # Brownian noise scales with the square root of the time conversion.
        return torch.ones_like(state) * (self.sigma * math.sqrt(self.time_scale))


def infer_trajectory(
    x0: Tensor,
    t_span: Tensor,
    node: NeuralODE,
    n_plot_steps: int = 10,
) -> Tensor:
    """Integrate and display the deterministic ODE from the supplied start time."""
    if x0.ndim != 2 or x0.shape[1] != 2:
        raise ValueError("x0 must have shape [batch, 2]")
    if t_span.ndim != 1 or t_span.numel() < 2 or not torch.all(t_span[1:] > t_span[:-1]):
        raise ValueError("t_span must contain at least two strictly increasing times")
    with torch.no_grad():
        trajectory = node.trajectory(x0, t_span=t_span)
    plot_trajectory_distributions(trajectory, t_span, x0, n_steps=n_plot_steps)
    return trajectory


def infer_sde_trajectory(
    x0: Tensor,
    t_span: Tensor,
    drift: Module,
    score: Module,
    sigma: float,
    dt: float = 0.01,
    time_scale: float = 1.0,
    n_plot_steps: int = 10,
) -> Tensor:
    """Integrate and display the stochastic SF2M dynamics from supplied starts.

    ``time_scale`` converts the original unit-length interval clock to the
    normalized global clock. It scales score drift by ``time_scale`` and the
    diffusion coefficient by its square root.
    """
    if x0.ndim != 2 or x0.shape[1] != 2:
        raise ValueError("x0 must have shape [batch, 2]")
    if t_span.ndim != 1 or t_span.numel() < 2 or not torch.all(t_span[1:] > t_span[:-1]):
        raise ValueError("t_span must contain at least two strictly increasing times")
    if sigma < 0 or dt <= 0 or time_scale <= 0:
        raise ValueError("sigma must be non-negative; dt and time_scale must be positive")
    sde = SingleCellSDE(drift, score, sigma, time_scale).to(x0.device)
    with torch.no_grad():
        trajectory = torchsde.sdeint(sde, x0, ts=t_span, dt=dt)
    plot_trajectory_distributions(trajectory, t_span, x0, n_steps=n_plot_steps)
    return trajectory


def trajectory_variance(xt: Tensor, x0: Tensor) -> Tensor:
    """Return the change in average per-coordinate variance from ``x0`` to ``xt``."""
    current_variance = xt.var(dim=0, correction=0).mean()
    starting_variance = x0.var(dim=0, correction=0).mean()
    return current_variance - starting_variance


def plot_trajectory_distributions(
    trajectory: Tensor,
    t_span: Tensor,
    x0: Tensor,
    n_steps: int = 10,
) -> None:
    """Show marginal KDEs for evenly spaced trajectory times.

    One figure shows selected timepoints from left to right and coordinates from
    top to bottom. The initial distribution is a dashed reference, and each
    timepoint title reports variance change relative to the supplied ``x0``.
    """
    if trajectory.ndim != 3:
        raise ValueError("trajectory must have shape [time, batch, features]")
    if trajectory.shape[1:] != x0.shape:
        raise ValueError("x0 must match the trajectory batch and feature dimensions")
    if t_span.ndim != 1 or t_span.numel() != trajectory.shape[0]:
        raise ValueError("t_span must contain one time for each trajectory state")
    if n_steps < 1:
        raise ValueError("n_steps must be positive")

    indices = (
        torch.linspace(0, trajectory.shape[0] - 1, steps=min(n_steps, trajectory.shape[0]))
        .round()
        .long()
        .unique(sorted=True)
        .tolist()
    )
    initial = x0.detach().cpu().numpy()
    n_dimensions = trajectory.shape[2]
    fig, axes = plt.subplots(
        n_dimensions,
        len(indices),
        figsize=(3.2 * len(indices), 3.2 * n_dimensions),
        squeeze=False,
        sharey="row",
    )
    for column, index in enumerate(indices):
        current = trajectory[index]
        current_values = current.detach().cpu().numpy()
        variance_change = trajectory_variance(current, x0).item()
        for dimension in range(n_dimensions):
            ax = axes[dimension, column]
            distributions = (
                (initial[:, dimension], "x0", "tab:gray", "--"),
                (current_values[:, dimension], "current", "tab:blue", "-"),
            )
            for values, label, color, linestyle in distributions:
                if np.unique(values).size < 2:
                    ax.axvline(values[0], color=color, linestyle=linestyle, label=label)
                else:
                    sns.kdeplot(
                        x=values,
                        ax=ax,
                        color=color,
                        linestyle=linestyle,
                        label=label,
                        marker=None,
                        common_norm=False,
                    )
            if dimension == 0:
                ax.set_title(f"t = {t_span[index].item():.3f}\nΔvariance = {variance_change:+.5g}")
            if dimension == n_dimensions - 1:
                ax.set_xlabel("Value")
            if column == 0:
                ax.set_ylabel(f"Dimension {dimension}\nDensity")
            if column == len(indices) - 1:
                ax.legend()
    fig.tight_layout()
    plt.show()


def _rbf_mmd(x: Tensor, y: Tensor) -> Tensor:
    """Return biased RBF MMD using a bandwidth fixed by held-out targets."""
    distances = torch.cdist(y, y).square()
    positive = distances[distances > 0]
    if positive.numel():
        bandwidth = positive.median().clamp_min(torch.finfo(x.dtype).eps)
    else:
        bandwidth = x.new_tensor(1.0)
    xx = torch.exp(-torch.cdist(x, x).square() / (2 * bandwidth))
    yy = torch.exp(-torch.cdist(y, y).square() / (2 * bandwidth))
    xy = torch.exp(-torch.cdist(x, y).square() / (2 * bandwidth))
    return (xx.mean() + yy.mean() - 2 * xy.mean()).clamp_min(0)


def evaluate_validation_mmd(
    model: Module,
    populations: Sequence[Tensor],
    max_cells: int = 512,
    n_timesteps: int = 64,
) -> dict[str, float]:
    """Measure held-out interval fit in standardized two-dimensional space."""
    if len(populations) < 2:
        raise ValueError("at least two validation populations are required")
    if max_cells < 1 or n_timesteps < 2:
        raise ValueError("max_cells must be positive and n_timesteps at least two")
    n_intervals = len(populations) - 1
    node = NeuralODE(torch_wrapper(model), solver="dopri5", sensitivity="adjoint")
    values: dict[str, float] = {}
    with torch.no_grad():
        for index, (source, target) in enumerate(
            zip(populations[:-1], populations[1:], strict=True)
        ):
            if (
                source.ndim != 2
                or target.ndim != 2
                or source.shape[1] != 2
                or target.shape[1] != 2
            ):
                raise ValueError(f"validation pair {index} must contain [n_cells, 2] tensors")
            n_cells = min(max_cells, source.shape[0], target.shape[0])
            if n_cells < 1:
                raise ValueError(f"validation pair {index} cannot contain empty populations")
            start = source[:n_cells]
            end = target[:n_cells]
            start_time = index / n_intervals
            end_time = (index + 1) / n_intervals
            times = torch.linspace(start_time, end_time, n_timesteps, device=start.device)
            prediction = node.trajectory(start, t_span=times)[-1]
            values[f"interval_{index}"] = float(_rbf_mmd(prediction, end).item())
    values["aggregate"] = sum(values.values()) / len(values)
    return values


def plot_trajectories_adata(
    traj: np.ndarray,
    adata: AnnData,
    legend: bool = True,
) -> None:
    """Plot trajectories against the standardized PHATE populations in ``adata``."""
    n = 2000
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    scprep.plot.scatter(
        adata.obsm["X_standardized"][:, 0],
        adata.obsm["X_standardized"][:, 1],
        c=adata.obs["sample_labels"],
        ax=ax,
    )
    # ax.scatter(traj[0, :n, 0], traj[0, :n, 1], s=10, alpha=0.8, c="black")
    ax.scatter(traj[:, :n, 0], traj[:, :n, 1], s=0.4, alpha=0.1, c="olive")
    # ax.scatter(traj[-1, :n, 0], traj[-1, :n, 1], s=4, alpha=1, c="blue")

    for i in range(15):
        ax.plot(traj[:, i, 0], traj[:, i, 1], alpha=0.9, c="red")
    if legend:
        plt.legend([r"$p_0$", r"$p_t$", r"$p_1$", r"$X_t \mid X_0$"])
    # plt.xticks([])
    # plt.yticks([])
    # plt.axis("off")


def plot_trajectories(
    trajectory_2d: np.ndarray,
    x_2d: np.ndarray,
    y: np.ndarray,
    legend: bool = True,
    figsize=(10, 10),
) -> None:
    """Plot model trajectories and observed points in a shared 2D space.

    ``trajectory_2d`` shape: [n_timesteps, n_samples, 2]. It contains the 2D
    model trajectories / 2D dim after projecting their n-dimensional points into 2D.
    ``x_2d`` shape: [n_points, 2], the observed points in that same 2D space/ 2D projection (such as umap).
    ``y`` shape: [n_points], one timepoint label per observed point.

    For a UMAP visualization, fit the reducer on the observed data, then use
    that same fitted reducer to project the model output. The CFM output can
    stay in its original n-dimensional space for analysis. UMAP projection is
    for visualization, and can distort trajectory paths and distances.
    """
    n_samples = min(2000, trajectory_2d.shape[1])
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Observed points are colored by their timepoint labels.
    labels, label_codes = np.unique(y, return_inverse=True)
    scatter = ax.scatter(
        x_2d[:, 0],
        x_2d[:, 1],
        c=label_codes,
        s=4,
        alpha=0.8,
    )
    colorbar = fig.colorbar(
        scatter,
        ax=ax,
        ticks=np.arange(len(labels)),
        label="Timepoint",
    )
    colorbar.ax.set_yticklabels(labels)

    # Faint olive points show the projected samples at every trajectory step.
    ax.scatter(
        trajectory_2d[:, :n_samples, 0],
        trajectory_2d[:, :n_samples, 1],
        s=0.4,
        alpha=0.1,
        c="olive",
    )

    # Red lines highlight up to 15 individual projected trajectories.
    for i in range(min(15, n_samples)):
        ax.plot(
            trajectory_2d[:, i, 0],
            trajectory_2d[:, i, 1],
            alpha=0.9,
            c="red",
        )

    if legend:
        ax.legend([r"$p_0$", r"$p_t$", r"$p_1$", r"$X_t \mid X_0$"])
