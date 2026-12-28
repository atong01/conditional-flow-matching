"""Training utilities for flow matching on ordered single-cell populations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, Literal

import torch
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer
from tqdm.auto import trange


def load_checkpoint(
    checkpoint_path: str | Path,
    model: Module,
    optimizer: Optimizer,
    device: torch.device,
    score_model: Module | None = None,
) -> tuple[Module, Module | None, Optimizer, int]:
    """Restore flow, optional score, and optimizer state from a checkpoint."""
    # Checkpoints in this example store model objects, matching the original notebook.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_model = checkpoint["model"]
    if isinstance(saved_model, Module):
        model.load_state_dict(saved_model.state_dict())
    else:
        model.load_state_dict(saved_model)
    saved_optimizer = checkpoint["optimizer"]
    optimizer_state = (
        saved_optimizer.state_dict() if isinstance(saved_optimizer, Optimizer) else saved_optimizer
    )
    optimizer.load_state_dict(optimizer_state)
    if score_model is not None:
        saved_score_model = checkpoint["score_model"]
        if isinstance(saved_score_model, Module):
            score_model.load_state_dict(saved_score_model.state_dict())
        else:
            score_model.load_state_dict(saved_score_model)
    step = int(checkpoint.get("step", -1))
    print(f"Loaded model from {checkpoint_path}")
    return model, score_model, optimizer, step


def train_iter_ot(
    x0: Sequence[Tensor],
    x1: Sequence[Tensor],
    **kwargs: Any,
) -> None:
    """Perform one OT-CFM update with flow matching endpoint batches.

    Args:
        x0: Source endpoint batches, one for each matched interval.
        x1: Target endpoint batches aligned with ``x0``.
        **kwargs: Provides ``model``, ``optimizer``, and ``matcher``. The model
            predicts velocity from ``xt`` and ``t``; the optimizer updates the
            model; the matcher applies a conditional flow-matching rule to each
            paired ``x0``/``x1`` batch. The batch helper maps local times to
            global ``[0, 1]`` and scales target velocities to that time unit.
    """
    model: Module = kwargs["model"]
    optimizer: Optimizer = kwargs["optimizer"]
    matcher: Module = kwargs["matcher"]
    optimizer.zero_grad()
    t, xt, ut = make_adjacent_timepoint_flow_batch(matcher, x0, x1)
    prediction = model(torch.cat((xt, t[:, None]), dim=-1))
    loss = torch.mean((prediction - ut) ** 2)
    loss.backward()
    optimizer.step()


def train_iter_sf2m(
    x0: Sequence[Tensor],
    x1: Sequence[Tensor],
    **kwargs: Any,
) -> None:
    """Perform one SF2M flow and score optimization step."""
    model: Module = kwargs["model"]
    score_model: Module = kwargs["score_model"]
    optimizer: Optimizer = kwargs["optimizer"]
    matcher: Module = kwargs["matcher"]
    optimizer.zero_grad()
    t, xt, ut, noise = make_adjacent_timepoint_flow_batch(matcher, x0, x1, return_noise=True)
    score = score_model(torch.cat((xt, t[:, None]), dim=-1))
    # Recover the matcher-local time from the normalized global time in [0, 1].
    local_t = torch.remainder(t * len(x0), 1)
    lambda_t = matcher.compute_lambda(local_t)
    score_loss = torch.mean((lambda_t[:, None] * score + noise) ** 2)
    prediction = model(torch.cat((xt, t[:, None]), dim=-1))
    flow_loss = torch.mean((prediction - ut) ** 2)
    loss = flow_loss + score_loss
    loss.backward()
    optimizer.step()


def _save_checkpoint(
    checkpoint_path: Path,
    model: Module,
    score_model: Module | None,
    optimizer: Optimizer,
    step: int,
) -> None:
    """Save method models and optimizer using the original single-cell schema."""
    checkpoint = {"model": model, "optimizer": optimizer, "step": step}
    if score_model is not None:
        checkpoint["score_model"] = score_model
    torch.save(checkpoint, checkpoint_path)


def _report_validation_metrics(metrics: dict[str, float], context: str) -> float:
    """Print per-interval and aggregate validation metrics and return the aggregate."""
    if "aggregate" not in metrics:
        raise ValueError("validation_fn must return an 'aggregate' metric")
    aggregate = metrics["aggregate"]
    interval_metrics = {key: value for key, value in metrics.items() if key != "aggregate"}
    print(f"Validation {context}: interval MMD={interval_metrics}, aggregate MMD={aggregate:.6g}")
    return aggregate


def split_populations(
    populations: Sequence[Tensor],
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[list[Tensor], list[Tensor]]:
    """Split each timepoint independently into training and held-out cells."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if len(populations) < 2:
        raise ValueError("at least two timepoint populations are required")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    training: list[Tensor] = []
    validation: list[Tensor] = []
    for index, population in enumerate(populations):
        if population.ndim != 2 or population.shape[1] != 2:
            raise ValueError(f"population {index} must have shape [n_cells, 2]")
        if population.shape[0] < 2:
            raise ValueError(f"population {index} needs at least two cells")
        order = torch.randperm(population.shape[0], generator=generator)
        n_validation = min(
            population.shape[0] - 1, max(1, round(population.shape[0] * validation_fraction))
        )
        validation.append(population.index_select(0, order[:n_validation].to(population.device)))
        training.append(population.index_select(0, order[n_validation:].to(population.device)))
    return training, validation


def sample_adjacent_timepoint_endpoints(
    populations: Sequence[Tensor],
    batch_size: int,
    device: torch.device,
) -> tuple[list[Tensor], list[Tensor]]:
    """Independently sample tensor endpoints from each consecutive pair."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(populations) < 2:
        raise ValueError("at least two timepoint populations are required")
    if any(not isinstance(population, Tensor) for population in populations):
        raise TypeError("populations must contain torch.Tensor values")
    left: list[Tensor] = []
    right: list[Tensor] = []
    for index in range(len(populations) - 1):
        source, target = populations[index], populations[index + 1]
        if source.ndim != 2 or target.ndim != 2 or source.shape[1] != 2 or target.shape[1] != 2:
            raise ValueError(f"population pair {index} must contain 2D coordinates")
        if source.shape[0] == 0 or target.shape[0] == 0:
            raise ValueError(f"population pair {index} cannot contain an empty population")
        source_indices = torch.randint(source.shape[0], (batch_size,), device=source.device)
        target_indices = torch.randint(target.shape[0], (batch_size,), device=target.device)
        # This is a no-op when the sampled tensor is already on `device`.
        left.append(source.index_select(0, source_indices).to(device))
        right.append(target.index_select(0, target_indices).to(device))
    return left, right


def make_adjacent_timepoint_flow_batch(
    matcher: Module,
    x0_batches: Sequence[Tensor],
    x1_batches: Sequence[Tensor],
    return_noise: bool = False,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build concatenated supervision on a normalized global time interval.

    Each adjacent endpoint pair uses a local matcher time in ``[0, 1]``. The
    returned times map all pairs onto global ``[0, 1]``, and target velocities
    are scaled to represent derivatives with respect to that normalized time.
    """
    if len(x0_batches) == 0 or len(x0_batches) != len(x1_batches):
        raise ValueError("source and target batches must have equal non-zero length")
    times: list[Tensor] = []
    states: list[Tensor] = []
    velocities: list[Tensor] = []
    noises: list[Tensor] = []
    n_intervals = len(x0_batches)
    for interval, (x0, x1) in enumerate(zip(x0_batches, x1_batches, strict=True)):
        if x0.shape != x1.shape or x0.ndim != 2 or x0.shape[1] != 2:
            raise ValueError(f"endpoint batch {interval} must be matching [batch, 2] tensors")
        if return_noise:
            time, state, velocity, noise = matcher.sample_location_and_conditional_flow(
                x0, x1, return_noise=True
            )
            noises.append(noise)
        else:
            time, state, velocity = matcher.sample_location_and_conditional_flow(x0, x1)
        # Map this unit-length interval into its part of global time [0, 1].
        times.append((time + interval) / n_intervals)
        states.append(state)
        # Rescale dx/dt for the shorter normalized interval duration.
        velocities.append(velocity * n_intervals)
    result = (torch.cat(times), torch.cat(states), torch.cat(velocities))
    if return_noise:
        return (*result, torch.cat(noises))
    return result


def train_model(
    populations: Sequence[Tensor],
    device: torch.device,
    n_epochs: int,
    train_iter_func: Callable[..., None],
    checkpoint_path: str | Path,
    batch_size: int,
    steps_per_epoch: int = 1,
    mode: Literal["scratch", "resume", "inference"] = "scratch",
    validation_fn: Callable[[Module], dict[str, float]] | None = None,
    validation_every: int = 1,
    use_early_stopping: bool = False,
    early_stopping_patience: int = 10,
    min_improvement: float = 0.0,
    **kwargs: Any,
) -> tuple[Module, Module | None, Optimizer]:
    """Train from scratch, resume, or load a checkpoint for inference.

    ``populations`` must contain one ``[n_cells, 2]`` tensor per timepoint.
    ``n_epochs`` is the number of additional epochs to train, and each epoch
    contains ``steps_per_epoch`` optimization updates. The iteration function
    defines method-specific training. The shared loop samples endpoints from
    every adjacent population pair and passes them as ``x0`` and ``x1``;
    ``kwargs`` supplies the method's model, optimizer, matcher, and optional
    score model.
    """
    if n_epochs < 1:
        raise ValueError("n_epochs must be positive")
    if steps_per_epoch < 1:
        raise ValueError("steps_per_epoch must be positive")
    if validation_every < 1:
        raise ValueError("validation_every must be positive")
    if early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be positive")
    if min_improvement < 0:
        raise ValueError("min_improvement must be non-negative")
    if use_early_stopping and validation_fn is None:
        raise ValueError("early stopping requires validation_fn")
    if mode not in ("scratch", "resume", "inference"):
        raise ValueError(f"Invalid mode: {mode}")
    if any(not isinstance(population, Tensor) for population in populations):
        raise TypeError("populations must contain torch.Tensor values")
    model: Module = kwargs["model"]
    optimizer: Optimizer = kwargs["optimizer"]
    score_model: Module | None = kwargs.get("score_model")
    model.to(device)
    if score_model is not None:
        score_model.to(device)
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_exists = destination.exists()
    if mode == "inference" and checkpoint_exists:
        model, score_model, optimizer, _ = load_checkpoint(
            destination, model, optimizer, device, score_model
        )
        if validation_fn is not None:
            _report_validation_metrics(validation_fn(model), "loaded checkpoint")
    else:
        if mode == "resume" and checkpoint_exists:
            model, score_model, optimizer, last_step = load_checkpoint(
                destination, model, optimizer, device, score_model
            )
            start_step = last_step + 1
            start_epoch = start_step // steps_per_epoch
            print(f"Resuming training from epoch {start_epoch + 1}")
        else:
            start_step = 0
            start_epoch = 0
            print("Starting training from scratch.")
        step = start_step - 1
        end_epoch = start_epoch + n_epochs
        best_validation = float("inf")
        epochs_without_improvement = 0
        for epoch in trange(
            start_epoch,
            end_epoch,
            initial=start_epoch,
            total=end_epoch,
            desc="Epochs",
        ):
            for _ in range(steps_per_epoch):
                x0, x1 = sample_adjacent_timepoint_endpoints(populations, batch_size, device)
                train_iter_func(x0, x1, **kwargs)
                step += 1
            completed_epoch = epoch + 1
            should_validate = validation_fn is not None and (
                completed_epoch % validation_every == 0 or completed_epoch == end_epoch
            )
            improved = False
            if should_validate:
                aggregate = _report_validation_metrics(
                    validation_fn(model), f"epoch {completed_epoch}"
                )
                improved = aggregate < best_validation - min_improvement
                if improved:
                    best_validation = aggregate
                    epochs_without_improvement = 0
                    if use_early_stopping:
                        _save_checkpoint(destination, model, score_model, optimizer, step)
                elif use_early_stopping:
                    epochs_without_improvement += 1
            # Preserve the existing periodic checkpoint policy when early
            # stopping is off. With early stopping, keep the best validation model.
            if not use_early_stopping and (
                completed_epoch % 100 == 0 or completed_epoch == end_epoch
            ):
                _save_checkpoint(destination, model, score_model, optimizer, step)
                print(f"Saved model to {destination}")
            if use_early_stopping and epochs_without_improvement >= early_stopping_patience:
                print(f"Early stopping after epoch {completed_epoch}")
                break
        if use_early_stopping:
            model, score_model, optimizer, _ = load_checkpoint(
                destination, model, optimizer, device, score_model
            )
    return model, score_model, optimizer
