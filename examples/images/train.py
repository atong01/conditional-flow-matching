from pathlib import Path
from typing import Any, Callable, Literal
from tqdm import tqdm
import torch


def load_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[torch.nn.Module, torch.optim.Optimizer, int]:
    """Restore model parameters and optimizer state from a saved checkpoint."""
    # Load the saved checkpoint and map its tensors to the current device (CPU/GPU)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # Restore the learned model parameters (weights and biases) and persistent buffers
    model.load_state_dict(checkpoint["model"])
    # Restore Adam's accumulated first and second moments, step counters and hyperparameters
    optimizer.load_state_dict(checkpoint["optimizer"])
    epoch = checkpoint["epoch"]  # Zero-based index of the last completed epoch
    print(f"Loaded model from {checkpoint_path}")
    return model, optimizer, epoch


def train_model(
    train_loader: Any,
    device: torch.device,
    n_epochs: int,
    train_iter_func: Callable[..., None],
    checkpoint_path: str | Path,
    mode: Literal["scratch", "resume", "inference"] = "scratch",
    **kwargs: Any,
) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    """Train from scratch, resume from a checkpoint, or load a checkpoint for inference.

    n_epochs specifies the number of additional epochs to train. train_iter_func defines
    the method-specific training logic; kwargs contains its model and optimizer objects.
    """
    checkpoint_path = Path(checkpoint_path)  # model checkpoint path
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_exists = checkpoint_path.exists()
    model = kwargs["model"]
    optimizer = kwargs["optimizer"]
    if mode not in ("scratch", "resume", "inference"):
        raise ValueError(f"Invalid mode: {mode}")

    if not checkpoint_exists or mode in ("scratch", "resume"):
        # Train from scratch or resume training
        if checkpoint_exists and mode == "resume":
            model, optimizer, last_epoch = load_checkpoint(checkpoint_path, model, optimizer, device)
            start_epoch = last_epoch + 1
            print(f"Resuming training from epoch {start_epoch + 1}")
        else:
            # Use freshly initialized parameters; an existing checkpoint is overwritten
            start_epoch = 0
            print("Starting training from scratch.")
        end_epoch = start_epoch + n_epochs
        for epoch in range(start_epoch, end_epoch):
            print(f"Epoch {epoch + 1}/{end_epoch}")
            for i, data in tqdm(enumerate(train_loader), total=len(train_loader)):
                x1 = data[0].to(device)  # target distribution is the MNIST images
                x0 = torch.randn_like(x1)  # random noise as the source distribution
                # The flow matching method determines pairings, intermediate states and target velocity
                train_iter_func(x0, x1, **kwargs)
            # Save after each completed epoch so interrupted runs can resume
            torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint_path)
            print(f"Saved model to {checkpoint_path}")
    else:  # mode is inference
        # Restore the checkpoint without performing additional training
        model, optimizer, _ = load_checkpoint(checkpoint_path, model, optimizer, device)
    return model, optimizer
