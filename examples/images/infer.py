import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torchdyn.core import NeuralODE
from torchvision.transforms import ToPILImage
from torchvision.utils import make_grid


def trajectory_variance(xt: torch.Tensor) -> torch.Tensor:
    """Return the mean variance and per-pixel variance for a batch at one time."""
    # Measure how much samples differ at each pixel
    pixel_var = xt.var(dim=0, correction=0)  # per-pixel variance at this time step , with shape [1, 28, 28]
    variance_at_t = pixel_var.mean()  # scalar overall dispersion of the sample distribution
    return variance_at_t



def infer_trajectory(
    x0: Tensor,
    t_span: Tensor,
    node: NeuralODE,
    n: int | None = None,
) -> Tensor:
    """Integrate the learned velocity field from noise (t=0) to generated samples (t=1)."""
    with torch.no_grad():  # inference mode, no gradient computation
        # Solve dx/dt = v_theta(t, x), starting from x0
        # traj shape: [num_time_points, batch_size, 1, 28, 28]
        traj = node.trajectory(x0, t_span=t_span)
    print(len(traj))
    # Show the final trajectory state as its own figure
    grid = make_grid(traj[-1, :100].view(-1, 1, 28, 28).clip(-1, 1), value_range=(-1, 1), padding=0, nrow=10)
    plt.figure()
    plt.imshow(ToPILImage()(grid))
    plt.title(f"Final state, t = {t_span[-1].item():.1f}")
    plt.axis("off")
    plt.show()
    # By default, visualize all returned time points
    if n is None:
        n = len(t_span)
    # Select n approximately equally spaced indices; this affects visualization only
    indices = torch.linspace(0, len(traj) - 1, steps=n, device="cpu").round().long()
    fig, axes = plt.subplots(1, n, figsize=(15, 3), squeeze=False)
    for ax, index in zip(axes[0], indices):
        xt = traj[index].view(-1, 1, 28, 28)
        # Calculate variance across samples before clipping
        var_t = trajectory_variance(xt)
        # Clip only for visualization, leaving the original trajectory unchanged
        grid = make_grid(xt.clip(-1, 1), value_range=(-1, 1), padding=0, nrow=10)
        ax.imshow(ToPILImage()(grid))
        ax.set_title(f"t = {t_span[index].item():.01f}\n$\sigma^2$ = {var_t:.4f}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    return traj
