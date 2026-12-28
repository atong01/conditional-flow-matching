# single perceptron - Maps a vector to a scalar
    # computes: # $y = \mathbb{1}(w^Tx+b>0)$
    # modern artificial neuron generalizes this to: # $y = \sigma(w^Tx+b)$
    # where $\sigma$ can be ReLU, GELU, SiLU
# Single layer of perceptrons - number of neurons according to layer width:
#     Maps a vector to another vector: $h=\sigma(Wx+b)$
#     Each neuron has its own weights and bias: $h_i=\sigma(w_i^Tx+b_i)$
#     Each neuron receives the same input vector x of all inputs
# Multilayer perceptron (MLP)- Stack layers sequentially (Fully Connected Network):
    # Each neuron receives the entire output vector of the preceding layer
    # The final layer may optionally have an activation function $\sigma_{\text{out}}$ depending on the task
    # $h_1 = \sigma(W_1x+b_1)$
    # ..
    # $h_i = \sigma(W_ih_{i-1}+b_i)$
    # ..
    # $y=\sigma_{\text{out}}(W_nh_{n-1}+b_n)$


import torch


class MLP(torch.nn.Module):
    def __init__(self, dim, out_dim=None, w=64, time_varying=False):
        super().__init__()
        self.time_varying = time_varying
        if out_dim is None:
            out_dim = dim
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim + (1 if time_varying else 0), w),
            torch.nn.SELU(),
            torch.nn.Linear(w, w),
            torch.nn.SELU(),
            torch.nn.Linear(w, w),
            torch.nn.SELU(),
            torch.nn.Linear(w, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class GradModel(torch.nn.Module):
    def __init__(self, action):
        super().__init__()
        self.action = action

    def forward(self, x):
        x = x.requires_grad_(True)
        grad = torch.autograd.grad(torch.sum(self.action(x)), x, create_graph=True)[0]
        return grad[:, :-1]
