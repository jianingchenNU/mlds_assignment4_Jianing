import torch.nn as nn

ACTS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


class MLP(nn.Module):
    def __init__(self, act):
        super().__init__()
        # Activations have no parameters, so the same seed gives the same weights for every act.
        self.net = nn.Sequential(nn.Linear(784, 128), ACTS[act](), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)
