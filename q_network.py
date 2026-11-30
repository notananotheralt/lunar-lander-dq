import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()

        self.layers = nn.Sequential(
            # learn useful state patterns
            nn.Linear(state_size, 128),
            # nonlinear decision boundaries
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            # one score per action
            nn.Linear(128, action_size)
        )

    def forward(self, state):
        return self.layers(state)


if __name__ == "__main__":
    network = QNetwork(8, 4)
    sample_state = torch.zeros(1, 8)
    print(network(sample_state))
    print(network(sample_state).shape)
