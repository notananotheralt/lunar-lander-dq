import random
import torch


def select_action(network, state, action_count, epsilon):
    if random.random() < epsilon:
        return random.randint(0, action_count - 1)

    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        action_values = network(state_tensor)

    return action_values.argmax(dim=1).item()
