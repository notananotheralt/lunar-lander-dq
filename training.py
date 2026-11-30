import torch
from torch.nn import functional as F


def train_step(network, target_network, optimizer, buffer, batch_size, gamma):
    # wait for full batch
    if len(buffer) < batch_size:
        return None

    batch = buffer.sample(batch_size)
    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.tensor(states, dtype=torch.float32)
    actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
    rewards = torch.tensor(rewards, dtype=torch.float32)
    next_states = torch.tensor(next_states, dtype=torch.float32)
    dones = torch.tensor(dones, dtype=torch.float32)

    # pick out the action valz
    current_values = network(states).gather(1, actions).squeeze(1)

    # freeze target calc
    with torch.no_grad():
        next_values = target_network(next_states).max(dim=1).values
        target_values = rewards + gamma * next_values * (1 - dones)

    loss = F.mse_loss(current_values, target_values)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()
