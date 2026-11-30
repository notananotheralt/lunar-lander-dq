import gymnasium as gym
import torch

from action_selection import select_action
from q_network import QNetwork
from replay_buffer import ReplayBuffer
from training import train_step


env = gym.make("LunarLander-v3")

state_size = env.observation_space.shape[0]
action_count = env.action_space.n

network = QNetwork(state_size, action_count)
target_network = QNetwork(state_size, action_count)

target_network.load_state_dict(network.state_dict())

optimizer = torch.optim.Adam(network.parameters(), lr=0.001)

buffer = ReplayBuffer(10000)

episodes = 200
batch_size = 64
gamma = 0.99

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.99

target_update_frequency = 10
episode_returns = []

for episode in range(episodes):
    state, info = env.reset(seed=episode)

    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):
        action = select_action(network, state, action_count, epsilon)

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        buffer.add(state, action, reward, next_state, done)

        loss = train_step(
            network,
            target_network,
            optimizer,
            buffer,
            batch_size,
            gamma
        )

        state = next_state
        total_reward += reward

    episode_returns.append(total_reward)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    if (episode + 1) % target_update_frequency == 0:
        target_network.load_state_dict(network.state_dict())

    print(
        f"Episode {episode + 1}/{episodes}, "
        f"Return: {total_reward:.2f}, "
        f"Epsilon: {epsilon:.3f}"
    )

torch.save(network.state_dict(), "lunar_lander_dqn.pt")
env.close()
