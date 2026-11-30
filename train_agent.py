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
