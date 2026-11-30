import random
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        transition = (state, action, reward, next_state, done)
        self.memory.append(transition)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


if __name__ == "__main__":
    buffer = ReplayBuffer(3)

    buffer.add([1, 2], 0, 1.0, [2, 3], False)
    buffer.add([2, 3], 1, -1.0, [3, 4], True)

    print(len(buffer))
    print(buffer.sample(1))
