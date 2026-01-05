import numpy as np
import torch
from torch import nn

class ReplayBuffer:
    """
    该类实现了一个经验回放缓冲区，用于存储智能体与环境交互的经验数据。
    经验回放缓冲区在强化学习中是一个重要的组件，它可以帮助打破数据之间的相关性，提高训练的稳定性。
    """

    def __init__(self, buffer_size, state_shape, action_shape, device):
        """
        初始化经验回放缓冲区。

        参数:
        buffer_size (int): 缓冲区的最大容量。
        state_shape (tuple): 状态的形状。
        action_shape (tuple): 动作的形状。
        device (torch.device): 数据存储的设备（如 CPU 或 GPU）。
        """
        # 当前插入位置的索引
        self._p = 0
        # 当前缓冲区中存储的经验数量
        self._n = 0
        # 缓冲区的最大容量
        self.buffer_size = buffer_size

        # 用于存储状态的张量，形状为 (buffer_size, *state_shape)
        self.states = torch.empty((buffer_size, *state_shape), dtype=torch.float, device=device)
        # 用于存储动作的张量，形状为 (buffer_size, *action_shape)
        self.actions = torch.empty((buffer_size, *action_shape), dtype=torch.float, device=device)
        # 用于存储奖励的张量，形状为 (buffer_size, 1)
        self.rewards = torch.empty((buffer_size, 1), dtype=torch.float, device=device)
        # 用于存储回合结束标志的张量，形状为 (buffer_size, 1)
        self.dones = torch.empty((buffer_size, 1), dtype=torch.float, device=device)
        # 用于存储下一个状态的张量，形状为 (buffer_size, *state_shape)
        self.next_states = torch.empty((buffer_size, *state_shape), dtype=torch.float, device=device)

    def append(self, state, action, reward, done, next_state):
        """
        向缓冲区中添加一条经验数据。

        参数:
        state (np.ndarray): 当前状态。
        action (np.ndarray): 执行的动作。
        reward (float): 获得的奖励。
        done (bool): 回合是否结束的标志。
        next_state (np.ndarray): 下一个状态。
        """
        # 将当前状态从 NumPy 数组转换为 PyTorch 张量，并复制到缓冲区中
        self.states[self._p].copy_(torch.from_numpy(state))
        # 将执行的动作从 NumPy 数组转换为 PyTorch 张量，并复制到缓冲区中
        self.actions[self._p].copy_(torch.from_numpy(action))
        # 将获得的奖励存储到缓冲区中
        self.rewards[self._p] =  float(np.clip(reward, -1e6, 1e6))
        # 将回合结束标志存储到缓冲区中
        self.dones[self._p] = float(done)
        # 将下一个状态从 NumPy 数组转换为 PyTorch 张量，并复制到缓冲区中
        self.next_states[self._p].copy_(torch.from_numpy(next_state))

        # 更新插入位置的索引，使用取模运算确保索引在缓冲区容量范围内
        self._p = (self._p + 1) % self.buffer_size
        # 更新当前缓冲区中存储的经验数量，确保不超过缓冲区的最大容量
        self._n = min(self._n + 1, self.buffer_size)

    def sample(self, batch_size):
        """
        从缓冲区中随机采样一批经验数据。

        参数:
        batch_size (int): 采样的经验数量。

        返回:
        tuple: 包含采样的状态、动作、奖励、回合结束标志和下一个状态的元组。
        """
        # 从 0 到当前缓冲区中存储的经验数量之间随机选择 batch_size 个索引
        idxes = np.random.randint(low=0, high=self._n, size=batch_size)
        return (
            # 根据采样的索引获取状态
            self.states[idxes],
            # 根据采样的索引获取动作
            self.actions[idxes],
            # 根据采样的索引获取奖励
            self.rewards[idxes],
            # 根据采样的索引获取回合结束标志
            self.dones[idxes],
            # 根据采样的索引获取下一个状态
            self.next_states[idxes]
        )
