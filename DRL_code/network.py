import torch
from torch import nn
from torch.distributions import Normal
import torch.nn.functional as F
import utility
from pyglet.gl import *

class SACActor(nn.Module):
    """
    定义一个 SAC（Soft Actor-Critic）算法中的演员网络类。
    演员网络用于生成动作。
    """

    def __init__(self, state_shape, action_shape):
        """
        初始化 SACActor 类。

        参数:
        state_shape (tuple): 输入状态的形状。
        action_shape (tuple): 输出动作的形状。
        """
        # 调用父类 nn.Module 的构造函数
        super().__init__()

        # 定义一个顺序的神经网络模块
        self.net = nn.Sequential(
            # 输入层，将状态的维度作为输入，输出 256 维
            nn.Linear(state_shape[0], 256),
            # ReLU 激活函数，增加网络的非线性，inplace=True 表示直接在原张量上进行修改
            nn.ReLU(inplace=True),
            # 第一个隐藏层，输入 256 维，输出 256 维
            nn.Linear(256, 256),
            # ReLU 激活函数
            nn.ReLU(inplace=True),
            # 输出层，输入 256 维，输出 2 倍动作维度，用于后续分离出均值和对数标准差
            nn.Linear(256, 2 * action_shape[0]),
        )

    def forward(self, states):
        """
        定义网络的前向传播过程，用于确定性动作输出。

        参数:
        states (torch.Tensor): 输入的状态张量。

        返回:
        torch.Tensor: 经过 tanh 激活后的动作张量。
        """
        # 通过网络计算输出，并在最后一个维度上分成两部分，取第一部分作为均值
        # 对均值应用 tanh 激活函数，将动作值限制在 [-1, 1] 范围内
        return torch.tanh(self.net(states).chunk(2, dim=-1)[0])

    def sample(self, states):
        """
        从动作分布中采样动作，使用重参数化技巧。

        参数:
        states (torch.Tensor): 输入的状态张量。

        返回:
        torch.Tensor: 采样得到的动作张量。
        """
        # 通过网络计算输出，并在最后一个维度上分成两部分，分别得到均值和对数标准差
        means, log_stds = self.net(states).chunk(2, dim=-1)
        # 调用 utility 模块中的 reparameterize 函数，使用重参数化技巧采样动作
        return utility.reparameterize(means, log_stds.clamp(-20, 2))

class SACCritic(nn.Module):
    """
    定义一个 SAC（Soft Actor-Critic）算法中的评论家网络类。
    评论家网络用于评估状态 - 动作对的价值。
    """

    def __init__(self, state_shape, action_shape):
        """
        初始化 SACCritic 类。

        参数:
        state_shape (tuple): 输入状态的形状。
        action_shape (tuple): 输入动作的形状。
        """
        # 调用父类 nn.Module 的构造函数
        super().__init__()

        # 定义第一个评论家网络
        self.net1 = nn.Sequential(
            # 输入层，将状态和动作拼接后的维度作为输入，输出 256 维
            nn.Linear(state_shape[0] + action_shape[0], 256),
            # ReLU 激活函数，增加网络的非线性
            nn.ReLU(inplace=True),
            # 第一个隐藏层，输入 256 维，输出 256 维
            nn.Linear(256, 256),
            # ReLU 激活函数
            nn.ReLU(inplace=True),
            # 输出层，输入 256 维，输出 1 维，表示状态 - 动作对的价值
            nn.Linear(256, 1),
        )

        # 定义第二个评论家网络，用于减少过估计问题
        self.net2 = nn.Sequential(
            # 输入层，将状态和动作拼接后的维度作为输入，输出 256 维
            nn.Linear(state_shape[0] + action_shape[0], 256),
            # ReLU 激活函数
            nn.ReLU(inplace=True),
            # 第一个隐藏层，输入 256 维，输出 256 维
            nn.Linear(256, 256),
            # ReLU 激活函数
            nn.ReLU(inplace=True),
            # 输出层，输入 256 维，输出 1 维，表示状态 - 动作对的价值
            nn.Linear(256, 1),
        )

    def forward(self, states, actions):
        """
        定义网络的前向传播过程。

        参数:
        states (torch.Tensor): 输入的状态张量。
        actions (torch.Tensor): 输入的动作张量。

        返回:
        tuple: 包含两个评论家网络输出的元组。
        """
        # 将状态和动作在最后一个维度上拼接起来
        x = torch.cat([states, actions], dim=-1)
        # 分别通过两个评论家网络进行前向传播，并返回结果
        return self.net1(x), self.net2(x)


