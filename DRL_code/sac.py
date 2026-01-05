import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
import torch.nn.functional as F

import replay_memory
import network
import trainer
from pyglet.gl import *
class SAC(trainer.Algorithm):
    """
    实现软演员 - 评论家（Soft Actor - Critic, SAC）算法的类。
    SAC 是一种基于最大熵强化学习的无模型离线策略算法，用于优化智能体在环境中的行为。
    """

    def __init__(self, state_shape, action_shape, device=torch.device('cuda'), seed=0,
                 batch_size=256, gamma=0.99, lr_actor=3e-4, lr_critic=3e-4, lr_entropy=3e-4,
                 replay_size=10**6, start_steps=10**4, tau=0.01, alpha=1.0, reward_scale=1.0, auto_coef=False):
        """
        初始化 SAC 算法的参数和组件。

        参数:
        state_shape (tuple): 状态的形状。
        action_shape (tuple): 动作的形状。
        device (torch.device): 计算设备，默认为 CUDA。
        seed (int): 随机数种子，默认为 0。
        batch_size (int): 训练时的批量大小，默认为 256。
        gamma (float): 折扣因子，默认为 0.99。
        lr_actor (float): 演员网络的学习率，默认为 3e-4。
        lr_critic (float): 评论家网络的学习率，默认为 3e-4。
        lr_entropy (float): 熵系数的学习率，默认为 3e-4。
        replay_size (int): 经验回放缓冲区的大小，默认为 10^6。
        start_steps (int): 开始学习前的步数，默认为 10^4。
        tau (float): 目标网络的软更新系数，默认为 0.01。
        alpha (float): 熵系数，默认为 1.0。
        reward_scale (float): 奖励的缩放因子，默认为 1.0。
        auto_coef (bool): 是否自动调整熵系数，默认为 False。
        """
        super().__init__()

        # 初始化经验回放缓冲区
        self.buffer = replay_memory.ReplayBuffer(
            buffer_size=replay_size,
            state_shape=state_shape,
            action_shape=action_shape,
            device=device,
        )

        # 构建 SAC 算法所需的深度神经网络
        self.actor = network.SACActor(
            state_shape=state_shape,
            action_shape=action_shape
        ).to(device)
        self.critic = network.SACCritic(
            state_shape=state_shape,
            action_shape=action_shape
        ).to(device)
        self.critic_target = network.SACCritic(
            state_shape=state_shape,
            action_shape=action_shape
        ).to(device).eval()

        # 是否自动调整熵系数
        self.auto_coef = auto_coef

        self.alpha = alpha  # 熵系数
        if self.auto_coef:  # 如果需要自动调整系数
            self.target_entropy = -torch.prod(torch.Tensor(action_shape).to(device)).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)

        # 初始化目标网络
        self.critic_target.load_state_dict(self.critic.state_dict())
        for param in self.critic_target.parameters():
            param.requires_grad = False

        # 定义优化器
        self.optim_actor = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.optim_critic = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        if self.auto_coef:
            self.optim_alpha = torch.optim.Adam([self.log_alpha], lr=lr_entropy)  # 3e-4

        # 其他参数
        self.learning_steps = 0
        self.batch_size = batch_size
        self.device = device
        self.gamma = gamma
        self.start_steps = start_steps
        self.tau = tau
        self.reward_scale = reward_scale

    def explore(self, state):
        """
        以探索模式选择动作，并返回动作的对数概率密度。

        参数:
        state (np.ndarray): 当前状态。

        返回:
        tuple: 包含动作和动作的对数概率密度的元组。
        """
        state = torch.tensor(state, dtype=torch.float, device=self.device).unsqueeze_(0)
        with torch.no_grad():
            action, log_pi = self.actor.sample(state)
        return action.cpu().numpy()[0], log_pi.item()

    def exploit(self, state):
        """
        以利用模式选择确定性动作。

        参数:
        state (np.ndarray): 当前状态。

        返回:
        np.ndarray: 确定性动作。
        """
        state = torch.tensor(state, dtype=torch.float, device=self.device).unsqueeze_(0)
        with torch.no_grad():
            action = self.actor(state)
        return action.cpu().numpy()[0]

    def is_update(self, steps):
        """
        判断是否需要进行学习更新。
        在学习开始的一定步数（start_steps）内不进行学习。

        参数:
        steps (int): 当前的步数。

        返回:
        bool: 是否需要更新。
        """
        return steps >= max(self.start_steps, self.batch_size)

    def step(self, env, state, t, steps):
        """
        执行一个时间步的交互，与环境进行交互并更新状态。

        参数:
        env (object): 环境对象。
        state (np.ndarray): 当前状态。
        t (int): 当前的时间步。
        steps (int): 当前的总步数。

        返回:
        tuple: 包含下一个状态和更新后的时间步的元组。
        """
        t += 1
        if steps <= self.start_steps:
            action = env.action_space.sample()
        else:
            action, _ = self.explore(state)
        next_state, reward, done, _ = env.step(action)

        if t == 1000:
            done_masked = False
        else:
            done_masked = done

        # 将经验添加到回放缓冲区
        self.buffer.append(state, action, reward, done_masked, next_state)

        # 在回合结束时，重置环境
        if done:
            t = 0
            next_state = env.reset()

        return next_state, t

    def update(self):
        """
        更新算法的参数，包括评论家网络、演员网络和熵系数（如果需要），并更新目标网络。
        """
        self.learning_steps += 1
        states, actions, rewards, dones, next_states = self.buffer.sample(self.batch_size)

        self.update_critic(states, actions, rewards, dones, next_states)
        self.update_actor(states)
        if self.auto_coef:
            self.update_entropy_coef(states)
        self.update_target()

    def update_critic(self, states, actions, rewards, dones, next_states):
        """
        更新评论家网络的参数。

        参数:
        states (torch.Tensor): 状态张量。
        actions (torch.Tensor): 动作张量。
        rewards (torch.Tensor): 奖励张量。
        dones (torch.Tensor): 回合结束标志张量。
        next_states (torch.Tensor): 下一个状态张量。
        """
        curr_qs1, curr_qs2 = self.critic(states, actions)

        with torch.no_grad():
            next_actions, log_pis = self.actor.sample(next_states)
            next_qs1, next_qs2 = self.critic_target(next_states, next_actions)
            next_qs = torch.min(next_qs1, next_qs2) - self.alpha * log_pis
        target_qs = rewards * self.reward_scale + (1.0 - dones) * self.gamma * next_qs

        loss_critic1 = (curr_qs1 - target_qs).pow_(2).mean()
        loss_critic2 = (curr_qs2 - target_qs).pow_(2).mean()

        self.optim_critic.zero_grad()
        (loss_critic1 + loss_critic2).backward(retain_graph=False)
        self.optim_critic.step()

    def update_actor(self, states):
        actions, log_pis = self.actor.sample(states)
        qs1, qs2 = self.critic(states, actions)
        loss_actor = (self.alpha * log_pis - torch.min(qs1, qs2)).mean()

        self.optim_actor.zero_grad()
        loss_actor.backward(retain_graph=False)
        self.optim_actor.step()

    def update_entropy_coef(self, states):
        _, log_pis = self.actor.sample(states)

        alpha_loss = -(self.log_alpha * (log_pis + self.target_entropy).detach()).mean()

        self.optim_alpha.zero_grad()
        alpha_loss.backward()
        self.optim_alpha.step()

        self.alpha = self.log_alpha.exp()

    def update_target(self):
        for t, s in zip(self.critic_target.parameters(), self.critic.parameters()):
            t.data.mul_(1.0 - self.tau)
            t.data.add_(self.tau * s.data)

    def backup_model(self, steps):
        torch.save(self.actor.state_dict(), 'SAC_STL_actor_' + str(steps) + '.pth')
        torch.save(self.critic.state_dict(), 'SAC_STL_critic_' + str(steps) + '.pth')






        






