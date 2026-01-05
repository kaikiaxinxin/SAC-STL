from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
from matplotlib import animation
from time import time
from datetime import timedelta
import numpy as np
import torch
import pandas as pd

from pyglet import *




class Trainer:
    """
    该类用于训练和评估强化学习算法。它管理训练过程，包括与环境的交互、算法更新、策略评估和结果可视化。

    参数:
    env (object): 训练环境。
    env_test (object): 测试环境。
    algo (object): 要训练的算法对象，必须实现 `Algorithm` 抽象基类中的方法。
    seed (int, optional): 随机数种子，默认为 0。
    num_steps (int, optional): 训练的总步数，默认为 10^6。
    eval_interval (int, optional): 评估策略的间隔步数，默认为 10^4。
    num_eval_episodes (int, optional): 每次评估时运行的回合数，默认为 1。
    """
    def __init__(self, env, env_test, algo, seed=0, num_steps=10**6, eval_interval=10**4, num_eval_episodes=1):
        # 初始化训练环境
        self.env = env
        # 初始化测试环境
        self.env_test = env_test
        # 初始化要训练的算法
        self.algo = algo

        # 用于存储训练过程中的步数、平均回报和成功率
        self.returns = {'step': [], 'return': [], 'success_rate':[]}

        # 训练的总步数
        self.num_steps = num_steps
        # 评估策略的间隔步数
        self.eval_interval = eval_interval
        # 每次评估时运行的回合数
        self.num_eval_episodes = num_eval_episodes

    def train(self):
        """
        训练算法的主循环。与环境交互，更新算法，并定期评估策略。
        """
        # 记录训练开始时间
        self.start_time = time()

        # 初始化时间步
        t = 0

        # 重置训练环境并获取初始状态
        state = self.env.reset()

        # 开始训练循环，直到达到指定的总步数
        for steps in range(1, self.num_steps + 1): # num_steps = 6 * 10 ** (5)
            # 算法执行一步，与环境交互并更新状态和时间步
            state, t = self.algo.step(self.env, state, t, steps)

            # 检查是否需要更新算法
            if self.algo.is_update(steps):
                # 执行算法更新
                self.algo.update()

            # 每隔 eval_interval 步评估一次学习到的策略
            if steps % self.eval_interval == 0:
                # 执行策略评估
                self.evaluate(steps)
        # 保存最终策略的 GIF 动画
        self.save_gif()

    def save_gif(self):
        """
        保存测试环境的 GIF 动画，展示最终策略的表现。
        """
        # 存储环境渲染的图像帧
        images = []
        # 存储时间标记
        times = []
        # 重置测试环境并获取初始状态
        state = self.env_test.reset()
        # 标记回合是否结束
        done = False
        # 初始化时间
        time_elapsed = 0.0
        # 设置帧率
        fps = 20
        dt = 1.0 / fps

        # 循环直到回合结束或达到指定的持续时间
        while not done and time_elapsed < 30.0:  # 限制时间为10秒
            # 渲染当前环境状态并添加到图像帧列表
            images.append(self.env_test.render(mode='rgb_array'))
            # 记录当前时间
            times.append(time_elapsed)
            # 使用算法的 exploit 方法选择动作
            action = self.algo.exploit(state)
            # 执行动作并获取新状态、奖励、回合结束标志等信息
            state, reward, done, _ = self.env_test.step(action)
            # 增加时间
            time_elapsed += dt
        # 显示并保存 GIF 动画，只显示前10秒
        self.display_video(images, times, gif_filename='env.gif', duration=30, fps=fps)

    def display_video(self, frames, times, gif_filename='env.gif', duration=30, fps=20):
        """
        显示并保存一系列图像帧为 GIF 动画。

        参数:
        frames (list): 包含图像帧的列表。
        times (list): 包含每个时间节点的时间。
        gif_filename (str): 保存的 GIF 文件名。
        duration (int): 动画的持续时间（秒）。
        fps (int): 动画的帧率。
        """
        # 设置图形窗口的大小和分辨率
        fig, ax = plt.subplots(figsize=(10, 10), dpi=50)
        # 显示第一帧图像
        patch = ax.imshow(frames[0])
        # 关闭坐标轴显示
        ax.axis('on')

        # 计算要显示的帧数
        max_frames = duration * fps
        frames = frames[:max_frames]
        times = times[:max_frames]

        def animate(i):
            """
            更新动画帧的函数。

            参数:
            i (int): 当前帧的索引。
            """
            # 更新图像显示为当前帧
            patch.set_data(frames[i])
            # 清除之前的文本
            for text in ax.texts:
                text.remove()
            # 在图像上显示时间标记
            ax.text(1.0, 0.95, f'Time: {times[i]:.1f}s', color='white', fontsize=25, backgroundcolor='black', ha='right', va='bottom', transform=ax.transAxes)
            
        # 创建动画对象
        anim = animation.FuncAnimation(fig, animate, frames=len(frames), interval=50)

        # 保存动画为 GIF 文件
        anim.save(gif_filename, writer='pillow', fps=fps)
    def evaluate(self, steps):
        """
        评估当前策略的性能。在多个回合中运行策略，并记录平均回报和成功率。

        参数:
        steps (int): 当前的训练步数。
        """
        # 存储每个回合的回报
        returns = []
        # 存储每个回合的评估值
        evaluates = []
        # 折扣因子
        GAMMA = 0.99

        # 运行多个回合进行策略评估
        for _ in range(self.num_eval_episodes): # 100 episodes for policy evaluation
            # 初始化评估值
            evaluate_val = 1.0
            # 重置测试环境并获取初始状态
            state = self.env_test.reset()
            # 评估 STL 公式的初始值
            eval_temp = self.env_test.evaluate_stl_formula() # Return 1.0.
            # 更新评估值
            evaluate_val = min(evaluate_val, eval_temp) # \Phi = G\phi
            # 标记回合是否结束
            done = False
            # 初始化回合总回报
            episode_return = 0.0
            # 初始化折扣因子计数器
            gamma_count = 0

            # 循环直到回合结束
            while not done:
                # 使用算法的 exploit 方法选择动作
                action = self.algo.exploit(state)
                # 执行动作并获取新状态、奖励、回合结束标志等信息
                state, reward, done, _ = self.env_test.step(action)
                # 评估 STL 公式的当前值
                eval_temp = self.env_test.evaluate_stl_formula() # Return 0.0, if the past state sequence does not satisfy the STL specification at the time after k=tau-1.
                # 更新评估值
                evaluate_val = min(evaluate_val, eval_temp) # \Phi = G\phi
                # 累加回合总回报
                episode_return += (GAMMA**(gamma_count)) * reward
                # 增加折扣因子计数器
                gamma_count += 1

            # 将当前回合的评估值添加到列表
            evaluates.append(evaluate_val)
            # 将当前回合的回报添加到列表
            returns.append(episode_return)

        # 计算平均回报
        mean_return = np.mean(returns)
        # 计算成功率
        success_rate = np.mean(evaluates)
        # 记录当前步数
        self.returns['step'].append(steps)
        # 记录平均回报
        self.returns['return'].append(mean_return)
        # 记录成功率
        self.returns['success_rate'].append(success_rate)

        # 打印当前步数、平均回报、成功率和训练时间
        print(f'Num steps: {steps:<6}   '
              f'Return: {mean_return:<5.1f}   '
              f'Success Rate: {success_rate:<5.2f}   '
              f'Time: {self.time}')
        # 每 100000 步备份一次模型
        if steps % 100000 == 0:
            self.algo.backup_model(steps)

    def plot(self):
        """
        将训练过程中的回报和成功率保存为 CSV 文件。
        """
        # 将回报数据转换为 DataFrame 并保存为 CSV 文件
        datasets = pd.DataFrame(self.returns['return'])
        datasets.to_csv('returns.csv', mode='w')
        # 将成功率数据转换为 DataFrame 并保存为 CSV 文件
        datasets = pd.DataFrame(self.returns['success_rate'])
        datasets.to_csv('success.csv', mode='w')

    @property
    def time(self):
        """
        获取从训练开始到现在的时间。

        返回:
        str: 格式化的时间字符串。
        """
        return str(timedelta(seconds=int(time() - self.start_time)))

class Algorithm(ABC):
    """
    定义一个抽象基类 Algorithm，用于表示强化学习算法。
    所有具体的强化学习算法类都应该继承自这个抽象基类，并实现其中定义的抽象方法。
    """

    @abstractmethod
    def explore(self, state):
        """
        该方法用于在探索模式下选择动作。
        在探索过程中，算法通常会以一定的随机性选择动作，以发现更多的状态-动作对。

        参数:
        state: 当前环境的状态。

        返回:
        要执行的动作。
        """
        pass

    @abstractmethod
    def exploit(self, state):
        """
        该方法用于在利用模式下选择动作。
        在利用过程中，算法会根据当前学习到的策略选择最优动作。

        参数:
        state: 当前环境的状态。

        返回:
        要执行的动作。
        """
        pass

    @abstractmethod
    def is_update(self, steps):
        """
        该方法用于判断是否需要对算法进行更新。
        根据当前的训练步数，决定是否触发算法的更新操作。

        参数:
        steps: 当前的训练步数。

        返回:
        布尔值，表示是否需要更新算法。
        """
        pass

    @abstractmethod
    def step(self, env, state, t, steps):
        """
        该方法用于执行一个时间步的交互。
        在每个时间步中，算法与环境进行交互，选择动作并更新状态。

        参数:
        env: 环境对象，用于与环境进行交互。
        state: 当前环境的状态。
        t: 当前的时间步。
        steps: 当前的训练步数。

        返回:
        新的状态和更新后的时间步。
        """
        pass

    @abstractmethod
    def update(self):
        """
        该方法用于更新算法的参数。
        根据当前的经验数据，对算法的策略、价值函数等进行更新。

        返回:
        无
        """
        pass

    @abstractmethod
    def backup_model(self, steps):
        """
        该方法用于备份模型。
        在训练过程中，根据当前的训练步数，定期保存模型的参数。

        参数:
        steps: 当前的训练步数。

        返回:
        无
        """
        pass
