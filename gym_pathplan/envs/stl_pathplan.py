import numpy as np
import math
from pyglet.gl import *
# 导入 OpenAI Gym 库，这是一个用于开发和比较强化学习算法的工具包
import gym
# 从 gym 库中导入 error、spaces 和 utils 模块
# error 模块包含了 Gym 库中可能出现的错误类
# spaces 模块定义了各种动作和观测空间的类型
# utils 模块提供了一些实用工具函数
from gym import error, spaces, utils
# 从 gym.utils 子模块中导入 seeding 模块，用于生成随机数种子，确保实验的可重复性
from gym.utils import seeding

# 导入 sys 模块，该模块提供了一些与 Python 解释器和系统相关的功能
# 例如访问命令行参数、标准输入输出等，但在当前代码中未使用
import sys
# 导入 os 模块，该模块提供了与操作系统进行交互的功能
# 例如文件和目录操作、环境变量访问等，但在当前代码中未使用
import os

# 注释掉的导入语句，若取消注释可从 gym 库的经典控制环境子模块中导入 rendering 模块
# rendering 模块用于可视化环境，例如绘制图形、动画等
from gym.envs.classic_control import rendering
##########################################################################################
# With Preprocess (dim(\hat{z})=25)
# 表示接下来的代码实现的是经过预处理的环境，其状态维度为 25
##########################################################################################
class STL_Problem_Preprocess(gym.Env):

    """
    定义一个名为 STL_Problem_Preprocess 的类，继承自 gym.Env 类，用于解决经过预处理的特定强化学习问题。
    该问题涉及机器人在二维空间中的运动，目标是满足特定的信号时序逻辑（STL）公式。
    """
    metadata = {'render.modes': ['human', 'rgb_array']}
    def __init__(self):
        """
        初始化 STL_Problem_Preprocess 类的实例。
        该方法设置了环境的各种参数，包括渲染区域、动力学系统的采样周期、
        子信号时序逻辑（subSTL）的时间边界、动作和观测空间等。
        """
        # The area of render is [(0.0,0.0),(0.0,max_y),(max_x,0.0),(max_x,max_y)]
        self._max_x_of_window = 5.0  # 渲染窗口的最大 x 坐标
        self._max_y_of_window = 5.0  # 渲染窗口的最大 y 坐标

        self.dt = 0.1  # The sampling period of the dynamical system. 动力学系统的采样周期
        self._max_episode_steps = 1000  # 每个回合的最大步数
        self.trajectory = []  # 存储 (x, y) 坐标
        # The time bound of subSTL
        hrz_phi = 99.  # 子 STL 公式的时间范围
        self.phi_1_timebound = [0.0, hrz_phi]  # 子 STL 公式 1 的时间边界
        self.phi_2_timebound = [0.0, hrz_phi]  # 子 STL 公式 2 的时间边界
        self.tau = int(hrz_phi + 1)  # hrz(phi) + 1，用于确定过去状态的数量
        # 定义矩形障碍物
        
        self.obstacles = [
            {'type': 'rectangle', 'bottom_left': (0.0, 1.75), 'width': 0.9, 'height': 1.5},
            {'type': 'rectangle', 'bottom_left': (4.0, 3.75), 'width': 1.0, 'height': 1.5},
            {'type': 'rectangle', 'bottom_left': (1.75, 4.25), 'width': 1.5, 'height': 1.5},
            {'type': 'rectangle', 'bottom_left': (3.75, 1.75), 'width': 0.9, 'height': 1.5},
            {'type': 'rectangle', 'bottom_left': (1.75, 0), 'width': 1.5, 'height': 0.9},
             {'type': 'circle', 'center': (3.25, 3.65), 'radius': 0.5},
              {'type': 'circle', 'center': (2.5, 2.5), 'radius': 0.5},
            ]
        # The num of past actions of eended state (delta)
        self.num_of_past_actions = 10  # 扩展状态中过去动作的数量

        # true delay (uncertain value for the agent)
        self.d_sc = 3  # 未使用的延迟参数
        self.d_ca = 4  # 未使用的延迟参数
        self.network_delay = 7  # 网络延迟

        # log-sum-exp app parameter (beta)
        self.beta = 100.  # log-sum-exp 近似参数

        # robot param for render
        self.robot_radius = 0.15  # [m] 机器人的半径，用于渲染

        # action param
        self.max_velocity = 1.0   # [m/s] 最大线速度
        self.min_velocity = -1.0  # [m/s] 最小线速度
        self.max_angular_velocity = 1.0  # [rad/s] 最大角速度
        self.min_angular_velocity = -1.0 # [rad/s] 最小角速度

        self.num_steps = 0  # env_step counter 环境步数计数器

        # [car_x, car_y, car_yaw]
        self.high = np.array([np.inf, np.inf, np.pi], dtype=np.float32)  # 观测空间的上限
        self.low = np.array([-np.inf, -np.inf, -np.pi], dtype=np.float32)  # 观测空间的下限
        self.car_dim = 3  # 车辆状态的维度

        self.low_extended_state_space = -np.ones(self.car_dim + 2 + self.num_of_past_actions*2)  # 扩展状态空间的下限
        self.high_extended_state_space = np.ones(self.car_dim + 2 + self.num_of_past_actions*2)  # 扩展状态空间的上限

        # set action_space (velocity[m/s], omega[rad/s])
        self.action_low  = np.array([self.min_velocity, self.min_angular_velocity])  # 动作空间的下限
        self.action_high = np.array([self.max_velocity, self.max_angular_velocity])  # 动作空间的上限

        self.action_space = spaces.Box(low=self.action_low, high=self.action_high, shape =(2,), dtype=np.float32)  # 定义动作空间

        # 定义观测空间，移除不必要的反斜杠
        self.observation_space = spaces.Box(
            low=self.low,
            high=self.high,
            dtype=np.float32
        )

        # 定义扩展状态空间，移除不必要的反斜杠
        self.extended_state_space = spaces.Box(
            low=self.low_extended_state_space,
            high=self.high_extended_state_space,
            dtype=np.float32
        )

        self.seed()  # 设置随机数种子
        self.viewer = None  # 初始化渲染器
        self.vis_lidar = True  # 是否可视化激光雷达数据

        # varphi_{1}, varphi_{2}##################
        self.init_low_x = 0.0  # 初始区域的最小 x 坐标
        self.init_low_y = 0.0  # 初始区域的最小 y 坐标
        self.init_high_x = 1.5  # 初始区域的最大 x 坐标
        self.init_high_y = 1.5  # 初始区域的最大 y 坐标

        self.stl_1_low_x = 3.5  
        self.stl_1_low_y = 0.0
        self.stl_1_high_x = 5.0
        self.stl_1_high_y = 1.5   

        self.stl_2_low_x = 0   
        self.stl_2_low_y = 3.5
        self.stl_2_high_x = 1.5
        self.stl_2_high_y = 5.0



    def reset(self): 
        # Initialize the system state, the extended state, and past action sequence. 

        # initial state x=[x0(m), x1(m), x2(rad)]
        init_x0 = self.np_random.uniform(low=self.init_low_x, high=self.init_high_x)
        init_x1 = self.np_random.uniform(low=self.init_low_y, high=self.init_high_y)
        init_x2 = self.np_random.uniform(low=-np.pi/2, high=np.pi/2)

        # past trajectory memory [x_{t-tau+1},x_{t-tau+2},...,x_{t}]
        self.past_state_trajectory = [] 

        # past action memory [a_{t-D},a_{t-D+1},...,a_{t-1}]
        self.past_action_list = [] 
        self.trajectory = []

        for i in range(self.tau): # The initial past state trajectory is [x_0,x_0,...,x_0]
            current_state = np.array([init_x0, init_x1, init_x2])
            self.past_state_trajectory.append(current_state)
        for i in range(self.num_of_past_actions): # The initial past action memory is [0,0,...,0]
            temp_action = np.array([0.0,0.0]) # 0_{n_u}
            self.past_action_list.append(temp_action)

        self.num_steps = 0 # counter of exploration steps

        self.state = np.array([init_x0, init_x1, init_x2]) # the current state of the car

        # Construct tau-D-state
        self.observation = self.observe(self.past_state_trajectory, self.past_action_list) # z_{0} 
        
        self.done = False

        return self.observation # z_0= [[x_0...x_0]^T [0 ... 0]^T]  

    '''def reset(self): 
        """
        重置环境，初始化系统状态、扩展状态和过去动作序列。

        返回:
            np.ndarray: 初始化后的观测值，代表系统的初始状态。
        """
        # Initialize the system state, the extended state, and past action sequence.

        # initial state x=[x0(m), x1(m), x2(rad)]
        # 生成初始状态的 x0 坐标，范围在 init_low_x 到 init_high_x 之间
        init_x0 = self.np_random.uniform(low=self.init_low_x, high=self.init_high_x)
        # 生成初始状态的 x1 坐标，范围在 init_low_y 到 init_high_y 之间
        init_x1 = self.np_random.uniform(low=self.init_low_y, high=self.init_high_y)
        # 生成初始状态的 x2 角度，范围在 -π/2 到 π/2 之间
        init_x2 = self.np_random.uniform(low=-np.pi/2, high=np.pi/2)
        self.trajectory = []
        # past trajectory memory [x_{t-tau+1},x_{t-tau+2},...,x_{t}]
        # 初始化过去状态轨迹的列表
        self.past_state_trajectory = []
        # past action memory [a_{t-D},a_{t-D+1},...,a_{t-1}]
        # 初始化过去动作的列表
        self.past_action_list = []

        # 填充过去状态轨迹列表，初始时列表中的元素都为初始状态
        for i in range(self.tau): # The initial past state trajectory is [x_0,x_0,...,x_0]
            current_state = np.array([init_x0, init_x1, init_x2])
            self.past_state_trajectory.append(current_state)
        # 填充过去动作列表，初始时列表中的元素都为零动作
        for i in range(self.num_of_past_actions): # The initial past action memory is [0,0,...,0]
            temp_action = np.array([0.0,0.0]) # 0_{n_u}
            self.past_action_list.append(temp_action)

        # 初始化探索步数计数器
        self.num_steps = 0 # counter of exploration steps

        # 设置当前小车的状态
        self.state = np.array([init_x0, init_x1, init_x2]) # the current state of the car

        # Construct tau-D-state
        # 根据过去状态轨迹和过去动作列表生成初始观测值
        self.observation = self.observe(self.past_state_trajectory, self.past_action_list) # z_{0}

        # 初始化回合结束标志
        self.done = False
        self.state = np.array([init_x0, init_x1, init_x2])  # the current state of the car
        self.done = False
           # 返回初始观测值
        return self.observe(self.past_state_trajectory, self.past_action_list)'''
     
    '''def step(self, action): 
        """
        执行一个环境步骤，根据输入的控制动作更新环境状态并返回相应的观测、奖励和完成标志。

        参数:
            action (np.ndarray): 输入的控制动作，包含线速度和角速度。

        返回:
            tuple: 包含以下元素的元组
                - np.ndarray: 更新后的观测值。
                - float: 该步骤获得的奖励。
                - bool: 表示该回合是否结束的标志。
                - dict: 包含额外信息的字典，当前为空。
        """
        # k=0,1,2,..., that is t = d_sc, d_sc+1, ...
        # 根据过去的状态轨迹计算奖励
        reward = self.reward(self.past_state_trajectory) # R:Z -> R

        # 获取延迟后的真实动作，这里假设网络延迟为固定值
        true_action = self.past_action_list[len(self.past_action_list)-self.network_delay] # a_{t-7}

        # 更新过去动作列表，移除最旧的动作并添加新动作
        self.past_action_list = self.past_action_list[1:] # Update of the past action list
        self.past_action_list.append(action)

        # 生成系统噪声，用于模拟实际环境中的不确定性
        noise_w0 = 0.1*np.random.normal(0,1)
        noise_w1 = 0.1*np.random.normal(0,1)
        noise_w2 = 0.1*np.random.normal(0,1)

        # 系统状态更新 t = 0,1,... ================================================
        # 根据真实动作和噪声更新状态的 x 坐标
        self.state[0] += (true_action[0] * math.cos(self.state[2]) + noise_w0) * self.dt
        # 根据真实动作和噪声更新状态的 y 坐标
        self.state[1] += (true_action[0] * math.sin(self.state[2]) + noise_w1) * self.dt
        # 根据真实动作和噪声更新状态的角度
        self.state[2] += (true_action[1] + noise_w2) * self.dt

        # 确保角度值在 [-π, π] 范围内
        if self.state[2] < -np.pi:
            self.state[2] += np.pi * 2.0
        elif math.pi < self.state[2]:
            self.state[2] -= np.pi * 2.0
        #======================================================================

        # 更新过去的状态轨迹，移除最旧的状态并添加新状态
        self.past_state_trajectory = self.past_state_trajectory[1:] # Update the past state trajectory
        self.past_state_trajectory.append(self.state.copy())

        # 根据过去的状态轨迹和动作列表生成观测值并返回给智能体
        self.observation = self.observe(self.past_state_trajectory,self.past_action_list) # return to the agent

        # 增加步数计数器
        self.num_steps += 1
        current_x = self.state[0]
        current_y = self.state[1]
        self.trajectory.append((self.state[0], self.state[1]))  # 使用state中的原始坐标
        # 判断是否达到最大步数，如果达到则重置环境并标记回合结束
        if self.num_steps == self._max_episode_steps:
            return_done = True # Terminal of an episode
            self.reset()
        else:
            return_done = False
        current_x, current_y = self.state[0], self.state[1]
        # 检测碰撞并调整奖励
        if self.is_collision((current_x, current_y)):
            reward = -100  # 进入障碍物区域奖励-1
         # 返回更新后的观测值、奖励、回合结束标志和额外信息字典
        return self.observation, reward, return_done, {}'''
    def step(self, action): 
        
        # k=0,1,2,..., that is t = d_sc, d_sc+1, ...
        reward = self.reward(self.past_state_trajectory) # R:Z -> R

        true_action = self.past_action_list[len(self.past_action_list)-self.network_delay] # a_{t-7}

        self.past_action_list = self.past_action_list[1:] # Update of the past action list
        self.past_action_list.append(action)  

        # system noise

        noise_w0 = 0.1*np.random.normal(0,1) 
        noise_w1 = 0.1*np.random.normal(0,1)
        noise_w2 = 0.1*np.random.normal(0,1)
        
        # system state update t = 0,1,... ================================================
        self.state[0] += (true_action[0] * math.cos(self.state[2]) + noise_w0) * self.dt
        self.state[1] += (true_action[0] * math.sin(self.state[2]) + noise_w1) * self.dt
        self.state[2] += (true_action[1] + noise_w2) * self.dt 

        if self.state[2] < -np.pi:
            self.state[2] += np.pi * 2.0
        elif math.pi < self.state[2]:
            self.state[2] -= np.pi * 2.0
        #======================================================================

        self.past_state_trajectory = self.past_state_trajectory[1:] # Update the past state trajectory
        self.past_state_trajectory.append(self.state.copy())

        self.observation = self.observe(self.past_state_trajectory,self.past_action_list) # return to the agent
        
        self.num_steps += 1
        self.trajectory.append((self.state[0], self.state[1])) 

        if self.num_steps == self._max_episode_steps:
            return_done = True # Terminal of an episode
            self.reset() 
        else:
            return_done = False

        return self.observation, reward, return_done, {}

    def observe(self, tau_state, D_actions): # return wrapped tau_mdp state
        """
        根据给定的 tau 状态和过去的动作序列，生成观测值。

        参数:
            tau_state (list): 包含 tau 个状态的列表，每个状态是一个包含 3 个元素的数组。
            D_actions (list): 包含过去动作的列表，每个动作是一个包含 2 个元素的数组。

        返回:
            np.ndarray: 生成的观测值，是一个包含特定数量元素的一维数组。
        """
        # 获取 tau_state 的长度
        tau_num = len(tau_state)
        # 获取 D_actions 的长度
        D_num = len(D_actions)
        # 断言 tau_state 的维度是否正确
        assert tau_num == self.tau, "dim of tau-state is wrong."
        # 断言 D_actions 的维度是否正确
        assert D_num == self.num_of_past_actions, "dim of D-action is wrong."

        # 初始化观测值数组，其长度为 self.car_dim + 2 + self.num_of_past_actions * 2
        obs = np.zeros(self.car_dim + 2 + self.num_of_past_actions * 2) # obs dim
        # 设置观测值数组的第一个元素为当前状态的 x 坐标减去窗口最大 x 坐标的一半
        obs[0] = tau_state[tau_num-1][0] - (self._max_x_of_window/2) # current state x_t
        # 设置观测值数组的第二个元素为当前状态的 y 坐标减去窗口最大 y 坐标的一半
        obs[1] = tau_state[tau_num-1][1] - (self._max_y_of_window/2)
        # 设置观测值数组的第三个元素为当前状态的第三个值
        obs[2] = tau_state[tau_num-1][2]

        # Preprocessing (past state data) ===================================
        # 初始化子 STL 公式 1 的标志变量
        f1 = 0.0
        # 初始化子 STL 公式 2 的标志变量
        f2 = 0.0
        # 遍历 tau_state 列表
        for i in range(tau_num):
            # 如果当前状态满足子 STL 公式 1
            if self.subSTL_1_robustness(tau_state[i]) >= 0:
                # 设置 f1 为 1.0
                f1 = 1.0
            else:
                # 否则，更新 f1 的值，确保其不小于 0
                f1 = max(f1 - 1/(float(self.tau)), 0.0)
            # 如果当前状态满足子 STL 公式 2
            if self.subSTL_2_robustness(tau_state[i]) >= 0:
                # 设置 f2 为 1.0
                f2 = 1.0
            else:
                # 否则，更新 f2 的值，确保其不小于 0
                f2 = max(f2 - 1/(float(self.tau)), 0.0)
        # 将 f1 减去 0.5 后赋值给观测值数组的第四个元素
        obs[3] = f1 - 0.5
        # 将 f2 减去 0.5 后赋值给观测值数组的第五个元素
        obs[4] = f2 - 0.5
        # =================================================

        # 遍历过去动作列表
        for j in range(D_num):
            # 将过去动作的第一个元素赋值给观测值数组的相应位置
            obs[5 + 2*j] = D_actions[j][0]
            # 将过去动作的第二个元素赋值给观测值数组的相应位置
            obs[6 + 2*j] = D_actions[j][1]

        # 返回生成的观测值数组
        return obs


    def reward(self, tau_state):
        """
        根据过去的状态序列计算奖励值，并基于与障碍物的欧氏距离计算鲁棒值。
        """
        tau_num = len(tau_state)
        phi_1_rob = -500.
        phi_2_rob = -500.
    
        # 计算 STL 公式的鲁棒性
        for i in range(tau_num):
            temp_1_rob = self.subSTL_1_robustness(tau_state[i])
            temp_2_rob = self.subSTL_2_robustness(tau_state[i])
            phi_1_rob = max(phi_1_rob, temp_1_rob)
            phi_2_rob = max(phi_2_rob, temp_2_rob)
    
        stl_robustness = min(phi_1_rob, phi_2_rob)
    
        # 计算与障碍物的最小欧氏距离
        current_x, current_y = self.state[0], self.state[1]
        min_distance = float('inf')  # 初始化为正无穷
        for obstacle in self.obstacles:
            if obstacle['type'] == 'rectangle':
                # 计算矩形障碍物的中心点
                bottom_left_x, bottom_left_y = obstacle['bottom_left']
                center_x = bottom_left_x + obstacle['width'] / 2
                center_y = bottom_left_y + obstacle['height'] / 2
            elif obstacle['type'] == 'circle':
                # 圆形障碍物的中心点
                center_x, center_y = obstacle['center']
            else:
                continue
    
            # 计算机器人与障碍物中心的欧氏距离
            distance = math.sqrt((current_x - center_x)**2 + (current_y - center_y)**2)
            min_distance = min(min_distance, distance)
    
        # 计算基于距离的鲁棒值（距离越远，鲁棒值越高）
        distance_robustness = min_distance - self.robot_radius  # 减去机器人半径，确保安全距离
    
        # 综合 STL 公式鲁棒性和距离鲁棒性
        total_robustness = min(stl_robustness, distance_robustness)
    
        # 奖励函数
        if total_robustness >= 0:
            reward = 1.0
        else:
            reward = 0.0
    
        # 应用指数变换
        reward = -np.exp(-self.beta * reward)
        return reward


    def evaluate_stl_formula(self): # For evaluation (Success Checking)
        """
        评估信号时序逻辑（STL）公式的满足情况。

        此方法根据过去的状态轨迹评估两个子STL公式的鲁棒性，并根据结果判断整个STL公式是否满足。
        如果步数达到或超过 tau-1，则计算两个子公式的最大鲁棒性值，并取最小值作为最终结果。
        如果最终结果大于等于0，则认为公式满足，返回1.0；否则返回0.0。
        如果步数小于 tau-1，则不检查过去的部分轨迹，直接返回1.0。

        返回:
            float: 表示STL公式是否满足的结果，1.0表示满足，0.0表示不满足。
        """
        # 检查当前步数是否达到或超过 tau-1
        if self.num_steps >= self.tau-1:
            # 获取过去状态轨迹的长度
            tau_num = len(self.past_state_trajectory)
            # 初始化子STL公式1的鲁棒性值
            phi_1_rob = -500.
            # 初始化子STL公式2的鲁棒性值
            phi_2_rob = -500.
            # 遍历过去的状态轨迹
            for i in range(tau_num):
                # 计算当前状态下子STL公式1的鲁棒性值
                temp_1_rob = self.subSTL_1_robustness(self.past_state_trajectory[i])
                # 计算当前状态下子STL公式2的鲁棒性值
                temp_2_rob = self.subSTL_2_robustness(self.past_state_trajectory[i])
                # 更新子STL公式1的最大鲁棒性值
                phi_1_rob = max(phi_1_rob, temp_1_rob)
                # 更新子STL公式2的最大鲁棒性值
                phi_2_rob = max(phi_2_rob, temp_2_rob)

            # 取两个子公式最大鲁棒性值的最小值作为最终结果
            returns = min(phi_1_rob, phi_2_rob)

            # 判断最终结果是否大于等于0
            if returns >= 0 :
                # 如果满足条件，认为STL公式满足，返回1.0
                returns = 1.0
            else:
                # 否则，认为STL公式不满足，返回0.0
                returns = 0.0
        else: # t < tau-1
            # 如果步数小于 tau-1，则不检查过去的部分轨迹，直接返回1.0
            returns = 1.0

        return returns


    def subSTL_1_robustness(self, state):
        # 计算机器人当前 x 坐标与子 STL 公式 1 目标区域左边界的差值
        psi1 = state[0] - self.stl_1_low_x
        # 计算子 STL 公式 1 目标区域右边界与机器人当前 x 坐标的差值
        psi2 = self.stl_1_high_x - state[0]
        # 计算机器人当前 y 坐标与子 STL 公式 1 目标区域下边界的差值
        psi3 = state[1] - self.stl_1_low_y
        # 计算子 STL 公式 1 目标区域上边界与机器人当前 y 坐标的差值
        psi4 = self.stl_1_high_y - state[1]
        # 先取 psi1 和 psi2 中的最小值
        robustness = min(psi1, psi2)
        # 再将上述最小值与 psi3 比较，取最小值
        robustness = min(robustness, psi3)
        # 最后将上述最小值与 psi4 比较，取最小值
        robustness = min(robustness, psi4)
        # 返回最终计算得到的鲁棒性值
        return robustness

    
    def subSTL_2_robustness(self, state):
        # 计算状态的 x 坐标与目标区域 2 左边界的差值
        psi1 = state[0] - self.stl_2_low_x
        # 计算目标区域 2 右边界与状态的 x 坐标的差值
        psi2 = self.stl_2_high_x - state[0]
        # 计算状态的 y 坐标与目标区域 2 下边界的差值
        psi3 = state[1] - self.stl_2_low_y
        # 计算目标区域 2 上边界与状态的 y 坐标的差值
        psi4 = self.stl_2_high_y - state[1]
        # 先取 psi1 和 psi2 中的最小值
        robustness = min(psi1, psi2)
        # 再将上述最小值与 psi3 比较，取最小值
        robustness = min(robustness, psi3)
        # 最后将上述最小值与 psi4 比较，取最小值
        robustness = min(robustness, psi4)
        # 返回最终的鲁棒性值
        return robustness

    def render(self, mode='rgb_array', close=False):
        # 设置屏幕的宽度
        screen_width  = 300
        # 设置屏幕的高度
        screen_height = 300

        # 计算 x 方向的缩放比例，用于将实际坐标转换为屏幕坐标
        rate_x = screen_width / self._max_x_of_window
        # 计算 y 方向的缩放比例，用于将实际坐标转换为屏幕坐标
        rate_y = screen_height / self._max_y_of_window 

        # 计算起始区域左边界的缩放比例
        rate_init_l = self.init_low_x / self._max_x_of_window
        # 计算起始区域右边界的缩放比例
        rate_init_r = self.init_high_x / self._max_x_of_window
        # 计算起始区域上边界的缩放比例
        rate_init_t = self.init_high_y / self._max_y_of_window
        # 计算起始区域下边界的缩放比例
        rate_init_b = self.init_low_y / self._max_x_of_window
        # 计算目标区域 1 左边界的缩放比例
        rate_stl_1_l = self.stl_1_low_x / self._max_x_of_window
        # 计算目标区域 1 右边界的缩放比例
        rate_stl_1_r = self.stl_1_high_x / self._max_x_of_window
        # 计算目标区域 1 上边界的缩放比例
        rate_stl_1_t = self.stl_1_high_y / self._max_y_of_window
        # 计算目标区域 1 下边界的缩放比例
        rate_stl_1_b = self.stl_1_low_y / self._max_x_of_window
        # 计算目标区域 2 左边界的缩放比例
        rate_stl_2_l = self.stl_2_low_x / self._max_x_of_window
        # 计算目标区域 2 右边界的缩放比例
        rate_stl_2_r = self.stl_2_high_x / self._max_x_of_window
        # 计算目标区域 2 上边界的缩放比例
        rate_stl_2_t = self.stl_2_high_y / self._max_y_of_window
        # 计算目标区域 2 下边界的缩放比例
        rate_stl_2_b = self.stl_2_low_y / self._max_x_of_window

        # 如果 viewer 还未初始化，则进行初始化
        if self.viewer is None:

            # 创建一个新的 Viewer 对象，用于可视化环境
            self.viewer = rendering.Viewer(screen_width, screen_height)

            for obstacle in self.obstacles:
                if obstacle['type'] == 'rectangle':
                    bottom_left_x, bottom_left_y = obstacle['bottom_left']
                    width = obstacle['width']
                    height = obstacle['height']
                    bottom_left_x *= rate_x
                    bottom_left_y *= rate_y
                    width *= rate_x
                    height *= rate_y
                    obstacle_rect = rendering.FilledPolygon([
                        (bottom_left_x, bottom_left_y),
                        (bottom_left_x + width, bottom_left_y),
                        (bottom_left_x + width, bottom_left_y + height),
                        (bottom_left_x, bottom_left_y + height)
                    ])
                    obstacle_rect.set_color(0.5, 0.5, 0.5)
                    self.viewer.add_geom(obstacle_rect)
                elif obstacle['type'] == 'circle':
                    center_x, center_y = obstacle['center']
                    radius = obstacle['radius']
                    center_x *= rate_x
                    center_y *= rate_y
                    radius *= rate_x
                    obstacle_circle = rendering.make_circle(radius)
                    obstacle_circle.add_attr(rendering.Transform(translation=(center_x, center_y)))
                    obstacle_circle.set_color(0.5, 0.5, 0.5)
                    self.viewer.add_geom(obstacle_circle)
                elif obstacle['type'] == 'triangle':
                    vertices = obstacle['vertices']
                    vertices = [(x * rate_x, y * rate_y) for x, y in vertices]
                    obstacle_triangle = rendering.FilledPolygon(vertices)
                    obstacle_triangle.set_color(0.5, 0.5, 0.5)
                    self.viewer.add_geom(obstacle_triangle)
         #   计算起始区域在屏幕上的边界坐标
            start_l, start_r, start_t, start_b = rate_init_l*screen_width, rate_init_r*screen_width, rate_init_t*screen_height, rate_init_b*screen_height  #
            # 定义起始区域的顶点坐标
            self.start_area = [(start_l,start_b), (start_l,start_t), (start_r,start_t), (start_r,start_b)]
            # 创建一个多边形对象表示起始区域
            start = rendering.make_polygon(self.start_area)
            # 创建一个变换对象，用于对起始区域进行变换
            self.start_area_trans = rendering.Transform()
            # 将变换对象添加到起始区域多边形上
            start.add_attr(self.start_area_trans)
            # 设置起始区域的颜色
            start.set_color(0.4980, 0.6392, 0.3843)
            # 将起始区域添加到 Viewer 中
            self.viewer.add_geom(start)

            # 计算目标区域 1 在屏幕上的边界坐标
            g1_l, g1_r, g1_t, g1_b = rate_stl_1_l*screen_width, rate_stl_1_r*screen_width, rate_stl_1_t*screen_height, rate_stl_1_b*screen_height  # screen のサイズで与える．
            # 定义目标区域 1 的顶点坐标
            self.v1 = [(g1_l,g1_b), (g1_l,g1_t), (g1_r,g1_t), (g1_r,g1_b)]
            # 创建一个多边形对象表示目标区域 1
            g1 = rendering.make_polygon(self.v1)
            # 创建一个变换对象，用于对目标区域 1 进行变换
            self.g1trans = rendering.Transform()
            # 将变换对象添加到目标区域 1 多边形上
            g1.add_attr(self.g1trans)
            # 设置目标区域 1 的颜色
            g1.set_color(0.6235, 0.3412, 0.3176)
            # 将目标区域 1 添加到 Viewer 中
            self.viewer.add_geom(g1)

            # 计算目标区域 2 在屏幕上的边界坐标
            g2_l, g2_r, g2_t, g2_b = rate_stl_2_l*screen_width, rate_stl_2_r*screen_width, rate_stl_2_t*screen_height, rate_stl_2_b*screen_height  # screen のサイズで与える．
            # 定义目标区域 2 的顶点坐标
            self.v2 = [(g2_l,g2_b), (g2_l,g2_t), (g2_r,g2_t), (g2_r,g2_b)]
            # 创建一个多边形对象表示目标区域 2
            g2 = rendering.make_polygon(self.v2)
            # 创建一个变换对象，用于对目标区域 2 进行变换
            self.g2trans = rendering.Transform()
            # 将变换对象添加到目标区域 2 多边形上
            g2.add_attr(self.g2trans)
            # 设置目标区域 2 的颜色
            g2.set_color(0.6588, 0.7373, 0.8549)
            # 将目标区域 2 添加到 Viewer 中
            self.viewer.add_geom(g2)

            # 计算机器人头部在屏幕上的 x 坐标
            head_x = (self.robot_radius) * rate_x
            # 计算机器人头部在屏幕上的 y 坐标
            head_y = 0.0 * rate_y
            # 计算机器人尾部左侧在屏幕上的 x 坐标
            tail_left_x = (self.robot_radius*np.cos((5/6)+np.pi)) * rate_x
            # 计算机器人尾部左侧在屏幕上的 y 坐标
            tail_left_y = (self.robot_radius*np.sin((5/6)+np.pi)) * rate_y
            # 计算机器人尾部右侧在屏幕上的 x 坐标
            tail_right_x = (self.robot_radius*np.cos(-(5/6)+np.pi)) * rate_x
            # 计算机器人尾部右侧在屏幕上的 y 坐标
            tail_right_y = (self.robot_radius*np.sin(-(5/6)+np.pi)) * rate_y
            # 定义机器人的顶点坐标
            self.car_v = [(head_x,head_y), (tail_left_x,tail_left_y), (tail_right_x,tail_right_y)]
            # 创建一个填充多边形对象表示机器人
            car = rendering.FilledPolygon(self.car_v)
            # 创建一个变换对象，用于对机器人进行变换
            self.cartrans = rendering.Transform()
            # 将变换对象添加到机器人多边形上
            car.add_attr(self.cartrans)
            # 设置机器人的颜色
            car.set_color(0, 0, 0)
            # 将机器人添加到 Viewer 中
            self.viewer.add_geom(car)

        # 计算机器人在屏幕上的 x 坐标
        car_x = self.state[0] * rate_x
        # 计算机器人在屏幕上的 y 坐标
        car_y = self.state[1] * rate_y


        # 设置机器人的平移变换，将机器人移动到屏幕上对应的 (car_x, car_y) 位置
        self.cartrans.set_translation(car_x, car_y)
        # 设置机器人的旋转变换，旋转角度由 self.state[2] 决定
        self.cartrans.set_rotation(self.state[2])
        # 绘制轨迹
        if len(self.trajectory) >= 2:
            # 将实际坐标转换为屏幕坐标
            trajectory_pixels = [
                (x * rate_x, y * rate_y)
                for (x, y) in self.trajectory
            ]
            # 创建轨迹线
            self.viewer.draw_polyline(
                trajectory_pixels,
                color=(0.1, 0.1, 0.4),  # 轨迹颜色（RGB）
                linewidth=3
            )

        # 根据渲染模式返回渲染结果，如果 mode 为 'rgb_array' 则返回 RGB 数组，否则按默认方式渲染
        return self.viewer.render(return_rgb_array = mode=='rgb_array')

    def close(self):
        # 检查 self.viewer 是否存在，如果存在则关闭可视化窗口
        if self.viewer:
            # 调用 viewer 的 close 方法关闭窗口
            self.viewer.close()
            # 将 self.viewer 设置为 None，释放资源
            self.viewer = None

    def seed(self, seed=None):
        # 使用 seeding.np_random 函数根据传入的种子生成随机数生成器
        self.np_random, seed = seeding.np_random(seed)
        # 返回包含实际使用的随机数种子的列表，确保实验的可重复性
        return [seed]
