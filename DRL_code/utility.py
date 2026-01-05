import math
import torch

def calculate_log_pi(log_stds, noises, actions):
    """
    计算随机动作的对数概率密度。
    参数:
    log_stds (torch.Tensor): 对数标准差。
    noises (torch.Tensor): 从标准正态分布中采样的噪声。
    actions (torch.Tensor): 通过重参数化技巧生成的动作。
    返回:
    torch.Tensor: 随机动作的对数概率密度。
    """
    # 计算高斯分布的对数概率密度
    # 高斯分布的对数概率密度公式为：-0.5 * (x^2) - log(std)
    # 对最后一个维度求和，并保留维度，以确保输出的形状与输入兼容
    # 减去 0.5 * log(2 * pi) * 维度数量，完成高斯分布对数概率密度的计算
    gaussian_log_probs = \
        (-0.5 * noises.pow(2) - log_stds).sum(dim=-1, keepdim=True) - 0.5 * math.log(2 * math.pi) * log_stds.size(-1)

    # 由于使用了 tanh 函数对动作进行变换，需要对对数概率密度进行修正
    # 修正项为 -log(1 - action^2 + 1e-6)，其中 1e-6 是为了数值稳定性添加的小常数
    # 对最后一个维度求和，并保留维度，以确保输出的形状与输入兼容
    log_pis = gaussian_log_probs - torch.log(1 - actions.pow(2) + 1e-6).sum(dim=-1, keepdim=True)

    return log_pis


def reparameterize(means, log_stds):
    """
    使用重参数化技巧从给定的均值和对数标准差中采样动作，并计算这些动作的对数概率密度。

    参数:
    means (torch.Tensor): 高斯分布的均值。
    log_stds (torch.Tensor): 高斯分布的对数标准差。

    返回:
    tuple: 包含采样得到的动作和这些动作的对数概率密度的元组。
    """
    # 计算标准差，通过对对数标准差取指数得到
    stds = log_stds.exp()
    # 从标准正态分布中采样噪声，噪声的形状与均值相同
    noises = torch.randn_like(means)
    # 使用重参数化技巧从均值为 means、标准差为 stds 的高斯分布中采样
    # 公式为：样本 = 均值 + 噪声 * 标准差
    us = means + noises * stds
    # 对采样得到的值应用双曲正切函数 (tanh) 进行变换，将动作限制在 [-1, 1] 范围内
    actions = torch.tanh(us)
    # 调用 calculate_log_pi 函数计算随机动作的对数概率密度
    log_pis = calculate_log_pi(log_stds, noises, actions)
    return actions, log_pis

