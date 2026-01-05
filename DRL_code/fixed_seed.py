import numpy as np
import torch
import random

def fixed_seed_function(seed):
    """
    此函数用于为多个随机数生成器设置固定的种子，以确保实验的可重复性。

    参数:
    seed (int): 用于设置随机数生成器的种子值。

    返回:
    无
    """
    # 为 Python 内置的 random 模块设置随机数种子
    random.seed(seed)
    # 为 NumPy 的随机数生成器设置种子
    np.random.seed(seed)
    # 为 PyTorch 的 CPU 随机数生成器设置种子
    torch.manual_seed(seed)
    # 为 PyTorch 的所有 GPU 随机数生成器设置种子
    torch.cuda.manual_seed_all(seed)
    # 将 CuDNN 设置为确定性模式，确保卷积操作等的结果一致
    torch.backends.cudnn.deterministic = True
