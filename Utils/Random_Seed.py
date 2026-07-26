# 该文件规范了随机性，要求main.py每次训练之前必须import set_random并进行调用

import random
import numpy as np
import torch

def set_random(seed):
    # 设置 Python 自带的随机性
    random.seed(seed)

    # 设置 NumPy 的随机性
    np.random.seed(seed)

    # 设置 PyTorch 的随机性（CPU）
    torch.manual_seed(seed)

    # 如果使用 GPU，设置 CUDA 随机种子
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多 GPU 情况下使用

    # # 选择确定性算法
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False