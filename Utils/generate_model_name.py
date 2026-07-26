import hashlib

def generate_model_name(param_dict: dict, prefix):
    """
    根据参数字典生成一个唯一模型名称。
    param_dict: 模型参数（任意key-value）
    prefix: 可选的前缀，此处要求为模型名_数据集名
    """
    # 将字典按键排序，避免顺序导致哈希不同
    sorted_items = sorted(param_dict.items())
    s = "_".join(f"{k}={v}" for k, v in sorted_items)

    # 哈希摘要作为短编码
    code = hashlib.md5(s.encode()).hexdigest()[:6].upper()

    return f"{prefix}_{code}"