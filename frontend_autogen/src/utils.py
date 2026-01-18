import os
import random
import numpy as np
import logging
from typing import Optional
import yaml


def set_global_seed(seed: int = 42) -> None:
    """
    设置全局随机种子，确保前端逻辑（如 RAG 检索、随机策略生成）的可复现性。
    注意：前端仅依赖 numpy 和 random，严禁引入 torch/tensorflow。
    """
    random.seed(seed)
    np.random.seed(seed)
    # 移除了所有深度学习框架的种子设置，保持前端轻量


def ensure_dir(directory: str) -> None:
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def setup_logger(log_dir: str, log_filename: str = "experiment.log", level: int = logging.INFO) -> logging.Logger:
    """
    配置生产级日志记录器
    :param log_dir: 日志目录
    :param log_filename: 日志文件名
    :param level: 日志等级
    :return: 配置好的日志记录器
    """
    ensure_dir(log_dir)
    log_filepath = os.path.join(log_dir, log_filename)

    logger = logging.getLogger("Frontend")
    logger.setLevel(level)

    # 清除旧的 handlers 防止重复打印
    if logger.hasHandlers():
        logger.handlers.clear()

    # 文件处理器
    file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def load_yaml(path: str) -> dict:
    """安全加载 YAML"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: str) -> None:
    """保存 YAML"""
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def load_data(data_glob: str) -> dict:
    """
    加载符合模式的 CSV 数据文件
    :param data_glob: CSV 文件路径模式 (如 'data/*.csv')
    :return: 字典类型，包含每个文件的数据
    """
    import glob
    import pandas as pd

    all_data = {}
    files = glob.glob(data_glob)

    if not files:
        raise FileNotFoundError(f"No data files found matching pattern: {data_glob}")

    for file in files:
        try:
            df = pd.read_csv(file)

            # 确保数据包含 'timestamp' 和 'value' 列
            if 'timestamp' not in df.columns or 'value' not in df.columns:
                raise ValueError(f"Skipping {file}: Missing 'timestamp' or 'value' columns")

            all_data[file] = df
        except Exception as e:
            print(f"Error processing file {file}: {e}")

    return all_data
