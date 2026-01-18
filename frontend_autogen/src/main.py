import os
import sys
import logging
from datetime import datetime
from dotenv import load_dotenv
import numpy as np
import pandas as pd

# --- [关键修复] 将项目根目录加入 python path ---
# 获取当前文件的目录 (src/)
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (src/ 的上一级)
project_root = os.path.dirname(current_dir)
# 将根目录加入系统路径，这样才能识别 'src' 包
if project_root not in sys.path:
    sys.path.insert(0, project_root)
# ---------------------------------------------

# 显式导入各个组件
from src.utils import set_global_seed, setup_logger, load_yaml, ensure_dir
from src.tools_ts import load_data
from src.backend_client import BackendClient
from src.memory import StrategyMemory
from src.orchestrator import Orchestrator

# 加载环境变量
load_dotenv()


def preprocess_data(data: pd.DataFrame, n_vars: int) -> np.ndarray:
    """
    数据预处理函数，确保数据的维度符合后端要求。
    :param data: 输入的数据（DataFrame）
    :param n_vars: 后端模型期望的维度
    :return: 预处理后的数据
    """
    arr = np.array(data["value"], dtype=np.float32)  # 获取数据值列
    total_points = arr.size

    # 如果数据维度与后端模型维度不匹配，进行重塑
    if total_points % n_vars == 0:
        TimeSteps = total_points // n_vars
        arr = arr.reshape(1, TimeSteps, n_vars)
    else:
        arr = arr[None, :, None]  # 将数据重塑为适当的维度

    return arr


def main():
    # 1. 基础环境初始化
    config_path = os.path.join(project_root, "config", "runtime.yaml")

    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {config_path}")
        return

    config = load_yaml(config_path)
    seed = config["project"].get("seed", 42)
    set_global_seed(seed)

    # 2. 日志初始化
    log_dir = os.path.join(project_root, config["logging"]["run_dir"])
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(log_dir, run_id)
    logger = setup_logger(output_dir, log_filename="experiment.log")

    logger.info(f">>> Starting Experiment ID: {run_id}")
    logger.info(f"Global Seed: {seed}")

    # 3. 初始化后端客户端
    backend_url = os.getenv("BACKEND_API_URL", "http://localhost:8000")
    model_name = os.getenv("BACKEND_MODEL_NAME", "tcn_frozen")
    client = BackendClient(backend_url, model_name)

    # 检查后端是否运行
    logger.info(f"Connecting to Backend: {backend_url} ...")
    health = client.get_backend_status()
    if health.get("status") != "healthy":
        logger.error(f"CRITICAL: Backend is NOT ready! Response: {health}")
        logger.error("Please start the backend service first (python run.py --mode api).")
        return  # 强制退出

    logger.info("Backend connection established.")

    # 4. 初始化策略记忆库 (RAG)
    lib_path = os.path.join(project_root, "config", "strategy_library.json")
    if not os.path.exists(lib_path):
        logger.warning(f"Strategy library not found at {lib_path}, creating new one...")

    memory = StrategyMemory(filepath=lib_path)
    logger.info(f"Loaded Strategy Memory. Current strategies count: {len(memory.strategies)}")

    # 5. 初始化核心调度器
    orchestrator = Orchestrator(backend_client=client, strategy_memory=memory)

    # 6. 加载数据
    data_glob_pattern = config["data"]["csv_glob"]
    if not os.path.isabs(data_glob_pattern):
        full_data_pattern = os.path.join(project_root, data_glob_pattern)
    else:
        full_data_pattern = data_glob_pattern

    logger.info(f"Loading data from: {full_data_pattern}")
    all_data = load_data(full_data_pattern)

    if not all_data:
        logger.error(f"No data found matching {full_data_pattern}! Check your data directory.")
        data_dir = os.path.dirname(full_data_pattern)
        if os.path.exists(data_dir):
            logger.info(f"Directory {data_dir} exists. Files in dir: {os.listdir(data_dir)}")
        else:
            logger.error(f"Directory {data_dir} does NOT exist.")
        return

    # 7. 开始主循环 (实验环节)
    logger.info(">>> Starting Main Loop (Champion vs Challenger)...")

    total_runs = 0
    results_summary = []

    for filename, window_data in all_data.items():
        logger.info(f"--- Processing File: {os.path.basename(filename)} ---")

        try:
            # 运行周期
            final_strategy, metrics = orchestrator.run_cycle(window_data)
            # 在策略生成后，检查 'mode' 字段
            final_strategy = final_strategy or {}
            if 'mode' not in final_strategy:
                final_strategy['mode'] = 'fast'  # 默认为 'fast'，或者根据策略选择合适的 mode

            if 'mode' not in final_strategy:
                logger.error("Error: 'mode' not found in selected strategy.")
                continue  # 跳过当前策略，继续处理下一个文件

            logger.info(f"Winner Strategy: {final_strategy['mode']}")
            logger.info(f"Result metrics: MSE={metrics.get('mse', 'N/A')}")

            results_summary.append({
                "file": filename,
                "strategy": final_strategy,
                "metrics": metrics
            })
            total_runs += 1

        except Exception as e:
            logger.error(f"Error processing {filename}: {e}", exc_info=True)
            continue

    # 8. 实验结束
    logger.info(f"Experiment finished. Processed {total_runs} windows.")


if __name__ == "__main__":
    main()
