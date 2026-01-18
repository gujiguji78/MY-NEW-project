# src/tools_ts.py
import pandas as pd
import numpy as np
import glob
from typing import Dict, Any


def load_data(csv_glob: str) -> Dict[str, Any]:
    """
    加载多变量时间序列数据。
    自动识别时间列，并将剩余的所有数值列打包作为 'value' 发送给后端。
    """
    files = sorted(glob.glob(csv_glob))
    data = {}

    if not files:
        print(f"[Data] Warning: No files found for {csv_glob}")
        return {}

    # 常见的时间列名候选 (不区分大小写)
    TIME_CANDIDATES = ['date', 'timestamp', 'Date', 'Timestamp']

    for file in files:
        try:
            df = pd.read_csv(file)

            # 1. 自动定位时间列
            time_col = next((c for c in df.columns if c in TIME_CANDIDATES or c.lower() in TIME_CANDIDATES), None)

            if time_col:
                # 提取时间轴
                timestamps = df[time_col].tolist()

                # 2. [核心修改] 提取剩余所有数值列
                # 排除时间列
                feature_df = df.drop(columns=[time_col])
                # 只保留数值类型
                numeric_df = feature_df.select_dtypes(include=[np.number])

                if numeric_df.empty:
                    print(f"Skipping {file}: No numeric columns found after excluding {time_col}")
                    continue

                # 转换为 (T, N) 的矩阵
                # 例如: [[10.1, 98.0], [10.2, 97.5], ...]
                values = numeric_df.astype(float).values.tolist()

                data[file] = {
                    "timestamp": timestamps,
                    "value": values  # 这里现在是 (T, 21) 的矩阵
                }
                print(f"[Data] Loaded {file}: Shape (Rows={len(values)}, Cols={len(numeric_df.columns)})")

            else:
                # 如果找不到时间列，尝试直接全部当做数值列
                numeric_df = df.select_dtypes(include=[np.number])
                if not numeric_df.empty:
                    print(f"[Data] Warning: No time column in {file}, using index as time.")
                    values = numeric_df.astype(float).values.tolist()
                    data[file] = {
                        "timestamp": list(range(len(values))),
                        "value": values
                    }
                else:
                    print(f"Skipping {file}: No readable data found.")

        except Exception as e:
            print(f"Error reading {file}: {e}")

    return data


def compute_profile(data_window: Dict[str, Any]) -> Dict[str, Any]:
    """
    计算数据画像。
    对于多变量数据，取最后一列（通常是Target）做简化分析。
    """
    values = np.array(data_window["value"])  # (T, N)

    if len(values) == 0:
        return {"trend_score": 0, "entropy": 0, "volatility": 0}

    # 如果是多变量 (ndim > 1)，取最后一列分析
    if values.ndim > 1:
        target_series = values[:, -1]
    else:
        target_series = values

    from scipy.stats import linregress
    x = np.arange(len(target_series))

    slope = 0
    if len(target_series) > 1:
        slope = linregress(x, target_series).slope

    volatility = np.std(target_series)

    try:
        hist, _ = np.histogram(target_series, bins=10, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))
    except:
        entropy = 0

    return {
        "trend_score": float(slope),
        "entropy": float(entropy),
        "volatility": float(volatility),
        "has_break_point": False
    }