import json
import os
from typing import Dict, List, Any
import numpy as np


class StrategyMemory:
    def __init__(self, filepath: str = "config/strategy_library.json"):
        """
        初始化策略库管理。

        :param filepath: 策略库存储的文件路径。默认存储在 config 目录下的 strategy_library.json 文件中。
        """
        self.filepath = filepath
        self.load()

    def load(self):
        """加载策略库数据"""
        # 如果文件存在则加载策略库，否则初始化一个空的策略库
        if os.path.exists(self.filepath):
            with open(self.filepath, 'r', encoding="utf-8") as f:
                data = json.load(f)
                self.strategies = data.get("strategies", [])
                self.history = data.get("history", [])
        else:
            self.strategies = []  # 初始空策略库
            self.history = []  # 初始空历史记录

    def save(self):
        """保存策略库数据到文件"""
        # 将策略库保存到配置文件中
        with open(self.filepath, 'w', encoding="utf-8") as f:
            json.dump({"strategies": self.strategies, "history": self.history}, f, indent=2)

    def retrieve_champion(self) -> Dict[str, Any]:
        """
        获取当前最好的策略（Champion）。
        默认返回策略库中表现最好的策略，基于 MSE。

        :return: 最佳策略（Champion）
        """
        if not self.strategies:
            return None
        # 找出 MSE 最小的策略作为基准策略（Champion）
        return min(self.strategies, key=lambda x: x.get('avg_mse', 999))

    def evolve(self, new_strategy: Dict[str, Any], mse: float, profile: Dict[str, Any]) -> None:
        """
        如果新策略的表现优于当前策略（Champion），将其添加到策略库。

        :param new_strategy: 新生成的策略
        :param mse: 新策略的 MSE（评估值）
        :param profile: 当前数据画像，用于记录策略使用的背景信息
        """
        # 添加新策略到历史记录中，并记录其 MSE
        entry = {
            "strategy": new_strategy,
            "mse": mse,
            "profile_snapshot": profile,
            "timestamp": self._get_timestamp()
        }
        self.history.append(entry)
        self.save()

        print(f"🧬 新策略加入策略库，MSE: {mse:.4f}")

    def _get_timestamp(self) -> str:
        """返回当前时间戳"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def calculate_similarity(self, profile_a: Dict[str, Any], profile_b: Dict[str, Any]) -> float:
        """
        计算两个数据画像之间的相似度。我们使用 **欧氏距离** 来度量相似性。

        :param profile_a: 数据画像 A
        :param profile_b: 数据画像 B
        :return: 两个数据画像的相似度（欧氏距离）
        """
        # 假设 profile_a 和 profile_b 都是包含数值的字典
        vector_a = np.array([profile_a['trend_score'], profile_a['entropy'], profile_a['volatility']])
        vector_b = np.array([profile_b['trend_score'], profile_b['entropy'], profile_b['volatility']])
        return np.linalg.norm(vector_a - vector_b)

    def retrieve_best_from_history(self, current_profile: Dict[str, Any]) -> Dict[str, Any]:
        """
        从历史记录中检索与当前数据画像最相似的策略（基准策略）。

        :param current_profile: 当前的数据画像，用于与历史记录中的策略进行比较。
        :return: 最优策略（基于历史相似度和 MSE）
        """
        # 如果历史记录为空，返回空
        if not self.history:
            return None

        # 计算当前数据画像与历史策略的相似度，找到最优策略
        best_match = None
        best_similarity = float('inf')
        for entry in self.history:
            strategy = entry['strategy']
            similarity = self.calculate_similarity(current_profile, entry['profile_snapshot'])
            if similarity < best_similarity:
                best_similarity = similarity
                best_match = strategy

        return best_match

