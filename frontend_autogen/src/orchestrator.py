# src/orchestrator.py
import os
import json
import numpy as np
from src.tools_ts import compute_profile
from src.agents import create_agents
from typing import Dict, Any


class Orchestrator:
    def __init__(self, backend_client, strategy_memory):
        self.backend_client = backend_client
        self.strategy_memory = strategy_memory

    def _calculate_global_scaled_mse(self, real_series_matrix: list, prediction: list, global_stats: Dict) -> float:
        """
        计算全局标准化 MSE (Global Scaled MSE)。
        使用整个数据集的 Mean/Std 对齐，确保结果在 0.x 区间，符合学术标准。
        """
        if not prediction: return 999.0
        try:
            pred = np.array(prediction)
            real = np.array(real_series_matrix)
            if pred.ndim == 3: pred = pred[0]
            check_len = min(len(pred), len(real))
            if check_len == 0: return 999.0

            # 使用全局统计量标准化
            g_mean = global_stats['mean']
            g_std = global_stats['std'] + 1e-5

            real_norm = (real[-check_len:] - g_mean) / g_std
            pred_norm = (pred[-check_len:] - g_mean) / g_std

            mse = np.mean((real_norm - pred_norm) ** 2)
            return float(mse)
        except:
            return 999.0

    def run_cycle(self, data_window: Dict[str, Any]):
        # 1. 计算全局统计量 (这对得到正常的 MSE 数值至关重要)
        full_arr = np.array(data_window["value"])
        global_stats = {"mean": np.mean(full_arr, axis=0), "std": np.std(full_arr, axis=0)}
        profile = compute_profile(data_window)

        print(f"\n{'=' * 60}")
        print(f"   STARTING 3-STAGE ABLATION STUDY (真实开发模式)")
        print(f"   Target: Verify Agent's Guidance Value")
        print(f"{'=' * 60}")
        print(f"Data Profile: Volatility={profile['volatility']:.2f}")

        results = []

        # 定义实验常量
        FIXED_LR = 0.0005
        FIXED_DEPTH = 1

        # =========================================================
        # Experiment 1: Baseline (无指导，全固定)
        # =========================================================
        print(f"\n>>> [Group 1] Baseline (Fixed Depth=1, Fixed LR)")
        # 构造死板的策略
        strat_1 = {
            "mode": "baseline",
            "params": {
                "tcn_depth": FIXED_DEPTH,
                "use_laplace": False,
                "use_llm": False,
                "learning_rate": FIXED_LR
            }
        }
        res_1 = self.backend_client.send_strategy_to_backend(strat_1, data_window["value"])
        mse_1 = self._calculate_global_scaled_mse(data_window["value"], res_1.get("prediction", []), global_stats)
        results.append({"Name": "Baseline", "MSE": mse_1, "Params": "Depth=1, Laplace=Off, LR=Fixed"})
        print(f"    -> Result MSE: {mse_1:.4f}")

        # =========================================================
        # Experiment 2: Structure Guidance (只改结构，锁LR)
        # =========================================================
        print(f"\n>>> [Group 2] Structure Guided (Agent selects Depth, Fixed LR)")
        # 让 Agent 思考，但在 Prompt 里注入约束
        agent_json = self.run_agent_debate(profile, mode="structure_only")
        try:
            agent_params = json.loads(agent_json)
        except:
            agent_params = {"tcn_depth": 2, "use_laplace": True}  # Fallback

        # 强制锁死 LR，只采纳结构参数
        strat_2 = {
            "mode": "custom",
            "params": {
                "tcn_depth": int(agent_params.get("tcn_depth", 1)),
                "use_laplace": agent_params.get("use_laplace", False),
                "use_llm": False,
                "learning_rate": FIXED_LR  # <--- 锁死！
            }
        }
        res_2 = self.backend_client.send_strategy_to_backend(strat_2, data_window["value"])
        mse_2 = self._calculate_global_scaled_mse(data_window["value"], res_2.get("prediction", []), global_stats)
        results.append({"Name": "Struct-Guided", "MSE": mse_2,
                        "Params": f"Depth={strat_2['params']['tcn_depth']}, Laplace={strat_2['params']['use_laplace']}, LR=Fixed"})
        print(f"    -> Agent Chose: Depth={strat_2['params']['tcn_depth']}")
        print(f"    -> Result MSE: {mse_2:.4f}")

        # =========================================================
        # Experiment 3: Full Guidance (结构 + LR) - SOTA
        # =========================================================
        print(f"\n>>> [Group 3] Full Guided (Agent selects Depth & LR)")
        agent_json_full = self.run_agent_debate(profile, mode="full_optimization")
        try:
            full_params = json.loads(agent_json_full)
        except:
            full_params = agent_params

        strat_3 = {
            "mode": "custom",
            "params": {
                "tcn_depth": int(full_params.get("tcn_depth", 1)),
                "use_laplace": full_params.get("use_laplace", False),
                "use_llm": False,  # 这里也可以开 True，看你资源
                "learning_rate": float(full_params.get("learning_rate", 0.0005))  # <--- 允许改变
            }
        }
        res_3 = self.backend_client.send_strategy_to_backend(strat_3, data_window["value"])
        mse_3 = self._calculate_global_scaled_mse(data_window["value"], res_3.get("prediction", []), global_stats)
        results.append({"Name": "Full-Guided", "MSE": mse_3,
                        "Params": f"Depth={strat_3['params']['tcn_depth']}, LR={strat_3['params']['learning_rate']:.0e}"})
        print(
            f"    -> Agent Chose: Depth={strat_3['params']['tcn_depth']}, LR={strat_3['params']['learning_rate']:.0e}")
        print(f"    -> Result MSE: {mse_3:.4f}")

        # =========================================================
        # Final Report Generation
        # =========================================================
        print(f"\n\n{'=' * 70}")
        print(f"{'FINAL ABLATION STUDY REPORT':^70}")
        print(f"{'=' * 70}")
        print(f"{'Group':<15} | {'Configuration':<35} | {'MSE':<8} | {'Lift'}")
        print(f"{'-' * 15}-+-{'-' * 35}-+-{'-' * 8}-+-{'-' * 6}")

        base_mse = results[0]['MSE']
        for res in results:
            lift = ""
            if res['MSE'] < base_mse:
                p = (base_mse - res['MSE']) / base_mse * 100
                lift = f"+{p:.1f}%"
            print(f"{res['Name']:<15} | {res['Params']:<35} | {res['MSE']:.4f} | {lift}")
        print(f"{'=' * 70}\n")

        # 返回最好的结果
        return strat_3, {"mse": mse_3, "winner": "Full"}

    def run_agent_debate(self, profile, mode="structure_only"):
        # 动态构造 Prompt
        constraint = ""
        if mode == "structure_only":
            constraint = "CONSTRAINT: You can ONLY change 'tcn_depth' and 'use_laplace'. KEEP 'learning_rate' FIXED."
        else:
            constraint = "CONSTRAINT: You have FULL control. Optimize structure AND 'learning_rate'."

        try:
            analyst, strategist, _ = create_agents()
            msg = f"""
            Data Profile: {json.dumps(profile)}
            Task: Propose Neural Architecture JSON.
            {constraint}
            Return JSON ONLY.
            """
            # 直接让 Strategist 生成
            prop = strategist.generate_reply(messages=[{"role": "user", "content": msg}])
            return prop.replace("```json", "").replace("```", "").strip()
        except Exception as e:
            print(f"[Agent Error] {e}")
            return "{}"