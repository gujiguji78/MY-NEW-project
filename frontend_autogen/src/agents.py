# src/agents.py
import autogen

# 配置: 请确保这里换成你本地能跑通的配置 (DeepSeek/Qwen/Ollama)
# 不要直接用 GPT-4 的占位符，除非你真的有 Key
llm_config = {
    "config_list": [
        {
            "model": "qwen-max", # 替换为你真实使用的模型名
            "base_url": "http://localhost:11434/v1", # 替换为真实地址
            "api_key": "ollama",
            "price": [0, 0]
        }
    ],
    "temperature": 0.2, # 低温以保证输出 JSON 的稳定性
}

SYSTEM_PROMPT_ANALYST = """
You are an Expert Time-Series Data Scientist.
Analyze the input data window. Focus on:
1. **Volatility**: Is the data stable or chaotic? (High volatility implies need for deeper networks).
2. **Seasonality**: Are there repeating cycles? (Implies need for Laplace module).
Output a concise diagnosis.
"""

SYSTEM_PROMPT_STRATEGIST = """
You are a Neural Architecture Search (NAS) Architect.
Your goal is to configure the backend model structure to minimize MSE.

**Architectural Parameters (The Toolbox)**:
1. `tcn_depth` (int 1-5): Network depth. Increase for complex data.
2. `use_laplace` (bool): Frequency analysis. Enable for seasonal data.
3. `learning_rate` (float): Optimization step size. (Only modify if allowed).

**Constraint Handling**:
- If instructed "STRUCTURE_ONLY", keep `learning_rate` fixed.
- If instructed "FULL_OPTIMIZATION", optimize everything.

Output purely JSON format.
"""

def create_agents():
    analyst = autogen.AssistantAgent(
        name="Analyst",
        system_message=SYSTEM_PROMPT_ANALYST,
        llm_config=llm_config
    )
    strategist = autogen.AssistantAgent(
        name="Strategist",
        system_message=SYSTEM_PROMPT_STRATEGIST,
        llm_config=llm_config
    )
    # 省略 Judge 以简化流程，Strategist 直接输出即可
    return analyst, strategist, None