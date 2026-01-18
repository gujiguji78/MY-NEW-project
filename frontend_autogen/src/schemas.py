from pydantic import BaseModel, Field
from typing import Literal, Optional, Dict, Any


class BackendStrategy(BaseModel):
    """
    后端所接收的策略数据模型。所有前端生成的策略必须符合此结构。
    """
    mode: Literal["fast", "enhanced", "ensemble"] = Field(..., description="后端运行模式")

    # 灰盒旋钮（Knobs） - 允许 Agent 微调的参数
    lookback_window: int = Field(96, ge=24, le=192, description="输入历史长度，表示模型能够查看多少过去的历史数据")
    denoise_factor: float = Field(0.0, ge=0.0, le=1.0, description="Laplace 降噪强度，调节数据平滑度")
    prompt_focus: Literal["trend", "seasonality", "volatility"] = Field("trend", description="提示词侧重，分别是趋势、季节性和波动性")

    # 理由（用于可解释性分析）
    reasoning: str = Field(..., description="为什么选择这套参数？可以帮助理解策略背后的思考过程")


class DataProfile(BaseModel):
    """
    数据画像，用于 RAG 检索，描述数据的特征和属性。
    """
    trend_score: float = Field(..., description="趋势得分，表示数据趋势的强度")
    entropy: float = Field(..., description="数据的熵值，表示数据的随机性")
    volatility: float = Field(..., description="数据的波动性，表示数据波动的幅度")
    has_break_point: bool = Field(..., description="是否存在趋势突变点，指示数据是否有明显的模式转折")


class ModelResponse(BaseModel):
    """
    后端模型预测的响应数据模型。
    """
    predictions: list[float] = Field(..., description="模型的预测值，返回预测的时间序列数据")
    mse: float = Field(..., description="均方误差（MSE），表示预测的误差")
    mae: float = Field(..., description="平均绝对误差（MAE），表示预测的准确度")
    rmse: float = Field(..., description="均方根误差（RMSE），评估预测结果的离散程度")
    status: Literal["success", "error"] = Field(..., description="模型预测的状态，成功或失败")


class BackendHealthResponse(BaseModel):
    """
    后端健康检查的响应数据模型。
    """
    status: Literal["healthy", "unhealthy"] = Field(..., description="后端服务的健康状态")
    message: Optional[str] = Field(None, description="健康状态的附加信息")


class StrategyHistoryEntry(BaseModel):
    """
    存储历史策略的记录，包括策略、MSE 和数据画像。
    """
    strategy: BackendStrategy
    mse: float
    profile_snapshot: DataProfile
    timestamp: str


class EvolutionResult(BaseModel):
    """
    表示策略进化后的结果，返回新策略和 MSE。
    """
    new_strategy: BackendStrategy
    mse: float
    reason: str = Field(..., description="策略进化的原因或背景信息")
