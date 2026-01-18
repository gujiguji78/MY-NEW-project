# models/__init__.py
from .ensemble_model import BackendToolkit

# 为了保持对旧代码的兼容性，可以将 BackendToolkit 赋值给其他名称
TimeSeriesEnsemble = BackendToolkit
TimeSeriesLLM = BackendToolkit
