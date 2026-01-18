# run.py
import argparse
import sys
import os

# 确保当前目录在路径中，防止模块导入失败
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="Backend Entry Point")
    parser.add_argument("--mode", type=str, required=True, choices=["train", "test", "api"], help="Running mode")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    print(f"[Run] Mode: {args.mode}, Config: {args.config}")

    try:
        if args.mode == "train":
            # 动态导入，避免在不需要时触发复杂的依赖加载
            from training.pretrain_tcn import pretrain_stage1
            pretrain_stage1(config_path=args.config)

        elif args.mode == "test":
            from training.evaluate_test import evaluate_test
            evaluate_test(config_path=args.config)

        elif args.mode == "api":
            from api.server import run_api
            run_api(config_path=args.config)

    except ImportError as e:
        print(f"[Error] 模块导入失败: {e}")
        print("请检查 models/__init__.py 和 models/ensemble_model.py 中的类名定义是否一致。")
    except Exception as e:
        print(f"[Error] 运行出错: {e}")


if __name__ == "__main__":
    main()