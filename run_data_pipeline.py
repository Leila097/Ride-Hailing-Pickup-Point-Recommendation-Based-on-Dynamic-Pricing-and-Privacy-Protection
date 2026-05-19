from __future__ import annotations

"""run_data_pipeline.py

一键串联训练前的数据处理流程。

默认顺序：
1. 生成四环 70x70 网格
2. 清洗订单数据
3. 清洗 POI 数据
4. 生成 Taxi 交通特征
5. 清洗 GPS 数据
6. 基于订单做 anchor 聚类
7. 构建 anchor 时序数据，并合入 GPS/taxi 供给特征
8. 构建 anchor 静态特征
9. 可选：直接启动训练

说明：
- 默认会跑完整的数据处理链路，并包含 GPS 清洗；
- `anchor_ts.csv` 现在依赖 GPS/taxi 供给特征，所以 GPS 清洗必须早于 anchor 时序构建；
- 每一步都检查关键输出，已存在时默认跳过；
- 如果某一步失败，脚本会立刻停止，方便定位问题。
"""

from dataclasses import dataclass
from pathlib import Path
import argparse
import subprocess
import sys
from typing import Sequence


@dataclass(frozen=True)
class Step:
    name: str
    script: str
    outputs: tuple[str, ...]
    enabled_by_default: bool = True


def project_root() -> Path:
    return Path(__file__).resolve().parent


def build_steps() -> list[Step]:
    return [
        Step(
            name="生成北京四环网格",
            script="data_processing_BJ.py",
            outputs=("processed_data/beijing_grid_70x70.csv",),
        ),
        Step(
            name="清洗订单数据",
            script="data_processing_OrderData.py",
            outputs=("clean_data/OrderData_clean.csv",),
        ),
        Step(
            name="清洗 POI 数据",
            script="data_processing_POI.py",
            outputs=("processed_data/POI_clean.csv",),
        ),
        Step(
            name="构建 Taxi 交通特征",
            script="data_processing_Taxi.py",
            outputs=(
                "processed_data/taxi_traffic_features_daily.csv",
                "processed_data/taxi_traffic_features_hourly.csv",
            ),
        ),
        Step(
            name="清洗 GPS 数据",
            script="data_processing_GPSData.py",
            outputs=("clean_data/GPSData_clean.csv",),
            enabled_by_default=True,
        ),
        Step(
            name="识别上车锚点",
            script="anchor_DBSCAN.py",
            outputs=(
                "processed_data/anchors.csv",
                "processed_data/order_pickup_with_anchor.csv",
                "processed_data/anchor_neighborhood_stats.csv",
            ),
        ),
        Step(
            name="构建锚点时序数据",
            script="build_anchor_timeseries.py",
            outputs=("processed_data/anchor_ts.csv",),
        ),
        Step(
            name="构建锚点静态特征",
            script="build_anchor_features.py",
            outputs=("processed_data/anchor_features.csv",),
        ),
    ]


def outputs_exist(root: Path, outputs: Sequence[str]) -> bool:
    return all((root / out).exists() for out in outputs)


def run_python_script(root: Path, script_name: str) -> None:
    script_path = root / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"脚本不存在: {script_path}")
    cmd = [sys.executable, str(script_path)]
    subprocess.run(cmd, check=True, cwd=root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一键运行训练前数据处理流程")
    parser.add_argument(
        "--force",
        action="store_true",
        help="即使输出已存在，也强制重跑所有步骤",
    )
    parser.add_argument(
        "--with-gps",
        action="store_true",
        help="兼容旧参数；已包含 GPS 清洗",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="数据处理完成后自动运行 train.py",
    )
    parser.add_argument(
        "--train-args",
        type=str,
        default="",
        help="透传给 train.py 的额外参数，例如: --epochs 20 --batch-size 32",
    )
    return parser.parse_args()


def run_train(root: Path, train_args: str) -> None:
    train_script = root / "train.py"
    if not train_script.exists():
        raise FileNotFoundError(f"找不到训练脚本: {train_script}")

    cmd = [sys.executable, str(train_script)]
    if train_args.strip():
        cmd.extend(train_args.strip().split())

    print("\n" + "=" * 80)
    print("开始训练")
    print("命令:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=root)


def main() -> None:
    args = parse_args()
    root = project_root()
    steps = build_steps()

    print("=" * 80)
    print("训练前数据处理流水线")
    print(f"项目目录: {root}")
    print("=" * 80)

    for idx, step in enumerate(steps, start=1):
        print("\n" + "-" * 80)
        print(f"[{idx}] {step.name}")
        print(f"脚本: {step.script}")

        if not args.force and outputs_exist(root, step.outputs):
            print("检测到输出已存在，跳过本步骤。")
            for out in step.outputs:
                print(f"  - {out}")
            continue

        run_python_script(root, step.script)

        missing = [out for out in step.outputs if not (root / out).exists()]
        if missing:
            raise RuntimeError(
                f"步骤执行后仍缺少输出文件: {missing}\n"
                f"请检查脚本 {step.script} 的运行日志。"
            )

        print("步骤完成，输出如下：")
        for out in step.outputs:
            print(f"  - {out}")

    print("\n" + "=" * 80)
    print("数据处理流程完成。")
    print("推荐训练命令:")
    print(f"{sys.executable} train.py")
    print("=" * 80)

    if args.train:
        run_train(root, args.train_args)


if __name__ == "__main__":
    main()
