"""用一张按规则画好的第一幕地图，模拟开局选路。不启动游戏。

假模型读帧里的列号，选第 1 行最右边的普通战。

    python3 tools/manual_map.py
    python3 tools/manual_map.py --self-check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.manual import load_weights  # noqa: E402
from sts2rl.manual_map import (  # noqa: E402
    FakeMapPolicy, choose_map, map_opening, render_act1, sample_act1, self_check,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="样例第一幕地图上的开局选路")
    ap.add_argument("--character", default="故障机器人", help="角色，默认故障机器人")
    ap.add_argument("--self-check", action="store_true", help="检查地图规则、组帧和假模型")
    ap.add_argument("--weights", help="权重路径。不给就用假模型")
    ap.add_argument("--device", default="cpu", help="真网络所在设备，默认 cpu")
    a = ap.parse_args()
    vocab = Catalog().vocab
    if a.self_check:
        self_check(vocab)
        print("自检通过：样例地图符合第一幕规则，假模型按帧里的列号选路，特权字段会被拒绝")
        return
    nodes = sample_act1()
    model = load_weights(a.weights, a.device) or FakeMapPolicy()
    obs = map_opening(a.character, nodes, vocab)
    pick = choose_map(obs, model, vocab, a.device)
    print("第一幕样例（上为 Boss，A 起点，M 普通战，E 精英，? 问号，T 宝箱，$ 商店，R 休息，B Boss）")
    print(render_act1(nodes))
    print("当前位置：起点 (3, 0)。候选是第 1 行。每个候选的对象 B 是路线摘要。特权特征全 0。")
    note = "权重" if a.weights else "假模型（无权重，分数 = 帧里的列号）"
    print(f"模型：{note}")
    for i, ((row, col, kind), score) in enumerate(zip(pick.options, pick.scores)):
        mark = "  ← 选择" if i == pick.index else ""
        print(f"  {i}  ({col}, {row}) {kind}    分数 {score:g}{mark}")
    print(f"模型选择：{pick.index}  ({pick.col}, {pick.row}) {pick.kind}")


if __name__ == "__main__":
    main()
