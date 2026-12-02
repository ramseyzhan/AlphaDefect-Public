"""手填一整局，一次做一个决定。不启动游戏。

没有权重时，涅奥、地图、战斗和局外各用自己的假模型。--weights 给出的网络用于每一步。

    python3 tools/manual_run.py --self-check
    python3 tools/manual_run.py
    python3 tools/manual_run.py --weights ckpt.pt --device cpu
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.manual import load_weights  # noqa: E402
from sts2rl.manual_run import HandRun, self_check  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="手填一整局，一次输出一个决定")
    ap.add_argument("--self-check", action="store_true", help="用假模型把涅奥到事件的路走一遍")
    ap.add_argument("--script", help="从文件读命令；- 表示标准输入")
    ap.add_argument("--weights", help="权重路径。不给就用假模型")
    ap.add_argument("--device", default="cpu", help="真网络所在设备，默认 cpu")
    a = ap.parse_args()
    vocab = Catalog().vocab
    if a.self_check:
        self_check(vocab)
        print("自检通过：假模型从涅奥走到战斗、奖励、休息、商店、宝箱和事件，生命、金币、牌组和遗物跟着变")
        return
    run = HandRun(vocab, load_weights(a.weights, a.device), a.device)
    if a.script:
        text = sys.stdin.read() if a.script == "-" else Path(a.script).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.strip():
                print("> " + line.strip())
            _emit(run, line)
        return
    print("手填一整局。先 start 故障机器人，再 neow 遗物 遗物 遗物。输入 help 看命令。")
    while True:
        try:
            line = input("> ")
        except EOFError:
            print()
            return
        _emit(run, line)


def _emit(run: HandRun, line: str) -> None:
    try:
        text = run.command(line)
    except (ValueError, IndexError) as exc:
        print(f"  {exc}")
        return
    if text:
        print(text)


if __name__ == "__main__":
    main()
