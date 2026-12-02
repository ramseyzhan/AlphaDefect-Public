"""手填一整局，一次做一个决定。不启动游戏。

没有权重时，涅奥、地图、战斗和局外各用自己的假模型。--weights 给出的网络用于每一步。
--resume 装回一份公开局面。模型无状态，装回之后下一步 ask 重新计算。

    python3 tools/manual_run.py --self-check
    python3 tools/manual_run.py
    python3 tools/manual_run.py --resume 断点.json --save 断点.json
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
from sts2rl.manual_checkpoint import keeps_checkpoint, load_path, write_state  # noqa: E402
from sts2rl.manual_run import HandRun, self_check  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="手填一整局，一次输出一个决定")
    ap.add_argument("--self-check", action="store_true", help="用假模型把涅奥到事件的路走一遍，并核对断点")
    ap.add_argument("--script", help="从文件读命令；- 表示标准输入")
    ap.add_argument("--resume", help="从断点继续。JSON 是一份公开局面，jsonl 用最后一步")
    ap.add_argument("--save", help="每条改动账面的命令之后，把公开局面写到这个文件")
    ap.add_argument("--weights", help="权重路径。不给就用假模型")
    ap.add_argument("--device", default="cpu", help="真网络所在设备，默认 cpu")
    args = ap.parse_args()
    vocab = Catalog().vocab
    if args.self_check:
        self_check(vocab)
        print("自检通过：假模型从涅奥走到战斗、奖励、休息、商店、宝箱和事件；断点装回去之后公开局面不变，模型分数不在断点里")
        return
    run = HandRun(vocab, load_weights(args.weights, args.device), args.device)
    if args.resume:
        load_path(run, Path(args.resume))
        print("已从断点继续。模型无状态，下一步 ask 会重新计算。")
        if run.run is not None:
            print(run.summary())
    if args.script:
        text = sys.stdin.read() if args.script == "-" else Path(args.script).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.strip():
                print("> " + line.strip())
            _emit(run, line, args.save)
        return
    if not args.resume:
        print("手填一整局。先 start 故障机器人，再 neow 遗物 遗物 遗物。输入 help 看命令。")
    while True:
        try:
            line = input("> ")
        except EOFError:
            print()
            return
        _emit(run, line, args.save)


def _emit(run: HandRun, line: str, save: str | None) -> None:
    try:
        text = run.command(line)
    except (ValueError, IndexError) as exc:
        print(f"  {exc}")
        return
    if save and keeps_checkpoint(line):
        write_state(Path(save), run)
    if text:
        print(text)


if __name__ == "__main__":
    main()
