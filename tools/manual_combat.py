"""手填一场战斗，一次问一个动作。不启动游戏。

开场把敌人、意图和手牌说一次。之后 ok 只扣费用、把牌移出手里；血量、新抽到的牌和下一招意图用 set、drew 补。
没有权重时用假模型：打词表编号最大的那张牌，要目标时打生命更低的敌人。

    python3 tools/manual_combat.py --self-check
    python3 tools/manual_combat.py --demo
    python3 tools/manual_combat.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.manual import load_weights  # noqa: E402
from sts2rl.manual_combat import CombatSession, FakeCombatPolicy, self_check  # noqa: E402

DEMO = """
start 故障机器人 75
enemy NIBBIT 42 攻击 11
hand 打击 打击 防御 电击 双重释放
draw 防御 打击 电击
ask
ok
ask
ok
set enemy 0 hp 36
look
""".strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="手填战斗，一次输出一个动作")
    ap.add_argument("--self-check", action="store_true", help="检查组帧、账面和假模型")
    ap.add_argument("--demo", action="store_true", help="用一场尼比特的开场跑两步")
    ap.add_argument("--script", help="从文件读命令；- 表示标准输入")
    ap.add_argument("--weights", help="权重路径。不给就用假模型")
    ap.add_argument("--device", default="cpu", help="真网络所在设备，默认 cpu")
    a = ap.parse_args()
    vocab = Catalog().vocab
    if a.self_check:
        self_check(vocab)
        print("自检通过：假模型按帧里的牌选择，接受出牌不改血量，抽牌顺序不进帧，旧意图作废后要重填")
        return
    model = load_weights(a.weights, a.device) or FakeCombatPolicy()
    session = CombatSession(vocab)
    if a.demo:
        _run(session, DEMO.splitlines(), model, a.device)
        return
    if a.script:
        text = sys.stdin.read() if a.script == "-" else Path(a.script).read_text(encoding="utf-8")
        _run(session, text.splitlines(), model, a.device)
        return
    print("手填战斗。开场示例：")
    print("  start 故障机器人 75")
    print("  enemy NIBBIT 42 攻击 11")
    print("  hand 打击 打击 防御 电击 双重释放")
    print("然后 ask，看完屏幕再 ok。输入 help 看全部命令。")
    while True:
        try:
            line = input("> ")
        except EOFError:
            print()
            return
        _emit(session, line, model, a.device)


def _run(session: CombatSession, lines: list[str], model, device: str) -> None:
    for line in lines:
        if line.strip():
            print("> " + line.strip())
        _emit(session, line, model, device)


def _emit(session: CombatSession, line: str, model, device: str) -> None:
    try:
        text = session.command(line, model, device)
    except (ValueError, IndexError) as exc:
        print(f"  {exc}")
        return
    if text:
        print(text)


if __name__ == "__main__":
    main()
