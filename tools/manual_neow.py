"""手填涅奥开局的三件遗物，用模型选出一件。不启动游戏。

没有权重时用假模型（sts2rl.manual.FakePolicy）：分数是遗物的词表编号，选编号最大的那件。
这只说明输入进了帧、并且帧上没有特权字段。换上真权重后走同一条 choose。

    python3 tools/manual_neow.py --character 故障机器人 --relics ANCHOR,NEOWS_BONES,BAG_OF_PREPARATION
    python3 tools/manual_neow.py --self-check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.manual import FakePolicy, choose, load_weights, neow_offer, self_check  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="手填涅奥三件遗物，输出模型的选择")
    ap.add_argument("--character", help="角色：DEFECT / 故障机器人 等")
    ap.add_argument("--relics", help="三件遗物，逗号分隔，如 ANCHOR,NEOWS_BONES,LEAFY_POULTICE")
    ap.add_argument("--self-check", action="store_true", help="不读游戏，检查组帧和假模型")
    ap.add_argument("--weights", help="权重路径。不给就用假模型")
    ap.add_argument("--device", default="cpu", help="真网络所在设备，默认 cpu")
    a = ap.parse_args()
    vocab = Catalog().vocab
    if a.self_check:
        self_check(vocab)
        print("自检通过：三选一帧可被认出，假模型按遗物编号选择，特权字段会被拒绝")
        return
    if not a.character or not a.relics:
        ap.error("请给出 --character 和 --relics，或只跑 --self-check")
    relics = [p for p in a.relics.split(",") if p.strip()]
    model = load_weights(a.weights, a.device) or FakePolicy()
    obs, keys = neow_offer(a.character, relics, vocab)
    pick = choose(obs, model, vocab, a.device)
    note = "权重" if a.weights else "假模型（无权重，分数 = 遗物词表编号）"
    print(f"角色：{a.character.strip()}    模型：{note}")
    print("特权特征：全 0；预生成内容与预知记录：没有")
    missing = [keys[k].removeprefix("RELIC.") for k in range(3) if int(obs.tok_ints[2 + k, 1]) == 0]
    if missing:
        print("这些遗物没有对应的涅奥选项文本，选项词表 ID 记为 0，遗物编号仍在附加 ID 里：" + ", ".join(missing))
    print("三个选项：")
    for i, (key, name, score) in enumerate(zip(keys, pick.options, pick.scores)):
        mark = "  ← 选择" if i == pick.index else ""
        print(f"  {i}  {name}    词表 {vocab.index(key)}    分数 {score:g}{mark}")
    print(f"模型选择：{pick.index}  {pick.relic}")


if __name__ == "__main__":
    main()
