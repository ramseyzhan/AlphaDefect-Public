"""手填局面、不启动游戏进程的决策入口。

第一段只覆盖开局涅奥的遗物三选一：调用方给出角色和三件遗物，这里编成一帧公开观测，
交给模型选出其中一个。帧里没有种子、抽牌顺序、预生成内容和预知记录。
没有权重时用 FakePolicy：它只读候选所引用的选项记录上的遗物词表编号，分数就是这个编号。
换上真网络时仍走 choose，真网络要实现 forward_infer(batch) -> (logits, value)，batch 为 features.Batch.to 的结果。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sts2env.protocol import (
    CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV,
    ActionKind, DecisionKind, Obs, TokenKind, Zone, format_for,
)
from sts2rl.features import Batch, Ragged, collate_ragged

# 与 actor.MODE_RUN 相同：整局模式，局外决策走单独的打分头。这里不导入 actor，避免手填路径依赖 PyTorch。
MODE_RUN = 1

CHARACTERS = {
    "DEFECT": "DEFECT", "故障机器人": "DEFECT",
    "SILENT": "SILENT", "静默猎手": "SILENT", "猎人": "SILENT",
    "REGENT": "REGENT", "储君": "REGENT",
    "IRONCLAD": "IRONCLAD", "铁甲战士": "IRONCLAD", "铁甲": "IRONCLAD",
    "NECROBINDER": "NECROBINDER", "亡灵契约师": "NECROBINDER",
    "FOOL": "FOOL", "愚者": "FOOL",
}
NEOW_OPTION = "EVENTOPT:NEOW.pages.INITIAL.options."


def normalize_character(name: str) -> str:
    key = name.strip()
    if key.upper() in CHARACTERS:
        return CHARACTERS[key.upper()]
    if key in CHARACTERS:
        return CHARACTERS[key]
    raise ValueError(f"不认识的角色 {name}（可用 DEFECT、SILENT、REGENT、IRONCLAD、NECROBINDER、FOOL，或对应中文名）")


def relic_key(name: str) -> str:
    key = name.strip().upper().replace(" ", "_").replace("-", "_")
    if key.startswith("RELIC."):
        return key
    return "RELIC." + key


def _id(vocab: list[str], key: str) -> int | None:
    try:
        return vocab.index(key)
    except ValueError:
        return None


def neow_offer(character: str, relics: list[str], vocab: list[str]) -> tuple[Obs, list[str]]:
    """把开局三件遗物编成一帧事件决策。返回观测和写进帧里的遗物键（RELIC.…）。

    记录顺序：全局、角色、三个选项。选项的词表 ID 是涅奥选项文本，附加 ID 是遗物（训练代码 ancient_offer 靠附加 ID 认出是哪件）。
    候选按输入顺序，动作类型为事件选项，对象 A 指向对应选项，对象 B 为空。特权特征全是 0。
    血量、金币、初始牌组没有由调用方给出，这些位置保持 0，不替调用方编造。
    """
    character = normalize_character(character)
    if len(relics) != 3:
        raise ValueError(f"涅奥开局是三件遗物里选一件，收到 {len(relics)} 件")
    keys = [relic_key(r) for r in relics]
    relic_ids = []
    for key in keys:
        i = _id(vocab, key)
        if i is None:
            raise ValueError(f"词表里没有遗物 {key}")
        relic_ids.append(i)
    char_id = _id(vocab, "CHARACTER." + character)
    if char_id is None:
        raise ValueError(f"词表里没有角色 CHARACTER.{character}")

    n = 5
    ti = np.zeros((n, TOK_INTS), np.int32)
    tf = np.zeros((n, TOK_FEATS), np.float32)
    ti[0] = (int(TokenKind.GLOBAL), 0, int(Zone.NONE), -1, 0)
    ti[1] = (int(TokenKind.CREATURE), char_id, int(Zone.ALLY), -1, 0)
    tf[1, 3] = 1.0     # 活着
    tf[1, 5] = 1.0     # 是玩家
    option_ids = []
    for k, (key, rid) in enumerate(zip(keys, relic_ids)):
        entry = key.removeprefix("RELIC.")
        opt = _id(vocab, NEOW_OPTION + entry)
        option_ids.append(0 if opt is None else opt)
        ti[2 + k] = (int(TokenKind.OPTION), option_ids[-1], int(Zone.OFFER), -1, rid)

    ci = np.zeros((3, CAND_INTS), np.int32)
    cf = np.zeros((3, CAND_FEATS), np.float32)
    for k in range(3):
        ci[k] = (int(ActionKind.EVENT_OPTION), 2 + k, -1, 0, 0)

    header = np.zeros(HEADER_INTS, np.int32)
    header[0] = format_for(character)
    header[1] = int(DecisionKind.EVENT)
    header[2] = n
    header[3] = 3
    tp = np.zeros((n, TOK_PRIV), np.float32)
    obs = Obs(header, ti, tf, tp, ci, cf, labels=list(keys))
    return obs, keys


def ancient_relics(obs: Obs, vocab: list[str]) -> tuple[str, ...] | None:
    """与 actor.ancient_offer 同一条判定：事件决策里至少两个选项的附加 ID 是遗物。返回这些遗物（去掉 RELIC. 前缀，按候选顺序）。"""
    if obs.decision != DecisionKind.EVENT:
        return None
    names = []
    for k in range(obs.num_actions):
        if int(obs.cand_ints[k][0]) == int(ActionKind.EVENT_OPTION) and int(obs.cand_ints[k][1]) >= 0:
            r = int(obs.tok_ints[int(obs.cand_ints[k][1]), 4])
            if 0 < r < len(vocab) and vocab[r].startswith("RELIC."):
                names.append(vocab[r].removeprefix("RELIC."))
    if len(names) < 2:
        return None
    return tuple(names)


def assert_public(obs: Obs) -> None:
    """这一帧只能含调用方写进去的公开字段。特权特征必须为 0，且不能有预生成内容或预知记录。"""
    if np.any(obs.tok_priv != 0):
        raise ValueError("观测带了特权特征 tok_priv，手填测试拒绝这一帧")
    kinds = set(int(k) for k in obs.tok_ints[:, 0])
    if int(TokenKind.FUTURE_CONTENT) in kinds or int(TokenKind.ORACLE) in kinds:
        raise ValueError("观测带了预生成内容或预知记录，手填测试拒绝这一帧")


class FakePolicy:
    """没有权重的占位策略。分数等于候选引用的那条选项记录的附加 ID（遗物词表编号）。

    不读 tok_priv、不读记录数值、不读价值头。相同输入得到相同选择；三件遗物的编号不同时，选编号最大的那件。
    """

    name = "fake"

    def forward_infer(self, batch: Batch):
        if batch.core_idx.shape[0] != 1:
            raise ValueError("假模型这一步只接受一帧")
        score = np.full(batch.width, -np.inf, np.float32)
        for row, (kind, a, _b, _vid, _pad) in enumerate(batch.cand_ints):
            if int(kind) != int(ActionKind.EVENT_OPTION) or int(a) < 0:
                continue
            score[int(batch.cand_slot[row])] = float(batch.tok_ints[int(a), 4])
        logits = score.reshape(1, batch.width)
        value = np.zeros(1, np.float32)
        return logits, value


@dataclass
class Pick:
    index: int
    relic: str
    options: list[str]
    scores: list[float]
    recognized: tuple[str, ...]


def choose(obs: Obs, model, vocab: list[str], device: str = "cpu") -> Pick:
    """确认帧是公开的，组批，取对数几率最大的候选。model 为 FakePolicy，或带 forward_infer 的真网络。"""
    assert_public(obs)
    offer = ancient_relics(obs, vocab)
    if offer is None:
        raise ValueError("这一帧不是古神三选一（至少要有两个带遗物的事件选项）")
    batch = collate_ragged(Ragged.from_obs([obs], np.array([MODE_RUN], np.int64)))
    logits, _value = _forward(model, batch, device)
    n = obs.num_actions
    scores = [float(x) for x in np.asarray(logits[0, :n], np.float64)]
    index = int(np.argmax(scores))
    names = list(offer)
    return Pick(index=index, relic=names[index], options=names, scores=scores, recognized=tuple(names))


def _forward(model, batch: Batch, device: str):
    if isinstance(model, FakePolicy):
        return model.forward_infer(batch)
    import torch
    with torch.no_grad():
        logits, value = model.forward_infer(batch.to(device))
    return logits.detach().float().cpu().numpy(), value.detach().float().cpu().numpy()


def self_check(vocab: list[str]) -> None:
    """不靠游戏进程的自检：帧能被训练代码认出，假模型的选择随输入的遗物变，特权字段会被拒绝。"""
    obs, keys = neow_offer("故障机器人", ["LEAFY_POULTICE", "NEOWS_BONES", "POMANDER"], vocab)
    if any(int(obs.tok_ints[2 + k, 1]) == 0 for k in range(3)):
        raise AssertionError("涅奥选项文本应在词表里，选项记录的词表 ID 不应为 0")
    pick = choose(obs, FakePolicy(), vocab)
    ids = [vocab.index("RELIC." + name) for name in pick.options]
    expect = int(np.argmax(ids))
    if pick.index != expect or pick.relic != pick.options[expect]:
        raise AssertionError(f"假模型应选词表编号最大的遗物，得到 {pick.index} {pick.relic}")
    if pick.recognized != tuple(k.removeprefix("RELIC.") for k in keys):
        raise AssertionError(f"选项顺序应与输入一致，得到 {pick.recognized}")

    rotated, _ = neow_offer("DEFECT", pick.options[1:] + pick.options[:1], vocab)
    again = choose(rotated, FakePolicy(), vocab)
    if again.relic != pick.relic or again.index == pick.index:
        raise AssertionError("同一件遗物换了位置，选中的名字应不变、下标应跟着变")

    dirty = Obs(obs.header.copy(), obs.tok_ints.copy(), obs.tok_feats.copy(), obs.tok_priv.copy(),
                obs.cand_ints.copy(), obs.cand_feats.copy())
    dirty.tok_priv[0, 0] = 1
    try:
        choose(dirty, FakePolicy(), vocab)
    except ValueError:
        pass
    else:
        raise AssertionError("带特权特征的帧应被拒绝")

    leaked = Obs(obs.header.copy(), obs.tok_ints.copy(), obs.tok_feats.copy(), obs.tok_priv.copy(),
                 obs.cand_ints.copy(), obs.cand_feats.copy())
    leaked.tok_ints = np.concatenate([leaked.tok_ints, np.array([[int(TokenKind.ORACLE), 1, 0, -1, 0]], np.int32)])
    leaked.tok_feats = np.concatenate([leaked.tok_feats, np.zeros((1, TOK_FEATS), np.float32)])
    leaked.tok_priv = np.concatenate([leaked.tok_priv, np.zeros((1, TOK_PRIV), np.float32)])
    leaked.header = obs.header.copy()
    leaked.header[2] = leaked.tok_ints.shape[0]
    try:
        choose(leaked, FakePolicy(), vocab)
    except ValueError:
        pass
    else:
        raise AssertionError("带预知记录的帧应被拒绝")
