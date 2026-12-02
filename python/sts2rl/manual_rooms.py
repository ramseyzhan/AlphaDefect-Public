"""手填战斗之外的决策：卡牌奖励、奖励页、休息处、商店、宝箱、事件、选牌。

每一帧只有公开信息。牌面效果不在这里结算：选中之后由整局会话改生命、金币、牌组和遗物。
没有权重时用 FakeOffer：分数是候选所引用记录的词表编号，离开、跳过、确认是 -1。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sts2env.protocol import (
    ActionKind, DecisionKind, Obs, TokenKind, Zone,
)
from sts2rl.features import Batch, Ragged, collate_ragged
from sts2rl.manual import MODE_RUN, _forward, assert_public, pack_obs
from sts2rl.manual_combat import Card
from sts2rl.manual_map import _route_feats, _route_table


def _id(vocab: list[str], key: str) -> int:
    try:
        return vocab.index(key)
    except ValueError:
        raise ValueError(f"词表里没有 {key}") from None


def _card_row(card: Card, vocab: list[str], zone: Zone) -> tuple:
    return (
        int(TokenKind.CARD), _id(vocab, "CARD." + card.name), int(zone), -1, 0,
        {0: card.cost, 3: card.upgrade, 5: card.damage, 6: card.block, 16: card.damage, 17: card.block},
    )


def carried_rows(state, vocab: list[str]) -> list[tuple]:
    """牌组、身上的遗物、药水。插在玩家记录和这一决策自己的记录之间。"""
    rows = [_card_row(card, vocab, Zone.DECK) for card in state.deck]
    for relic in state.relics:
        rows.append((int(TokenKind.RELIC), _id(vocab, "RELIC." + relic.removeprefix("RELIC.")), int(Zone.ALLY), -1, 0, {}))
    for slot, name in enumerate(state.potions):
        rows.append((int(TokenKind.POTION), _id(vocab, "POTION." + name.removeprefix("POTION.")), int(Zone.ALLY), -1, 0, {0: slot, 1: 1}))
    return rows


def route_rows(state, vocab: list[str]) -> list[tuple]:
    """接下来能去的点的路线摘要。没有地图、或脚下没有下一步时为空。"""
    nodes, here = state.nodes, state.here
    if not nodes or here is None:
        return []
    by = {(n.row, n.col): n for n in nodes}
    stood = by.get(here)
    if stood is None or not stood.children:
        return []
    table = _route_table(nodes)
    boss_row = next(n.row for n in nodes if n.kind == "Boss")
    travel = sorted((by[c] for c in stood.children), key=lambda n: (n.col, n.row))[:7]
    rows = []
    for n in travel:
        rows.append((
            int(TokenKind.ROUTE_SUMMARY), _id(vocab, "MAPNODE:" + n.kind), int(Zone.NONE), -1, 0,
            _route_feats(table[(n.row, n.col)], boss_row, n.row, state.fire),
        ))
    return rows


def out_rows(state, vocab: list[str]) -> list[tuple]:
    char_id = _id(vocab, "CHARACTER." + state.character)
    rows = [(
        int(TokenKind.GLOBAL), char_id, int(Zone.NONE), -1, 0,
        {0: state.act, 1: state.floor, 2: state.ascension, 3: state.gold, 4: state.hp, 5: state.max_hp,
         11: state.potion_slots, 12: len(state.deck)},
    ), (
        int(TokenKind.CREATURE), char_id, int(Zone.ALLY), -1, 0,
        {0: state.hp, 1: state.max_hp, 3: 1, 5: 1},
    )]
    rows.extend(carried_rows(state, vocab))
    rows.extend(route_rows(state, vocab))
    return rows


def _finish(state, decision: int, rows: list[tuple], cands: list[tuple]) -> Obs:
    return pack_obs(
        state.character, decision, rows, cands,
        hp=state.hp, max_hp=state.max_hp, gold=state.gold, act=state.act, floor=state.floor,
    )


def card_reward_obs(state, cards: list[Card], vocab: list[str], *, skip: bool = True) -> Obs:
    rows = out_rows(state, vocab)
    cands = []
    for card in cards:
        at = len(rows)
        rows.append(_card_row(card, vocab, Zone.OFFER))
        cands.append((int(ActionKind.PICK_CARD_REWARD), at, -1, 0, {}, card.name))
    if skip:
        cands.append((int(ActionKind.CARD_REWARD_ALT), -1, -1, _id(vocab, "ALT:SKIP"), {}, "跳过"))
    return _finish(state, DecisionKind.CARD_REWARD, rows, cands)


def rewards_obs(state, vocab: list[str], *, gold: int = 0, potion: str | None = None,
                relic: str | None = None, has_cards: bool = False) -> Obs:
    rows = out_rows(state, vocab)
    cands = []
    if gold:
        at = len(rows)
        rows.append((int(TokenKind.OPTION), _id(vocab, "REWARD:GoldReward"), int(Zone.OFFER), -1, 0, {0: gold}))
        cands.append((int(ActionKind.TAKE_REWARD), at, -1, 0, {}, f"金币 {gold}"))
    if potion:
        at = len(rows)
        rows.append((int(TokenKind.POTION), _id(vocab, "POTION." + potion.removeprefix("POTION.")), int(Zone.OFFER), -1, 0, {0: -1, 1: 1}))
        cands.append((int(ActionKind.TAKE_REWARD), at, -1, 0, {}, potion))
    if relic:
        at = len(rows)
        rows.append((int(TokenKind.RELIC), _id(vocab, "RELIC." + relic.removeprefix("RELIC.")), int(Zone.OFFER), -1, 0, {}))
        cands.append((int(ActionKind.TAKE_REWARD), at, -1, 0, {}, relic))
    if has_cards:
        at = len(rows)
        rows.append((int(TokenKind.OPTION), _id(vocab, "REWARD:CardReward"), int(Zone.OFFER), -1, 0, {}))
        cands.append((int(ActionKind.TAKE_REWARD), at, -1, 0, {}, "卡牌奖励"))
    cands.append((int(ActionKind.LEAVE), -1, -1, 0, {}, "离开"))
    return _finish(state, DecisionKind.REWARDS, rows, cands)


def rest_obs(state, vocab: list[str], *, heal: int, smith: bool = True) -> Obs:
    rows = out_rows(state, vocab)
    cands = []
    actual = min(max(0, heal), max(0, state.max_hp - state.hp))
    if actual > 0 or not smith:
        at = len(rows)
        rows.append((int(TokenKind.OPTION), _id(vocab, "REST:HEAL"), int(Zone.OFFER), -1, 0, {
            2: actual / state.max_hp if state.max_hp else 0,
            3: heal / state.max_hp if state.max_hp else 0,
        }))
        cands.append((int(ActionKind.REST_OPTION), at, -1, 0, {}, f"休息 {actual}"))
    if smith:
        up = sum(1 for c in state.deck if c.upgrade < 1)
        at = len(rows)
        rows.append((int(TokenKind.OPTION), _id(vocab, "REST:SMITH"), int(Zone.OFFER), -1, 0, {
            2: up / len(state.deck) if state.deck else 0,
        }))
        cands.append((int(ActionKind.REST_OPTION), at, -1, 0, {}, "锻造"))
    if not cands:
        raise ValueError("休息处没有可选项")
    return _finish(state, DecisionKind.REST_SITE, rows, cands)


@dataclass
class Good:
    kind: str
    name: str
    price: int
    card: Card | None = None


def shop_obs(state, goods: list[Good], vocab: list[str]) -> Obs:
    rows = out_rows(state, vocab)
    cands = []
    for good in goods:
        if state.gold < good.price:
            vid, cat = _good_id(good, vocab)
            rows.append((int(TokenKind.POWER), vid, int(Zone.OFFER), 0, 0,
                         {0: good.price, 1: good.price - state.gold, 2: cat, 17: 1}))
            continue
        at = len(rows)
        _append_good(rows, good, vocab)
        cands.append((int(ActionKind.BUY), at, -1, 0, {0: good.price}, f"{good.name} {good.price}"))
    cands.append((int(ActionKind.LEAVE), -1, -1, 0, {}, "离开"))
    return _finish(state, DecisionKind.SHOP, rows, cands)


def _good_id(good: Good, vocab: list[str]) -> tuple[int, int]:
    if good.kind == "card":
        return _id(vocab, "CARD." + good.name), 1
    if good.kind == "relic":
        return _id(vocab, "RELIC." + good.name.removeprefix("RELIC.")), 2
    if good.kind == "potion":
        return _id(vocab, "POTION." + good.name.removeprefix("POTION.")), 3
    return _id(vocab, "SHOP:CARD_REMOVAL"), 4


def _append_good(rows: list[tuple], good: Good, vocab: list[str]) -> None:
    if good.kind == "card":
        card = good.card or Card(good.name)
        rows.append(_card_row(card, vocab, Zone.OFFER))
    elif good.kind == "relic":
        rows.append((int(TokenKind.RELIC), _id(vocab, "RELIC." + good.name.removeprefix("RELIC.")), int(Zone.OFFER), -1, 0, {}))
    elif good.kind == "potion":
        rows.append((int(TokenKind.POTION), _id(vocab, "POTION." + good.name.removeprefix("POTION.")), int(Zone.OFFER), -1, 0, {0: -1, 1: 1}))
    elif good.kind == "remove":
        rows.append((int(TokenKind.OPTION), _id(vocab, "SHOP:CARD_REMOVAL"), int(Zone.OFFER), -1, 0, {}))
    else:
        raise ValueError(f"不认识的商品 {good.kind}")


def treasure_obs(state, relics: list[str], vocab: list[str]) -> Obs:
    rows = out_rows(state, vocab)
    cands = []
    for name in relics:
        at = len(rows)
        rows.append((int(TokenKind.RELIC), _id(vocab, "RELIC." + name.removeprefix("RELIC.")), int(Zone.OFFER), -1, 0, {}))
        cands.append((int(ActionKind.PICK_RELIC), at, -1, 0, {}, name))
    cands.append((int(ActionKind.SKIP_RELIC), -1, -1, 0, {}, "跳过"))
    return _finish(state, DecisionKind.TREASURE, rows, cands)


def event_obs(state, options: list[tuple[str, str | None, list[float]]], vocab: list[str]) -> Obs:
    """options 的每一项是 (选项键, 附带遗物或 None, 选项上的数字)。"""
    if not options:
        raise ValueError("事件至少要有一个选项")
    rows = out_rows(state, vocab)
    cands = []
    for key, relic, nums in options:
        full = key if key.startswith("EVENTOPT:") else "EVENTOPT:" + key
        aux = _id(vocab, "RELIC." + relic.removeprefix("RELIC.")) if relic else 0
        feats = {2 + i: n for i, n in enumerate(nums[:6])}
        at = len(rows)
        rows.append((int(TokenKind.OPTION), _id(vocab, full), int(Zone.OFFER), -1, aux, feats))
        cands.append((int(ActionKind.EVENT_OPTION), at, -1, 0, {}, full.removeprefix("EVENTOPT:")))
    return _finish(state, DecisionKind.EVENT, rows, cands)


def select_obs(state, cards: list[Card], vocab: list[str], *, upgrade: bool = False,
               chosen: int | None = None, cancel: bool = False) -> Obs:
    """从这些牌里选一张。upgrade 时对象 B 是升级后的样子。还没选时可以取消（删牌）；选中之后只留确认。"""
    rows = out_rows(state, vocab)
    prompt = _id(vocab, "REST:SMITH") if upgrade else _id(vocab, "SHOP:CARD_REMOVAL")
    rows.append((int(TokenKind.SELECT_PROMPT), prompt, int(Zone.NONE), -1, 0, {
        7: 1 if chosen is None else 0, 8: 1, 9: 0 if chosen is None else 1,
        10: 1 if cancel and chosen is None else 0, 11: len(cards),
    }))
    cands = []
    if chosen is None:
        for card in cards:
            at = len(rows)
            rows.append(_card_row(card, vocab, Zone.OFFER))
            other = -1
            if upgrade:
                other = len(rows)
                preview = Card(card.name, card.cost, card.upgrade + 1, card.target, card.exhaust,
                               card.ethereal, card.retain, card.damage, card.block, card.hits)
                rows.append(_card_row(preview, vocab, Zone.UPGRADE_PREVIEW))
            cands.append((int(ActionKind.SELECT_CARD), at, other, 0, {}, card.name))
        if cancel:
            cands.append((int(ActionKind.LEAVE), -1, -1, 0, {}, "取消"))
    else:
        cands.append((int(ActionKind.CONFIRM_SELECTION), -1, -1, 0, {}, "确认"))
    return _finish(state, DecisionKind.CARD_SELECT, rows, cands)


class FakeOffer:
    """没有权重。分数是候选引用的那条记录的词表编号。离开、跳过、确认是 -1，所以有东西可拿时不会先走。"""

    name = "fake-offer"
    hand_local = True
    _LOW = {int(ActionKind.LEAVE), int(ActionKind.SKIP_RELIC), int(ActionKind.CONFIRM_SELECTION)}

    def forward_infer(self, batch: Batch):
        if batch.core_idx.shape[0] != 1:
            raise ValueError("假模型这一步只接受一帧")
        score = np.full(batch.width, -np.inf, np.float32)
        for row, (kind, a, _b, vid, _pad) in enumerate(batch.cand_ints):
            slot = int(batch.cand_slot[row])
            if int(kind) in self._LOW or int(a) < 0:
                score[slot] = -1.0 if int(vid) <= 0 else float(vid)
                if int(kind) in self._LOW:
                    score[slot] = -1.0
                continue
            score[slot] = float(batch.tok_ints[int(a), 1])
        return score.reshape(1, batch.width), np.zeros(1, np.float32)


@dataclass
class OfferPick:
    index: int
    action: str
    label: str
    options: list[str]
    scores: list[float]


def choose_offer(obs: Obs, model, vocab: list[str], device: str = "cpu") -> OfferPick:
    """确认帧是公开的，取分数最高的候选。真网络先把批次拷到 device。"""
    assert_public(obs)
    if obs.num_actions < 1:
        raise ValueError("这一帧没有候选")
    batch = collate_ragged(Ragged.from_obs([obs], np.array([MODE_RUN], np.int64)))
    logits, _value = _forward(model, batch, device)
    n = obs.num_actions
    scores = [float(x) for x in np.asarray(logits[0, :n], np.float64)]
    index = int(np.argmax(scores))
    action = ActionKind(int(obs.cand_ints[index, 0])).name
    label = obs.labels[index] if index < len(obs.labels) else action
    return OfferPick(index, action, label, list(obs.labels), scores)
