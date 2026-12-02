"""手填一场战斗，不启动游戏。

局面留在内存里。开场把敌人、意图、手牌和牌堆说一次。之后每次只问一个动作：
打出哪一张牌（多个敌人时打谁），或者结束回合。

接受这个动作时只做账面更新：打出的牌扣费用、离开手牌、进入弃牌堆或消耗堆，不结算牌面效果，
不改双方血量。结束回合时，没有保留的手牌进弃牌堆，虚无的牌进消耗堆，能量补满，
你的格挡和敌人上一回合留下的格挡清掉，旧意图作废。新抽到的牌、打出之后屏幕上的血量、
下一招意图，由调用方用补丁写进来。抽牌顺序不进帧。

没有权重时用 FakeCombatPolicy：分数来自帧里那张牌的词表编号，需要目标时用帧里的生命做次序，
编号一样就打生命更低的。没有可出的牌才结束回合。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from sts2env.protocol import (
    CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV,
    ActionKind, DecisionKind, Obs, TokenKind, Zone, format_for,
)
from sts2rl.features import Batch, Ragged, collate_ragged
from sts2rl.manual import MODE_RUN, _forward, assert_public, normalize_character, relic_key

# 故障机器人初始四张牌。裸名字用这里的费用、目标和牌面数字；屏幕上的预览不同就在名字后面加 /d、/b。
STARTERS = {
    "STRIKE_DEFECT": {"cost": 1, "target": True, "damage": 6},
    "DEFEND_DEFECT": {"cost": 1, "block": 5},
    "ZAP": {"cost": 1},
    "DUALCAST": {"cost": 1},
}
ALIASES = {
    "打击": "STRIKE_DEFECT", "防御": "DEFEND_DEFECT", "电击": "ZAP", "双重释放": "DUALCAST",
    "力量": "STRENGTH_POWER", "敏捷": "DEXTERITY_POWER",
    "易伤": "VULNERABLE_POWER", "虚弱": "WEAK_POWER", "脆弱": "FRAIL_POWER",
}
DEBUFFS = {"VULNERABLE_POWER", "WEAK_POWER", "FRAIL_POWER"}
HAND_LIMIT = 10


@dataclass
class Card:
    name: str
    cost: int = 1
    upgrade: int = 0
    target: bool = False
    exhaust: bool = False
    ethereal: bool = False
    retain: bool = False
    damage: int = 0
    block: int = 0
    hits: int = 1
    damage_set: bool = False
    block_set: bool = False

    def label(self, index: int | None = None) -> str:
        mark = f"#{index}" if index is not None else ""
        bits = [f"{self.name}{mark}({self.cost})"]
        if self.upgrade:
            bits.append(f"升级{self.upgrade}")
        if self.damage:
            bits.append(f"伤害{self.damage}")
        if self.block:
            bits.append(f"格挡{self.block}")
        if self.retain:
            bits.append("保留")
        if self.ethereal:
            bits.append("虚无")
        if self.exhaust:
            bits.append("消耗")
        return " ".join(bits)


@dataclass
class Intent:
    attack: bool = False
    buff: bool = False
    debuff: bool = False
    defend: bool = False
    damage: int = 0
    hits: int = 1

    @property
    def total(self) -> int:
        return self.damage * max(self.hits, 1) if self.attack else 0

    def text(self) -> str:
        parts = []
        if self.attack:
            parts.append(f"攻击 {self.damage}" if self.hits <= 1 else f"攻击 {self.damage}×{self.hits}")
        if self.buff:
            parts.append("增益")
        if self.debuff:
            parts.append("减益")
        if self.defend:
            parts.append("防御")
        return "、".join(parts) if parts else "未填"


@dataclass
class Orb:
    name: str
    passive: float
    evoke: float


@dataclass
class Potion:
    name: str
    target: bool = False
    block: int = 0


@dataclass
class Stack:
    name: str
    amount: int
    debuff: bool = False


@dataclass
class Enemy:
    name: str
    hp: int
    max_hp: int
    block: int = 0
    intent: Intent = field(default_factory=Intent)
    intent_set: bool = False
    powers: list[Stack] = field(default_factory=list)

    @property
    def alive(self) -> bool:
        return self.hp > 0


@dataclass
class Combat:
    character: str
    hp: int
    max_hp: int
    energy: int = 3
    max_energy: int = 3
    block: int = 0
    turn: int = 1
    hand: list[Card] = field(default_factory=list)
    draw: list[Card] = field(default_factory=list)
    discard: list[Card] = field(default_factory=list)
    exhaust: list[Card] = field(default_factory=list)
    enemies: list[Enemy] = field(default_factory=list)
    powers: list[Stack] = field(default_factory=list)
    relics: list[str] = field(default_factory=list)
    orbs: list[Orb] = field(default_factory=list)
    potions: list[Potion] = field(default_factory=list)
    cards_played: int = 0
    energy_spent: int = 0
    act: int = 0
    floor: int = 1
    gold: int = 0
    ascension: int = 0
    incoming: int | None = None
    draw_next: int = 5
    orb_slots: int = 0
    potion_slots: int = 3


@dataclass
class Cand:
    kind: str
    hand_index: int | None
    enemy_index: int | None
    label: str
    potion_index: int | None = None


@dataclass
class CombatPick:
    index: int
    kind: str
    label: str
    hand_index: int | None
    enemy_index: int | None
    options: list[str]
    scores: list[float]


def parse_intent(text: str) -> Intent:
    """「攻击 11」「攻击 7x2」「增益」「防御」「减益」，可以连写。"""
    raw = text.replace("×", "x").replace("*", "x").replace("，", " ").replace(",", " ").split()
    if not raw:
        raise ValueError("意图是空的")
    intent = Intent()
    i = 0
    while i < len(raw):
        word = raw[i]
        if word in ("攻击", "attack", "打"):
            if i + 1 >= len(raw):
                raise ValueError("攻击意图要带伤害，例如 攻击 11 或 攻击 7x2")
            dmg, hits = _hits(raw[i + 1])
            intent.attack = True
            intent.damage = dmg
            intent.hits = hits
            i += 2
        elif word in ("增益", "buff", "强化"):
            intent.buff = True
            i += 1
        elif word in ("减益", "debuff"):
            intent.debuff = True
            i += 1
        elif word in ("防御", "defend", "格挡"):
            intent.defend = True
            i += 1
        else:
            raise ValueError(f"看不懂的意图「{word}」（攻击、增益、减益、防御）")
    if not (intent.attack or intent.buff or intent.debuff or intent.defend):
        raise ValueError("意图至少要有一类")
    return intent


def _hits(token: str) -> tuple[int, int]:
    if "x" in token:
        a, b = token.split("x", 1)
        return int(a), int(b)
    return int(token), 1


def parse_card(spec: str, vocab: list[str]) -> Card:
    """牌的写法：名字，或 名字@费用，后面可用 /t 要目标、/x 消耗、/e 虚无、/r 保留、/u1 升级、/d6 伤害、/b5 格挡、/h2 段数。"""
    parts = spec.strip().split("/")
    if not parts or not parts[0]:
        raise ValueError("牌的名字是空的")
    head = parts[0]
    cost = None
    if "@" in head:
        head, cost_s = head.split("@", 1)
        cost = int(cost_s)
    name = ALIASES.get(head, head).removeprefix("CARD.")
    key = "CARD." + name
    if key not in vocab:
        raise ValueError(f"词表里没有卡牌 {key}")
    base = STARTERS.get(name, {})
    card = Card(
        name=name,
        cost=base.get("cost", 1) if cost is None else cost,
        target=bool(base.get("target", False)),
        damage=int(base.get("damage", 0)),
        block=int(base.get("block", 0)),
    )
    for tag in parts[1:]:
        if tag == "t":
            card.target = True
        elif tag == "x":
            card.exhaust = True
        elif tag == "e":
            card.ethereal = True
        elif tag == "r":
            card.retain = True
        elif tag.startswith("u") and tag[1:].isdigit():
            card.upgrade = int(tag[1:])
        elif tag.startswith("d") and tag[1:].isdigit():
            card.damage = int(tag[1:])
            card.damage_set = True
        elif tag.startswith("b") and tag[1:].isdigit():
            card.block = int(tag[1:])
            card.block_set = True
        elif tag.startswith("h") and tag[1:].isdigit():
            card.hits = int(tag[1:])
        else:
            raise ValueError(f"看不懂的牌标记 /{tag}（t x e r u1 d6 b5 h2）")
    return card


def parse_power(name: str, amount: int, vocab: list[str]) -> Stack:
    key_name = ALIASES.get(name, name).removeprefix("POWER.")
    key = "POWER." + key_name
    if key not in vocab:
        raise ValueError(f"词表里没有能力 {key}")
    return Stack(key_name, amount, debuff=key_name in DEBUFFS)


def _lookup(vocab: list[str], key: str) -> int:
    try:
        return vocab.index(key)
    except ValueError:
        raise ValueError(f"词表里没有 {key}") from None


def build_obs(state: Combat, vocab: list[str]) -> tuple[Obs, list[Cand]]:
    """把当前局面编成一帧战斗决策。特权特征全是 0，没有招式预告以外的未来、没有抽牌顺序。"""
    character = state.character
    char_id = _lookup(vocab, "CHARACTER." + character)
    rows: list[tuple[tuple[int, int, int, int, int], dict[int, float]]] = []

    def add(kind: int, vid: int, zone: int, owner: int, aux: int, feats: dict[int, float] | None = None) -> int:
        rows.append(((kind, vid, zone, owner, aux), dict(feats or {})))
        return len(rows) - 1

    loss = _end_loss(state)
    add(int(TokenKind.GLOBAL), char_id, int(Zone.NONE), -1, 0,
        {0: state.act, 1: state.floor, 2: state.ascension, 3: state.gold, 4: state.hp, 5: state.max_hp,
         6: state.energy, 7: state.max_energy, 9: state.turn, 10: state.orb_slots, 11: state.potion_slots,
         12: _deck_size(state), 13: 1})
    player = add(int(TokenKind.CREATURE), char_id, int(Zone.ALLY), -1, 0,
                 {0: state.hp, 1: state.max_hp, 2: state.block, 3: 1, 4: 1, 5: 1,
                  16: _frost_block(state), 17: loss})
    for pw in state.powers:
        _emit_power(add, vocab, pw, player, Zone.ALLY)
    enemy_tok: list[int] = []
    for slot, enemy in enumerate(state.enemies, start=1):
        flags = _intent_feats(enemy)
        tok = add(int(TokenKind.CREATURE), _lookup(vocab, "MONSTER." + enemy.name.removeprefix("MONSTER.")),
                  int(Zone.ENEMY), -1, slot, flags)
        enemy_tok.append(tok)
        for pw in enemy.powers:
            _emit_power(add, vocab, pw, tok, Zone.ENEMY)
    add(int(TokenKind.COMBAT_STAT), 0, int(Zone.NONE), player, 0,
        {0: 0, 1: state.cards_played, 5: state.energy_spent})
    for i, orb in enumerate(state.orbs):
        add(int(TokenKind.ORB), _lookup(vocab, "ORB." + orb.name), int(Zone.ALLY), player, 0,
            {0: i, 1: orb.passive, 2: orb.evoke, 3: 1})
    hand_tok: list[int] = []
    for card in state.hand:
        hand_tok.append(_emit_card(add, vocab, card, Zone.HAND, playable=_playable(card, state.energy), state=state))
    for card in sorted(state.draw, key=lambda c: (_lookup(vocab, "CARD." + c.name), c.upgrade)):
        _emit_card(add, vocab, card, Zone.DRAW, playable=False)
    for card in state.discard:
        _emit_card(add, vocab, card, Zone.DISCARD, playable=False)
    for card in state.exhaust:
        _emit_card(add, vocab, card, Zone.EXHAUST, playable=False)
    for relic in state.relics:
        add(int(TokenKind.RELIC), _lookup(vocab, relic_key(relic)), int(Zone.ALLY), -1, 0)
    potion_tok: list[int] = []
    for slot, pot in enumerate(state.potions):
        potion_tok.append(add(int(TokenKind.POTION), _lookup(vocab, "POTION." + pot.name), int(Zone.ALLY), -1, 0,
                              {0: slot, 1: 1}))

    alive_n = sum(1 for e in state.enemies if e.alive)
    end_feats = {10: loss, 11: state.hp - loss}
    cands: list[Cand] = [Cand("end", None, None, "结束回合")]
    ci_rows: list[tuple[int, int, int]] = [(int(ActionKind.END_TURN), -1, -1)]
    cf_rows: list[dict[int, float]] = [end_feats]
    for hi, card in enumerate(state.hand):
        if not _playable(card, state.energy):
            continue
        targets = [i for i, e in enumerate(state.enemies) if e.alive] if card.target else [None]
        for ei in targets:
            label = f"打出 {card.label(hi)}"
            foe = None if ei is None else state.enemies[ei]
            if ei is not None:
                label += f" → {foe.name}"
            cands.append(Cand("play", hi, ei, label))
            ci_rows.append((int(ActionKind.PLAY_CARD), hand_tok[hi], -1 if ei is None else enemy_tok[ei]))
            cf_rows.append(_play_feats(card, foe, state, loss, alive_n))
    for pi, pot in enumerate(state.potions):
        targets = [i for i, e in enumerate(state.enemies) if e.alive] if pot.target else [None]
        for ei in targets:
            label = f"用 {pot.name}"
            if ei is not None:
                label += f" → {state.enemies[ei].name}"
            cands.append(Cand("potion", None, ei, label, pi))
            gained = pot.block
            drop = max(0, loss - gained)
            ci_rows.append((int(ActionKind.USE_POTION), potion_tok[pi], -1 if ei is None else enemy_tok[ei]))
            cf_rows.append({8: gained, 10: drop, 11: state.hp - drop})

    n, m = len(rows), len(cands)
    ti = np.zeros((n, TOK_INTS), np.int32)
    tf = np.zeros((n, TOK_FEATS), np.float32)
    for i, (ints, feats) in enumerate(rows):
        ti[i] = ints
        for k, v in feats.items():
            tf[i, k] = v
    ci = np.zeros((m, CAND_INTS), np.int32)
    cf = np.zeros((m, CAND_FEATS), np.float32)
    for i, ((kind, a, b), feats) in enumerate(zip(ci_rows, cf_rows)):
        ci[i] = (kind, a, b, 0, 0)
        for k, v in feats.items():
            cf[i, k] = v
    header = np.zeros(HEADER_INTS, np.int32)
    header[0] = format_for(character)
    header[1] = int(DecisionKind.COMBAT)
    header[2] = n
    header[3] = m
    header[6] = state.act
    header[7] = state.floor
    header[8] = state.hp
    header[9] = state.max_hp
    header[10] = state.gold
    header[11] = 1
    header[26] = 1
    header[27] = max(0, HAND_LIMIT - len(state.hand))
    retained = sum(1 for c in state.hand if c.retain)
    header[31] = state.draw_next
    header[32] = retained
    header[33] = min(state.draw_next, max(0, HAND_LIMIT - retained))
    tp = np.zeros((n, TOK_PRIV), np.float32)
    obs = Obs(header, ti, tf, tp, ci, cf, labels=[c.label for c in cands])
    return obs, cands


def _deck_size(state: Combat) -> int:
    return len(state.hand) + len(state.draw) + len(state.discard) + len(state.exhaust)


def _playable(card: Card, energy: int) -> bool:
    return card.cost <= energy


def _intent_feats(enemy: Enemy) -> dict[int, float]:
    it = enemy.intent if enemy.intent_set else Intent()
    return {
        0: enemy.hp, 1: enemy.max_hp, 2: enemy.block,
        3: 1 if enemy.alive else 0, 4: 1 if enemy.alive else 0, 5: 0,
        6: it.damage if it.attack else 0, 7: it.hits if it.attack else 0, 8: it.total,
        9: 1 if it.attack else 0, 10: 1 if it.buff else 0, 11: 1 if it.debuff else 0, 12: 1 if it.defend else 0,
    }


def _emit_power(add, vocab: list[str], pw: Stack, owner: int, zone: Zone) -> None:
    add(int(TokenKind.POWER), _lookup(vocab, "POWER." + pw.name), int(zone), owner, 0,
        {0: pw.amount, 1: 1 if pw.debuff else 0, 2: pw.amount})


def _amount(powers: list[Stack], name: str) -> int:
    return next((p.amount for p in powers if p.name == name), 0)


def _scaled(base: float, state: Combat, enemy: Enemy | None, kind: str) -> float:
    """没写 /d、/b 时，按力量、敏捷、虚弱、易伤、脆弱把牌面原值算成预览。格式 20 起截掉小数。"""
    value = float(base)
    if kind == "damage" and base > 0:
        value += _amount(state.powers, "STRENGTH_POWER")
        if _amount(state.powers, "WEAK_POWER"):
            value *= 0.75
        if enemy is not None and _amount(enemy.powers, "VULNERABLE_POWER"):
            value *= 1.5
    elif kind == "block" and base > 0:
        value += _amount(state.powers, "DEXTERITY_POWER")
        if _amount(state.powers, "FRAIL_POWER"):
            value *= 0.75
    if format_for(state.character) >= 20:
        value = float(int(value))
    return value


def _frost_block(state: Combat) -> float:
    return float(sum(o.passive for o in state.orbs if o.name == "FROST_ORB"))


def _end_loss(state: Combat) -> float:
    """现在结束回合会掉的血。set incoming 写的是屏幕上的最终数字；否则用意图总伤害减去格挡和冰霜。"""
    if state.incoming is not None:
        return float(max(0, state.incoming))
    incoming = sum(e.intent.total for e in state.enemies if e.alive)
    return float(max(0, incoming - state.block - _frost_block(state)))


def _emit_card(add, vocab: list[str], card: Card, zone: Zone, playable: bool, state: Combat | None = None) -> int:
    damage = card.damage if card.damage_set or state is None else _scaled(card.damage, state, None, "damage")
    block = card.block if card.block_set or state is None else _scaled(card.block, state, None, "block")
    return add(
        int(TokenKind.CARD), _lookup(vocab, "CARD." + card.name), int(zone), -1, 0,
        {
            0: card.cost, 3: card.upgrade, 4: 1 if playable else 0,
            5: card.damage, 6: card.block,
            9: 1 if card.ethereal else 0, 10: 1 if card.retain else 0, 11: 1 if card.exhaust else 0,
            16: damage, 17: block,
        },
    )


def _play_feats(card: Card, enemy: Enemy | None, state: Combat, loss: float, alive_n: int) -> dict[int, float]:
    block = card.block if card.block_set else _scaled(card.block, state, None, "block")
    damage = card.damage if card.damage_set else _scaled(card.damage, state, enemy, "damage")
    kills = False
    feats: dict[int, float] = {}
    if enemy is not None and damage > 0:
        total = damage * max(card.hits, 1)
        kills = total >= enemy.hp + enemy.block
        feats.update({4: damage, 5: card.hits, 6: total, 7: 1 if kills else 0})
    drop = 0.0 if kills and alive_n == 1 else max(0.0, loss - block)
    feats.update({8: block, 10: drop, 11: state.hp - drop})
    return feats


class FakeCombatPolicy:
    """没有权重。出牌的分数是帧里这张牌的词表编号乘 100，再减去目标生命（组批后的压缩值）。

    编号大的牌优先。同一张牌打几个敌人时，打帧里生命更低的那个。结束回合的分数是 -1，只有没有可出的牌时才会选到。
    不读 tok_priv。
    """

    name = "fake-combat"
    hand_local = True

    def forward_infer(self, batch: Batch):
        if batch.core_idx.shape[0] != 1:
            raise ValueError("假模型这一步只接受一帧")
        score = np.full(batch.width, -np.inf, np.float32)
        for row, (kind, a, b, _vid, _pad) in enumerate(batch.cand_ints):
            slot = int(batch.cand_slot[row])
            if int(kind) == int(ActionKind.END_TURN):
                score[slot] = -1.0
            elif int(kind) == int(ActionKind.PLAY_CARD) and int(a) >= 0:
                hp = float(batch.tok_feats[int(b), 0]) if int(b) >= 0 else 0.0
                score[slot] = float(batch.tok_ints[int(a), 1]) * 100.0 - hp
        return score.reshape(1, batch.width), np.zeros(1, np.float32)


def choose_combat(obs: Obs, cands: list[Cand], model, vocab: list[str], device: str = "cpu") -> CombatPick:
    """确认帧是公开的，在结束回合和出牌候选里取分数最高的一个。"""
    assert_public(obs)
    if obs.decision != DecisionKind.COMBAT:
        raise ValueError("这一帧不是战斗")
    if obs.num_actions != len(cands) or obs.num_actions < 1:
        raise ValueError("战斗帧的候选和动作对不上")
    batch = collate_ragged(Ragged.from_obs([obs], np.array([MODE_RUN], np.int64)))
    logits, _value = _forward(model, batch, device)
    n = obs.num_actions
    scores = [float(x) for x in np.asarray(logits[0, :n], np.float64)]
    index = int(np.argmax(scores))
    cand = cands[index]
    return CombatPick(index, cand.kind, cand.label, cand.hand_index, cand.enemy_index,
                      [c.label for c in cands], scores)


class CombatSession:
    """一场战斗的账面。ask 问模型，ok 只搬牌和能量，补丁只改调用方写进来的那几项。"""

    def __init__(self, vocab: list[str]):
        self.vocab = vocab
        self.state: Combat | None = None
        self._last: CombatPick | None = None

    def start(self, character: str, hp: int, max_hp: int | None = None, energy: int = 3, max_energy: int | None = None) -> str:
        character = normalize_character(character)
        _lookup(self.vocab, "CHARACTER." + character)
        self.state = Combat(
            character=character, hp=hp, max_hp=hp if max_hp is None else max_hp,
            energy=energy, max_energy=energy if max_energy is None else max_energy,
            orb_slots=3 if character == "DEFECT" else 0,
        )
        self._last = None
        return f"战斗开始：{character}  {self.state.hp}/{self.state.max_hp}  能量 {self.state.energy}/{self.state.max_energy}"

    def add_enemy(self, name: str, hp: int, max_hp: int | None, intent: Intent) -> str:
        state = self._need()
        key = "MONSTER." + ALIASES.get(name, name).removeprefix("MONSTER.")
        _lookup(self.vocab, key)
        enemy = Enemy(key.removeprefix("MONSTER."), hp, hp if max_hp is None else max_hp, intent=intent, intent_set=True)
        state.enemies.append(enemy)
        self._last = None
        return f"敌人 {len(state.enemies) - 1}  {enemy.name}  {enemy.hp}/{enemy.max_hp}  意图 {intent.text()}"

    def set_pile(self, pile: str, cards: list[Card]) -> str:
        state = self._need()
        if pile == "hand":
            self._last = None
        setattr(state, pile, list(cards))
        names = {"hand": "手牌", "draw": "抽牌堆", "discard": "弃牌堆", "exhaust": "消耗堆"}
        shown = " ".join(c.label(i) for i, c in enumerate(cards)) if cards else "（空）"
        return f"{names[pile]}：{shown}"

    def add_relic(self, name: str) -> str:
        state = self._need()
        key = relic_key(name)
        _lookup(self.vocab, key)
        state.relics.append(key.removeprefix("RELIC."))
        return f"遗物：{', '.join(state.relics)}"

    def set_power(self, name: str, amount: int, enemy: int | None = None) -> str:
        state = self._need()
        stack = parse_power(name, amount, self.vocab)
        piles = state.powers if enemy is None else self._enemy(enemy).powers
        piles[:] = [p for p in piles if p.name != stack.name]
        who = "你" if enemy is None else f"敌人 {enemy}"
        if amount != 0:
            piles.append(stack)
        text = "无" if not piles else " ".join(f"{p.name} {p.amount}" for p in piles)
        return f"{who}的能力：{text}"

    def patch_player(self, hp: int | None = None, block: int | None = None, energy: int | None = None) -> str:
        state = self._need()
        if hp is not None:
            state.hp = hp
        if block is not None:
            state.block = block
        if energy is not None:
            state.energy = energy
        return self.summary()

    def patch_enemy(self, index: int, hp: int | None = None, block: int | None = None, intent: Intent | None = None) -> str:
        enemy = self._enemy(index)
        if hp is not None:
            enemy.hp = hp
        if block is not None:
            enemy.block = block
        if intent is not None:
            enemy.intent = intent
            enemy.intent_set = True
        return self.summary()

    def drew(self, specs: list[str]) -> str:
        """这些牌出现在手里。抽牌堆里有同名同升级的，拿走那一张；没有就当作生成的牌。"""
        state = self._need()
        self._last = None
        taken = []
        for spec in specs:
            want = parse_card(spec, self.vocab)
            found = next((i for i, c in enumerate(state.draw) if c.name == want.name and c.upgrade == want.upgrade), None)
            card = state.draw.pop(found) if found is not None else want
            state.hand.append(card)
            taken.append(card.label(len(state.hand) - 1))
        return "进手：" + " ".join(taken) + "\n" + self.summary()

    def ask(self, model=None, device: str = "cpu") -> str:
        state = self._need()
        if not state.enemies:
            raise ValueError("还没有敌人")
        missing = [i for i, e in enumerate(state.enemies) if e.alive and not e.intent_set]
        if missing:
            raise ValueError("这些敌人的意图还没填：" + ", ".join(str(i) for i in missing))
        if not any(e.alive for e in state.enemies):
            raise ValueError("敌人已经倒了，这场战斗没有下一步")
        model = FakeCombatPolicy() if model is None else model
        obs, cands = build_obs(state, self.vocab)
        pick = choose_combat(obs, cands, model, self.vocab, device)
        self._last = pick
        lines = [self.summary()]
        if isinstance(model, FakeCombatPolicy):
            lines.append("模型：假模型（无权重）。分数来自帧里的牌编号，同一张牌打生命更低的目标。")
        else:
            lines.append("模型：权重")
        lines.append("候选：")
        for i, (label, score) in enumerate(zip(pick.options, pick.scores)):
            mark = "  ← 选择" if i == pick.index else ""
            lines.append(f"  {i}  {label}    分数 {score:g}{mark}")
        lines.append(f"模型选择：{pick.label}")
        lines.append("ok 接受这一步。血量、格挡、新抽到的牌和屏幕不一致时，用 set 或 drew 改。")
        return "\n".join(lines)

    def accept(self) -> str:
        state = self._need()
        pick = self._last
        if pick is None:
            raise ValueError("还没有问过模型")
        self._last = None
        if pick.kind == "end":
            return self._end_turn()
        if pick.kind == "potion":
            if pick.potion_index is None or pick.potion_index >= len(state.potions):
                raise ValueError("这瓶药水已经不在栏里")
            pot = state.potions.pop(pick.potion_index)
            return f"已用 {pot.name}。效果没有结算，血量、格挡和充能球请按屏幕补。\n" + self.summary()
        if pick.hand_index is None or pick.hand_index >= len(state.hand):
            raise ValueError("这一步要打的牌已经不在手里")
        card = state.hand.pop(pick.hand_index)
        state.energy = max(0, state.energy - card.cost)
        state.energy_spent += card.cost
        state.cards_played += 1
        where = "消耗堆" if card.exhaust else "弃牌堆"
        (state.exhaust if card.exhaust else state.discard).append(card)
        return f"已打出 {card.label()}：能量剩 {state.energy}，这张牌进入{where}。血量没有改。\n" + self.summary()

    def summary(self) -> str:
        state = self._need()
        lines = [
            f"你  {state.hp}/{state.max_hp}  格挡 {state.block}  能量 {state.energy}/{state.max_energy}  第 {state.turn} 回合"
            + ("" if not state.powers else "  能力 " + " ".join(f"{p.name}{p.amount}" for p in state.powers))
        ]
        if state.relics:
            lines.append("遗物  " + ", ".join(state.relics))
        if state.orbs:
            lines.append("充能球  " + " ".join(f"{o.name} 被动{o.passive:g} 激发{o.evoke:g}" for o in state.orbs))
        if state.potions:
            lines.append("药水  " + " ".join(p.name for p in state.potions))
        if state.incoming is not None:
            lines.append(f"结束回合掉血（手填）  {state.incoming}")
        for i, e in enumerate(state.enemies):
            powers = "" if not e.powers else "  能力 " + " ".join(f"{p.name}{p.amount}" for p in e.powers)
            lines.append(f"敌人 {i}  {e.name}  {e.hp}/{e.max_hp}  格挡 {e.block}  意图 {e.intent.text() if e.intent_set else '未填'}{powers}")
        lines.append("手牌  " + (" ".join(c.label(i) for i, c in enumerate(state.hand)) if state.hand else "（空）"))
        lines.append(f"抽牌 {len(state.draw)}  弃牌 {len(state.discard)}  消耗 {len(state.exhaust)}")
        return "\n".join(lines)

    def command(self, line: str, model=None, device: str = "cpu") -> str:
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            return ""
        cmd, args = parts[0], parts[1:]
        if cmd == "start":
            return self._cmd_start(args)
        if cmd == "enemy":
            return self._cmd_enemy(args)
        if cmd in ("hand", "draw", "discard", "exhaust"):
            return self.set_pile(cmd, [parse_card(s, self.vocab) for s in args])
        if cmd == "relic":
            if len(args) != 1:
                raise ValueError("用法：relic 遗物")
            return self.add_relic(args[0])
        if cmd == "power":
            if len(args) != 2:
                raise ValueError("用法：power 能力 层数")
            return self.set_power(args[0], int(args[1]))
        if cmd == "orb":
            return self._cmd_orb(args)
        if cmd == "potion":
            return self._cmd_potion(args)
        if cmd == "open":
            return self.open_hand(args)
        if cmd == "set":
            return self._cmd_set(args)
        if cmd == "drew":
            if not args:
                raise ValueError("用法：drew 牌 牌 …")
            return self.drew(args)
        if cmd == "ask":
            return self.ask(model, device)
        if cmd == "ok":
            return self.accept()
        if cmd == "look":
            return self.summary()
        if cmd == "help":
            return HELP
        raise ValueError(f"没有这条命令：{cmd}")

    def _cmd_start(self, args: list[str]) -> str:
        if len(args) < 2:
            raise ValueError("用法：start 角色 生命 [最大生命] [能量] [能量上限]")
        nums = [int(x) for x in args[1:]]
        hp, max_hp, energy, max_energy = nums[0], None, 3, None
        if len(nums) >= 2:
            max_hp = nums[1]
        if len(nums) >= 3:
            energy = nums[2]
        if len(nums) >= 4:
            max_energy = nums[3]
        return self.start(args[0], hp, max_hp, energy, max_energy)

    def _cmd_enemy(self, args: list[str]) -> str:
        if len(args) < 3:
            raise ValueError("用法：enemy 名字 生命 [最大生命] 意图")
        name, hp = args[0], int(args[1])
        rest = args[2:]
        max_hp = None
        if rest and rest[0].lstrip("-").isdigit():
            max_hp = int(rest[0])
            rest = rest[1:]
        return self.add_enemy(name, hp, max_hp, parse_intent(" ".join(rest)))

    def _cmd_set(self, args: list[str]) -> str:
        if not args:
            raise ValueError("用法：set hp|block|energy 数值，或 set enemy 序号 hp|block|intent|power …")
        if args[0] == "hp" and len(args) == 2:
            return self.patch_player(hp=int(args[1]))
        if args[0] == "block" and len(args) == 2:
            return self.patch_player(block=int(args[1]))
        if args[0] == "energy" and len(args) == 2:
            return self.patch_player(energy=int(args[1]))
        if args[0] == "power" and len(args) == 3:
            return self.set_power(args[1], int(args[2]))
        if args[0] == "enemy" and len(args) >= 4:
            index = int(args[1])
            field_name = args[2]
            if field_name == "hp" and len(args) == 4:
                return self.patch_enemy(index, hp=int(args[3]))
            if field_name == "block" and len(args) == 4:
                return self.patch_enemy(index, block=int(args[3]))
            if field_name == "intent":
                return self.patch_enemy(index, intent=parse_intent(" ".join(args[3:])))
            if field_name == "power" and len(args) == 5:
                return self.set_power(args[3], int(args[4]), enemy=index)
        if args[0] == "incoming" and len(args) == 2:
            state = self._need()
            self._last = None
            if args[1] == "auto":
                state.incoming = None
                return "结束回合掉血改回按意图减格挡和冰霜"
            state.incoming = int(args[1])
            return f"结束回合掉血记为 {state.incoming}（不再用意图重算）"
        if args[0] == "draw" and len(args) == 2:
            state = self._need()
            state.draw_next = int(args[1])
            return f"下回合抽牌张数记为 {state.draw_next}"
        raise ValueError("用法：set hp 70、set block 5、set energy 2、set incoming 11、set enemy 0 hp 36、set enemy 0 intent 攻击 7x2")

    def _end_turn(self) -> str:
        state = self._need()
        kept: list[Card] = []
        for card in state.hand:
            if card.ethereal:
                state.exhaust.append(card)
            elif card.retain:
                kept.append(card)
            else:
                state.discard.append(card)
        state.hand = kept
        state.energy = state.max_energy
        state.block = 0
        state.turn += 1
        state.cards_played = 0
        state.energy_spent = 0
        state.incoming = None
        for enemy in state.enemies:
            enemy.block = 0
            enemy.intent_set = False
        return "回合结束：没保留的手牌进了弃牌堆，虚无的牌进了消耗堆，能量已补满，双方格挡已清零，旧意图作废。\n请用 set enemy N intent 填下一招，用 drew 补新抽到的牌，血量和屏幕不一致就 set。\n" + self.summary()

    def _need(self) -> Combat:
        if self.state is None:
            raise ValueError("还没有 start")
        return self.state

    def open_hand(self, specs: list[str]) -> str:
        """开场手牌：从抽牌堆里按顺序拿走这些牌。抽牌堆里没有的不凭空生成。"""
        state = self._need()
        self._last = None
        hand: list[Card] = []
        for spec in specs:
            want = parse_card(spec, self.vocab)
            found = next((i for i, c in enumerate(state.draw) if c.name == want.name and c.upgrade == want.upgrade), None)
            if found is None:
                raise ValueError(f"抽牌堆里没有 {want.name}")
            hand.append(state.draw.pop(found))
        state.hand = hand
        return "开场手牌：" + " ".join(c.label(i) for i, c in enumerate(hand)) + "\n" + self.summary()

    def _cmd_orb(self, args: list[str]) -> str:
        state = self._need()
        self._last = None
        if not args or args[0] == "clear":
            state.orbs.clear()
            return "充能球已清空"
        if len(args) != 3:
            raise ValueError("用法：orb 闪电 被动 激发，或 orb clear")
        name = {"闪电": "LIGHTNING_ORB", "冰霜": "FROST_ORB", "黑暗": "DARK_ORB", "等离子": "PLASMA_ORB", "玻璃": "GLASS_ORB"}.get(args[0], args[0])
        name = name.removeprefix("ORB.")
        _lookup(self.vocab, "ORB." + name)
        state.orbs.append(Orb(name, float(args[1]), float(args[2])))
        return f"充能球 {len(state.orbs) - 1}  {name}  被动 {args[1]}  激发 {args[2]}"

    def _cmd_potion(self, args: list[str]) -> str:
        state = self._need()
        self._last = None
        if not args or args[0] == "clear":
            state.potions.clear()
            return "药水栏已清空"
        name = args[0].removeprefix("POTION.")
        target = False
        block = 0
        for tag in args[1:]:
            if tag == "/t":
                target = True
            elif tag.startswith("/b") and tag[2:].isdigit():
                block = int(tag[2:])
            else:
                raise ValueError("药水标记只有 /t 和 /b5")
        _lookup(self.vocab, "POTION." + name)
        state.potions.append(Potion(name, target, block))
        return f"药水 {len(state.potions) - 1}  {name}" + ("  要目标" if target else "")

    def _enemy(self, index: int) -> Enemy:
        state = self._need()
        if index < 0 or index >= len(state.enemies):
            raise ValueError(f"没有敌人 {index}")
        return state.enemies[index]


HELP = """命令：
  start 角色 生命 [最大生命] [能量] [能量上限]
  enemy 名字 生命 [最大生命] 意图
  hand|draw|discard|exhaust 牌…          整叠换成这些牌；不写牌就是清空
  relic 遗物          power 能力 层数
  orb 闪电 被动 激发    orb clear
  potion 药水 [/t] [/b5]    potion clear
  open 牌…            从抽牌堆拿走这些牌，作为开场手牌
  ask                 问模型这一下打什么
  ok                  接受。只扣费用、搬牌或拿走药水，不改血量
  set hp|block|energy 数值
  set incoming 11     结束回合掉的血以这个数为准；set incoming auto 改回按意图算
  set draw 5          下回合抽几张
  set enemy 序号 hp|block 数值
  set enemy 序号 intent 攻击 7x2
  set enemy 序号 power 能力 层数
  drew 牌…            这些牌进了手。抽牌堆里有就从那里拿走
  look
牌可以写 打击、防御、电击、双重释放，或 STRIKE_DEFECT。标记：@费用 /t 要目标 /x 消耗 /e 虚无 /r 保留 /u1 /d6 /b5。
没写 /d、/b 时，伤害和格挡按力量、敏捷、虚弱、易伤、脆弱从牌面原值算。写了就用你写的数。
意图：攻击 11、攻击 7x2、增益、减益、防御。不写 incoming 时，结束回合掉血 = 意图总伤害 − 格挡 − 冰霜被动。"""


def self_check(vocab: list[str]) -> None:
    """不靠游戏进程：假模型读的是帧，账面只搬牌，抽牌顺序不进帧，结束回合后必须重新填意图。"""
    session = CombatSession(vocab)
    session.start("故障机器人", 75)
    session.add_enemy("NIBBIT", 42, None, parse_intent("攻击 11"))
    session.set_pile("hand", [parse_card(s, vocab) for s in ("打击", "打击", "防御", "电击", "双重释放")])
    session.set_pile("draw", [parse_card(s, vocab) for s in ("防御", "打击", "电击")])
    first = _ask(session)
    if first.kind != "play" or first.hand_index != 3 or session.state.hand[3].name != "ZAP":
        raise AssertionError(f"假模型应先打词表编号最大的电击，得到 {first.label}")
    enemy_hp = session.state.enemies[0].hp
    session.accept()
    if session.state.enemies[0].hp != enemy_hp or session.state.energy != 2:
        raise AssertionError("接受出牌只扣能量，不改敌人血量")
    if [c.name for c in session.state.hand] != ["STRIKE_DEFECT", "STRIKE_DEFECT", "DEFEND_DEFECT", "DUALCAST"]:
        raise AssertionError(f"电击应离手，得到 {[c.name for c in session.state.hand]}")
    if [c.name for c in session.state.discard] != ["ZAP"]:
        raise AssertionError("电击应进入弃牌堆")

    second = _ask(session)
    if second.hand_index != 0 or session.state.hand[0].name != "STRIKE_DEFECT":
        raise AssertionError(f"电击离手后应打第一张打击，得到 {second.label}")

    low = CombatSession(vocab)
    low.start("DEFECT", 75)
    low.add_enemy("NIBBIT", 40, None, parse_intent("攻击 11"))
    low.add_enemy("NIBBIT", 20, None, parse_intent("增益"))
    low.set_pile("hand", [parse_card("打击", vocab)])
    aimed = _ask(low)
    if aimed.enemy_index != 1:
        raise AssertionError(f"同一张牌应打帧里生命更低的敌人，得到 {aimed.label}")
    wiped, cands = build_obs(low.state, vocab)
    for i in range(wiped.tok_ints.shape[0]):
        if int(wiped.tok_ints[i, 0]) == int(TokenKind.CREATURE) and int(wiped.tok_ints[i, 2]) == int(Zone.ENEMY):
            wiped.tok_feats[i, 0] = 40
    tied = choose_combat(wiped, cands, FakeCombatPolicy(), vocab)
    if tied.enemy_index != 0:
        raise AssertionError("两个目标在帧里的生命一样时，应打候选里更靠前的那个")

    swapped, cands = build_obs(session.state, vocab)
    defend_at = next(i for i in range(swapped.tok_ints.shape[0])
                     if int(swapped.tok_ints[i, 0]) == int(TokenKind.CARD)
                     and int(swapped.tok_ints[i, 2]) == int(Zone.HAND)
                     and vocab[int(swapped.tok_ints[i, 1])].endswith("DEFEND_DEFECT"))
    for i in range(swapped.tok_ints.shape[0]):
        if int(swapped.tok_ints[i, 0]) == int(TokenKind.CARD) and int(swapped.tok_ints[i, 2]) == int(Zone.HAND):
            swapped.tok_ints[i, 1] = 1
    swapped.tok_ints[defend_at, 1] = 10_000
    followed = choose_combat(swapped, cands, FakeCombatPolicy(), vocab)
    if followed.hand_index != 2:
        raise AssertionError("把防御在帧里的词表编号改成最大之后，假模型应改打防御")

    session.state.energy = 0
    only = _ask(session)
    if only.kind != "end" or only.index != 0:
        raise AssertionError("没有付得起的牌时只应结束回合")
    session.state.hand.append(parse_card("防御/r", vocab))
    session.state.hand.append(parse_card("打击/e", vocab))
    session.accept()
    if session.state.turn != 2 or session.state.energy != 3 or session.state.block != 0:
        raise AssertionError("结束回合应进入下一回合、补满能量并清掉格挡")
    if [c.name for c in session.state.hand] != ["DEFEND_DEFECT"] or not session.state.hand[0].retain:
        raise AssertionError("保留的牌应留在手里")
    if not any(c.ethereal and c.name == "STRIKE_DEFECT" for c in session.state.exhaust):
        raise AssertionError("虚无的牌应进入消耗堆")
    try:
        session.ask()
    except ValueError:
        pass
    else:
        raise AssertionError("旧意图作废之后，补上新意图之前不能问")
    session.patch_enemy(0, intent=parse_intent("攻击 7x2"))
    session.drew(["打击"])
    if not any(c.name == "STRIKE_DEFECT" for c in session.state.hand):
        raise AssertionError("drew 应把牌放进手牌")
    if any(c.name == "STRIKE_DEFECT" for c in session.state.draw):
        raise AssertionError("drew 应从抽牌堆拿走那一张")
    _ask(session)

    forward = CombatSession(vocab)
    forward.start("故障机器人", 75)
    forward.add_enemy("NIBBIT", 42, None, parse_intent("攻击 11"))
    forward.set_pile("draw", [parse_card(s, vocab) for s in ("打击", "防御")])
    backward = CombatSession(vocab)
    backward.start("故障机器人", 75)
    backward.add_enemy("NIBBIT", 42, None, parse_intent("攻击 11"))
    backward.set_pile("draw", [parse_card(s, vocab) for s in ("防御", "打击")])
    a, _ = build_obs(forward.state, vocab)
    b, _ = build_obs(backward.state, vocab)
    if not np.array_equal(a.tok_ints, b.tok_ints) or not np.array_equal(a.tok_feats, b.tok_feats):
        raise AssertionError("抽牌堆的输入顺序不应改变帧")
    if np.any(a.tok_priv != 0):
        raise AssertionError("手填战斗帧的特权特征应为 0")

    dirty = replace(a)
    dirty.tok_priv = a.tok_priv.copy()
    dirty.tok_priv[0, 0] = 1
    try:
        choose_combat(dirty, [Cand("end", None, None, "结束回合")], FakeCombatPolicy(), vocab)
    except ValueError:
        pass
    else:
        raise AssertionError("带特权特征的战斗帧应被拒绝")

    script = CombatSession(vocab)
    text = "\n".join(script.command(line) for line in (
        "start 故障机器人 75",
        "enemy NIBBIT 40 42 攻击 7x2",
        "hand 打击 防御",
        "ask",
        "ok",
        "set enemy 0 hp 34",
    ))
    if "打出 STRIKE_DEFECT#0" not in text or "34/42" not in text:
        raise AssertionError(f"命令脚本没有走通出牌和补血，得到：\n{text}")

    shown = CombatSession(vocab)
    shown.start("故障机器人", 75)
    shown.add_enemy("NIBBIT", 42, None, parse_intent("攻击 11"))
    shown.set_power("力量", 3)
    shown.set_pile("hand", [parse_card("防御", vocab), parse_card("打击", vocab)])
    obs, cands = build_obs(shown.state, vocab)
    strike = next(i for i in range(obs.tok_ints.shape[0])
                  if int(obs.tok_ints[i, 0]) == int(TokenKind.CARD) and vocab[int(obs.tok_ints[i, 1])].endswith("STRIKE_DEFECT"))
    if obs.tok_feats[strike, 5] != 6 or obs.tok_feats[strike, 16] != 9:
        raise AssertionError("力量 3 时打击的牌面仍是 6，预览应是 9")
    play = next(k for k, c in enumerate(cands) if c.kind == "play" and c.hand_index == 1)
    if obs.cand_feats[play, 4] != 9 or obs.cand_feats[0, 10] != 11:
        raise AssertionError("候选上的伤害预览和结束回合掉血应分别是 9 和 11")
    defend = next(k for k, c in enumerate(cands) if c.kind == "play" and c.hand_index == 0)
    if obs.cand_feats[defend, 8] != 5 or obs.cand_feats[defend, 10] != 6:
        raise AssertionError("防御应记 5 点格挡，结束回合掉血减到 6")
    shown.set_pile("hand", [parse_card("打击/d6", vocab)])
    pinned, _ = build_obs(shown.state, vocab)
    pinned_strike = next(i for i in range(pinned.tok_ints.shape[0])
                         if int(pinned.tok_ints[i, 0]) == int(TokenKind.CARD))
    if pinned.tok_feats[pinned_strike, 16] != 6:
        raise AssertionError("写了 /d 的伤害应保持手填的数，不再加力量")
    shown.command("orb 闪电 3 8")
    shown.command("potion BLOCK_POTION /b12")
    shown.command("set incoming 4")
    rich, rich_cands = build_obs(shown.state, vocab)
    if not any(int(rich.tok_ints[i, 0]) == int(TokenKind.ORB) for i in range(rich.tok_ints.shape[0])):
        raise AssertionError("充能球应写进帧")
    if not any(c.kind == "potion" for c in rich_cands):
        raise AssertionError("药水应成为一个候选")
    me = next(i for i in range(rich.tok_ints.shape[0])
              if int(rich.tok_ints[i, 0]) == int(TokenKind.CREATURE) and int(rich.tok_ints[i, 2]) == int(Zone.ALLY))
    if rich.tok_feats[me, 17] != 4:
        raise AssertionError("set incoming 之后，结束回合掉血应改成手填的数")
    opened = CombatSession(vocab)
    opened.start("故障机器人", 75)
    opened.add_enemy("NIBBIT", 10, None, parse_intent("攻击 1"))
    opened.set_pile("draw", [parse_card("打击", vocab), parse_card("防御", vocab)])
    opened.open_hand(["防御"])
    if [c.name for c in opened.state.hand] != ["DEFEND_DEFECT"] or [c.name for c in opened.state.draw] != ["STRIKE_DEFECT"]:
        raise AssertionError("open 应从抽牌堆拿走开场手牌")


def _ask(session: CombatSession) -> CombatPick:
    session.ask()
    pick = session._last
    if pick is None:
        raise AssertionError("ask 没有留下选择")
    return pick
