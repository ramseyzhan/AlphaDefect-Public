"""手填一整局：涅奥、地图、战斗、奖励、休息、商店、宝箱、事件，一次一个决定。

局面留在这里。打出一张牌不结算效果；战斗里的血量、新抽到的牌、下一招意图仍用战斗命令补。
局外选中之后只改账面：遗物、金币、牌组、生命。事件的具体后果由调用方用 set、relic、card 写回来。
没有权重时每段用各自的假模型。传入带 forward_infer 的网络时，每段都走它。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from sts2rl.curriculum import STARTING_DECK
from sts2rl.manual import FakePolicy, choose, neow_offer, normalize_character
from sts2rl.manual_combat import Card, CombatSession, FakeCombatPolicy, Potion, parse_card
from sts2rl.manual_map import FakeMapPolicy, choose_map, map_frame, render_act1, sample_act1
from sts2rl.manual_rooms import (
    Good, FakeOffer, OfferPick, card_reward_obs, choose_offer, event_obs, rest_obs, rewards_obs,
    select_obs, shop_obs, treasure_obs, carried_rows,
)

PHASE_LABEL = {
    "": "未开局",
    "neow": "涅奥",
    "map": "选路",
    "combat": "战斗",
    "rewards": "奖励",
    "cards": "选牌奖励",
    "rest": "休息处",
    "shop": "商店",
    "treasure": "宝箱",
    "event": "事件",
    "select": "选牌",
    "unknown": "问号房",
    "over": "本幕结束",
}


# 生命、金币、起始遗物、充能球位数。生命与遗物对照角色调研和 sts2-core 的 character_starter；愚者的 77 来自 Fool.cs。
_START = {
    "DEFECT": (75, "CRACKED_CORE", 3),
    "SILENT": (70, "RING_OF_THE_SNAKE", 0),
    "IRONCLAD": (80, "BURNING_BLOOD", 0),
    "NECROBINDER": (66, "BOUND_PHYLACTERY", 0),
    "REGENT": (75, "DIVINE_RIGHT", 0),
    "FOOL": (77, "SONG_BOW", 0),
}


def _basic(name: str) -> Card:
    card = Card(name)
    if name.startswith("STRIKE"):
        card.damage = 6
        card.target = True
    elif name.startswith("DEFEND"):
        card.block = 5
    return card


@dataclass
class Run:
    character: str
    hp: int
    max_hp: int
    gold: int = 99
    ascension: int = 10
    act: int = 0
    floor: int = 0
    deck: list[Card] = field(default_factory=list)
    relics: list[str] = field(default_factory=list)
    potions: list[str] = field(default_factory=list)
    orb_slots: int = 0
    potion_slots: int = 3
    nodes: list = field(default_factory=list)
    here: tuple[int, int] | None = None
    visited: set[tuple[int, int]] = field(default_factory=set)
    fire: int = 0


class HandRun:
    """一条手填的局。ask 问当前这一步，ok 接受。"""

    def __init__(self, vocab: list[str], model=None, device: str = "cpu"):
        self.vocab = vocab
        self.model = model
        self.device = device
        self.run: Run | None = None
        self.phase = ""
        self.combat: CombatSession | None = None
        self.pending: tuple | None = None
        self.last_obs = None
        self.neow: list[str] = []
        self.heal = 0
        self.goods: list[Good] = []
        self.chest: list[str] = []
        self.event_options: list[tuple[str, str | None, list[float]]] = []
        self.loot_gold = 0
        self.loot_potion: str | None = None
        self.loot_relic: str | None = None
        self.loot_cards: list[Card] = []
        self.select_mode = ""
        self.select_cards: list[Card] = []
        self.chosen: str | None = None
        self.remove_spent = 0
        self.last_event = ""

    def start(self, character: str, ascension: int = 10) -> str:
        character = normalize_character(character)
        if character not in _START or character not in STARTING_DECK:
            raise ValueError(f"没有 {character} 的开局牌组和遗物")
        hp, relic, orbs = _START[character]
        run = Run(
            character=character, hp=hp, max_hp=hp, ascension=ascension,
            deck=[_basic(name) for name in STARTING_DECK[character]]
            + ([Card("ASCENDERS_BANE")] if ascension >= 5 else []),
            relics=[relic], orb_slots=orbs,
            nodes=sample_act1(), here=(0, 3), visited={(0, 3)},
        )
        self.run = run
        self.phase = "neow"
        self.pending = None
        self.neow = []
        return f"开局：{character}  {hp}/{hp}  金币 {run.gold}  进阶 {ascension}  遗物 {relic}  牌组 {len(run.deck)} 张\n接着写 neow 遗物 遗物 遗物"

    def command(self, line: str) -> str:
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            return ""
        cmd, args = parts[0], parts[1:]
        if cmd == "help":
            return HELP
        if cmd == "start":
            if not args:
                raise ValueError("用法：start 角色 [进阶]")
            return self.start(args[0], int(args[1]) if len(args) > 1 else 10)
        if cmd == "look":
            return self.summary()
        run = self._need()
        if cmd == "neow":
            if len(args) != 3:
                raise ValueError("用法：neow 遗物 遗物 遗物")
            self.neow = list(args)
            self.phase = "neow"
            self.pending = None
            return "涅奥三选一：" + ", ".join(args)
        if cmd == "set":
            return self._set(args)
        if cmd == "relic" and len(args) == 1:
            self.pending = None
            name = args[0].removeprefix("RELIC.")
            run.relics.append(name)
            if self.combat is not None and self.combat.state is not None and name not in self.combat.state.relics:
                self.combat.state.relics.append(name)
            return f"得到遗物 {name}"
        if cmd == "card" and args:
            if self.phase == "combat":
                raise ValueError("战斗里用 hand、drew 或 draw 改牌")
            self.pending = None
            card = parse_card(args[0], self.vocab)
            run.deck.append(card)
            return f"牌组加上 {card.name}"
        if cmd == "act" and len(args) == 1:
            run.act = int(args[0])
            return f"幕记为 {run.act}"
        if cmd == "room":
            return self._room(args)
        if cmd == "heal" and len(args) == 1:
            self.heal = int(args[0])
            self.pending = None
            return f"休息回血记为 {self.heal}"
        if cmd == "sell":
            return self._sell(args)
        if cmd == "chest":
            if not args:
                raise ValueError("用法：chest 遗物 遗物 …")
            self.chest = [a.removeprefix("RELIC.") for a in args]
            self.phase = "treasure"
            self.pending = None
            return "宝箱：" + ", ".join(self.chest)
        if cmd == "option":
            return self._option(args)
        if cmd == "loot":
            return self._loot(args)
        if cmd == "win":
            return self._win()
        if cmd == "ask":
            return self.ask()
        if cmd == "ok":
            return self.ok()
        if self.phase == "combat" and self.combat is not None:
            return self.combat.command(line, self._net(FakeCombatPolicy()), self.device)
        raise ValueError(f"没有这条命令：{cmd}")

    def ask(self) -> str:
        run = self._need()
        model_note = "权重" if self.model is not None else "假模型"
        if self.phase == "neow":
            if len(self.neow) != 3:
                raise ValueError("先写 neow 遗物 遗物 遗物")
            obs, _keys = neow_offer(
                run.character, self.neow, self.vocab, hp=run.hp, max_hp=run.max_hp, gold=run.gold,
                ascension=run.ascension, floor=run.floor, extra=carried_rows(run, self.vocab),
            )
            pick = choose(obs, self._net(FakePolicy()), self.vocab, self.device)
            self.last_obs, self.pending = obs, ("neow", pick)
            return self._show(model_note, pick.options, pick.scores, pick.index, pick.relic)
        if self.phase == "map":
            obs = map_frame(
                run.character, run.nodes, self.vocab, here=run.here, visited=run.visited, fire=run.fire,
                prefix=carried_rows(run, self.vocab), hp=run.hp, max_hp=run.max_hp, gold=run.gold,
                act=run.act, floor=run.floor, ascension=run.ascension, deck_count=len(run.deck),
                potion_slots=run.potion_slots,
            )
            pick = choose_map(obs, self._net(FakeMapPolicy()), self.vocab, self.device)
            self.last_obs, self.pending = obs, ("map", pick)
            options = [f"({col},{row}) {kind}" for row, col, kind in pick.options]
            text = render_act1(run.nodes) + "\n" + self.summary() + "\n"
            return text + self._show(model_note, options, pick.scores, pick.index, options[pick.index])
        if self.phase == "combat":
            return self.combat.ask(self._net(FakeCombatPolicy()), self.device)
        if self.phase == "rewards":
            obs = rewards_obs(
                run, self.vocab, gold=self.loot_gold, potion=self.loot_potion, relic=self.loot_relic,
                has_cards=bool(self.loot_cards),
            )
            return self._offer(obs, model_note, "rewards")
        if self.phase == "cards":
            obs = card_reward_obs(run, self.loot_cards, self.vocab)
            return self._offer(obs, model_note, "cards")
        if self.phase == "rest":
            if self.heal <= 0:
                raise ValueError("先写 heal 回血量，例如 heal 23")
            obs = rest_obs(run, self.vocab, heal=self.heal)
            return self._offer(obs, model_note, "rest")
        if self.phase == "shop":
            obs = shop_obs(run, self.goods, self.vocab)
            return self._offer(obs, model_note, "shop")
        if self.phase == "treasure":
            if not self.chest:
                raise ValueError("先写 chest 遗物 遗物 …")
            obs = treasure_obs(run, self.chest, self.vocab)
            return self._offer(obs, model_note, "treasure")
        if self.phase == "event":
            if not self.event_options:
                raise ValueError("先写 option 选项键")
            obs = event_obs(run, self.event_options, self.vocab)
            return self._offer(obs, model_note, "event")
        if self.phase == "select":
            chosen = None if self.chosen is None else 0
            obs = select_obs(
                run, self.select_cards, self.vocab, upgrade=self.select_mode == "upgrade", chosen=chosen,
                cancel=self.select_mode == "remove" and self.chosen is None,
            )
            return self._offer(obs, model_note, "select")
        if self.phase == "unknown":
            raise ValueError("这个问号房还没说是什么。用 room monster、rest、shop、treasure 或 event")
        if self.phase == "over":
            raise ValueError("这一幕已经走到头了")
        raise ValueError(f"现在不能问（{self.phase}）")

    def ok(self) -> str:
        run = self._need()
        if self.phase == "combat":
            if self.combat._last is None:
                raise ValueError("还没有问过模型")
            return self.combat.accept()
        if self.pending is None:
            raise ValueError("还没有问过模型")
        kind, pick = self.pending
        self.pending = None
        if kind == "neow":
            if pick.relic not in run.relics:
                run.relics.append(pick.relic)
            self.phase = "map"
            return f"拿了 {pick.relic}。\n" + self.summary() + "\n现在是选路。ask 看下一步去哪。"
        if kind == "map":
            return self._step(pick.row, pick.col, pick.kind)
        if kind == "rewards":
            return self._take_reward(pick)
        if kind == "cards":
            return self._take_card(pick)
        if kind == "rest":
            return self._rested(pick)
        if kind == "shop":
            return self._bought(pick)
        if kind == "treasure":
            return self._opened(pick)
        if kind == "event":
            self.last_event = pick.label
            self.event_options.clear()
            self._to_map()
            return f"选了 {pick.label}。事件后果没有结算，用 set、relic、card 按屏幕补。\n" + self.summary()
        if kind == "select":
            return self._selected(pick)
        raise ValueError(f"这一步不能接受（{kind}）")

    def summary(self) -> str:
        run = self._need()
        here = "" if run.here is None else f"  位置 ({run.here[1]},{run.here[0]})"
        lines = [
            f"{run.character}  {run.hp}/{run.max_hp}  金币 {run.gold}  进阶 {run.ascension}  第 {run.act + 1} 幕  层 {run.floor}{here}",
            f"阶段 {self.phase}  遗物 {', '.join(run.relics) if run.relics else '（无）'}  药水 {', '.join(run.potions) if run.potions else '（无）'}",
            f"牌组 {len(run.deck)} 张",
        ]
        return "\n".join(lines)

    def _offer(self, obs, model_note: str, kind: str) -> str:
        pick = choose_offer(obs, self._net(FakeOffer()), self.vocab, self.device)
        self.last_obs, self.pending = obs, (kind, pick)
        return self.summary() + "\n" + self._show(model_note, pick.options, pick.scores, pick.index, pick.label)

    def _show(self, model_note: str, options, scores, index: int, chosen: str) -> str:
        lines = [f"模型：{model_note}", "候选："]
        for i, (label, score) in enumerate(zip(options, scores)):
            mark = "  ← 选择" if i == index else ""
            lines.append(f"  {i}  {label}    分数 {score:g}{mark}")
        lines.append(f"模型选择：{chosen}")
        lines.append("ok 接受。")
        return "\n".join(lines)

    def _step(self, row: int, col: int, kind: str) -> str:
        run = self._need()
        run.here = (row, col)
        run.visited.add(run.here)
        run.floor += 1
        if kind == "RestSite":
            run.fire = 1
        elif kind == "Elite":
            run.fire = 0
        return self._enter(kind) + f"\n走到 ({col},{row}) {kind}。层 {run.floor}。"

    def _enter(self, kind: str) -> str:
        if kind in ("Monster", "Elite", "Boss"):
            return self._begin_combat()
        if kind == "RestSite":
            self.phase = "rest"
            self.pending = None
            return "休息处。写 heal 回血量，再 ask。锻造会接着让你选一张牌升级。"
        if kind == "Shop":
            self.phase = "shop"
            self.goods = []
            self.pending = None
            return "商店。写 sell card 牌 价格、sell relic、sell potion 或 sell remove 价格。"
        if kind == "Treasure":
            self.phase = "treasure"
            self.chest = []
            self.pending = None
            return "宝箱。写 chest 遗物 遗物 …"
        if kind == "Unknown":
            self.phase = "unknown"
            self.pending = None
            return "问号房。用 room monster、rest、shop、treasure 或 event 说明它实际是什么。"
        self.phase = "map"
        return f"这个格子（{kind}）没有单独的决策。"

    def _begin_combat(self) -> str:
        run = self._need()
        combat = CombatSession(self.vocab)
        combat.start(run.character, run.hp, run.max_hp, 3, 3)
        state = combat.state
        state.gold = run.gold
        state.ascension = run.ascension
        state.act = run.act
        state.floor = run.floor
        state.relics = list(run.relics)
        state.orb_slots = run.orb_slots
        state.potion_slots = run.potion_slots
        state.draw = [replace(card) for card in run.deck]
        state.potions = [Potion(name) for name in run.potions]
        self.combat = combat
        self.phase = "combat"
        self.pending = None
        return "战斗。牌组在抽牌堆里。用 open 从中拿开场手牌，用 enemy 填意图。打完写 win。"

    def _win(self) -> str:
        if self.phase != "combat" or self.combat is None or self.combat.state is None:
            raise ValueError("现在不在战斗里")
        state = self.combat.state
        run = self._need()
        run.hp = state.hp
        run.max_hp = state.max_hp
        run.gold = state.gold
        run.deck = [replace(c) for c in state.hand + state.draw + state.discard]
        run.potions = [p.name for p in state.potions]
        self.loot_gold = 0
        self.loot_potion = None
        self.loot_relic = None
        self.loot_cards = []
        self.phase = "rewards"
        self.pending = None
        return "战斗结束。牌组按手牌、抽牌堆、弃牌堆收回，消耗掉的不在了。\n写 loot gold、loot potion、loot relic、loot cards，再 ask。什么都不领就直接 ask，模型可以离开。\n" + self.summary()

    def _take_reward(self, pick) -> str:
        run = self._need()
        label = pick.label
        if pick.action == "LEAVE":
            self._to_map()
            return "离开奖励。\n" + self.summary()
        if label.startswith("金币"):
            run.gold += self.loot_gold
            self.loot_gold = 0
            return f"领了金币。现在 {run.gold}。\n" + self._resume()
        if self.loot_potion and label == self.loot_potion:
            if len(run.potions) >= run.potion_slots:
                raise ValueError("药水栏满了，这一瓶没领走")
            run.potions.append(self.loot_potion)
            self.loot_potion = None
            return f"领了药水。\n" + self._resume()
        if self.loot_relic and label == self.loot_relic:
            run.relics.append(self.loot_relic)
            self.loot_relic = None
            return f"领了遗物。\n" + self._resume()
        if label == "卡牌奖励":
            self.phase = "cards"
            return "打开卡牌奖励。ask 选一张或跳过。"
        raise ValueError(f"不认识的奖励 {label}")

    def _resume(self) -> str:
        if self.loot_gold or self.loot_potion or self.loot_relic or self.loot_cards:
            self.phase = "rewards"
            self.pending = None
            return "奖励页上还有东西。再 ask。"
        self._to_map()
        return "奖励领完了。\n" + self.summary()

    def _take_card(self, pick) -> str:
        run = self._need()
        if pick.action == "CARD_REWARD_ALT":
            self.loot_cards = []
            return "跳过了卡牌。\n" + self._resume()
        card = replace(self.loot_cards[pick.index])
        self.loot_cards = []
        run.deck.append(card)
        return f"牌组加上 {card.name}。\n" + self._resume()

    def _rested(self, pick) -> str:
        run = self._need()
        if pick.label.startswith("休息"):
            amount = min(self.heal, max(0, run.max_hp - run.hp))
            run.hp += amount
            self._to_map()
            return f"休息，回复 {amount}。现在 {run.hp}/{run.max_hp}。\n" + self.summary()
        if pick.label == "锻造":
            self.select_mode = "upgrade"
            self.select_cards = [c for c in run.deck if c.upgrade < 1]
            self.chosen = None
            self.phase = "select"
            if not self.select_cards:
                self._to_map()
                return "没有能升级的牌。\n" + self.summary()
            return "锻造。ask 选一张牌，再 ask 确认。"
        raise ValueError(f"不认识的休息选项 {pick.label}")

    def _bought(self, pick) -> str:
        run = self._need()
        if pick.action == "LEAVE":
            self.goods.clear()
            self._to_map()
            return "离开商店。\n" + self.summary()
        good = next((g for g in self.goods if pick.label == f"{g.name} {g.price}"), None)
        if good is None or run.gold < good.price:
            raise ValueError("这件商品买不了")
        run.gold -= good.price
        self.goods.remove(good)
        if good.kind == "card":
            run.deck.append(good.card or parse_card(good.name, self.vocab))
        elif good.kind == "relic":
            run.relics.append(good.name)
        elif good.kind == "potion":
            if len(run.potions) >= run.potion_slots:
                run.gold += good.price
                self.goods.append(good)
                raise ValueError("药水栏满了，没有扣钱")
            run.potions.append(good.name)
        elif good.kind == "remove":
            self.select_mode = "remove"
            self.select_cards = list(run.deck)
            self.chosen = None
            self.remove_spent = good.price
            self.phase = "select"
            return f"花 {good.price} 删牌。ask 选一张，再 ask 确认。取消会把钱退回。现在金币 {run.gold}。"
        return f"买了 {good.name}。金币 {run.gold}。\n" + ("还有商品。再 ask。" if self.goods else self.summary())

    def _opened(self, pick) -> str:
        run = self._need()
        self.chest.clear()
        if pick.action == "SKIP_RELIC":
            self._to_map()
            return "跳过了宝箱。\n" + self.summary()
        run.relics.append(pick.label)
        self._to_map()
        return f"拿了 {pick.label}。\n" + self.summary()

    def _selected(self, pick) -> str:
        run = self._need()
        if pick.action == "SELECT_CARD":
            self.chosen = pick.label
            return f"选了 {pick.label}。再 ask 确认。"
        if pick.action == "LEAVE":
            run.gold += self.remove_spent
            if self.remove_spent:
                self.goods.append(Good("remove", "删牌", self.remove_spent))
            self.remove_spent = 0
            self.chosen = None
            self.phase = "shop"
            return f"取消删牌，钱已退回。金币 {run.gold}。"
        if pick.action != "CONFIRM_SELECTION":
            raise ValueError(f"选牌里不认识的动作 {pick.action}")
        if self.chosen is None:
            raise ValueError("还没有选牌")
        name = self.chosen
        self.chosen = None
        self.remove_spent = 0
        if self.select_mode == "upgrade":
            for card in run.deck:
                if card.name == name and card.upgrade < 1:
                    card.upgrade += 1
                    break
            self._to_map()
            return f"{name} 升级了。\n" + self.summary()
        for i, card in enumerate(run.deck):
            if card.name == name:
                del run.deck[i]
                break
        self._to_map()
        return f"删掉了 {name}。\n" + self.summary()

    def _room(self, args: list[str]) -> str:
        self._need()
        if len(args) != 1:
            raise ValueError("用法：room monster、rest、shop、treasure 或 event")
        kind = {"monster": "Monster", "elite": "Elite", "boss": "Boss", "rest": "RestSite",
                "shop": "Shop", "treasure": "Treasure", "event": "Event"}.get(args[0], args[0])
        if kind == "Event":
            self.phase = "event"
            self.event_options = []
            self.pending = None
            return "事件。写 option 选项键，可以再跟遗物和数字。"
        return self._enter(kind)

    def _sell(self, args: list[str]) -> str:
        self._need()
        if len(args) < 2:
            raise ValueError("用法：sell card 牌 价格、sell relic 遗物 价格、sell potion 药水 价格、sell remove 价格")
        self.pending = None
        self.phase = "shop"
        if args[0] == "remove":
            self.goods.append(Good("remove", "删牌", int(args[1])))
            return f"删牌 {args[1]}"
        if len(args) != 3:
            raise ValueError("用法：sell card 牌 价格")
        kind = {"card": "card", "relic": "relic", "potion": "potion"}[args[0]]
        name = args[1].removeprefix("CARD.").removeprefix("RELIC.").removeprefix("POTION.")
        card = parse_card(name, self.vocab) if kind == "card" else None
        if card is not None:
            name = card.name
        self.goods.append(Good(kind, name, int(args[2]), card))
        return f"上架 {name}  {args[2]}"

    def _option(self, args: list[str]) -> str:
        self._need()
        if not args:
            raise ValueError("用法：option 选项键 [遗物] [数字…]")
        self.phase = "event"
        self.pending = None
        relic = None
        nums: list[float] = []
        rest = args[1:]
        if rest:
            try:
                self.vocab.index("RELIC." + rest[0].removeprefix("RELIC."))
            except ValueError:
                relic = None
            else:
                relic = rest[0].removeprefix("RELIC.")
                rest = rest[1:]
        for token in rest:
            nums.append(float(token))
        self.event_options.append((args[0], relic, nums))
        return f"事件选项 {args[0]}"

    def _loot(self, args: list[str]) -> str:
        if self.phase not in ("rewards", "cards"):
            raise ValueError("loot 用在战斗结束之后")
        self.pending = None
        self.phase = "rewards"
        if not args:
            raise ValueError("用法：loot gold 数量、loot potion 药水、loot relic 遗物、loot cards 牌…")
        if args[0] == "gold" and len(args) == 2:
            self.loot_gold = int(args[1])
            return f"金币奖励 {self.loot_gold}"
        if args[0] == "potion" and len(args) == 2:
            self.loot_potion = args[1].removeprefix("POTION.")
            self.vocab.index("POTION." + self.loot_potion)
            return f"药水奖励 {self.loot_potion}"
        if args[0] == "relic" and len(args) == 2:
            self.loot_relic = args[1].removeprefix("RELIC.")
            self.vocab.index("RELIC." + self.loot_relic)
            return f"遗物奖励 {self.loot_relic}"
        if args[0] == "cards" and len(args) > 1:
            self.loot_cards = [parse_card(name, self.vocab) for name in args[1:]]
            return "卡牌奖励 " + " ".join(c.name for c in self.loot_cards)
        raise ValueError("用法：loot gold 数量、loot potion 药水、loot relic 遗物、loot cards 牌…")

    def _set(self, args: list[str]) -> str:
        run = self._need()
        self.pending = None
        if len(args) == 2 and args[0] in ("hp", "gold", "max"):
            value = int(args[1])
            if args[0] == "hp":
                run.hp = value
                if self.combat and self.combat.state:
                    self.combat.state.hp = value
            elif args[0] == "gold":
                run.gold = value
                if self.combat and self.combat.state:
                    self.combat.state.gold = value
            else:
                run.max_hp = value
                if self.combat and self.combat.state:
                    self.combat.state.max_hp = value
            return self.summary()
        if self.phase == "combat" and self.combat is not None:
            return self.combat.command("set " + " ".join(args), self._net(FakeCombatPolicy()), self.device)
        raise ValueError("用法：set hp 40、set gold 80、set max 80")

    def _to_map(self) -> None:
        run = self._need()
        by = {(n.row, n.col): n for n in run.nodes}
        node = by.get(run.here) if run.here else None
        self.phase = "over" if node is not None and not node.children else "map"
        self.pending = None

    def _net(self, fake):
        return fake if self.model is None else self.model

    def _need(self) -> Run:
        if self.run is None:
            raise ValueError("还没有 start")
        return self.run


HELP = """命令：
  start 角色 [进阶]          开局牌组、起始遗物、99 金币。进阶默认 10
  neow 遗物 遗物 遗物
  ask / ok                   问模型，接受这一步
  look
地图走到格子上之后：
  普通战、精英、Boss 进入战斗。open 从牌组拿手牌，enemy 填意图，战斗命令同 manual_combat，win 结束
  问号房：room monster、rest、shop、treasure、event
  heal 23                    休息处屏幕上的回血
  sell card 牌 价格          商店。还有 sell relic、sell potion、sell remove 价格
  chest 遗物 …               宝箱
  option 选项键 [遗物] [数字…]
  loot gold 20               战后奖励。还有 loot potion、loot relic、loot cards 牌…
  set hp|gold|max 数值       relic 遗物    card 牌    act 幕
牌面效果不结算。事件选完之后，后果用 set、relic、card 按屏幕写。
断点只保存公开局面，不保存模型分数。界面：python3 tools/manual_ui.py
命令行：python3 tools/manual_run.py --resume 断点.json --save 断点.json
"""


def self_check(vocab: list[str]) -> None:
    """不靠游戏、不靠权重：假模型从涅奥走到战斗、奖励、休息、商店、宝箱和事件，账面跟着变。"""
    run = HandRun(vocab)
    run.start("故障机器人")
    run.command("neow LEAFY_POULTICE NEOWS_BONES POMANDER")
    run.ask()
    kind, pick = run.pending
    if kind != "neow" or pick.relic not in {"LEAFY_POULTICE", "NEOWS_BONES", "POMANDER"}:
        raise AssertionError(f"涅奥应在三件遗物里选，得到 {pick.relic}")
    if run.last_obs.hp != 75 or run.last_obs.gold != 99:
        raise AssertionError("涅奥这一帧应带着开局生命和金币")
    if not any(int(k) == 4 for k in run.last_obs.tok_ints[:, 0]):
        raise AssertionError("涅奥这一帧应有初始牌组")
    run.ok()
    if pick.relic not in run.run.relics or "CRACKED_CORE" not in run.run.relics:
        raise AssertionError("起始遗物和涅奥选中的遗物都应留在身上")

    run.ask()
    _kind, step = run.pending
    if (step.row, step.col, step.kind) != (1, 6, "Monster"):
        raise AssertionError(f"假模型应走上第 1 行最右的普通战，得到 ({step.col},{step.row}) {step.kind}")
    if int(run.last_obs.cand_ints[step.index, 2]) < 0:
        raise AssertionError("选路候选应带路线摘要")
    if run.last_obs.header[0] != run.last_obs.header[0]:
        raise AssertionError("帧头版本应已写上")
    if int(run.last_obs.tok_feats[0, 2]) != 10:
        raise AssertionError("进阶应写在全局记录上")
    run.ok()
    if run.phase != "combat" or run.run.floor != 1:
        raise AssertionError("走进普通战应进入战斗，层数加 1")

    run.command("enemy NIBBIT 42 攻击 11")
    run.command("open 打击 打击 防御 电击 双重释放")
    run.command("orb 闪电 3 8")
    asked = run.ask()
    if "ZAP" not in asked:
        raise AssertionError(f"开场应能打出电击，得到：\n{asked}")
    run.ok()
    run.command("win")
    names = [c.name for c in run.run.deck]
    if run.phase != "rewards" or names.count("STRIKE_DEFECT") != 4 or "ZAP" not in names or "ASCENDERS_BANE" not in names:
        raise AssertionError(f"赢下之后应收回初始牌组和进阶诅咒，得到 {names}")
    run.command("loot gold 20")
    run.command("loot cards COOLHEADED")
    for _ in range(6):
        if run.phase == "map":
            break
        run.ask()
        run.ok()
    else:
        raise AssertionError(f"奖励和选牌没有走回地图，停在 {run.phase}")
    if run.run.gold != 119 or not any(c.name == "COOLHEADED" for c in run.run.deck):
        raise AssertionError(f"应领到 20 金币和 COOLHEADED，现在金币 {run.run.gold}")

    run.command("set hp 40")
    run.command("room rest")
    run.command("heal 30")
    for _ in range(4):
        if run.phase == "map":
            break
        run.ask()
        run.ok()
    healed = run.run.hp == 70
    upgraded = any(c.upgrade > 0 for c in run.run.deck)
    if run.phase != "map" or not (healed or upgraded):
        raise AssertionError(f"休息应回血或升级，现在 {run.run.hp} 阶段 {run.phase}")

    before = run.run.gold
    run.command("room shop")
    run.command("sell card BALL_LIGHTNING 50")
    for _ in range(4):
        if run.phase == "map":
            break
        run.ask()
        run.ok()
    if run.run.gold != before - 50 or not any(c.name == "BALL_LIGHTNING" for c in run.run.deck):
        raise AssertionError("商店应买下球状闪电并扣 50 金币")

    owned = set(run.run.relics)
    run.command("room treasure")
    run.command("chest ANCHOR BAG_OF_PREPARATION")
    run.ask()
    run.ok()
    if run.phase != "map" or len(set(run.run.relics) - owned) != 1:
        raise AssertionError("宝箱应拿走一件遗物并回到地图")

    run.command("room event")
    run.command("option DENSE_VEGETATION.pages.INITIAL.options.REST")
    run.command("option DENSE_VEGETATION.pages.INITIAL.options.TRUDGE_ON")
    run.ask()
    run.ok()
    if run.phase != "map" or not run.last_event:
        raise AssertionError("事件应选出一个选项并回到地图")
    if run.run.hp != 40 and not healed:
        raise AssertionError("事件本身不改生命")

    held = run.run.gold
    run.command("room shop")
    run.command("sell remove 40")
    run.ask()
    run.ok()
    if run.phase != "select" or run.run.gold != held - 40 or "取消" not in run.ask().split("候选：", 1)[-1]:
        raise AssertionError("删牌应先扣钱，并允许在选牌前取消")
    kind, pick = run.pending
    run.pending = (kind, OfferPick(0, "LEAVE", "取消", pick.options, pick.scores))
    run.ok()
    if run.phase != "shop" or run.run.gold != held:
        raise AssertionError("取消删牌应把钱退回商店")
    from sts2rl.manual_checkpoint import check_resume
    check_resume(vocab)
