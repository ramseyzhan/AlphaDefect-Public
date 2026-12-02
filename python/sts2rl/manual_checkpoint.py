"""把手填的公开局面写成 JSON，再装回另一份会话。

模型不在这份文件里。`forward_infer` 只吃当前这一帧，返回对数几率和价值，
两次决策之间没有要保存的隐状态。断点只记账面：生命、金币、牌组、遗物、药水、
地图、战斗牌堆、你填过的意图，以及商店、宝箱、事件这些还没选完的屏幕内容。
装回来之后上一次的选择是空的，下一次 ask 用当前载入的模型重新算。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from sts2rl.manual_combat import Card, Combat, CombatSession, Enemy, Intent, Orb, Potion, Stack
from sts2rl.manual_map import GLYPH, WIDTH, MapNode
from sts2rl.manual_rooms import Good
from sts2rl.manual_run import PHASE_LABEL, HandRun, Run

VERSION = 1

_TOP = (
    "version", "phase", "run", "combat", "neow", "heal", "goods", "chest", "event_options",
    "loot_gold", "loot_potion", "loot_relic", "loot_cards", "select_mode", "select_cards",
    "chosen", "remove_spent", "last_event",
)
_CARD = (
    "name", "cost", "upgrade", "target", "exhaust", "ethereal", "retain",
    "damage", "block", "hits", "damage_set", "block_set",
)
_SKIPPED = {"pending", "scores", "logits", "weights", "_last", "last_obs", "reply"}


def export_state(run: HandRun) -> dict:
    """公开局面。不含模型、不含上一次 ask 的选择。"""
    combat = None
    if run.combat is not None and run.combat.state is not None:
        combat = _combat_to(run.combat.state)
    return {
        "version": VERSION,
        "phase": run.phase,
        "run": None if run.run is None else _run_to(run.run),
        "combat": combat,
        "neow": list(run.neow),
        "heal": run.heal,
        "goods": [_good_to(g) for g in run.goods],
        "chest": list(run.chest),
        "event_options": [[key, relic, list(nums)] for key, relic, nums in run.event_options],
        "loot_gold": run.loot_gold,
        "loot_potion": run.loot_potion,
        "loot_relic": run.loot_relic,
        "loot_cards": [_card_to(c) for c in run.loot_cards],
        "select_mode": run.select_mode,
        "select_cards": [_card_to(c) for c in run.select_cards],
        "chosen": run.chosen,
        "remove_spent": run.remove_spent,
        "last_event": run.last_event,
    }


def dumps_state(run: HandRun) -> str:
    return json.dumps(export_state(run), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def import_state(run: HandRun, data: dict) -> None:
    """用断点盖掉这份会话的账面。模型、词表和设备保持原样。上一次的选择清掉。"""
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise ValueError("这份文件不是手填局面的断点")
    missing = [key for key in _TOP if key not in data]
    if missing:
        raise ValueError("断点缺少 " + "、".join(missing))
    phase = data["phase"]
    if not isinstance(phase, str):
        raise ValueError("断点的阶段不是字符串")
    if phase == "combat" and data["combat"] is None:
        raise ValueError("战斗阶段的断点里没有战斗局面")
    run.phase = phase
    run.run = None if data["run"] is None else _run_from(data["run"])
    if data["combat"] is None:
        run.combat = None
    else:
        session = CombatSession(run.vocab)
        session.state = _combat_from(data["combat"])
        session._last = None
        run.combat = session
    run.pending = None
    run.last_obs = None
    run.neow = [str(x) for x in data["neow"]]
    run.heal = int(data["heal"])
    run.goods = [_good_from(g) for g in data["goods"]]
    run.chest = [str(x) for x in data["chest"]]
    run.event_options = [_option_from(row) for row in data["event_options"]]
    run.loot_gold = int(data["loot_gold"])
    run.loot_potion = None if data["loot_potion"] is None else str(data["loot_potion"])
    run.loot_relic = None if data["loot_relic"] is None else str(data["loot_relic"])
    run.loot_cards = [_card_from(c) for c in data["loot_cards"]]
    run.select_mode = str(data["select_mode"])
    run.select_cards = [_card_from(c) for c in data["select_cards"]]
    run.chosen = None if data["chosen"] is None else str(data["chosen"])
    run.remove_spent = int(data["remove_spent"])
    run.last_event = str(data["last_event"])


def load_state(run: HandRun, text: str) -> None:
    import_state(run, decode_checkpoint(text))


def load_path(run: HandRun, path: Path) -> None:
    load_state(run, Path(path).read_text(encoding="utf-8"))


def write_state(path: Path, run: HandRun) -> None:
    """整份写入。先写临时文件再换名，避免写到一半把上一份断点截断。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(export_state(run), ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def decode_checkpoint(text: str) -> dict:
    """一份局面，或日志文件。日志取最后一行里的 state，不读 reply。"""
    stripped = text.strip()
    if not stripped:
        raise ValueError("断点文件是空的")
    lines = [ln for ln in stripped.splitlines() if ln.strip()]
    try:
        first = json.loads(lines[0])
    except json.JSONDecodeError:
        first = None
    if isinstance(first, dict) and "seq" in first and "state" in first:
        last = json.loads(lines[-1])
        state = last.get("state")
    else:
        state = json.loads(stripped)
        if isinstance(state, dict) and "seq" in state and "state" in state and "version" not in state:
            state = state["state"]
    if not isinstance(state, dict):
        raise ValueError("这份文件不是手填局面的断点")
    return state


def keeps_checkpoint(line: str) -> bool:
    """help 和 look 不改账面。其余成功的命令都写一笔，ask 的原文只留在日志里给人看。"""
    parts = line.split()
    return bool(parts) and not parts[0].startswith("#") and parts[0] not in {"help", "look"}


def place_label(state: dict) -> str:
    phase = PHASE_LABEL.get(state.get("phase") or "", "未开局")
    run = state.get("run")
    if not run:
        return phase
    here = ""
    if run.get("here"):
        row, col = run["here"]
        here = f"  ({col},{row})"
    return f"{phase}  {run['hp']}/{run['max_hp']}  金币 {run['gold']}  第 {run['act'] + 1} 幕  层 {run['floor']}{here}"


def describe(run: HandRun) -> dict:
    """界面用的账面。选择是否还在内存里另看 pending，不从这里读。"""
    player = None
    if run.run is not None:
        cur = run.run
        player = {
            "character": cur.character,
            "hp": cur.hp,
            "max_hp": cur.max_hp,
            "gold": cur.gold,
            "ascension": cur.ascension,
            "act": cur.act + 1,
            "floor": cur.floor,
            "here": None if cur.here is None else {"row": cur.here[0], "col": cur.here[1]},
            "relics": list(cur.relics),
            "potions": list(cur.potions),
            "deck_count": len(cur.deck),
            "deck": _group_deck(cur.deck),
            "fire": cur.fire,
        }
    return {
        "started": run.run is not None,
        "phase": run.phase,
        "phase_label": PHASE_LABEL.get(run.phase, run.phase or "未开局"),
        "summary": run.summary() if run.run is not None else "",
        "player": player,
        "map": None if run.run is None else _map_view(run.run),
        "combat": _combat_view(run),
        "offers": {
            "neow": list(run.neow),
            "heal": run.heal,
            "goods": [f"{g.name}  {g.price}" for g in run.goods],
            "chest": list(run.chest),
            "events": [key for key, _relic, _nums in run.event_options],
            "loot_gold": run.loot_gold,
            "loot_potion": run.loot_potion,
            "loot_relic": run.loot_relic,
            "loot_cards": [c.name for c in run.loot_cards],
            "select_mode": run.select_mode,
            "chosen": run.chosen,
            "last_event": run.last_event,
        },
    }


class Journal:
    """每一步一条公开局面。reply 只给人看，装回时不读。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries: list[dict] = []

    def load(self) -> None:
        self.entries = []
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.entries.append(json.loads(line))

    def append(self, command: str, run: HandRun, reply: str = "") -> dict:
        seq = self.entries[-1]["seq"] + 1 if self.entries else 1
        entry = {
            "seq": seq,
            "command": command,
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reply": reply,
            "state": export_state(run),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.entries.append(entry)
        return entry

    def truncate_after(self, seq: int) -> Path | None:
        """留下 seq 及以前的步骤。更后面的复制到 archive，再从当前日志去掉。"""
        keep = [e for e in self.entries if e["seq"] <= seq]
        drop = [e for e in self.entries if e["seq"] > seq]
        if not drop:
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = self.path.parent / "archive" / f"tail-{seq}-{stamp}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in drop), encoding="utf-8")
        self.entries = keep
        self._rewrite()
        return dest

    def archive_all(self) -> Path | None:
        if not self.entries and not self.path.exists():
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = self.path.parent / "archive" / f"run-{stamp}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self.entries:
            dest.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.entries), encoding="utf-8")
        elif self.path.exists():
            self.path.replace(dest)
            self.entries = []
            return dest
        self.entries = []
        if self.path.exists():
            self.path.unlink()
        return dest

    def _rewrite(self) -> None:
        payload = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.entries)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(self.path)


def check_resume(vocab: list[str]) -> None:
    """断点装回去之后账面相同，上一次的选择不在，同一帧再问得到同一个建议。"""
    import tempfile

    run = HandRun(vocab)
    run.start("故障机器人")
    run.command("neow LEAFY_POULTICE NEOWS_BONES POMANDER")
    run.ask()
    before = dumps_state(run)
    run.ask()
    if dumps_state(run) != before:
        raise AssertionError("再问一次不应改公开局面")
    blob = export_state(run)
    found = _SKIPPED & set(_keys(blob))
    if found:
        raise AssertionError("断点里不该有模型的选择：" + "、".join(sorted(found)))
    held = HandRun(vocab)
    load_state(held, before)
    try:
        held.ok()
    except ValueError as exc:
        if "还没有问过" not in str(exc):
            raise AssertionError(f"装回之后应拒绝接受上一次的建议，得到：{exc}") from exc
    else:
        raise AssertionError("装回断点后不应还能接受问过但没写进账面的那一步")

    run.ok()
    run.ask()
    run.ok()
    for line in (
        "enemy NIBBIT 42 攻击 11",
        "open 打击 防御",
        "hand 打击/d6 防御/x",
        "power 力量 2",
        "set enemy 0 block 4",
        "set enemy 0 power 虚弱 1",
        "orb 闪电 3 8",
        "potion BLOCK_POTION /b12",
        "set incoming 4",
    ):
        run.command(line)
    mid = dumps_state(run)
    other = HandRun(vocab)
    load_state(other, mid)
    if other.pending is not None or other.combat is None or other.combat._last is not None:
        raise AssertionError("装回战斗断点后不应留着上一次的选择")
    if dumps_state(other) != mid:
        raise AssertionError("断点装回去再导出来应相同")
    card = other.combat.state.hand[0]
    if card.name != "STRIKE_DEFECT" or not card.damage_set or card.damage != 6:
        raise AssertionError("手填的伤害应留在断点里")
    if not other.combat.state.hand[1].exhaust:
        raise AssertionError("消耗标记应留在断点里")
    orb = other.combat.state.orbs[0]
    if orb.name != "LIGHTNING_ORB" or orb.passive != 3 or orb.evoke != 8:
        raise AssertionError("充能球应留在断点里")
    pot = other.combat.state.potions[0]
    if pot.name != "BLOCK_POTION" or pot.block != 12:
        raise AssertionError("药水应留在断点里")
    if other.combat.state.incoming != 4 or other.combat.state.enemies[0].block != 4:
        raise AssertionError("手填的掉血和格挡应留在断点里")
    if not any(p.name == "STRENGTH_POWER" and p.amount == 2 for p in other.combat.state.powers):
        raise AssertionError("能力层数应留在断点里")
    if other.combat.state.enemies[0].intent.text() != "攻击 11":
        raise AssertionError("意图应留在断点里")
    first = HandRun(vocab)
    second = HandRun(vocab)
    load_state(first, mid)
    load_state(second, mid)
    if first.ask() != second.ask():
        raise AssertionError("同一份公开局面，两次 ask 应得到同一个建议")
    first.ok()
    if dumps_state(second) != mid:
        raise AssertionError("接受一步不应改动另一份装回来的局面")
    played = dumps_state(first)
    resumed = HandRun(vocab)
    load_state(resumed, played)
    landed = first.combat.state.discard + first.combat.state.exhaust
    restored = resumed.combat.state.discard + resumed.combat.state.exhaust
    if not landed or [c.name for c in restored] != [c.name for c in landed]:
        raise AssertionError("已经打出的牌应留在弃牌堆或消耗堆里，不必重放这一步")
    if [c.name for c in resumed.combat.state.hand] != [c.name for c in first.combat.state.hand]:
        raise AssertionError("手里剩下的牌应和接受那一步之后相同")
    if resumed.run.floor != 1 or resumed.run.here != (1, 6):
        raise AssertionError("走到的格子应留在断点里")

    resumed.command("win")
    resumed.command("loot gold 15")
    resumed.command("loot potion BLOCK_POTION")
    resumed.command("loot cards COOLHEADED")
    reward = dumps_state(resumed)
    back = HandRun(vocab)
    load_state(back, reward)
    if back.phase != "rewards" or back.loot_gold != 15 or back.loot_potion != "BLOCK_POTION":
        raise AssertionError("战后奖励应在断点里")
    if not any(c.name == "COOLHEADED" for c in back.loot_cards):
        raise AssertionError("卡牌奖励应在断点里")
    names = [c.name for c in back.run.deck]
    if "ZAP" not in names or "STRIKE_DEFECT" not in names:
        raise AssertionError("赢下之后收回的牌组应在断点里")

    shop = HandRun(vocab)
    shop.start("故障机器人")
    shop.command("neow LEAFY_POULTICE NEOWS_BONES POMANDER")
    shop.ask()
    shop.ok()
    shop.command("room shop")
    shop.command("sell card BALL_LIGHTNING 50")
    listed = HandRun(vocab)
    load_state(listed, dumps_state(shop))
    if listed.phase != "shop" or listed.goods[0].card is None or listed.goods[0].card.name != "BALL_LIGHTNING":
        raise AssertionError("商品上的牌应留在断点里")
    shop.goods.clear()
    shop.command("sell remove 40")
    shop.ask()
    shop.ok()
    if shop.phase != "select" or shop.chosen is not None or shop.remove_spent != 40 or shop.run.gold != 59:
        raise AssertionError(f"删牌应先扣钱并进入选牌，现在 {shop.phase} 金币 {shop.run.gold}")
    picked = dumps_state(shop)
    shop_back = HandRun(vocab)
    load_state(shop_back, picked)
    if shop_back.phase != "select" or len(shop_back.select_cards) != len(shop.run.deck):
        raise AssertionError("选牌列表应留在断点里")
    if "取消" not in shop_back.ask():
        raise AssertionError("装回删牌这一步后应还能取消")
    shop_back.ok()
    if shop_back.chosen is None:
        raise AssertionError("应选中一张牌")
    chosen = dumps_state(shop_back)
    confirmed = HandRun(vocab)
    load_state(confirmed, chosen)
    if confirmed.chosen != shop_back.chosen or confirmed.pending is not None:
        raise AssertionError("选中的牌应留在断点里，选择本身不留")
    if "确认" not in confirmed.ask():
        raise AssertionError("装回已选中的牌之后，下一步应是确认")

    event = HandRun(vocab)
    event.start("故障机器人")
    event.command("neow LEAFY_POULTICE NEOWS_BONES POMANDER")
    event.ask()
    event.ok()
    event.command("room event")
    event.command("option DENSE_VEGETATION.pages.INITIAL.options.REST")
    event.command("option DENSE_VEGETATION.pages.INITIAL.options.TRUDGE_ON ANCHOR 3 1.5")
    event_back = HandRun(vocab)
    load_state(event_back, dumps_state(event))
    if event_back.event_options != event.event_options or event_back.phase != "event":
        raise AssertionError("事件选项应留在断点里")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "journal.jsonl"
        journal = Journal(path)
        run = HandRun(vocab)
        run.start("故障机器人")
        journal.append("start 故障机器人", run, "开局")
        run.command("neow LEAFY_POULTICE NEOWS_BONES POMANDER")
        journal.append("neow LEAFY_POULTICE NEOWS_BONES POMANDER", run, "建议原文")
        archived = journal.truncate_after(1)
        if archived is None or len(journal.entries) != 1:
            raise AssertionError("回到更早的一步时应把后面的记录归档")
        if "建议原文" in json.dumps(journal.entries[0]["state"]):
            raise AssertionError("给人看的回复不应写进局面")
        again = Journal(path)
        again.load()
        if len(again.entries) != 1 or not again.entries[0]["command"].startswith("start"):
            raise AssertionError("归档之后日志里应只剩留下的那一步")
        if "NEOWS_BONES" not in archived.read_text(encoding="utf-8"):
            raise AssertionError("归档文件应留着被挪走的那一步")
        fresh = HandRun(vocab)
        load_state(fresh, json.dumps(again.entries[-1]["state"], ensure_ascii=False))
        if fresh.phase != "neow" or fresh.neow:
            raise AssertionError("应从留下的那一步继续，而不是把后面的命令再放一遍")


def _keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from _keys(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _keys(value)


def _card_to(card: Card) -> dict:
    return {key: getattr(card, key) for key in _CARD}


def _card_from(data: dict) -> Card:
    if not isinstance(data, dict) or "name" not in data:
        raise ValueError("断点里的牌不完整")
    missing = [key for key in _CARD if key not in data]
    if missing:
        raise ValueError("断点里的牌缺少 " + "、".join(missing))
    return Card(
        str(data["name"]), int(data["cost"]), int(data["upgrade"]), bool(data["target"]),
        bool(data["exhaust"]), bool(data["ethereal"]), bool(data["retain"]),
        int(data["damage"]), int(data["block"]), int(data["hits"]),
        bool(data["damage_set"]), bool(data["block_set"]),
    )


def _intent_to(intent: Intent) -> dict:
    return {
        "attack": intent.attack, "buff": intent.buff, "debuff": intent.debuff, "defend": intent.defend,
        "damage": intent.damage, "hits": intent.hits,
    }


def _intent_from(data: dict) -> Intent:
    return Intent(
        bool(data["attack"]), bool(data["buff"]), bool(data["debuff"]), bool(data["defend"]),
        int(data["damage"]), int(data["hits"]),
    )


def _stack_to(stack: Stack) -> dict:
    return {"name": stack.name, "amount": stack.amount, "debuff": stack.debuff}


def _stack_from(data: dict) -> Stack:
    return Stack(str(data["name"]), int(data["amount"]), bool(data["debuff"]))


def _combat_to(state: Combat) -> dict:
    return {
        "character": state.character,
        "hp": state.hp,
        "max_hp": state.max_hp,
        "energy": state.energy,
        "max_energy": state.max_energy,
        "block": state.block,
        "turn": state.turn,
        "hand": [_card_to(c) for c in state.hand],
        "draw": [_card_to(c) for c in state.draw],
        "discard": [_card_to(c) for c in state.discard],
        "exhaust": [_card_to(c) for c in state.exhaust],
        "enemies": [{
            "name": e.name, "hp": e.hp, "max_hp": e.max_hp, "block": e.block,
            "intent": _intent_to(e.intent), "intent_set": e.intent_set,
            "powers": [_stack_to(p) for p in e.powers],
        } for e in state.enemies],
        "powers": [_stack_to(p) for p in state.powers],
        "relics": list(state.relics),
        "orbs": [{"name": o.name, "passive": o.passive, "evoke": o.evoke} for o in state.orbs],
        "potions": [{"name": p.name, "target": p.target, "block": p.block} for p in state.potions],
        "cards_played": state.cards_played,
        "energy_spent": state.energy_spent,
        "act": state.act,
        "floor": state.floor,
        "gold": state.gold,
        "ascension": state.ascension,
        "incoming": state.incoming,
        "draw_next": state.draw_next,
        "orb_slots": state.orb_slots,
        "potion_slots": state.potion_slots,
    }


def _combat_from(data: dict) -> Combat:
    state = Combat(
        character=str(data["character"]), hp=int(data["hp"]), max_hp=int(data["max_hp"]),
        energy=int(data["energy"]), max_energy=int(data["max_energy"]), block=int(data["block"]),
        turn=int(data["turn"]),
    )
    state.hand = [_card_from(c) for c in data["hand"]]
    state.draw = [_card_from(c) for c in data["draw"]]
    state.discard = [_card_from(c) for c in data["discard"]]
    state.exhaust = [_card_from(c) for c in data["exhaust"]]
    state.enemies = [_enemy_from(e) for e in data["enemies"]]
    state.powers = [_stack_from(p) for p in data["powers"]]
    state.relics = [str(x) for x in data["relics"]]
    state.orbs = [Orb(str(o["name"]), float(o["passive"]), float(o["evoke"])) for o in data["orbs"]]
    state.potions = [Potion(str(p["name"]), bool(p["target"]), int(p["block"])) for p in data["potions"]]
    state.cards_played = int(data["cards_played"])
    state.energy_spent = int(data["energy_spent"])
    state.act = int(data["act"])
    state.floor = int(data["floor"])
    state.gold = int(data["gold"])
    state.ascension = int(data["ascension"])
    state.incoming = None if data["incoming"] is None else int(data["incoming"])
    state.draw_next = int(data["draw_next"])
    state.orb_slots = int(data["orb_slots"])
    state.potion_slots = int(data["potion_slots"])
    return state


def _enemy_from(data: dict) -> Enemy:
    return Enemy(
        str(data["name"]), int(data["hp"]), int(data["max_hp"]), int(data["block"]),
        _intent_from(data["intent"]), bool(data["intent_set"]),
        [_stack_from(p) for p in data["powers"]],
    )


def _run_to(run: Run) -> dict:
    return {
        "character": run.character,
        "hp": run.hp,
        "max_hp": run.max_hp,
        "gold": run.gold,
        "ascension": run.ascension,
        "act": run.act,
        "floor": run.floor,
        "deck": [_card_to(c) for c in run.deck],
        "relics": list(run.relics),
        "potions": list(run.potions),
        "orb_slots": run.orb_slots,
        "potion_slots": run.potion_slots,
        "nodes": [{
            "row": n.row, "col": n.col, "kind": n.kind,
            "children": [[r, c] for r, c in n.children],
        } for n in sorted(run.nodes, key=lambda n: (n.row, n.col))],
        "here": None if run.here is None else [run.here[0], run.here[1]],
        "visited": [[r, c] for r, c in sorted(run.visited)],
        "fire": run.fire,
    }


def _run_from(data: dict) -> Run:
    here = data["here"]
    run = Run(
        character=str(data["character"]), hp=int(data["hp"]), max_hp=int(data["max_hp"]),
        gold=int(data["gold"]), ascension=int(data["ascension"]), act=int(data["act"]),
        floor=int(data["floor"]),
        deck=[_card_from(c) for c in data["deck"]],
        relics=[str(x) for x in data["relics"]],
        potions=[str(x) for x in data["potions"]],
        orb_slots=int(data["orb_slots"]), potion_slots=int(data["potion_slots"]),
        nodes=[_node_from(n) for n in data["nodes"]],
        here=None if here is None else (int(here[0]), int(here[1])),
        visited={(int(r), int(c)) for r, c in data["visited"]},
        fire=int(data["fire"]),
    )
    return run


def _node_from(data: dict) -> MapNode:
    children = tuple((int(r), int(c)) for r, c in data["children"])
    return MapNode(int(data["row"]), int(data["col"]), str(data["kind"]), children)


def _good_to(good: Good) -> dict:
    return {
        "kind": good.kind,
        "name": good.name,
        "price": good.price,
        "card": None if good.card is None else _card_to(good.card),
    }


def _good_from(data: dict) -> Good:
    card = data["card"]
    return Good(str(data["kind"]), str(data["name"]), int(data["price"]), None if card is None else _card_from(card))


def _option_from(row) -> tuple[str, str | None, list[float]]:
    key, relic, nums = row
    return str(key), None if relic is None else str(relic), [float(n) for n in nums]


def _group_deck(cards: list[Card]) -> list[dict]:
    order: list[tuple[str, int]] = []
    counts: dict[tuple[str, int], int] = {}
    for card in cards:
        key = (card.name, card.upgrade)
        if key not in counts:
            counts[key] = 0
            order.append(key)
        counts[key] += 1
    return [{"name": name, "upgrade": upgrade, "count": counts[(name, upgrade)]} for name, upgrade in order]


def _map_view(run: Run) -> dict | None:
    by = {(n.row, n.col): n for n in run.nodes}
    if not by:
        return None
    max_row = max(row for row, _col in by)
    rows = []
    for row in range(max_row, -1, -1):
        cells = []
        for col in range(WIDTH):
            node = by.get((row, col))
            if node is None:
                cells.append(None)
            else:
                cells.append({
                    "kind": node.kind,
                    "glyph": GLYPH.get(node.kind, "?"),
                    "here": run.here == (row, col),
                    "visited": (row, col) in run.visited,
                })
        rows.append({"row": row, "cells": cells})
    return {"rows": rows}


def _combat_view(run: HandRun) -> dict | None:
    if run.phase != "combat" or run.combat is None or run.combat.state is None:
        return None
    state = run.combat.state
    return {
        "hp": state.hp,
        "max_hp": state.max_hp,
        "block": state.block,
        "energy": state.energy,
        "max_energy": state.max_energy,
        "turn": state.turn,
        "powers": [f"{p.name} {p.amount}" for p in state.powers],
        "orbs": [f"{o.name} 被动{o.passive:g} 激发{o.evoke:g}" for o in state.orbs],
        "potions": [p.name for p in state.potions],
        "incoming": state.incoming,
        "enemies": [{
            "name": e.name,
            "hp": e.hp,
            "max_hp": e.max_hp,
            "block": e.block,
            "intent": e.intent.text() if e.intent_set else "未填",
            "alive": e.alive,
            "powers": [f"{p.name} {p.amount}" for p in e.powers],
        } for e in state.enemies],
        "hand": [c.label(i) for i, c in enumerate(state.hand)],
        "draw": len(state.draw),
        "discard": len(state.discard),
        "exhaust": len(state.exhaust),
    }
