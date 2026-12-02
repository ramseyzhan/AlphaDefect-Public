"""手填第一幕地图，不启动游戏。

sample_act1 画一张满足标准地图规则的图：7 列，起点在第 0 行第 3 列，Boss 在第 16 行第 3 列，
边只进下一行。第 1 行整行普通战，第 9 行整行宝箱，第 15 行整行休息处，这三行是生成器先盖章、
不走随机摆放检查的固定行。其余格子放进阶 1 以上的数量：精英 8、商店 3、额外休息处 6、问号 12，
剩下是普通战。七条路各走一列笔直上去，没有交叉。

开局选路时人已经到过起点。候选是第 1 行的七个点。FakeMapPolicy 读帧里的列号，选最右边的一列。
每个候选的对象 B 是从这个点走到 Boss 的路线摘要，按边上的公开规则算，不读游戏。
问号房的实际概率这次不填（是 0）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sts2env.protocol import (
    CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV,
    ActionKind, DecisionKind, Obs, TokenKind, Zone, format_for,
)
from sts2rl.features import Batch, Ragged, collate_ragged
from sts2rl.manual import MODE_RUN, _forward, assert_public, normalize_character

WIDTH = 7
ACT1_ROOMS = 15
BOSS_ROW = ACT1_ROOMS + 1          # map_length = 房间行数 + 1
TOP_ROW = BOSS_ROW - 1             # 生成器先把这一行盖成休息处
TREASURE_ROW = BOSS_ROW - 7        # 生成器先把这一行盖成宝箱
LOWER_BAN = 6                      # 第 6 行之前不放休息处、精英
UPPER_REST = BOSS_ROW - 3          # 这一行及更上面，随机摆放不再放休息处

# 随机摆放才检查的相邻限制（精英、休息、宝箱、商店不能和父节点或子节点同型）
ADJACENT_RESTRICTED = frozenset({"Elite", "RestSite", "Treasure", "Shop"})
# 同一父节点下不能有两个同型（普通战也算；宝箱不算）
SIBLING_RESTRICTED = frozenset({"RestSite", "Monster", "Unknown", "Elite", "Shop"})

GLYPH = {
    "Ancient": "A", "Boss": "B", "Elite": "E", "Monster": "M",
    "RestSite": "R", "Shop": "$", "Treasure": "T", "Unknown": "?",
}

# 固定行以外的精英、商店、额外休息处。列号错开，竖直方向不和同型挨着。
_ELITES = ((0, 6), (1, 7), (2, 8), (3, 10), (4, 11), (5, 12), (6, 6), (0, 10))
_SHOPS = ((1, 8), (3, 11), (5, 6))
_RESTS = ((2, 6), (4, 7), (6, 8), (1, 10), (3, 12), (5, 11))
_UNKNOWN_N = 12


@dataclass(frozen=True)
class MapNode:
    row: int
    col: int
    kind: str
    children: tuple[tuple[int, int], ...] = ()


def sample_act1() -> list[MapNode]:
    """第一幕的一张满格直路图。每个房间行 7 个点，点只连正上方的同列，起点连第 1 行全部，顶行连 Boss。"""
    kind: dict[tuple[int, int], str] = {(0, 3): "Ancient", (BOSS_ROW, 3): "Boss"}
    for col in range(WIDTH):
        kind[(1, col)] = "Monster"
        kind[(TREASURE_ROW, col)] = "Treasure"
        kind[(TOP_ROW, col)] = "RestSite"
    for col, row in _ELITES:
        kind[(row, col)] = "Elite"
    for col, row in _SHOPS:
        kind[(row, col)] = "Shop"
    for col, row in _RESTS:
        kind[(row, col)] = "RestSite"
    unknown = 0
    for row in range(2, TOP_ROW):
        for col in range(WIDTH):
            if (row, col) in kind:
                continue
            if unknown < _UNKNOWN_N:
                kind[(row, col)] = "Unknown"
                unknown += 1
            else:
                kind[(row, col)] = "Monster"
    if unknown != _UNKNOWN_N:
        raise RuntimeError(f"问号房只放进了 {unknown} 个")

    def children(row: int, col: int) -> tuple[tuple[int, int], ...]:
        if row == 0:
            return tuple((1, c) for c in range(WIDTH))
        if row == BOSS_ROW:
            return ()
        if row == TOP_ROW:
            return ((BOSS_ROW, 3),)
        return ((row + 1, col),)

    nodes = [MapNode(row, col, k, children(row, col)) for (row, col), k in sorted(kind.items())]
    problems = validate_act1(nodes)
    if problems:
        raise RuntimeError("样例地图不合法：" + "；".join(problems))
    return nodes


def validate_act1(nodes: list[MapNode]) -> list[str]:
    """按生成器的形状和五条摆放约束检查。固定行是生成器先盖章的，不拿兄弟约束再卡第 1 行的普通战。"""
    bad: list[str] = []
    by = {(n.row, n.col): n for n in nodes}
    if len(by) != len(nodes):
        bad.append("有重复坐标")
    start, boss = by.get((0, 3)), by.get((BOSS_ROW, 3))
    if start is None or start.kind != "Ancient":
        bad.append("起点应是 (0, 3) 的 Ancient")
    if boss is None or boss.kind != "Boss":
        bad.append(f"Boss 应是 ({BOSS_ROW}, 3)")
    for row in range(1, TOP_ROW + 1):
        for col in range(WIDTH):
            if (row, col) not in by:
                bad.append(f"缺 ({row}, {col})")
    counts = {k: 0 for k in ("Elite", "Shop", "RestSite", "Unknown", "Monster", "Treasure")}
    parents: dict[tuple[int, int], list[MapNode]] = {key: [] for key in by}
    for n in nodes:
        if n.kind in counts and n.row != 0 and n.row != BOSS_ROW:
            counts[n.kind] += 1
        child_cols = []
        for cr, cc in n.children:
            child = by.get((cr, cc))
            if child is None:
                bad.append(f"({n.row},{n.col}) 连到不存在的 ({cr},{cc})")
                continue
            if cr != n.row + 1:
                bad.append(f"({n.row},{n.col}) 的边没有进下一行")
            if child.col - n.col == 0:
                pass
            else:
                blocker = by.get((n.row, child.col))
                if blocker is not None:
                    for br, bc in blocker.children:
                        if bc - blocker.col == -(child.col - n.col):
                            bad.append(f"边 ({n.row},{n.col})→({cr},{cc}) 与 ({blocker.row},{blocker.col}) 的边交叉")
            parents[(cr, cc)].append(n)
            child_cols.append(cc)
        if n.row not in (0, BOSS_ROW) and len(child_cols) > 3:
            bad.append(f"({n.row},{n.col}) 的子节点超过 3 个")
        if len(child_cols) != len(set(child_cols)):
            bad.append(f"({n.row},{n.col}) 有重复子节点")
    if counts["Elite"] != 8 or counts["Shop"] != 3 or counts["Unknown"] != _UNKNOWN_N:
        bad.append(f"数量不对：{counts}")
    # 顶行 7 个休息处是盖章，池子里再加 6 个
    if counts["RestSite"] != WIDTH + len(_RESTS) or counts["Treasure"] != WIDTH:
        bad.append(f"固定行数量不对：{counts}")
    for n in nodes:
        if n.row < LOWER_BAN and n.kind in ("RestSite", "Elite"):
            bad.append(f"({n.row},{n.col}) {n.kind} 不该出现在前几行")
        if n.row >= UPPER_REST and n.kind == "RestSite" and n.row != TOP_ROW:
            bad.append(f"({n.row},{n.col}) 休息处不该出现在顶行以外的上部")
        if n.row == 1 and n.kind != "Monster":
            bad.append(f"第 1 行 ({n.row},{n.col}) 应是普通战")
        if n.row == TREASURE_ROW and n.kind != "Treasure":
            bad.append(f"宝箱行 ({n.row},{n.col}) 应是宝箱")
        if n.row == TOP_ROW and n.kind != "RestSite":
            bad.append(f"顶行 ({n.row},{n.col}) 应是休息处")
        if n.kind in ADJACENT_RESTRICTED:
            for p in parents[(n.row, n.col)]:
                if p.kind == n.kind:
                    bad.append(f"({n.row},{n.col}) 与父节点同为 {n.kind}")
            for cr, cc in n.children:
                if by[(cr, cc)].kind == n.kind:
                    bad.append(f"({n.row},{n.col}) 与子节点同为 {n.kind}")
        if n.kind in SIBLING_RESTRICTED and n.row != 1:
            for p in parents[(n.row, n.col)]:
                for sib in p.children:
                    if sib != (n.row, n.col) and by[sib].kind == n.kind:
                        bad.append(f"({n.row},{n.col}) 与兄弟 {sib} 同为 {n.kind}")
    return bad


def render_act1(nodes: list[MapNode]) -> str:
    """Boss 在上、起点在下，空位是点。"""
    by = {(n.row, n.col): n for n in nodes}
    lines = []
    for row in range(BOSS_ROW, -1, -1):
        cells = []
        for col in range(WIDTH):
            n = by.get((row, col))
            cells.append(GLYPH[n.kind] if n else ".")
        lines.append(f"{row:2d}  " + " ".join(cells))
    return "\n".join(lines)


def _descendants(src: MapNode, by: dict[tuple[int, int], MapNode]) -> set[tuple[int, int]]:
    seen: set[tuple[int, int]] = set()
    stack = [src]
    while stack:
        n = stack.pop()
        key = (n.row, n.col)
        if key in seen:
            continue
        seen.add(key)
        for child in n.children:
            stack.append(by[child])
    return seen


_ROUTE_KIND = {"Monster": 0, "Elite": 1, "Unknown": 2, "Shop": 3, "RestSite": 4}


def _route_table(nodes: list[MapNode]) -> dict[tuple[int, int], dict]:
    """从每个点（含）到 Boss（不含）的路线摘要。边上递推，不枚举每一条路。数字的含义同观测格式里的路线摘要。"""
    by = {(n.row, n.col): n for n in nodes}
    memo: dict[tuple[int, int], dict] = {}

    def walk(n: MapNode) -> dict:
        key = (n.row, n.col)
        if key in memo:
            return memo[key]
        if n.kind == "Boss" or not n.children:
            memo[key] = {
                "paths": 1.0, "mn": [0] * 5, "mx": [0] * 5,
                "rest": [0, -1, -1, -1], "covered": [0, 0], "allc": [0, 0],
                "to_rest": -1, "to_shop": -1, "elites": 0, "fights": 0,
            }
            return memo[key]
        kids = [walk(by[c]) for c in n.children]
        mn, mx = [0] * 5, [0] * 5
        paths = 0.0
        tab = [-1, -1, -1, -1]
        for i, c in enumerate(kids):
            paths += c["paths"]
            for k in range(5):
                mn[k] = c["mn"][k] if i == 0 else min(mn[k], c["mn"][k])
                mx[k] = c["mx"][k] if i == 0 else max(mx[k], c["mx"][k])
            for e in range(4):
                tab[e] = max(tab[e], c["rest"][e])
        own = _ROUTE_KIND.get(n.kind, -1)
        covered, allc = [0, 0], [0, 0]
        for f in (0, 1):
            fin = 1 if own == 4 else 0 if own == 1 else f
            cov, alc = -1, -1
            for c in kids:
                cov = max(cov, c["covered"][fin])
                alc = max(alc, c["allc"][fin])
            elite = own == 1
            covered[f] = cov + (1 if elite and f == 1 else 0)
            allc[f] = -1 if (elite and f == 0) or alc < 0 else alc + (1 if elite else 0)
        if own >= 0:
            mn[own] += 1
            mx[own] += 1

        def nearest(field: str) -> int:
            best = -1
            for c in kids:
                v = c[field]
                if v >= 0 and (best < 0 or v < best):
                    best = v
            return -1 if best < 0 else best + 1

        if own == 4:
            to_rest, elites, fights = 1, 0, 0
        else:
            to_rest = nearest("to_rest")
            elites = min(c["elites"] for c in kids) + (1 if own == 1 else 0)
            fights = min(c["fights"] for c in kids) + (1 if own in (0, 1) else 0)
        to_shop = 1 if own == 3 else nearest("to_shop")
        rest = [-1, -1, -1, -1]
        for e in range(4):
            if tab[e] < 0:
                continue
            ne = min(e + 1, 3) if own == 1 else e
            nr = tab[e] + (1 if own == 4 else 0)
            rest[ne] = max(rest[ne], nr)
        memo[key] = {
            "paths": paths, "mn": mn, "mx": mx, "rest": rest, "covered": covered, "allc": allc,
            "to_rest": to_rest, "to_shop": to_shop, "elites": elites, "fights": fights,
        }
        return memo[key]

    for n in nodes:
        walk(n)
    return memo


def _route_feats(info: dict, boss_row: int, row: int, fire: int) -> dict[int, float]:
    fire = 1 if fire else 0
    feats = {
        0: boss_row - row,
        1: math.log2(info["paths"] + 1),
        7: info["mn"][0], 8: info["mn"][1], 9: info["mn"][4],
        10: info["covered"][fire], 11: info["allc"][fire],
        16: info["to_rest"], 17: info["to_shop"], 18: info["elites"], 19: info["fights"],
    }
    for k in range(5):
        feats[2 + k] = info["mx"][k]
    for e in range(4):
        feats[12 + e] = info["rest"][e]
    return feats


def map_frame(character: str, nodes: list[MapNode], vocab: list[str], *,
              here: tuple[int, int] = (0, 3), visited: set[tuple[int, int]] | None = None, fire: int = 0,
              prefix: list[tuple] | None = None, hp: int = 0, max_hp: int = 0, gold: int = 0,
              act: int = 0, floor: int = 0, ascension: int = 0, deck_count: int = 0,
              potion_slots: int = 0) -> Obs:
    """人站在 here 时的选路帧。prefix 是插在玩家和地图之间的记录（牌组、遗物、药水）。候选的对象 B 是路线摘要。"""
    character = normalize_character(character)
    char_id = vocab.index("CHARACTER." + character)
    by = {(n.row, n.col): n for n in nodes}
    if here not in by:
        raise ValueError(f"地图上没有 {here}")
    ordered = sorted(nodes, key=lambda n: (n.row, n.col))
    index = {(n.row, n.col): i for i, n in enumerate(ordered)}
    stood = by[here]
    travelable = sorted((by[c] for c in stood.children), key=lambda n: (n.col, n.row))[:7]
    if not travelable:
        raise ValueError(f"({stood.col},{stood.row}) 没有下一步")
    reach = [_descendants(t, by) for t in travelable]
    reachable = set().union(*reach) if reach else set()
    been = set(visited or {(0, 3)})
    routes = _route_table(nodes)
    boss_row = next(n.row for n in nodes if n.kind == "Boss")
    body = list(prefix or [])

    n_tok = 2 + len(body) + len(ordered) + len(travelable)
    ti = np.zeros((n_tok, TOK_INTS), np.int32)
    tf = np.zeros((n_tok, TOK_FEATS), np.float32)
    ti[0] = (int(TokenKind.GLOBAL), char_id, int(Zone.NONE), -1, 0)
    tf[0, 0] = act
    tf[0, 1] = floor
    tf[0, 2] = ascension
    tf[0, 3] = gold
    tf[0, 4] = hp
    tf[0, 5] = max_hp
    tf[0, 11] = potion_slots
    tf[0, 12] = deck_count
    ti[1] = (int(TokenKind.CREATURE), char_id, int(Zone.ALLY), -1, 0)
    tf[1, 0] = hp
    tf[1, 1] = max_hp
    tf[1, 3] = 1.0
    tf[1, 5] = 1.0
    for i, (kind, vid, zone, owner, aux, feats) in enumerate(body):
        ti[2 + i] = (kind, vid, zone, owner, aux)
        for k, v in (feats or {}).items():
            tf[2 + i, k] = v
    base = 2 + len(body)
    for n in ordered:
        i = base + index[(n.row, n.col)]
        ti[i] = (int(TokenKind.MAP_NODE), vocab.index("MAPNODE:" + n.kind), int(Zone.NONE), -1, 0)
        tf[i, 0] = n.row
        tf[i, 1] = n.col
        tf[i, 2] = 1.0 if (n.row, n.col) in been else 0.0
        tf[i, 3] = 1.0 if n in travelable else 0.0
        tf[i, 4] = 1.0 if (n.row, n.col) == here else 0.0
        tf[i, 5] = 1.0 if (n.row, n.col) in reachable else 0.0
        for k, (_r, col) in enumerate(sorted(n.children, key=lambda c: c[1])[:3]):
            tf[i, 6 + k] = col + 1
        for k, got in enumerate(reach):
            tf[i, 9 + k] = 1.0 if (n.row, n.col) in got else 0.0
    route_at = base + len(ordered)
    for k, n in enumerate(travelable):
        i = route_at + k
        ti[i] = (int(TokenKind.ROUTE_SUMMARY), vocab.index("MAPNODE:" + n.kind), int(Zone.NONE), -1, 0)
        for col, val in _route_feats(routes[(n.row, n.col)], boss_row, n.row, fire).items():
            tf[i, col] = val

    m = len(travelable)
    ci = np.zeros((m, CAND_INTS), np.int32)
    cf = np.zeros((m, CAND_FEATS), np.float32)
    for k, n in enumerate(travelable):
        ci[k] = (int(ActionKind.MAP_MOVE), base + index[(n.row, n.col)], route_at + k, 0, 0)
    header = np.zeros(HEADER_INTS, np.int32)
    header[0] = format_for(character)
    header[1] = int(DecisionKind.MAP)
    header[2] = n_tok
    header[3] = m
    header[6] = act
    header[7] = floor
    header[8] = hp
    header[9] = max_hp
    header[10] = gold
    header[26] = 1
    tp = np.zeros((n_tok, TOK_PRIV), np.float32)
    labels = [f"({n.col},{n.row}) {n.kind}" for n in travelable]
    return Obs(header, ti, tf, tp, ci, cf, labels=labels)


def map_opening(character: str, nodes: list[MapNode], vocab: list[str]) -> Obs:
    """站在起点、下一步是第 1 行时的选路帧。特权特征全 0，带路线摘要。"""
    return map_frame(character, nodes, vocab)


class FakeMapPolicy:
    """没有权重。分数是候选所引用的地图节点在帧里的列号（组批之后的压缩值）。列号越大分越高。"""

    name = "fake-map"
    hand_local = True

    def forward_infer(self, batch: Batch):
        if batch.core_idx.shape[0] != 1:
            raise ValueError("假模型这一步只接受一帧")
        score = np.full(batch.width, -np.inf, np.float32)
        for row, (kind, a, _b, _vid, _pad) in enumerate(batch.cand_ints):
            if int(kind) != int(ActionKind.MAP_MOVE) or int(a) < 0:
                continue
            score[int(batch.cand_slot[row])] = float(batch.tok_feats[int(a), 1])
        return score.reshape(1, batch.width), np.zeros(1, np.float32)


@dataclass
class MapPick:
    index: int
    row: int
    col: int
    kind: str
    options: list[tuple[int, int, str]]
    scores: list[float]


def choose_map(obs: Obs, model, vocab: list[str], device: str = "cpu") -> MapPick:
    """确认帧是公开的，在前往地图的候选里取分数最高的一个。真网络先把批次拷到 device。"""
    assert_public(obs)
    if obs.decision != DecisionKind.MAP:
        raise ValueError("这一帧不是选路")
    if obs.num_actions < 1:
        raise ValueError("选路帧没有候选")
    batch = collate_ragged(Ragged.from_obs([obs], np.array([MODE_RUN], np.int64)))
    logits, _value = _forward(model, batch, device)
    n = obs.num_actions
    scores = [float(x) for x in np.asarray(logits[0, :n], np.float64)]
    index = int(np.argmax(scores))
    options = []
    for k in range(n):
        rec = int(obs.cand_ints[k, 1])
        kind = vocab[int(obs.tok_ints[rec, 1])].removeprefix("MAPNODE:")
        options.append((int(obs.tok_feats[rec, 0]), int(obs.tok_feats[rec, 1]), kind))
    row, col, kind = options[index]
    return MapPick(index, row, col, kind, options, scores)


def self_check(vocab: list[str]) -> None:
    nodes = sample_act1()
    obs = map_opening("故障机器人", nodes, vocab)
    pick = choose_map(obs, FakeMapPolicy(), vocab)
    if pick.options != [(1, col, "Monster") for col in range(WIDTH)]:
        raise AssertionError(f"第一步候选应是第 1 行七个普通战，得到 {pick.options}")
    if (pick.row, pick.col, pick.kind) != (1, WIDTH - 1, "Monster"):
        raise AssertionError(f"假模型应选最右列，得到 ({pick.col},{pick.row}) {pick.kind}")
    start = next(n for n in nodes if n.row == 0)
    start_rec = 2 + sorted(nodes, key=lambda n: (n.row, n.col)).index(start)
    if list(obs.tok_feats[start_rec, 6:9]) != [1.0, 2.0, 3.0]:
        raise AssertionError("起点只能把前三条边写进特征，应按列号写成 1、2、3")
    route = int(obs.cand_ints[pick.index, 2])
    if int(obs.tok_ints[route, 0]) != int(TokenKind.ROUTE_SUMMARY):
        raise AssertionError("选路候选的对象 B 应是路线摘要")
    if obs.tok_feats[route, 0] != BOSS_ROW - 1 or abs(float(obs.tok_feats[route, 1]) - 1.0) > 1e-6:
        raise AssertionError("直路上的第 1 行到 Boss 应剩 15 行、只有 1 条路")

    class _Net:
        def forward_infer(self, batch):
            if getattr(batch, "went", None) != "cpu":
                raise AssertionError("真模型应先把批次拷到设备上")
            return np.zeros((1, batch.width), np.float32), np.zeros(1, np.float32)

    real_to = Batch.to

    def _to(self, device):
        self.went = device
        return self

    Batch.to = _to
    try:
        moved = choose_map(obs, _Net(), vocab, device="cpu")
    finally:
        Batch.to = real_to
    if moved.index != 0:
        raise AssertionError("分数全是 0 时不应选到最右列以外的特殊位置")

    blank = Obs(obs.header.copy(), obs.tok_ints.copy(), obs.tok_feats.copy(), obs.tok_priv.copy(),
                obs.cand_ints.copy(), obs.cand_feats.copy(), labels=list(obs.labels))
    blank.tok_feats[:, 1] = 0
    wiped = choose_map(blank, FakeMapPolicy(), vocab)
    if wiped.index != 0:
        raise AssertionError("列号从帧里抹掉之后，假模型不该再选到最右列")

    dirty = Obs(obs.header.copy(), obs.tok_ints.copy(), obs.tok_feats.copy(), obs.tok_priv.copy(),
                obs.cand_ints.copy(), obs.cand_feats.copy())
    dirty.tok_priv[0, 0] = 1
    try:
        choose_map(dirty, FakeMapPolicy(), vocab)
    except ValueError:
        pass
    else:
        raise AssertionError("带特权特征的地图帧应被拒绝")
