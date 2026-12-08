"""装箱启发式选型：预算受限的紧凑二维分区模型。

背景
----
六条固定装箱打法（FIRST_FIT / BEST_FIT / WORST_FIT / FFD / BFD /
NEXT_FIT）对应六个配置编号 ``0..5``。进线批次的两个归一化特征
``f = (x0, x1)`` 决定当前混装形态下该选哪条打法：尺寸整齐的批次里
固定打法够用，大小混装、均值漂移时则需要按批次特征选型。

模型
----
1. 取训练样本逐维 min/max 作为归一化边界（窄域、偏态、离散档位等
   分布都会被拉伸到整张网格，而不是挤在一角）。
2. 按样本量自适应选择网格边长 ``side``（约 sqrt(3n)，受字节预算
   封顶为 19）：样本越多网格越细。
3. 每个网格单元的配置编号由全部训练样本做高斯核加权投票得到：

       votes[a] = Σ_i exp(-||pos_i - cell_center||² / (2·bw²)) · [a_i == a]

   带宽按网格密度自适应（约 0.9·sqrt(side²/n) 个单元，夹在
   [0.8, 3.0]）：样本稀疏/档位离散时带宽变宽，让相邻区域共享证据，
   对小批次和 8% 标注噪声稳健；样本稠密时带宽收窄，保住真实分区
   边界。单元中心取网格格心（+0.5），没有样本的单元也由邻域核
   证据自然赋值，不需要额外填充。

序列化（硬预算 176 字节）
-------------------------
产物只存网格参数、不存样本，体积与训练样本总数无关：

    偏移  长度  内容
    0     3     魔数 ``b"BF1"``
    3     1     布局版本
    4     1     网格边长 side
    5     32    四个 little-endian float64：low0, low1, high0, high1
    37    ceil(3·side²/8)  单元表；每个编号 0..5 用 3 bit 打包

边长上限 19：最大产物 = 37 + ceil(3·19²/8) = 173 字节 ≤ 176。
float64 边界与 3-bit 编号都是无损编码，``serialize -> deserialize``
往返后打分与直接打分逐路径一致；同一输入序列化结果逐字节确定。
"""

from __future__ import annotations

import math
import struct

N_ACTIONS = 6
_D = 2

_MAGIC = b"BF1"
_VERSION = 1
_HEADER_LEN = 5  # magic(3) + version(1) + side(1)
_RANGE = struct.Struct("<" + "d" * (2 * _D))  # 4 个 float64 = 32 字节

SIZE_MAX = 176
_MIN_SIDE = 2
_MAX_SIDE = 19  # 37 + 32 + ceil(3*side^2/8) <= 176 时 side 最大为 19

#: 核带宽的自适应系数与夹取范围（单位：网格单元）。
_BW_FACTOR = 0.9
_BW_MIN = 0.8
_BW_MAX = 3.0

#: 拟合时最多使用的样本数；超出则等距跨步抽样，保证超大历史下耗时有界。
#: 验收工况最多数百条样本，不会触发。
_MAX_FIT_ROWS = 2048


def _plan_side(count):
    """按样本量决定网格边长：约 sqrt(3n)，并夹到 [_MIN_SIDE, _MAX_SIDE]。"""
    target = 3 * max(1, count)
    if target < 8:
        target = 8
    side = int(round(math.sqrt(target)))
    if side < _MIN_SIDE:
        side = _MIN_SIDE
    if side > _MAX_SIDE:
        side = _MAX_SIDE
    return side


def _bandwidth(side, count):
    """密度自适应核带宽：网格单元的典型间距尺度。"""
    spacing = math.sqrt((side * side) / max(1, count))
    bw = _BW_FACTOR * spacing
    if bw < _BW_MIN:
        return _BW_MIN
    if bw > _BW_MAX:
        return _BW_MAX
    return bw


def _cell_index(value, low, high, side):
    """特征值 -> 网格单元编号；边界外裁剪到边缘单元。

    score 的查询落点与 fit 的网格坐标共用同一套归一化约定。
    """
    span = high - low
    if span <= 1e-12:
        return 0
    pos = (float(value) - low) / span
    if pos <= 0.0:
        return 0
    if pos >= 1.0:
        return side - 1
    return int(pos * side)


def _continuous_position(value, low, high, side):
    """特征值 -> 连续网格坐标（单位：cell，范围约 [0, side]）。"""
    span = high - low
    if span <= 1e-12:
        return 0.0
    return (float(value) - low) / span * side


def _pack_table(table):
    """把每个 0..5 的编号按 3 bit、LSB 先行位打包成字节串。"""
    n_bits = len(table) * 3
    packed = bytearray((n_bits + 7) // 8)
    for i, action in enumerate(table):
        for bit in range(3):
            if (action >> bit) & 1:
                pos = i * 3 + bit
                packed[pos >> 3] |= 1 << (pos & 7)
    return bytes(packed)


def _unpack_table(body, cells):
    table = []
    for i in range(cells):
        value = 0
        for bit in range(3):
            pos = i * 3 + bit
            if body[pos >> 3] & (1 << (pos & 7)):
                value |= 1 << bit
        if value >= N_ACTIONS:
            raise ValueError("bad table: action id out of range")
        table.append(value)
    return table


def fit(samples):
    """从带标签样本拟合紧凑核加权网格选型模型。

    样本形如 ``{"f": [x0, x1], "a": 配置编号}``；返回的模型只含
    可序列化的网格参数（边界、边长、单元编号表）。
    """
    rows = []
    for sample in samples:
        feats = sample["f"]
        rows.append(([float(feats[0]), float(feats[1])][:_D], int(sample["a"])))

    if len(rows) > _MAX_FIT_ROWS:
        stride = (len(rows) + _MAX_FIT_ROWS - 1) // _MAX_FIT_ROWS
        rows = rows[::stride][:_MAX_FIT_ROWS]

    if rows:
        low = [min(row[0][j] for row in rows) for j in range(_D)]
        high = [max(row[0][j] for row in rows) for j in range(_D)]
    else:
        low = [0.0] * _D
        high = [1.0] * _D

    side = _plan_side(len(rows))
    cells = side * side
    bw = _bandwidth(side, len(rows))
    inv_two_bw2 = 1.0 / (2.0 * bw * bw)

    # 样本在连续网格坐标中的位置及其标签。
    positions = []
    actions = []
    for feats, action in rows:
        positions.append((
            _continuous_position(feats[0], low[0], high[0], side),
            _continuous_position(feats[1], low[1], high[1], side),
        ))
        actions.append(action)

    table = [0] * cells
    for key in range(cells):
        # key = cell_dim0 * side + cell_dim1（与 score 的编码一致）；
        # 核中心取该单元的格心。
        cx = key // side + 0.5
        cy = key % side + 0.5
        votes = [0.0] * N_ACTIONS
        for (px, py), action in zip(positions, actions):
            dx = px - cx
            dy = py - cy
            votes[action] += math.exp(-(dx * dx + dy * dy) * inv_two_bw2)
        # 严格大于 + 按编号升序扫描：完全并列时取最小编号，确定性且
        # 与参考实现的 argmin(…, a) 平局约定一致。
        best = 0
        best_vote = -1.0
        for action in range(N_ACTIONS):
            if votes[action] > best_vote:
                best_vote = votes[action]
                best = action
        table[key] = best

    return {"low": low, "high": high, "side": side, "table": table}


def score(model, queries):
    """对每条查询批次返回一个合法配置编号（0..N_ACTIONS-1）。"""
    low = model["low"]
    high = model["high"]
    side = int(model["side"])
    table = model["table"]
    out = []
    for query in queries:
        feats = query["f"]
        key = 0
        for j in range(_D):
            key = key * side + _cell_index(float(feats[j]), low[j], high[j], side)
        action = int(table[key])
        if action < 0 or action >= N_ACTIONS:
            action = 0
        out.append(action)
    return out


def serialize(model):
    """把模型序列化为确定性的、不超过 SIZE_MAX 字节的产物。"""
    side = int(model["side"])
    if not (_MIN_SIDE <= side <= _MAX_SIDE):
        raise ValueError("side out of range")
    table = [int(action) for action in model["table"]]
    if len(table) != side * side:
        raise ValueError("table length mismatch")
    for action in table:
        if not (0 <= action < N_ACTIONS):
            raise ValueError("action id out of range")

    head = _MAGIC + bytes([_VERSION, side])
    ranges = _RANGE.pack(*(list(model["low"]) + list(model["high"])))
    data = head + ranges + _pack_table(table)
    if len(data) > SIZE_MAX:
        raise ValueError("serialized model exceeds byte budget")
    return data


def deserialize(data):
    """从 :func:`serialize` 产出的字节还原模型；布局非法时抛 ValueError。"""
    data = bytes(data)
    if len(data) < _HEADER_LEN + _RANGE.size or data[:3] != _MAGIC:
        raise ValueError("bad model bytes: header")
    version = data[3]
    side = data[4]
    if version != _VERSION or not (_MIN_SIDE <= side <= _MAX_SIDE):
        raise ValueError("bad model bytes: layout")
    cells = side * side
    body_len = (cells * 3 + 7) // 8
    expected_len = _HEADER_LEN + _RANGE.size + body_len
    if len(data) != expected_len:
        raise ValueError("bad model bytes: length")

    values = _RANGE.unpack(data[_HEADER_LEN:_HEADER_LEN + _RANGE.size])
    table = _unpack_table(data[_HEADER_LEN + _RANGE.size:], cells)
    return {
        "low": list(values[:_D]),
        "high": list(values[_D:]),
        "side": side,
        "table": table,
    }
