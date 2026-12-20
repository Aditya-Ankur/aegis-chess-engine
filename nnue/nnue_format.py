"""
nnue_format.py - Single source of truth shared between the C++ engine and Python trainer:
  * the 32-byte training-record layout        (datagen.cpp)
  * AEGISNN1 (legacy 768->H*2->8 SCReLU) and
    AEGISNN2 (king-bucketed, mirrored, runtime H, SCReLU or PairwiseMul SCReLU)
  * AEGISNN3 adds optional attack counts and a two-layer residual network
  * feature indexing, quantisation, file I/O, and exact integer reference evaluation

No torch needed here, only numpy.
"""
import struct
import numpy as np

# ----------------------------------------------------------------------------- constants
BASE_INPUTS = 768
INPUTS = BASE_INPUTS          # AEGISNN1 compatibility alias
OUTPUT_BUCKETS = 8
QA = 255                      # quantisation of the first layer (accumulator)
QB = 64                       # quantisation of the output layer
SCALE = 400                   # network output 1.0 == 400 centipawns
RECORD_BYTES = 32

MAGIC_V1 = b"AEGISNN1"
MAGIC_V2 = b"AEGISNN2"
MAGIC_V3 = b"AEGISNN3"
MAGIC = MAGIC_V1              # legacy alias

HEADER_V1 = struct.Struct("<8sIIIHHiI")   # magic, hidden, inputs, buckets, QA, QB, SCALE, reserved
HEADER_V2 = struct.Struct("<8sIIIHHiHH")  # magic, hidden, inputs, buckets, QA, QB, SCALE, kingBuckets, flags
HEADER = HEADER_V1
assert HEADER_V1.size == 32 and HEADER_V2.size == 32

FLAG_PAIRWISE = 1 << 0
FLAG_MIRROR = 1 << 1
FLAG_THREATS = 1 << 2
FLAG_DEEP = 1 << 3
QH = 4096
CONTACTS = 72


def head_shapes(threats, deep):
    """Ordered, input-major int16 tensors appended after the V2 payload."""
    shapes = {}
    if threats:
        shapes["contacts"] = (CONTACTS, 16 if deep else OUTPUT_BUCKETS)
    if deep:
        shapes.update(w1=(32, 16), b1=(16,), w2=(16, 16), b2=(16,), readout=(16, OUTPUT_BUCKETS))
    return shapes


def attack_geometry():
    """Piece code x source x target. Invalid edges use -1, valid ones store intervening squares."""
    table = np.full((16, 64, 64), -1, dtype=np.int64)
    for a in range(64):
        for b in range(64):
            if a == b:
                continue
            dx, dy = b % 8 - a % 8, b // 8 - a // 8
            if abs(dx) == 1 and abs(dy) == 1:
                table[0 if dy > 0 else 8, a, b] = 0
            if abs(dx * dy) == 2:
                table[[1, 9], a, b] = 0
            if max(abs(dx), abs(dy)) == 1:
                table[[5, 13], a, b] = 0
            if dx and dy and abs(dx) != abs(dy):
                continue
            step = (b - a) // max(abs(dx), abs(dy))
            between = sum(1 << s for s in range(a + step, b, step))
            pt = 2 if dx and dy else 3
            table[[pt, pt + 8, 4, 12], a, b] = between
    return table


ATTACK_GEOMETRY = attack_geometry()


def threat_counts(pieces, stm):
    """Count geometric attacks, including pinned attackers and checks, once per edge."""
    occ = sum(1 << int(s) for s, _, _ in pieces)
    result = np.zeros(CONTACTS, dtype=np.int64)
    for a, c, pt in pieces:
        masks = ATTACK_GEOMETRY[c * 8 + pt, a]
        for b, target_color, victim in pieces:
            if c != target_color and not (int(masks[b]) & occ):
                result[(c ^ stm) * 36 + pt * 6 + victim] += 1
    return result

KING_BUCKETS_V2 = 8
# Must match NNUE::KING_BUCKET_LAYOUT_V2 in nnue.h exactly.
KING_BUCKET_LAYOUT_V2 = (
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 4, 5, 5, 5, 5, 4, 4,
    6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
)

CLIP = 127.0 / QB   # output weights satisfy |w*QB| <= 127 so (v*w) fits in int16
FT_CLIP = 1.98      # FT weights/biases clipped so a sum of 33 of them cannot overflow int16

# ----------------------------------------------------------------------------- records
def read_records(path, max_records=None):
    """Return the file as an (N, 32) uint8 array (memory-mapped, so it is cheap)."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n = raw.shape[0] // RECORD_BYTES
    if max_records is not None:
        n = min(n, max_records)
    return raw[: n * RECORD_BYTES].reshape(n, RECORD_BYTES)


def decode_record(row):
    """One record -> dict(pieces=[(square, colour, type0)], score_white, result_white, stm)."""
    row = bytes(row)
    occ = struct.unpack_from("<Q", row, 0)[0]
    pcs = row[8:24]
    score, result, stm = struct.unpack_from("<hBB", row, 24)
    pieces = []
    i = 0
    for sq in range(64):
        if (occ >> sq) & 1:
            byte = pcs[i >> 1]
            code = (byte >> 4) if (i & 1) else (byte & 15)
            pieces.append((sq, code >> 3, code & 7))      # (square, colour 0/1, type 0..5)
            i += 1
    return dict(pieces=pieces, score_white=score, result_white=result, stm=stm)


def feature_index(persp, colour, type0, sq):
    """AEGISNN1 feature index (no king buckets / no mirroring). Mirrors nnue.h."""
    return (0 if colour == persp else 384) + type0 * 64 + (sq if persp == 0 else sq ^ 56)


def feature_index_v2(persp, colour, type0, sq, ksq, king_buckets=KING_BUCKETS_V2, mirror=True):
    """AEGISNN2 feature index with optional mirrored king buckets. Mirrors nnue.h."""
    rel_k = ksq if persp == 0 else (ksq ^ 56)
    flip = 7 if (mirror and (rel_k & 7) >= 4) else 0
    bucket = KING_BUCKET_LAYOUT_V2[rel_k] if king_buckets > 1 else 0
    rel_sq = (sq if persp == 0 else (sq ^ 56)) ^ flip
    return bucket * BASE_INPUTS + (0 if colour == persp else 384) + type0 * 64 + rel_sq


def bucket_of(num_pieces):
    return min(max((num_pieces - 2) // 4, 0), OUTPUT_BUCKETS - 1)


_PIECE_CHARS = "PNBRQK"


def record_to_fen(rec):
    board = {sq: (c, t) for sq, c, t in rec["pieces"]}
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for f in range(8):
            p = board.get(rank * 8 + f)
            if p is None:
                empty += 1
            else:
                if empty:
                    row += str(empty); empty = 0
                ch = _PIECE_CHARS[p[1]]
                row += ch.lower() if p[0] == 1 else ch
        if empty:
            row += str(empty)
        rows.append(row)
    return "/".join(rows) + (" b" if rec["stm"] else " w") + " - - 0 1"


def fen_to_pieces(fen):
    """Parse a FEN into ([(square, colour, type0)], stm)  (placement + side to move only)."""
    parts = fen.split()
    pieces = []
    for r, row in enumerate(parts[0].split("/")):
        rank, f = 7 - r, 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                pieces.append((rank * 8 + f, 0 if ch.isupper() else 1, _PIECE_CHARS.index(ch.upper())))
                f += 1
    return pieces, (1 if parts[1] == "b" else 0)

# ----------------------------------------------------------------------------- network file
class QuantNet:
    """Integer network exactly as stored in the file."""
    def __init__(self, ft_w, ft_b, out_w, out_b, version=1, king_buckets=1, mirror=False, pairwise=False, head=None):
        self.ft_w = ft_w                  # int16 (inputs, H)
        self.ft_b = ft_b                  # int16 (H,)
        self.out_w = out_w                # int16 (8, H if pairwise else 2H)
        self.out_b = out_b                # int32 (8,)
        self.hidden = int(ft_b.shape[0])
        self.inputs = int(ft_w.shape[0])
        self.version = int(version)
        self.king_buckets = int(king_buckets)
        self.mirror = bool(mirror)
        self.pairwise = bool(pairwise)
        self.head = {} if head is None else head
        self.threats = "contacts" in self.head
        self.deep = "w1" in self.head
        shapes = head_shapes(self.threats, self.deep)
        if (self.version == 3) != bool(shapes) or self.head.keys() != shapes.keys():
            raise ValueError("residual tensors and network version do not match")
        for name, shape in shapes.items():
            if self.head[name].shape != shape:
                raise ValueError(f"incorrect shape for {name}")


def quantize(ft_w, ft_b, out_w, out_b, version=1, king_buckets=1, mirror=False, pairwise=False, head=None):
    """float arrays -> QuantNet."""
    q_ftw = np.round(np.clip(ft_w, -FT_CLIP, FT_CLIP) * QA).astype(np.int16)
    q_ftb = np.round(np.clip(ft_b, -FT_CLIP, FT_CLIP) * QA).astype(np.int16)
    q_ow = np.round(np.clip(out_w, -CLIP, CLIP) * QB).astype(np.int16)
    q_ob = np.round(out_b * (QA * QB)).astype(np.int32)
    q_head = {k: np.round(np.clip(v, -2, 2) * QH).astype(np.int16) for k, v in (head or {}).items()}
    return QuantNet(q_ftw, q_ftb, q_ow, q_ob, version=version, head=q_head,
                    king_buckets=king_buckets, mirror=mirror, pairwise=pairwise)


def write_net(path, net):
    with open(path, "wb") as f:
        if net.version == 1:
            assert net.inputs == BASE_INPUTS and net.king_buckets == 1 and not net.mirror and not net.pairwise
            f.write(HEADER_V1.pack(MAGIC_V1, net.hidden, BASE_INPUTS, OUTPUT_BUCKETS, QA, QB, SCALE, 0))
        elif net.version in (2, 3):
            flags = (FLAG_PAIRWISE if net.pairwise else 0) | (FLAG_MIRROR if net.mirror else 0)
            flags |= (FLAG_THREATS if net.threats else 0) | (FLAG_DEEP if net.deep else 0)
            assert net.king_buckets in (1, KING_BUCKETS_V2)
            assert net.inputs == BASE_INPUTS * net.king_buckets
            assert net.hidden % (32 if net.pairwise else 16) == 0
            magic = MAGIC_V3 if net.version == 3 else MAGIC_V2
            f.write(HEADER_V2.pack(magic, net.hidden, net.inputs, OUTPUT_BUCKETS, QA, QB, SCALE,
                                   net.king_buckets, flags))
        else:
            raise ValueError(f"unsupported version {net.version}")
        f.write(np.ascontiguousarray(net.ft_w, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(net.ft_b, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(net.out_w, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(net.out_b, dtype="<i4").tobytes())
        for key in head_shapes(net.threats, net.deep):
            f.write(np.ascontiguousarray(net.head[key], dtype="<i2").tobytes())


def read_net(path):
    with open(path, "rb") as f:
        raw_h = f.read(32)
        magic = raw_h[:8]
        head = {}
        if magic == MAGIC_V1:
            _, hidden, inputs, buckets, qa, qb, scale, _ = HEADER_V1.unpack(raw_h)
            assert inputs == BASE_INPUTS and buckets == OUTPUT_BUCKETS and (qa, qb, scale) == (QA, QB, SCALE)
            version, king_buckets, mirror, pairwise = 1, 1, False, False
        elif magic in (MAGIC_V2, MAGIC_V3):
            _, hidden, inputs, buckets, qa, qb, scale, king_buckets, flags = HEADER_V2.unpack(raw_h)
            assert king_buckets in (1, KING_BUCKETS_V2)
            assert inputs == BASE_INPUTS * king_buckets and buckets == OUTPUT_BUCKETS and (qa, qb, scale) == (QA, QB, SCALE)
            version = 3 if magic == MAGIC_V3 else 2
            if flags & ~15 or bool(flags & (FLAG_THREATS | FLAG_DEEP)) != (version == 3):
                raise ValueError("invalid NNUE flags")
            pairwise = bool(flags & FLAG_PAIRWISE)
            mirror = bool(flags & FLAG_MIRROR)
        else:
            raise ValueError(f"unknown network magic {magic!r}")
        out_in = hidden if pairwise else 2 * hidden
        ft_w = np.frombuffer(f.read(inputs * hidden * 2), dtype="<i2").reshape(inputs, hidden)
        ft_b = np.frombuffer(f.read(hidden * 2), dtype="<i2")
        out_w = np.frombuffer(f.read(buckets * out_in * 2), dtype="<i2").reshape(buckets, out_in)
        out_b = np.frombuffer(f.read(buckets * 4), dtype="<i4")
        if version == 3:
            for name, shape in head_shapes(flags & FLAG_THREATS, flags & FLAG_DEEP).items():
                head[name] = np.frombuffer(f.read(int(np.prod(shape))*2), dtype="<i2").reshape(shape).copy()
                if np.any(np.abs(head[name].astype(np.int32)) > 2 * QH):
                    raise ValueError("residual parameter out of range")
        if out_b.size != buckets or f.read(1):
            raise ValueError("incorrect network length")
    return QuantNet(ft_w.copy(), ft_b.copy(), out_w.copy(), out_b.copy(),
                    version=version, king_buckets=king_buckets, mirror=mirror, pairwise=pairwise, head=head)


def _trunc_div(a, b):
    """Integer division truncating toward zero, like C++ (Python's // floors)."""
    q = abs(int(a)) // b
    return q if a >= 0 else -q


def evaluate_quantized(net, pieces, stm):
    """Integer reference of the engine's evaluation: centipawns for the side to move."""
    ksq = [None, None]
    for sq, colour, t in pieces:
        if t == 5:
            ksq[colour] = sq
    acc = []
    for persp in (0, 1):
        a = net.ft_b.astype(np.int32).copy()
        if net.version == 1:
            for sq, colour, t in pieces:
                a += net.ft_w[feature_index(persp, colour, t, sq)].astype(np.int32)
        else:
            pk = ksq[persp]
            assert pk is not None, f"missing king for persp {persp}"
            for sq, colour, t in pieces:
                idx = feature_index_v2(persp, colour, t, sq, pk, net.king_buckets, net.mirror)
                a += net.ft_w[idx].astype(np.int32)
        acc.append(a)
    us, them = acc[stm], acc[1 - stm]
    b = bucket_of(len(pieces))
    w = net.out_w[b].astype(np.int64)
    half = net.hidden // 2 if net.pairwise else net.hidden

    if net.pairwise:
        def dot(a, ww):
            v0 = np.clip(a[:half], 0, QA).astype(np.int64)
            v1 = np.clip(a[half:], 0, QA).astype(np.int64)
            return int(((v0 * ww) * v1).sum())
    else:
        def dot(a, ww):
            v = np.clip(a, 0, QA).astype(np.int64)
            return int(((v * ww) * v).sum())

    s = dot(us, w[:half]) + dot(them, w[half:])
    s = _trunc_div(s, QA) + int(net.out_b[b])
    if net.head:
        h = net.head
        extra = threat_counts(pieces, stm) @ h["contacts"] if net.threats else 0
        if net.deep:
            x = np.clip(np.concatenate([us[:16], them[:16]]), 0, QA).astype(np.int64)
            x = np.clip((x @ h["w1"] + QA * (h["b1"].astype(np.int64) + extra)) // QH, 0, QA)
            x = np.clip((x @ h["w2"] + QA * h["b2"].astype(np.int64)) // QH, 0, QA)
            correction = x @ h["readout"][:, b]
        else:
            correction = QA * int(extra[b])
        s += _trunc_div(correction, QH // QB)
    return _trunc_div(s * SCALE, QA * QB)
