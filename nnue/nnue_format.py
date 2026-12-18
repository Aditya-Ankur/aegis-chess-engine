"""
nnue_format.py - everything that must agree EXACTLY between the engine (C++) and the trainer:
  * the 32-byte training-record layout        (datagen.cpp)
  * the input feature numbering               (nnue.h: featureIndex)
  * the quantisation and the network file     (nnue.cpp: loadNetwork / output)
  * an integer reference implementation of the network, used to verify the engine

No torch needed here, only numpy.
"""
import struct
import numpy as np

# ----------------------------------------------------------------------------- constants
INPUTS = 768
OUTPUT_BUCKETS = 8
QA = 255          # quantisation of the first layer (accumulator)
QB = 64           # quantisation of the output layer
SCALE = 400       # network output 1.0 == 400 centipawns
RECORD_BYTES = 32
MAGIC = b"AEGISNN1"
HEADER = struct.Struct("<8sIIIHHiI")   # magic, hidden, inputs, buckets, QA, QB, SCALE, reserved  (32 bytes)
assert HEADER.size == 32

CLIP = 127.0 / QB   # output weights must satisfy |w*QB| <= 127 (see nnue.cpp: (v*w) must fit in int16)
FT_CLIP = 1.98      # first layer weights/biases are clipped to +-1.98 so that a sum of 33 of them cannot overflow int16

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
    """Input number of a piece seen from perspective `persp` (0 white, 1 black). Mirrors nnue.h."""
    return (0 if colour == persp else 384) + type0 * 64 + (sq if persp == 0 else sq ^ 56)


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
    def __init__(self, ft_w, ft_b, out_w, out_b):
        self.ft_w = ft_w          # int16 (768, H)
        self.ft_b = ft_b          # int16 (H,)
        self.out_w = out_w        # int16 (8, 2H)
        self.out_b = out_b        # int32 (8,)
        self.hidden = ft_b.shape[0]


def quantize(ft_w, ft_b, out_w, out_b):
    """float arrays (ft_w: (768,H), ft_b: (H), out_w: (8,2H), out_b: (8)) -> QuantNet."""
    q_ftw = np.round(np.clip(ft_w, -FT_CLIP, FT_CLIP) * QA).astype(np.int16)
    q_ftb = np.round(np.clip(ft_b, -FT_CLIP, FT_CLIP) * QA).astype(np.int16)
    q_ow = np.round(np.clip(out_w, -CLIP, CLIP) * QB).astype(np.int16)
    q_ob = np.round(out_b * (QA * QB)).astype(np.int32)
    return QuantNet(q_ftw, q_ftb, q_ow, q_ob)


def write_net(path, net):
    with open(path, "wb") as f:
        f.write(HEADER.pack(MAGIC, net.hidden, INPUTS, OUTPUT_BUCKETS, QA, QB, SCALE, 0))
        f.write(np.ascontiguousarray(net.ft_w, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(net.ft_b, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(net.out_w, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(net.out_b, dtype="<i4").tobytes())


def read_net(path):
    with open(path, "rb") as f:
        magic, hidden, inputs, buckets, qa, qb, scale, _ = HEADER.unpack(f.read(HEADER.size))
        assert magic == MAGIC and inputs == INPUTS and buckets == OUTPUT_BUCKETS and (qa, qb, scale) == (QA, QB, SCALE)
        ft_w = np.frombuffer(f.read(INPUTS * hidden * 2), dtype="<i2").reshape(INPUTS, hidden)
        ft_b = np.frombuffer(f.read(hidden * 2), dtype="<i2")
        out_w = np.frombuffer(f.read(buckets * 2 * hidden * 2), dtype="<i2").reshape(buckets, 2 * hidden)
        out_b = np.frombuffer(f.read(buckets * 4), dtype="<i4")
        assert f.read(1) == b""
    return QuantNet(ft_w.copy(), ft_b.copy(), out_w.copy(), out_b.copy())


def _trunc_div(a, b):
    """Integer division truncating toward zero, like C++ (Python's // floors)."""
    q = abs(int(a)) // b
    return q if a >= 0 else -q


def evaluate_quantized(net, pieces, stm):
    """Integer reference of the engine's evaluation: centipawns for the side to move."""
    acc = []
    for persp in (0, 1):
        a = net.ft_b.astype(np.int32).copy()
        for sq, colour, t in pieces:
            a += net.ft_w[feature_index(persp, colour, t, sq)].astype(np.int32)
        acc.append(a)
    us, them = acc[stm], acc[1 - stm]
    b = bucket_of(len(pieces))
    w = net.out_w[b].astype(np.int64)
    h = net.hidden

    def dot(a, ww):
        v = np.clip(a, 0, QA).astype(np.int64)
        return int(((v * ww) * v).sum())          # (v*w) fits in int16 by construction

    s = dot(us, w[:h]) + dot(them, w[h:])
    s = _trunc_div(s, QA) + int(net.out_b[b])
    return _trunc_div(s * SCALE, QA * QB)
