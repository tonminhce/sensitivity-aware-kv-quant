#!/usr/bin/env python3
"""test-00000-of-00001.parquet -> test.jsonl without a Parquet library (none is installed). Only what this one file uses:
flat required/optional string columns, Snappy or no compression, PLAIN or dictionary encoding, data pages v1."""
import hashlib, json, struct
from pathlib import Path

HERE = Path(__file__).parent
SHA = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"


def varint(b, i):
    out = shift = 0
    while True:
        out |= (b[i] & 127) << shift
        shift, i = shift + 7, i + 1
        if b[i - 1] < 128:
            return out, i


def thrift(b, i, kind=12):
    """Compact protocol: one value of the given type; structs become {field id: value}."""
    if kind in (1, 2):
        return kind == 1, i
    if kind == 3:
        return b[i], i + 1
    if kind in (4, 5, 6):
        n, i = varint(b, i)
        return (n >> 1) ^ -(n & 1), i
    if kind == 7:
        return struct.unpack("<d", b[i : i + 8])[0], i + 8
    if kind == 8:
        n, i = varint(b, i)
        return b[i : i + n], i + n
    if kind in (9, 10):
        n, item, i = b[i] >> 4, b[i] & 15, i + 1
        if n == 15:
            n, i = varint(b, i)
        out = []
        for _ in range(n):
            x, i = thrift(b, i, item)
            out.append(x)
        return out, i
    assert kind == 12, kind
    out, field = {}, 0
    while b[i]:
        delta, item, i = b[i] >> 4, b[i] & 15, i + 1
        if delta:
            field += delta
        else:
            field, i = thrift(b, i, 4)
        out[field], i = thrift(b, i, item)
    return out, i + 1


def snappy(b):
    size, i = varint(b, 0)
    out = bytearray()
    while i < len(b):
        tag, i = b[i], i + 1
        if tag & 3 == 0:
            n = tag >> 2
            if n >= 60:
                k = n - 59
                n, i = int.from_bytes(b[i : i + k], "little"), i + k
            out += b[i : i + n + 1]
            i += n + 1
            continue
        if tag & 3 == 1:
            n, back, i = (tag >> 2 & 7) + 4, (tag >> 5) << 8 | b[i], i + 1
        else:
            k = 2 if tag & 3 == 2 else 4
            n, back, i = (tag >> 2) + 1, int.from_bytes(b[i : i + k], "little"), i + k
        for _ in range(n):
            out.append(out[-back])
    assert len(out) == size
    return bytes(out)


def hybrid(b, i, end, width, count):
    """RLE / bit-packed runs of `count` integers."""
    out = []
    while len(out) < count and i < end:
        head, i = varint(b, i)
        if head & 1:
            n = (head >> 1) * width
            word, i = int.from_bytes(b[i : i + n], "little"), i + n
            out += [word >> (width * j) & ((1 << width) - 1) for j in range((head >> 1) * 8)]
        else:
            n = (width + 7) // 8
            out += [int.from_bytes(b[i : i + n], "little")] * (head >> 1)
            i += n
    return out[:count]


def strings(b, i, count):
    out = []
    for _ in range(count):
        n = int.from_bytes(b[i : i + 4], "little")
        out.append(b[i + 4 : i + 4 + n].decode())
        i += 4 + n
    return out


def column(raw, meta, optional):
    i, out, words, unpack = meta.get(11, meta[9]), [], None, {0: bytes, 1: snappy}[meta[4]]
    while len(out) < meta[5]:
        head, i = thrift(raw, i)
        page, i = unpack(raw[i : i + head[3]]), i + head[3]
        if head[1] == 2:
            words = strings(page, 0, head[7][1])
            continue
        assert head[1] == 0, "data page v1 only"
        count, at = head[5][1], 0
        if optional:
            at = 4 + int.from_bytes(page[:4], "little")
            assert all(hybrid(page, 4, at, 1, count)), "null value"
        if head[5][2] == 0:
            out += strings(page, at, count)
        else:
            out += [words[j] for j in hybrid(page, at + 1, len(page), page[at], count)] if page[at] else [words[0]] * count
    return out


raw = (HERE / "test-00000-of-00001.parquet").read_bytes()
assert hashlib.sha256(raw).hexdigest() == SHA and raw[-4:] == b"PAR1"
footer = thrift(raw, len(raw) - 8 - int.from_bytes(raw[-8:-4], "little"))[0]
optional = {x[4].decode(): x.get(3) == 1 for x in footer[2][1:]}
data = {}
for group in footer[4]:
    for c in group[1]:
        name = c[3][3][0].decode()
        data.setdefault(name, []).extend(column(raw, c[3], optional[name]))
rows = [dict(zip(data, r)) for r in zip(*data.values(), strict=True)]
assert len(rows) == footer[3] == 1319 and all("####" in r["answer"] for r in rows)
(HERE / "test.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(len(rows), "questions, columns", list(data))
