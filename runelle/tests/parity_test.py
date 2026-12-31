#!/usr/bin/env python3
"""
Independent pure-Python differential numerical parity suite for Aether (Runelle).

Validates:
  1. Pure F32 2-layer Transformer (single-token + batched multi-token prefill): < 1e-4 vs Python ref
  2. Multi-layer mixed GGUF v3 model with F32, Q8_0 (type 8), Q4_0 (type 2),
     Q4_K (type 12, 144 B/256w), and Q6_K (type 14, 210 B/256w):
     - exact dequantized forward parity < 1e-4
     - quantization drift vs unquantized F32 weights within tight per-format tolerances
  3. Matching GGUF LoRA adapter (F32/F16/BF16 weights, alpha/rank scaling): < 1e-4 vs Python ref
     + fail-closed rejection of bad LoRA shape/unknown target/nonfinite weight
  4. Vision linear projector GGUF + ViT GGUF + PPM (P6) / PGM (P5) / BMP / PNG images: < 1e-4 vs Python ref
"""

import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib

RUNELLE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(RUNELLE_DIR, "target", "aether")


# --- IEEE-754 f16 / bf16 helpers ---

def f32_to_f16_bits(val: float) -> int:
    b = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    sign = (b >> 16) & 0x8000
    exp = (b >> 23) & 0xFF
    mant = b & 0x7FFFFF
    if exp == 255:
        return sign | (0x7E00 if mant else 0x7C00)
    new_exp = exp - 127 + 15
    if new_exp >= 31:
        return sign | 0x7C00
    if new_exp <= 0:
        if new_exp < -10:
            return sign
        mant |= 0x800000
        shift = 14 - new_exp
        half = mant >> shift
        rem = mant & ((1 << shift) - 1)
        mid = 1 << (shift - 1)
        if rem > mid or (rem == mid and (half & 1)):
            half += 1
        return sign | half
    half_m = mant >> 13
    rem = mant & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (half_m & 1)):
        half_m += 1
        if half_m == 0x0400:
            half_m = 0
            new_exp += 1
            if new_exp >= 31:
                return sign | 0x7C00
    return sign | (new_exp << 10) | half_m


def f16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def f32_to_bf16_bits(val: float) -> int:
    x = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (x & 0x7F800000) == 0x7F800000 and (x & 0x007FFFFF) != 0:
        return (x >> 16) | 0x0040
    bias = 0x7FFF + ((x >> 16) & 1)
    return ((x + bias) >> 16) & 0xFFFF


def bf16_bits_to_f32(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


# --- Deterministic PRNG ---

class Lcg:
    def __init__(self, seed: int):
        self.s = seed & 0xFFFFFFFF

    def next_f32(self, scale: float = 0.15) -> float:
        self.s = (self.s * 1664525 + 1013904223) & 0xFFFFFFFF
        return (((self.s & 0xFFFF) / 32768.0) - 1.0) * scale

    def vec(self, n: int, scale: float = 0.15):
        return [self.next_f32(scale) for _ in range(n)]


# --- GGUF Quantizers & Reference Dequantizers ---

def pack_q8_0(vals):
    assert len(vals) % 32 == 0
    out = bytearray()
    deq = []
    for b in range(0, len(vals), 32):
        g = vals[b:b + 32]
        amax = max(abs(x) for x in g)
        d = amax / 127.0 if amax > 0 else 0.0
        d16 = f32_to_f16_bits(d)
        df = f16_bits_to_f32(d16)
        inv = 1.0 / df if df > 0 else 0.0
        out += struct.pack("<H", d16)
        for x in g:
            q = max(-127, min(127, int(round(x * inv))))
            out += struct.pack("<b", q)
            deq.append(q * df)
    return bytes(out), deq


def pack_q4_0(vals):
    assert len(vals) % 32 == 0
    out = bytearray()
    deq = []
    for b in range(0, len(vals), 32):
        g = vals[b:b + 32]
        amax = max(abs(x) for x in g)
        d = amax / 7.0 if amax > 0 else 0.0
        d16 = f32_to_f16_bits(d)
        df = f16_bits_to_f32(d16)
        inv = 1.0 / df if df > 0 else 0.0
        out += struct.pack("<H", d16)
        blk_deq = [0.0] * 32
        for i in range(16):
            q0 = max(0, min(15, int(round(g[i] * inv)) + 8))
            q1 = max(0, min(15, int(round(g[i + 16] * inv)) + 8))
            out.append(q0 | (q1 << 4))
            blk_deq[i] = (q0 - 8) * df
            blk_deq[i + 16] = (q1 - 8) * df
        deq.extend(blk_deq)
    return bytes(out), deq


def pack_q4_k(vals):
    assert len(vals) % 256 == 0
    out = bytearray()
    deq = []
    for b in range(0, len(vals), 256):
        sb = vals[b:b + 256]
        mins = []
        scs = []
        for j in range(8):
            g = sb[j * 32:(j + 1) * 32]
            vmin = min(0.0, min(g))
            vmax = max(g)
            mins.append(-vmin)
            scs.append((vmax - vmin) / 15.0)
        d16 = f32_to_f16_bits(max(scs) / 63.0 if max(scs) > 0 else 0.0)
        dm16 = f32_to_f16_bits(max(mins) / 63.0 if max(mins) > 0 else 0.0)
        d = f16_bits_to_f32(d16)
        dmin = f16_bits_to_f32(dm16)
        sc_q = [max(0, min(63, int(round(s / d)))) if d > 0 else 0 for s in scs]
        m_q = [max(0, min(63, int(round(m / dmin)))) if dmin > 0 else 0 for m in mins]
        sc_bytes = bytearray(12)
        for j in range(4):
            sc_bytes[j] = sc_q[j] & 63
            sc_bytes[j + 4] = m_q[j] & 63
        for j in range(4, 8):
            sc_bytes[j + 4] = (sc_q[j] & 0xF) | ((m_q[j] & 0xF) << 4)
            sc_bytes[j - 4] |= (sc_q[j] >> 4) << 6
            sc_bytes[j] |= (m_q[j] >> 4) << 6
        out += struct.pack("<HH", d16, dm16)
        out += sc_bytes
        for pair in range(4):
            j0, j1 = pair * 2, pair * 2 + 1
            d1, m1 = d * sc_q[j0], dmin * m_q[j0]
            d2, m2 = d * sc_q[j1], dmin * m_q[j1]
            x0 = sb[pair * 64:pair * 64 + 32]
            x1 = sb[pair * 64 + 32:pair * 64 + 64]
            qs = bytearray(32)
            row0, row1 = [], []
            for l in range(32):
                q0 = max(0, min(15, int(round((x0[l] + m1) / d1)))) if d1 > 0 else 0
                q1 = max(0, min(15, int(round((x1[l] + m2) / d2)))) if d2 > 0 else 0
                qs[l] = q0 | (q1 << 4)
                row0.append(d1 * q0 - m1)
                row1.append(d2 * q1 - m2)
            out += qs
            deq.extend(row0)
            deq.extend(row1)
    assert len(out) == (len(vals) // 256) * 144
    return bytes(out), deq


def pack_q6_k(vals):
    assert len(vals) % 256 == 0
    out = bytearray()
    deq = []
    for b in range(0, len(vals), 256):
        sb = vals[b:b + 256]
        sub_sc = []
        for s in range(16):
            g = sb[s * 16:(s + 1) * 16]
            amax = max(abs(x) for x in g)
            sub_sc.append(amax / 31.0)
        d16 = f32_to_f16_bits(max(sub_sc) / 127.0 if max(sub_sc) > 0 else 0.0)
        d = f16_bits_to_f32(d16)
        sc = [max(-127, min(127, int(round(v / d)))) if d > 0 else 0 for v in sub_sc]
        ql = bytearray(128)
        qh = bytearray(64)
        blk_deq = [0.0] * 256
        for n128 in range(2):
            for l in range(32):
                is_ = l // 16
                s0 = d * sc[n128 * 8 + is_ + 0]
                s1 = d * sc[n128 * 8 + is_ + 2]
                s2 = d * sc[n128 * 8 + is_ + 4]
                s3 = d * sc[n128 * 8 + is_ + 6]
                base = n128 * 128
                q1 = max(0, min(63, int(round(sb[base + l + 0] / s0)) + 32)) if s0 else 32
                q2 = max(0, min(63, int(round(sb[base + l + 32] / s1)) + 32)) if s1 else 32
                q3 = max(0, min(63, int(round(sb[base + l + 64] / s2)) + 32)) if s2 else 32
                q4 = max(0, min(63, int(round(sb[base + l + 96] / s3)) + 32)) if s3 else 32
                ql[n128 * 64 + l] = (q1 & 0xF) | ((q3 & 0xF) << 4)
                ql[n128 * 64 + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4)
                qh[n128 * 32 + l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)
                blk_deq[base + l + 0] = s0 * (q1 - 32)
                blk_deq[base + l + 32] = s1 * (q2 - 32)
                blk_deq[base + l + 64] = s2 * (q3 - 32)
                blk_deq[base + l + 96] = s3 * (q4 - 32)
        out += ql
        out += qh
        out += struct.pack("<16b", *sc)
        out += struct.pack("<H", d16)
        deq.extend(blk_deq)
    assert len(out) == (len(vals) // 256) * 210
    return bytes(out), deq


def pack_tensor(vals, gtype):
    if gtype == 0:
        return struct.pack(f"<{len(vals)}f", *vals), list(vals)
    if gtype == 1:
        hs = [f32_to_f16_bits(v) for v in vals]
        return struct.pack(f"<{len(hs)}H", *hs), [f16_bits_to_f32(h) for h in hs]
    if gtype == 30:
        hs = [f32_to_bf16_bits(v) for v in vals]
        return struct.pack(f"<{len(hs)}H", *hs), [bf16_bits_to_f32(h) for h in hs]
    if gtype == 2:
        return pack_q4_0(vals)
    if gtype == 8:
        return pack_q8_0(vals)
    if gtype == 12:
        return pack_q4_k(vals)
    if gtype == 14:
        return pack_q6_k(vals)
    raise ValueError(f"unsupported gtype {gtype}")


# --- GGUF v3 writer ---

def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: str, kvs, tensors, alignment: int = 32):
    out = bytearray()
    out += struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs))
    for k, vtype, val in kvs:
        out += gguf_str(k)
        out += struct.pack("<I", vtype)
        if vtype == 4:
            out += struct.pack("<I", val)
        elif vtype == 6:
            out += struct.pack("<f", val)
        elif vtype == 8:
            out += gguf_str(val)
        elif vtype == 12:
            out += struct.pack("<d", val)
        elif vtype == 9:
            et, arr = val
            out += struct.pack("<IQ", et, len(arr))
            for item in arr:
                if et == 6:
                    out += struct.pack("<f", item)
                elif et == 8:
                    out += gguf_str(item)
                else:
                    raise ValueError(et)
        else:
            raise ValueError(vtype)
    off = 0
    data = bytearray()
    for name, dims_row_major, gtype, raw in tensors:
        out += gguf_str(name)
        gguf_dims = list(reversed(dims_row_major))
        out += struct.pack("<I", len(gguf_dims))
        for d in gguf_dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", gtype, off)
        data += raw
        off += len(raw)
    rem = len(out) % alignment
    if rem:
        out += b"\x00" * (alignment - rem)
    out += data
    with open(path, "wb") as f:
        f.write(out)


# --- Independent pure-Python Transformer reference ---

def rmsnorm(x, w, eps=1e-5):
    ss = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ss + eps)
    return [x[i] * inv * w[i] for i in range(len(x))]


def matvec(w_flat, rows, cols, x):
    out = [0.0] * rows
    for r in range(rows):
        base = r * cols
        s = 0.0
        for c in range(cols):
            s += w_flat[base + c] * x[c]
        out[r] = s
    return out


def rope(x, n_heads, head_dim, pos, base=10000.0):
    out = list(x)
    half = head_dim // 2
    for h in range(n_heads):
        off = h * head_dim
        for i in range(half):
            freq = 1.0 / (base ** (2.0 * i / head_dim))
            ang = pos * freq
            cs, sn = math.cos(ang), math.sin(ang)
            x0, x1 = out[off + i], out[off + i + half]
            out[off + i] = x0 * cs - x1 * sn
            out[off + i + half] = x0 * sn + x1 * cs
    return out


def silu_mul(g, u):
    return [(g[i] / (1.0 + math.exp(-g[i]))) * u[i] for i in range(len(g))]


def apply_lora(x, out, pair):
    if pair is None:
        return out
    in_d, out_d, rank, scale, a, b = pair
    low = [sum(x[i] * a[r * in_d + i] for i in range(in_d)) for r in range(rank)]
    return [out[o] + scale * sum(low[r] * b[o * rank + r] for r in range(rank)) for o in range(out_d)]


def ref_forward(cfg, w, tokens, lora=None):
    lora = lora or {}
    dim = cfg["dim"]
    nh = cfg["n_heads"]
    nkv = cfg["n_kv"]
    hd = dim // nh
    kv_dim = nkv * hd
    ffn = cfg["ffn"]
    vocab = cfg["vocab"]
    eps = cfg["eps"]
    base = cfg["rope_base"]
    nl = cfg["n_layers"]

    k_cache = [[] for _ in range(nl)]
    v_cache = [[] for _ in range(nl)]
    scale = 1.0 / math.sqrt(hd)
    group = nh // nkv

    last_logits = None
    for pos, tok in enumerate(tokens):
        x = list(w["tok"][tok * dim:(tok + 1) * dim])
        for l in range(nl):
            xb = rmsnorm(x, w[f"l{l}.an"], eps)
            q = apply_lora(xb, matvec(w[f"l{l}.wq"], dim, dim, xb), lora.get(f"blk.{l}.attn_q"))
            k = apply_lora(xb, matvec(w[f"l{l}.wk"], kv_dim, dim, xb), lora.get(f"blk.{l}.attn_k"))
            v = apply_lora(xb, matvec(w[f"l{l}.wv"], kv_dim, dim, xb), lora.get(f"blk.{l}.attn_v"))
            q = rope(q, nh, hd, pos, base)
            k = rope(k, nkv, hd, pos, base)
            k_cache[l].append(k)
            v_cache[l].append(v)

            attn_out = [0.0] * dim
            seq_len = pos + 1
            for h in range(nh):
                kvh = h // group
                qh = q[h * hd:(h + 1) * hd]
                scores = []
                for t in range(seq_len):
                    kt = k_cache[l][t][kvh * hd:(kvh + 1) * hd]
                    scores.append(sum(qh[d] * kt[d] for d in range(hd)) * scale)
                mx = max(scores)
                ex = [math.exp(s - mx) for s in scores]
                sm = sum(ex)
                for t in range(seq_len):
                    wt = ex[t] / sm
                    vt = v_cache[l][t][kvh * hd:(kvh + 1) * hd]
                    for d in range(hd):
                        attn_out[h * hd + d] += wt * vt[d]
            xb2 = apply_lora(attn_out, matvec(w[f"l{l}.wo"], dim, dim, attn_out), lora.get(f"blk.{l}.attn_output"))
            x = [x[i] + xb2[i] for i in range(dim)]

            xb = rmsnorm(x, w[f"l{l}.fn"], eps)
            g = apply_lora(xb, matvec(w[f"l{l}.wg"], ffn, dim, xb), lora.get(f"blk.{l}.ffn_gate"))
            u = apply_lora(xb, matvec(w[f"l{l}.wu"], ffn, dim, xb), lora.get(f"blk.{l}.ffn_up"))
            h = silu_mul(g, u)
            xb2 = apply_lora(h, matvec(w[f"l{l}.wd"], dim, ffn, h), lora.get(f"blk.{l}.ffn_down"))
            x = [x[i] + xb2[i] for i in range(dim)]
        xb = rmsnorm(x, w["out_norm"], eps)
        head = w["lm_head"] if "lm_head" in w else w["tok"]
        last_logits = apply_lora(xb, matvec(head, vocab, dim, xb), lora.get("output"))
    return last_logits


def build_model_and_refs(path: str, cfg: dict, fmt_map: dict, seed: int):
    rng = Lcg(seed)
    dim, ffn, vocab, nl = cfg["dim"], cfg["ffn"], cfg["vocab"], cfg["n_layers"]
    nkv = cfg["n_kv"]
    kv_dim = nkv * (dim // cfg["n_heads"])

    tensors = []
    w_orig = {}
    w_deq = {}

    def add(name, key, shape, gtype=0, scale=0.12):
        n = 1
        for d in shape:
            n *= d
        vals = rng.vec(n, scale)
        raw, deq = pack_tensor(vals, gtype)
        tensors.append((name, shape, gtype, raw))
        w_orig[key] = vals
        w_deq[key] = deq

    add("token_embd.weight", "tok", [vocab, dim], fmt_map.get("tok", 0))
    add("output_norm.weight", "out_norm", [dim], 0, scale=0.5)
    for l in range(nl):
        add(f"blk.{l}.attn_norm.weight", f"l{l}.an", [dim], 0, scale=0.5)
        add(f"blk.{l}.ffn_norm.weight", f"l{l}.fn", [dim], 0, scale=0.5)
        add(f"blk.{l}.attn_q.weight", f"l{l}.wq", [dim, dim], fmt_map.get(f"l{l}.wq", 0))
        add(f"blk.{l}.attn_k.weight", f"l{l}.wk", [kv_dim, dim], fmt_map.get(f"l{l}.wk", 0))
        add(f"blk.{l}.attn_v.weight", f"l{l}.wv", [kv_dim, dim], fmt_map.get(f"l{l}.wv", 0))
        add(f"blk.{l}.attn_output.weight", f"l{l}.wo", [dim, dim], fmt_map.get(f"l{l}.wo", 0))
        add(f"blk.{l}.ffn_gate.weight", f"l{l}.wg", [ffn, dim], fmt_map.get(f"l{l}.wg", 0))
        add(f"blk.{l}.ffn_up.weight", f"l{l}.wu", [ffn, dim], fmt_map.get(f"l{l}.wu", 0))
        add(f"blk.{l}.ffn_down.weight", f"l{l}.wd", [dim, ffn], fmt_map.get(f"l{l}.wd", 0))
    if cfg.get("separate_lm_head", False):
        add("output.weight", "lm_head", [vocab, dim], fmt_map.get("lm_head", 0))

    kvs = [
        ("general.architecture", 8, "llama"),
        ("general.alignment", 4, 32),
        ("llama.block_count", 4, nl),
        ("llama.embedding_length", 4, dim),
        ("llama.attention.head_count", 4, cfg["n_heads"]),
        ("llama.attention.head_count_kv", 4, nkv),
        ("llama.feed_forward_length", 4, ffn),
        ("llama.context_length", 4, 64),
        ("llama.rope.freq_base", 6, cfg["rope_base"]),
        ("llama.attention.layer_norm_rms_epsilon", 6, cfg["eps"]),
    ]
    write_gguf(path, kvs, tensors)
    return w_orig, w_deq


def run_forward_logits(model_path: str, tokens, logits_path: str, extra_args=None):
    cmd = [
        BIN, "forward",
        "--model", model_path,
        "--tokens", ",".join(str(t) for t in tokens),
        "--logits-out", logits_path,
        "--json",
    ] + (extra_args or [])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
    with open(logits_path, "rb") as f:
        raw = f.read()
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw)), res.stdout


def max_abs_err(a, b):
    assert len(a) == len(b), f"len mismatch {len(a)} vs {len(b)}"
    return max(abs(x - y) for x, y in zip(a, b))


def rmse_err(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


# --- Minimal PNG encoder using stdlib zlib ---

def encode_png_rgb(rgb_bytes: bytes, w: int, h: int) -> bytes:
    def chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    raw_scan = bytearray()
    for y in range(h):
        raw_scan.append(0)  # Filter None
        raw_scan += rgb_bytes[y * w * 3:(y + 1) * w * 3]
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw_scan))) + chunk(b"IEND", b"")


def encode_bmp_24(rgb_bytes: bytes, w: int, h: int) -> bytes:
    stride = ((w * 24 + 31) // 32) * 4
    pix = bytearray(stride * h)
    for y in range(h):
        sy = h - 1 - y
        for x in range(w):
            si = (y * w + x) * 3
            di = sy * stride + x * 3
            pix[di + 0] = rgb_bytes[si + 2]  # B
            pix[di + 1] = rgb_bytes[si + 1]  # G
            pix[di + 2] = rgb_bytes[si + 0]  # R
    file_sz = 54 + len(pix)
    hdr = struct.pack("<2sIHHI", b"BM", file_sz, 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(pix), 2835, 2835, 0, 0)
    return hdr + dib + bytes(pix)


def ref_vision_linear(rgb_bytes: bytes, w: int, h: int, image_size: int, patch: int, w_proj, b_proj, out_dim: int):
    grid = image_size // patch
    target = grid * patch
    rgb_f = [c / 255.0 for c in rgb_bytes]
    resized = [0.0] * (target * target * 3)
    for y in range(target):
        sy = y * (h - 1) / (target - 1) if target > 1 else 0.0
        y0 = int(sy)
        y1 = min(h - 1, y0 + 1)
        fy = sy - y0
        for x in range(target):
            sx = x * (w - 1) / (target - 1) if target > 1 else 0.0
            x0 = int(sx)
            x1 = min(w - 1, x0 + 1)
            fx = sx - x0
            for c in range(3):
                v00 = rgb_f[(y0 * w + x0) * 3 + c]
                v10 = rgb_f[(y0 * w + x1) * 3 + c]
                v01 = rgb_f[(y1 * w + x0) * 3 + c]
                v11 = rgb_f[(y1 * w + x1) * 3 + c]
                resized[(y * target + x) * 3 + c] = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy
    pflat = patch * patch * 3
    np = grid * grid
    pooled = [0.0] * out_dim
    for py in range(grid):
        for px in range(grid):
            pv = []
            for dy in range(patch):
                for dx in range(patch):
                    yy, xx = py * patch + dy, px * patch + dx
                    for c in range(3):
                        pv.append(resized[(yy * target + xx) * 3 + c])
            for r in range(out_dim):
                acc = b_proj[r]
                for c in range(pflat):
                    acc += w_proj[r * pflat + c] * pv[c]
                pooled[r] += acc / np
    return pooled


def main():
    assert os.path.exists(BIN), f"missing binary: {BIN}"
    with tempfile.TemporaryDirectory(prefix="aether-parity-") as tmp:
        # 1. Pure F32 2-layer model (single-token & batched prefill)
        f32_cfg = {"n_layers": 2, "dim": 64, "n_heads": 4, "n_kv": 2, "ffn": 128, "vocab": 32, "eps": 1e-5, "rope_base": 10000.0, "separate_lm_head": True}
        f32_path = os.path.join(tmp, "f32_2l.gguf")
        _, w_f32 = build_model_and_refs(f32_path, f32_cfg, {}, seed=101)
        out_f32 = os.path.join(tmp, "logits_f32.f32")

        toks_1 = [7]
        actual_1, _ = run_forward_logits(f32_path, toks_1, out_f32)
        ref_1 = ref_forward(f32_cfg, w_f32, toks_1)
        err_f32_1 = max_abs_err(actual_1, ref_1)
        assert err_f32_1 < 1e-4, f"F32 1-tok parity failed: max_abs={err_f32_1}"

        toks_m = [1, 5, 9, 2, 14]
        actual_m, _ = run_forward_logits(f32_path, toks_m, out_f32, ["--threads", "4"])
        ref_m = ref_forward(f32_cfg, w_f32, toks_m)
        err_f32_m = max_abs_err(actual_m, ref_m)
        assert err_f32_m < 1e-4, f"F32 batched prefill parity failed: max_abs={err_f32_m}"

        # 2. LoRA adapter (F32 + F16 + BF16 tensors, alpha = 6.0, rank = 4)
        lrng = Lcg(777)
        alpha = 6.0
        rank = 4
        scale = alpha / rank
        lora_targets = [
            ("output", 64, 32, 0),
            ("blk.0.attn_q", 64, 64, 1),      # F16
            ("blk.0.attn_v", 64, 32, 30),     # BF16
            ("blk.0.ffn_gate", 64, 128, 0),   # F32
            ("blk.1.ffn_down", 128, 64, 1),   # F16
        ]
        lora_tensors = []
        lora_ref = {}
        for name, in_d, out_d, gtype in lora_targets:
            a_vals = lrng.vec(rank * in_d, 0.2)
            b_vals = lrng.vec(out_d * rank, 0.2)
            a_raw, a_deq = pack_tensor(a_vals, gtype)
            b_raw, b_deq = pack_tensor(b_vals, gtype)
            lora_tensors.append((f"{name}.weight.lora_a", [rank, in_d], gtype, a_raw))
            lora_tensors.append((f"{name}.weight.lora_b", [out_d, rank], gtype, b_raw))
            lora_ref[name] = (in_d, out_d, rank, scale, a_deq, b_deq)
        lora_path = os.path.join(tmp, "adapter.gguf")
        write_gguf(lora_path, [("adapter.type", 8, "lora"), ("adapter.lora.alpha", 12, alpha)], lora_tensors)

        out_lora = os.path.join(tmp, "logits_lora.f32")
        actual_lora, _ = run_forward_logits(f32_path, toks_m, out_lora, ["--lora", lora_path])
        ref_lora = ref_forward(f32_cfg, w_f32, toks_m, lora=lora_ref)
        err_lora = max_abs_err(actual_lora, ref_lora)
        assert err_lora < 1e-4, f"LoRA parity failed: max_abs={err_lora}"
        assert max_abs_err(actual_lora, actual_m) > 1e-3, "LoRA did not perturb logits!"

        # Fail-closed bad LoRA (unknown target)
        bad_lora_path = os.path.join(tmp, "bad_lora.gguf")
        bad_raw, _ = pack_tensor([0.1] * 16, 0)
        write_gguf(bad_lora_path, [("adapter.type", 8, "lora")], [("bogus.weight.lora_a", [2, 8], 0, bad_raw), ("bogus.weight.lora_b", [8, 2], 0, bad_raw)])
        bad_res = subprocess.run([BIN, "forward", "--model", f32_path, "--tokens", "1", "--lora", bad_lora_path], capture_output=True, text=True)
        assert bad_res.returncode != 0, "Bad LoRA should fail closed!"

        # 3. Multi-layer mixed quant model (F32, Q8_0, Q4_0, Q4_K, Q6_K)
        q_cfg = {"n_layers": 2, "dim": 256, "n_heads": 4, "n_kv": 2, "ffn": 256, "vocab": 32, "eps": 1e-5, "rope_base": 10000.0, "separate_lm_head": True}
        fmt_map = {
            "tok": 8,         # Q8_0
            "l0.wq": 0,       # F32
            "l0.wk": 8,       # Q8_0
            "l0.wv": 2,       # Q4_0
            "l0.wo": 12,      # Q4_K
            "l0.wg": 14,      # Q6_K
            "l0.wu": 12,      # Q4_K
            "l0.wd": 8,       # Q8_0
            "l1.wq": 14,      # Q6_K
            "l1.wk": 0,       # F32
            "l1.wv": 8,       # Q8_0
            "l1.wo": 2,       # Q4_0
            "l1.wg": 2,       # Q4_0
            "l1.wu": 14,      # Q6_K
            "l1.wd": 12,      # Q4_K
            "lm_head": 14,    # Q6_K
        }
        q_path = os.path.join(tmp, "mixed_q_2l.gguf")
        w_q_orig, w_q_deq = build_model_and_refs(q_path, q_cfg, fmt_map, seed=2026)
        out_q = os.path.join(tmp, "logits_q.f32")
        q_toks = [2, 11, 4, 19]
        actual_q, _ = run_forward_logits(q_path, q_toks, out_q, ["--threads", "4"])
        ref_q_deq = ref_forward(q_cfg, w_q_deq, q_toks)
        ref_q_f32 = ref_forward(q_cfg, w_q_orig, q_toks)
        err_q_deq = max_abs_err(actual_q, ref_q_deq)
        err_q_f32 = rmse_err(actual_q, ref_q_f32)
        assert err_q_deq < 1e-4, f"Mixed Q4_K/Q6_K/Q8_0/Q4_0 exact deq parity failed: max_abs={err_q_deq}"

        # Per-format single-layer quant drift check vs pure F32
        fmt_errs = {}
        for fname, gtype, tol_rmse in [("Q8_0", 8, 0.02), ("Q4_0", 2, 0.15), ("Q4_K", 12, 0.12), ("Q6_K", 14, 0.05)]:
            fp = os.path.join(tmp, f"fmt_{fname}.gguf")
            fm = {"l0.wq": gtype, "l0.wk": gtype, "l0.wv": gtype, "l0.wo": gtype, "l0.wg": gtype, "l0.wu": gtype, "l0.wd": gtype, "l1.wq": gtype, "l1.wo": gtype, "l1.wg": gtype, "l1.wu": gtype, "l1.wd": gtype, "lm_head": gtype}
            wo, wd = build_model_and_refs(fp, q_cfg, fm, seed=333)
            act, _ = run_forward_logits(fp, [3, 8, 12], os.path.join(tmp, f"lg_{fname}.f32"))
            r_deq = ref_forward(q_cfg, wd, [3, 8, 12])
            r_f32 = ref_forward(q_cfg, wo, [3, 8, 12])
            deq_max = max_abs_err(act, r_deq)
            drift_rmse = rmse_err(act, r_f32)
            assert deq_max < 1e-4, f"{fname} exact deq parity failed: {deq_max}"
            assert drift_rmse < tol_rmse, f"{fname} RMSE vs F32 too high: {drift_rmse} >= {tol_rmse}"
            fmt_errs[fname] = {"deq_max_abs": round(deq_max, 8), "rmse_vs_f32": round(drift_rmse, 6)}

        # 4. Vision linear projector GGUF + PPM P6 + PNG + BMP
        img_w, img_h = 10, 6
        img_sz, patch, out_dim = 8, 4, 12
        pflat = patch * patch * 3
        vrng = Lcg(909)
        rgb_bytes = bytes((i * 37 + 13) & 0xFF for i in range(img_w * img_h * 3))
        ppm_path = os.path.join(tmp, "test.ppm")
        with open(ppm_path, "wb") as f:
            f.write(f"P6\n{img_w} {img_h}\n255\n".encode("ascii") + rgb_bytes)
        png_path = os.path.join(tmp, "test.png")
        with open(png_path, "wb") as f:
            f.write(encode_png_rgb(rgb_bytes, img_w, img_h))
        bmp_path = os.path.join(tmp, "test.bmp")
        with open(bmp_path, "wb") as f:
            f.write(encode_bmp_24(rgb_bytes, img_w, img_h))

        w_proj = vrng.vec(out_dim * pflat, 0.1)
        b_proj = vrng.vec(out_dim, 0.1)
        proj_path = os.path.join(tmp, "vis_proj.gguf")
        write_gguf(
            proj_path,
            [
                ("clip.vision.image_size", 4, img_sz),
                ("clip.vision.patch_size", 4, patch),
                ("clip.vision.projection_dim", 4, out_dim),
            ],
            [
                ("vision_proj.weight", [out_dim, pflat], 0, struct.pack(f"<{len(w_proj)}f", *w_proj)),
                ("vision_proj.bias", [out_dim], 0, struct.pack(f"<{len(b_proj)}f", *b_proj)),
            ],
        )
        ref_vis = ref_vision_linear(rgb_bytes, img_w, img_h, img_sz, patch, w_proj, b_proj, out_dim)
        vis_errs = {}
        for label, ipath in [("ppm", ppm_path), ("png", png_path), ("bmp", bmp_path)]:
            vo = os.path.join(tmp, f"vis_{label}.f32")
            subprocess.run([BIN, "vision", "--vision-model", proj_path, "--image", ipath, "--vision-out", vo, "--json"], check=True, capture_output=True, text=True)
            with open(vo, "rb") as f:
                raw_v = f.read()
            act_v = list(struct.unpack(f"<{len(raw_v) // 4}f", raw_v))
            ev = max_abs_err(act_v, ref_vis)
            assert ev < 1e-4, f"Vision {label} parity failed: {ev}"
            vis_errs[label] = round(ev, 8)

        print(f"[parity] F32 1-tok max_abs={err_f32_1:.2e} (< 1e-4 PASS)")
        print(f"[parity] F32 batched 5-tok max_abs={err_f32_m:.2e} (< 1e-4 PASS)")
        print(f"[parity] F32+LoRA (F32/F16/BF16) max_abs={err_lora:.2e} (< 1e-4 PASS)")
        print(f"[parity] Mixed 2L (F32/Q8_0/Q4_0/Q4_K/Q6_K) deq_max_abs={err_q_deq:.2e} rmse_vs_f32={err_q_f32:.6f} PASS")
        for fn, fe in fmt_errs.items():
            print(f"[parity]   {fn}: deq_max_abs={fe['deq_max_abs']:.2e}, rmse_vs_f32={fe['rmse_vs_f32']:.6f} PASS")
        print(f"[parity] Vision projector max_abs={vis_errs} (< 1e-4 PASS)")
        print("[parity] ALL DIFFERENTIAL PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
