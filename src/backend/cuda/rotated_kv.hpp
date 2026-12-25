#pragma once
#include <string>

namespace aether {
// One warp owns a 32-element block. XOR partners implement the normalized
// Sylvester transform (upper half = partner - self), also its own inverse.
inline std::string rotated_kv_ptx() {
  const std::string rotate = R"(
    mov.u32 step, 1;
    {
      .reg .pred upper;
    butterfly:
      shfl.sync.bfly.b32 tmp, x, step, 31, 0xffffffff;
      and.b32 idx, lane, step;
      setp.ne.u32 upper, idx, 0;
      @upper neg.f32 x, x;
      add.rn.f32 x, tmp, x;
      shl.b32 step, step, 1;
      setp.lt.u32 upper, step, 32;
      @upper bra butterfly;
      mul.rn.f32 x, x, 0f3e3504f3;
    }
)";
  const std::string load = R"(
    // ptr points to the block. Return one decoded coefficient in y.
    @halfmode mul.wide.u32 off, lane, 2;
    @halfmode add.u64 addr, ptr, off;
    @halfmode ld.global.b16 h, [addr];
    @halfmode cvt.f32.f16 y, h;
    @!halfmode ld.global.b16 h, [ptr];
    @!halfmode cvt.f32.f16 y, h;
    and.b32 idx, lane, 15;
    cvt.u64.u32 off, idx;
    add.u64 addr, ptr, off;
    @!halfmode ld.global.u8 code, [addr+2];
    setp.ge.u32 high, lane, 16;
    @high shr.u32 code, code, 4;
    and.b32 code, code, 15;
    sub.s32 code, code, 8;
    cvt.rn.f32.s32 tmp, code;
    @!halfmode mul.f32 y, y, tmp;
)";
  const std::string generic = R"(
    mov.u32 t, 0;
time_loop:
    mov.u32 g, 0;
    mov.f32 dot, 0f00000000;
group_loop:
    mad.lo.u32 d, g, 32, lane;
    setp.lt.u32 valid, d, hd;
    mul.wide.u32 off, d, 4;
    add.u64 addr, q, off;
    mov.f32 x, 0f00000000;
    @valid ld.global.f32 x, [addr];
    @halfmode bra dot_load;
)" + rotate + R"(
dot_load:
    mul.wide.u32 off, g, stride;
    add.u64 ptr, k, row;
    add.u64 ptr, ptr, off;
)" + load + R"(
    fma.rn.f32 dot, x, y, dot;
    add.u32 g, g, 1;
    setp.lt.u32 p, g, ng;
    @p bra group_loop;
)";
  // Each lane keeps eight transformed query coefficients for the whole
  // sequence. Keep the original FMA chain and butterfly order bit-exact.
  std::string fast = R"(
    .reg .f32 qr<8>;
    .reg .u64 delta_lane;
    mov.u32 g, 0;
cache_query:
    mad.lo.u32 d, g, 32, lane;
    mul.wide.u32 off, d, 4;
    add.u64 addr, q, off;
    ld.global.f32 x, [addr];
)" + rotate;
  for (int i = 0; i < 8; ++i) {
    fast += "    setp.eq.u32 p, g, " + std::to_string(i) + ";\n";
    fast += "    @p mov.f32 qr" + std::to_string(i) + ", x;\n";
  }
  fast += R"(
    add.u32 g, g, 1;
    setp.lt.u32 p, g, 8;
    @p bra cache_query;
    and.b32 idx, lane, 15;
    cvt.u64.u32 delta_lane, idx;
    setp.ge.u32 high, lane, 16;
    mov.u32 t, 0;
time_loop:
    mov.f32 dot, 0f00000000;
    add.u64 ptr, k, row;
    add.u64 addr, ptr, delta_lane;
)";
  // Blocks are 18 bytes apart, so wider aligned vector loads are unsafe.
  // Each half warp reads the same contiguous 16 bytes and shares the scale.
  for (int i = 0; i < 8; ++i) {
    fast += "    ld.global.b16 h, [ptr+" + std::to_string(i * 18) + "];\n";
    fast += "    ld.global.u8 code, [addr+" + std::to_string(i * 18 + 2) + "];\n";
    fast += R"(
    cvt.f32.f16 y, h;
    @high shr.u32 code, code, 4;
    and.b32 code, code, 15;
    sub.s32 code, code, 8;
    cvt.rn.f32.s32 tmp, code;
    mul.f32 y, y, tmp;
)";
    fast += "    fma.rn.f32 dot, qr" + std::to_string(i) + ", y, dot;\n";
  }
  const std::string store = R"(
.visible .entry kv_store_rotated(.param .u64 cache, .param .u64 src,
    .param .u32 base, .param .u32 width, .param .u32 dim, .param .u32 fp16) {
    .reg .u32 lane, step, idx, b, g, hd, ng, d, n, stride, mode, code, other;
    .reg .u64 ptr, addr, off;
    .reg .f32 tmp, x, peak, scale;
    .reg .b16 h;
    .reg .pred valid, p;
    mov.u32 lane, %tid.x;
    mov.u32 b, %ctaid.x;
    mov.u32 g, %ctaid.y;
    ld.param.u32 hd, [dim];
    ld.param.u32 n, [width];
    ld.param.u32 mode, [fp16];
    add.u32 ng, hd, 31;
    shr.u32 ng, ng, 5;
    rem.u32 d, g, ng;
    mad.lo.u32 d, d, 32, lane;
    setp.lt.u32 valid, d, hd;
    div.u32 idx, g, ng;
    mad.lo.u32 idx, idx, hd, d;
    mad.lo.u32 idx, b, n, idx;
    mul.wide.u32 off, idx, 4;
    ld.param.u64 addr, [src];
    add.u64 addr, addr, off;
    mov.f32 x, 0f00000000;
    @valid ld.global.f32 x, [addr];
    ld.param.u32 idx, [base];
    add.u32 b, b, idx;
    mov.u32 stride, %nctaid.y;
    mul.wide.u32 off, b, stride;
    cvt.u64.u32 ptr, g;
    add.u64 off, off, ptr;
    setp.ne.u32 p, mode, 0;
    selp.u32 stride, 64, 18, p;
    cvt.u64.u32 ptr, stride;
    mul.lo.u64 off, off, ptr;
    ld.param.u64 ptr, [cache];
    add.u64 ptr, ptr, off;
    @!p bra pack4;
    mul.wide.u32 off, lane, 2;
    add.u64 ptr, ptr, off;
    cvt.rn.f16.f32 h, x;
    st.global.b16 [ptr], h;
    ret;
pack4:
)" + rotate + R"(
    abs.f32 peak, x;
    mov.u32 step, 16;
peakloop:
    shfl.sync.bfly.b32 tmp, peak, step, 31, 0xffffffff;
    max.f32 peak, peak, tmp;
    shr.u32 step, step, 1;
    setp.ne.u32 p, step, 0;
    @p bra peakloop;
    div.rn.f32 scale, peak, 0f40e00000;
    min.f32 scale, scale, 0f477fe000;
    cvt.rn.f16.f32 h, scale;
    cvt.f32.f16 scale, h;
    setp.eq.u32 p, lane, 0;
    @p st.global.b16 [ptr], h;
    setp.gt.f32 p, scale, 0f00000000;
    mov.u32 code, 0;
    @p div.rn.f32 tmp, x, scale;
    @p cvt.rni.s32.f32 code, tmp;
    min.s32 code, code, 7;
    max.s32 code, code, -7;
    add.u32 code, code, 8;
    shfl.sync.bfly.b32 other, code, 16, 31, 0xffffffff;
    shl.b32 other, other, 4;
    or.b32 code, code, other;
    cvt.u64.u32 off, lane;
    add.u64 ptr, ptr, off;
    setp.lt.u32 p, lane, 16;
    @p st.global.u8 [ptr+2], code;
    ret;
}
)";
  auto attention = [&](bool aq4_256) {
    const std::string name = aq4_256 ? "gqa_rotated_aq4_256" : "gqa_rotated";
    return R"(
// One warp per output group. Online softmax avoids a decoded KV scratch
// buffer. Recompute the dot for each group to keep register use bounded.
.visible .entry )" + name + R"((.param .u64 output, .param .u64 query,
    .param .u64 keys, .param .u64 vals, .param .u32 base,
    .param .u32 nq, .param .u32 nk, .param .u32 dim,
    .param .f32 scale, .param .u32 fp16) {
    .reg .u32 lane, step, idx, gid, og, hd, ng, d, qh, kh, head, stride, mode, code, t, endpos, g;
    .reg .u64 ptr, addr, off, row, k, v, q, o, delta;
    .reg .f32 tmp, x, y, dot, m, nextm, alpha, beta, acc, denom, factor;
    .reg .b16 h;
    .reg .pred valid, p, high, halfmode;
    mov.u32 lane, %tid.x;
    mov.u32 gid, %ctaid.x;
    mov.u32 og, %ctaid.y;
    mov.u32 ng, %nctaid.y;
    ld.param.u32 hd, [dim];
    ld.param.u32 qh, [nq];
    ld.param.u32 kh, [nk];
    ld.param.u32 mode, [fp16];
    ld.param.f32 factor, [scale];
    mul.f32 factor, factor, 0f3fb8aa3b;
    setp.ne.u32 halfmode, mode, 0;
    selp.u32 stride, 64, 18, halfmode;
    div.u32 idx, gid, qh;
    ld.param.u32 endpos, [base];
    add.u32 endpos, endpos, idx;
    rem.u32 head, gid, qh;
    div.u32 idx, qh, kh;
    div.u32 head, head, idx;
    mul.lo.u32 head, head, ng;
    mul.lo.u32 kh, kh, ng;
    mul.wide.u32 delta, kh, stride;
    mul.wide.u32 row, head, stride;
    ld.param.u64 k, [keys];
    ld.param.u64 v, [vals];
    ld.param.u64 q, [query];
    ld.param.u64 o, [output];
    mul.wide.u32 off, gid, hd;
    shl.b64 off, off, 2;
    add.u64 q, q, off;
    add.u64 o, o, off;
    mov.f32 m, 0fff800000;
    mov.f32 acc, 0f00000000;
    mov.f32 denom, 0f00000000;
)" + (aq4_256 ? fast : generic) + R"(
    // Keep this loop intact. Unrolling changed low bits on sm_120.
    mov.u32 step, 16;
sum_loop:
    shfl.sync.bfly.b32 tmp, dot, step, 31, 0xffffffff;
    add.f32 dot, dot, tmp;
    shr.u32 step, step, 1;
    setp.ne.u32 p, step, 0;
    @p bra sum_loop;
    mul.f32 dot, dot, factor;
    max.f32 nextm, m, dot;
    sub.f32 alpha, m, nextm;
    sub.f32 beta, dot, nextm;
    ex2.approx.f32 alpha, alpha;
    ex2.approx.f32 beta, beta;
    mov.f32 m, nextm;
    fma.rn.f32 denom, denom, alpha, beta;
    mul.wide.u32 off, og, stride;
    add.u64 ptr, v, row;
    add.u64 ptr, ptr, off;
)" + load + R"(
    mul.f32 acc, acc, alpha;
    fma.rn.f32 acc, y, beta, acc;
    add.u64 row, row, delta;
    add.u32 t, t, 1;
    setp.le.u32 p, t, endpos;
    @p bra time_loop;
    div.rn.f32 x, acc, denom;
    @halfmode bra write_out;
)" + rotate + R"(
write_out:
    mad.lo.u32 d, og, 32, lane;
    setp.lt.u32 valid, d, hd;
    mul.wide.u32 off, d, 4;
    add.u64 addr, o, off;
    @valid st.global.f32 [addr], x;
    ret;
}
)";
  };
  return store + attention(false) + attention(true);
}
}  // namespace aether
