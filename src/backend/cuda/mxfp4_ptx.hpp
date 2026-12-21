#pragma once

// One warp per row. Each lane reads one E2M1 code per 17-byte block.
inline constexpr char kMxFp4Ptx[] = R"ptx(
.visible .entry matvec_mxfp4(
    .param .u64 outp, .param .u64 wp, .param .u64 xp,
    .param .u32 rows, .param .u32 cols)
{
    .reg .u64 w, x, y, offset, addr;
    .reg .u32 row, lane, tid, n, blocks, q, shift, e, bits, small, idx;
    .reg .f32 scale, value, acc, input_val, other;
    .reg .pred pred;
    ld.param.u64 w, [wp];
    ld.param.u64 x, [xp];
    ld.param.u64 y, [outp];
    ld.param.u32 n, [rows];
    ld.param.u32 blocks, [cols];
    mov.u32 tid, %tid.x;
    mov.u32 row, %ctaid.x;
    mad.lo.u32 tid, row, 256, tid;
    shr.u32 row, tid, 5;
    setp.ge.u32 pred, row, n;
    @pred ret;
    and.b32 lane, tid, 31;
    shr.u32 blocks, blocks, 5;
    mul.lo.u32 idx, row, blocks;
    mul.wide.u32 offset, idx, 17;
    add.u64 w, w, offset;
    mul.wide.u32 offset, lane, 4;
    add.u64 x, x, offset;
    and.b32 idx, lane, 15;
    cvt.u64.u32 offset, idx;
    shr.u32 shift, lane, 4;
    shl.b32 shift, shift, 2;
    mov.f32 acc, 0f00000000;
mx_loop:
    ld.global.u8 e, [w];
    sub.u32 bits, e, 1;
    shl.b32 bits, bits, 23;
    shl.b32 small, 0x200000, e;
    setp.lt.u32 pred, e, 2;
    selp.b32 bits, small, bits, pred;
    mov.b32 scale, bits;
    add.u64 addr, w, offset;
    ld.global.u8 q, [addr+1];
    shr.u32 q, q, shift;
    and.b32 idx, q, 7;
    shl.b32 idx, idx, 2;
    shr.u32 bits, 0xc8643210, idx;
    and.b32 bits, bits, 15;
    cvt.rn.f32.u32 value, bits;
    and.b32 q, q, 8;
    setp.ne.u32 pred, q, 0;
    @pred neg.f32 value, value;
    mul.rn.f32 value, value, scale;
    ld.global.f32 input_val, [x];
    fma.rn.f32 acc, value, input_val, acc;
    add.u64 x, x, 128;
    add.u64 w, w, 17;
    sub.u32 blocks, blocks, 1;
    setp.ne.u32 pred, blocks, 0;
    @pred bra mx_loop;
    mov.u32 idx, 16;
mx_reduce:
    shfl.sync.down.b32 other, acc, idx, 31, 0xffffffff;
    add.f32 acc, acc, other;
    shr.u32 idx, idx, 1;
    setp.ne.u32 pred, idx, 0;
    @pred bra mx_reduce;
    mul.wide.u32 offset, row, 4;
    add.u64 y, y, offset;
    setp.eq.u32 pred, lane, 0;
    @pred st.global.f32 [y], acc;
    ret;
}
)ptx";
