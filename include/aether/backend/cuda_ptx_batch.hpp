#pragma once

namespace aether {

// Extended clean-room PTX 7.5 kernels for Aether 1.0:
// - Direct GGUF Q4_K & Q6_K warp-cooperative matvec (decode)
// - Batched prefill GEMM kernels (up to 8 tokens per weight load) across F32/BF16/F16/AQ8_0/AQ4_0/Q4_K/Q6_K
// - Batched RoPE, bias-add, causal multi-token GQA attention, and Q8_0 quantized KV cache kernels
inline constexpr const char* kAetherCudaBatchPtx = R"ptx(
.version 7.5
.target sm_75
.address_size 64

// -----------------------------------------------------------------------------
// matvec_gguf_q4_k(out, w, x, out_dim, in_dim)
// Q4_K block = 256 elems, 144 bytes:
//   [0..1] f16 d, [2..3] f16 dmin, [4..15] uint8 scales[12], [16..143] uint8 qs[128]
// -----------------------------------------------------------------------------
.visible .entry matvec_gguf_q4_k(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<20>;
    .reg .u32 %r<28>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .f32 %f<12>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_out_dim];
    ld.param.u32 %r2, [p_in_dim];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;             // warp_id
    and.b32 %r5, %r3, 31;            // lane 0..31
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;     // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_Q4K_DONE;

    shr.u32 %r8, %r2, 8;             // num_blocks = in_dim / 256
    mul.lo.u32 %r9, %r8, 144;        // row_bytes
    cvt.u64.u32 %rd4, %r7;
    cvt.u64.u32 %rd5, %r9;
    mul.lo.u64 %rd6, %rd4, %rd5;
    add.u64 %rd2, %rd2, %rd6;        // row ptr

    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;                 // blk b
L_Q4K_BLK:
    setp.ge.u32 %p2, %r10, %r8;
    @%p2 bra L_Q4K_RED;

    mul.lo.u32 %r11, %r10, 144;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd8, %rd2, %rd7;        // blk ptr

    ld.global.b16 %hb1, [%rd8];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f2, %hf1;           // d

    ld.global.b16 %hb2, [%rd8 + 2];
    mov.b16 %hf2, %hb2;
    cvt.f32.f16 %f3, %hf2;           // dmin

    shl.b32 %r12, %r10, 8;           // blk_elem_base = b * 256
    mov.u32 %r13, 0;                 // sb = 0..7
L_Q4K_SB:
    setp.ge.u32 %p2, %r13, 8;
    @%p2 bra L_Q4K_NEXT_BLK;

    // Decode 6-bit sc & m for sub-block sb
    setp.lt.u32 %p3, %r13, 4;
    @%p3 bra L_Q4K_LOW4;
    // sb >= 4: sc = (scales[sb+4] & 0xF) | ((scales[sb-4] >> 6) << 4)
    //          m  = (scales[sb+4] >> 4)  | ((scales[sb] >> 6) << 4)
    add.u32 %r14, %r13, 8;           // 4 + sb + 4
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r15, [%rd9];       // scales[sb+4]
    cvt.u64.u32 %rd10, %r13;         // 4 + (sb - 4) = sb
    add.u64 %rd10, %rd8, %rd10;
    ld.global.u8 %r16, [%rd10];      // scales[sb-4]
    add.u32 %r17, %r13, 4;
    cvt.u64.u32 %rd11, %r17;
    add.u64 %rd11, %rd8, %rd11;
    ld.global.u8 %r18, [%rd11];      // scales[sb]

    and.b32 %r19, %r15, 15;
    shr.u32 %r16, %r16, 6;
    shl.b32 %r16, %r16, 4;
    or.b32 %r19, %r19, %r16;         // sc

    shr.u32 %r20, %r15, 4;
    shr.u32 %r18, %r18, 6;
    shl.b32 %r18, %r18, 4;
    or.b32 %r20, %r20, %r18;         // m
    bra L_Q4K_QVAL;

L_Q4K_LOW4:
    add.u32 %r14, %r13, 4;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r19, [%rd9];
    and.b32 %r19, %r19, 63;          // sc = scales[sb] & 63
    add.u32 %r14, %r13, 8;
    cvt.u64.u32 %rd10, %r14;
    add.u64 %rd10, %rd8, %rd10;
    ld.global.u8 %r20, [%rd10];
    and.b32 %r20, %r20, 63;          // m = scales[sb+4] & 63

L_Q4K_QVAL:
    cvt.rn.f32.u32 %f4, %r19;
    mul.f32 %f4, %f4, %f2;           // d1 = d * sc
    cvt.rn.f32.u32 %f5, %r20;
    mul.f32 %f5, %f5, %f3;           // min1 = dmin * m

    shr.u32 %r21, %r13, 1;           // g = sb >> 1
    and.b32 %r22, %r13, 1;           // hi = sb & 1
    shl.b32 %r23, %r21, 5;           // g * 32
    add.u32 %r23, %r23, %r5;         // g*32 + lane
    add.u32 %r23, %r23, 16;          // + qs offset 16
    cvt.u64.u32 %rd12, %r23;
    add.u64 %rd12, %rd8, %rd12;
    ld.global.u8 %r24, [%rd12];
    shl.b32 %r25, %r22, 2;           // shift = hi * 4
    shr.u32 %r24, %r24, %r25;
    and.b32 %r24, %r24, 15;
    cvt.rn.f32.u32 %f6, %r24;
    mul.f32 %f6, %f6, %f4;
    sub.f32 %f6, %f6, %f5;           // w_val

    shl.b32 %r26, %r13, 5;           // sb * 32
    add.u32 %r26, %r26, %r12;
    add.u32 %r26, %r26, %r5;
    cvt.u64.u32 %rd13, %r26;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd3, %rd13;
    ld.global.f32 %f7, [%rd13];
    fma.rn.f32 %f1, %f6, %f7, %f1;

    add.u32 %r13, %r13, 1;
    bra L_Q4K_SB;

L_Q4K_NEXT_BLK:
    add.u32 %r10, %r10, 1;
    bra L_Q4K_BLK;

L_Q4K_RED:
    shfl.sync.down.b32 %f8, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f8;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_Q4K_DONE;
    shl.b64 %rd14, %rd4, 2;
    add.u64 %rd14, %rd1, %rd14;
    st.global.f32 [%rd14], %f1;
L_Q4K_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// matvec_gguf_q6_k(out, w, x, out_dim, in_dim)
// Q6_K block = 256 elems, 210 bytes:
//   [0..127] ql[128], [128..191] qh[64], [192..207] int8 sc[16], [208..209] f16 d
// -----------------------------------------------------------------------------
.visible .entry matvec_gguf_q6_k(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<22>;
    .reg .u32 %r<28>;
    .reg .s32 %ri<8>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .f32 %f<10>;
    .reg .pred %p<5>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_out_dim];
    ld.param.u32 %r2, [p_in_dim];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;            // lane l = 0..31
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_Q6K_DONE;

    shr.u32 %r8, %r2, 8;
    mul.lo.u32 %r9, %r8, 210;
    cvt.u64.u32 %rd4, %r7;
    cvt.u64.u32 %rd5, %r9;
    mul.lo.u64 %rd6, %rd4, %rd5;
    add.u64 %rd2, %rd2, %rd6;

    shr.u32 %r11, %r5, 4;            // is = l / 16 (0 or 1)
    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;
L_Q6K_BLK:
    setp.ge.u32 %p2, %r10, %r8;
    @%p2 bra L_Q6K_RED;

    mul.lo.u32 %r12, %r10, 210;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd8, %rd2, %rd7;        // blk ptr
    ld.global.b16 %hb1, [%rd8 + 208];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f2, %hf1;           // d

    shl.b32 %r13, %r10, 8;           // blk elem base
    mov.u32 %r14, 0;                 // n128 = 0, 1
L_Q6K_HALF:
    setp.ge.u32 %p2, %r14, 2;
    @%p2 bra L_Q6K_NEXT_BLK;

    mul.lo.u32 %r15, %r14, 64;       // ql off
    mul.lo.u32 %r16, %r14, 32;       // qh off
    add.u32 %r16, %r16, 128;
    mul.lo.u32 %r17, %r14, 8;        // sc off
    add.u32 %r17, %r17, 192;
    add.u32 %r17, %r17, %r11;        // + is

    add.u32 %r18, %r15, %r5;
    cvt.u64.u32 %rd9, %r18;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r19, [%rd9];       // qlp[l]
    ld.global.u8 %r20, [%rd9 + 32];  // qlp[l+32]

    add.u32 %r21, %r16, %r5;
    cvt.u64.u32 %rd10, %r21;
    add.u64 %rd10, %rd8, %rd10;
    ld.global.u8 %r22, [%rd10];      // qhp[l]

    shl.b32 %r23, %r14, 7;           // n128 * 128
    add.u32 %r23, %r23, %r13;
    add.u32 %r23, %r23, %r5;         // elem base for qtr 0

    // qtr 0: (qlp[l] & 0xF) | ((qhp[l] & 3) << 4) - 32, sc[is+0]
    and.b32 %r24, %r19, 15;
    and.b32 %r25, %r22, 3;
    shl.b32 %r25, %r25, 4;
    or.b32 %r24, %r24, %r25;
    sub.s32 %ri1, %r24, 32;
    cvt.rn.f32.s32 %f3, %ri1;
    cvt.u64.u32 %rd11, %r17;
    add.u64 %rd11, %rd8, %rd11;
    ld.global.s8 %ri2, [%rd11];
    cvt.rn.f32.s32 %f4, %ri2;
    mul.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, %f2;
    cvt.u64.u32 %rd12, %r23;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd3, %rd12;
    ld.global.f32 %f5, [%rd12];
    fma.rn.f32 %f1, %f3, %f5, %f1;

    // qtr 1: (qlp[l+32] & 0xF) | (((qhp[l]>>2) & 3) << 4) - 32, sc[is+2]
    and.b32 %r24, %r20, 15;
    shr.u32 %r25, %r22, 2;
    and.b32 %r25, %r25, 3;
    shl.b32 %r25, %r25, 4;
    or.b32 %r24, %r24, %r25;
    sub.s32 %ri1, %r24, 32;
    cvt.rn.f32.s32 %f3, %ri1;
    ld.global.s8 %ri2, [%rd11 + 2];
    cvt.rn.f32.s32 %f4, %ri2;
    mul.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, %f2;
    ld.global.f32 %f5, [%rd12 + 128];
    fma.rn.f32 %f1, %f3, %f5, %f1;

    // qtr 2: (qlp[l] >> 4) | (((qhp[l]>>4) & 3) << 4) - 32, sc[is+4]
    shr.u32 %r24, %r19, 4;
    shr.u32 %r25, %r22, 4;
    and.b32 %r25, %r25, 3;
    shl.b32 %r25, %r25, 4;
    or.b32 %r24, %r24, %r25;
    sub.s32 %ri1, %r24, 32;
    cvt.rn.f32.s32 %f3, %ri1;
    ld.global.s8 %ri2, [%rd11 + 4];
    cvt.rn.f32.s32 %f4, %ri2;
    mul.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, %f2;
    ld.global.f32 %f5, [%rd12 + 256];
    fma.rn.f32 %f1, %f3, %f5, %f1;

    // qtr 3: (qlp[l+32] >> 4) | (((qhp[l]>>6) & 3) << 4) - 32, sc[is+6]
    shr.u32 %r24, %r20, 4;
    shr.u32 %r25, %r22, 6;
    and.b32 %r25, %r25, 3;
    shl.b32 %r25, %r25, 4;
    or.b32 %r24, %r24, %r25;
    sub.s32 %ri1, %r24, 32;
    cvt.rn.f32.s32 %f3, %ri1;
    ld.global.s8 %ri2, [%rd11 + 6];
    cvt.rn.f32.s32 %f4, %ri2;
    mul.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, %f2;
    ld.global.f32 %f5, [%rd12 + 384];
    fma.rn.f32 %f1, %f3, %f5, %f1;

    add.u32 %r14, %r14, 1;
    bra L_Q6K_HALF;

L_Q6K_NEXT_BLK:
    add.u32 %r10, %r10, 1;
    bra L_Q6K_BLK;

L_Q6K_RED:
    shfl.sync.down.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f6;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_Q6K_DONE;
    shl.b64 %rd14, %rd4, 2;
    add.u64 %rd14, %rd1, %rd14;
    st.global.f32 [%rd14], %f1;
L_Q6K_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// Batched auxiliary kernels for prefill (batch <= 8):
// 1. rope_batch_f32(vec, cs_table, base_pos, num_heads, head_dim)
//    Grid: (batch, num_heads, 1), Block: (128, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry rope_batch_f32(
    .param .u64 p_vec,
    .param .u64 p_cs,
    .param .u32 p_base_pos,
    .param .u32 p_heads,
    .param .u32 p_hd
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<16>;
    .reg .f32 %f<10>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_vec];
    ld.param.u64 %rd2, [p_cs];
    ld.param.u32 %r1, [p_base_pos];
    ld.param.u32 %r2, [p_heads];
    ld.param.u32 %r3, [p_hd];

    mov.u32 %r4, %ctaid.x;           // token b
    mov.u32 %r5, %ctaid.y;           // head h
    mov.u32 %r6, %tid.x;             // tid 0..127
    shr.u32 %r7, %r3, 1;             // half = hd / 2

    mul.lo.u32 %r8, %r2, %r3;        // q_dim
    mul.lo.u32 %r9, %r4, %r8;
    mad.lo.u32 %r9, %r5, %r3, %r9;   // head offset in vec
    cvt.u64.u32 %rd3, %r9;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;

    add.u32 %r10, %r1, %r4;          // pos
    mul.lo.u32 %r10, %r10, %r3;
    cvt.u64.u32 %rd4, %r10;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd2, %rd4;        // cs_row

    mov.u32 %r11, %r6;
L_ROPE_B_LOOP:
    setp.ge.u32 %p1, %r11, %r7;
    @%p1 bra L_ROPE_B_DONE;
    add.u32 %r12, %r11, %r7;
    cvt.u64.u32 %rd5, %r11;
    shl.b64 %rd6, %rd5, 2;
    cvt.u64.u32 %rd7, %r12;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd6, %rd3, %rd6;
    add.u64 %rd7, %rd3, %rd7;
    shl.b64 %rd8, %rd5, 3;
    add.u64 %rd8, %rd4, %rd8;

    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];
    ld.global.f32 %f4, [%rd8 + 4];
    mul.f32 %f5, %f1, %f3;
    mul.f32 %f6, %f2, %f4;
    sub.f32 %f7, %f5, %f6;
    mul.f32 %f8, %f2, %f3;
    fma.rn.f32 %f9, %f1, %f4, %f8;
    st.global.f32 [%rd6], %f7;
    st.global.f32 [%rd7], %f9;
    add.u32 %r11, %r11, 128;
    bra L_ROPE_B_LOOP;
L_ROPE_B_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// add_bias_batch_{f32,bf16,f16}(dst, bias, total_elems, dim)
// -----------------------------------------------------------------------------
.visible .entry add_bias_batch_f32(
    .param .u64 p_dst,
    .param .u64 p_bias,
    .param .u32 p_total,
    .param .u32 p_dim
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_bias];
    ld.param.u32 %r1, [p_total];
    ld.param.u32 %r2, [p_dim];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_ABB_F32_DONE;
    rem.u32 %r6, %r5, %r2;
    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;
    cvt.u64.u32 %rd4, %r6; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd2, %rd4;
    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd3], %f1;
L_ABB_F32_DONE:
    ret;
}

.visible .entry add_bias_batch_bf16(
    .param .u64 p_dst,
    .param .u64 p_bias,
    .param .u32 p_total,
    .param .u32 p_dim
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .u16 %rs<2>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_bias];
    ld.param.u32 %r1, [p_total];
    ld.param.u32 %r2, [p_dim];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_ABB_BF16_DONE;
    rem.u32 %r6, %r5, %r2;
    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;
    cvt.u64.u32 %rd4, %r6; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd2, %rd4;
    ld.global.f32 %f1, [%rd3];
    ld.global.u16 %rs1, [%rd4];
    cvt.u32.u16 %r7, %rs1;
    shl.b32 %r7, %r7, 16;
    mov.b32 %f2, %r7;
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd3], %f1;
L_ABB_BF16_DONE:
    ret;
}

.visible .entry add_bias_batch_f16(
    .param .u64 p_dst,
    .param .u64 p_bias,
    .param .u32 p_total,
    .param .u32 p_dim
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .b16 %hb<2>;
    .reg .f16 %hf<2>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_bias];
    ld.param.u32 %r1, [p_total];
    ld.param.u32 %r2, [p_dim];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_ABB_F16_DONE;
    rem.u32 %r6, %r5, %r2;
    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;
    cvt.u64.u32 %rd4, %r6; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd2, %rd4;
    ld.global.f32 %f1, [%rd3];
    ld.global.b16 %hb1, [%rd4];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f2, %hf1;
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd3], %f1;
L_ABB_F16_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// kv_store_q8_0_batch(cache, src, base_pos, kv_dim)
// Grid: (batch, kv_dim / 32, 1), Block: (32, 1, 1)
// Quantizes 32-element KV blocks into Q8_0 (34B: 2B f16 scale + 32B int8)
// -----------------------------------------------------------------------------
.visible .entry kv_store_q8_0_batch(
    .param .u64 p_cache,
    .param .u64 p_src,
    .param .u32 p_base_pos,
    .param .u32 p_kv_dim
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<16>;
    .reg .s32 %ri<4>;
    .reg .b16 %hb<2>;
    .reg .f16 %hf<2>;
    .reg .f32 %f<8>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_cache];
    ld.param.u64 %rd2, [p_src];
    ld.param.u32 %r1, [p_base_pos];
    ld.param.u32 %r2, [p_kv_dim];

    mov.u32 %r3, %ctaid.x;           // token b
    mov.u32 %r4, %ctaid.y;           // blk index in kv_dim/32
    mov.u32 %r5, %tid.x;             // lane 0..31

    mul.lo.u32 %r6, %r3, %r2;
    shl.b32 %r7, %r4, 5;
    add.u32 %r6, %r6, %r7;
    add.u32 %r6, %r6, %r5;
    cvt.u64.u32 %rd3, %r6;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd2, %rd3;
    ld.global.f32 %f1, [%rd3];       // src val

    abs.f32 %f2, %f1;
    shfl.sync.down.b32 %f3, %f2, 16, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.down.b32 %f3, %f2, 8,  31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.down.b32 %f3, %f2, 4,  31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.down.b32 %f3, %f2, 2,  31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.down.b32 %f3, %f2, 1,  31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.idx.b32  %f2, %f2, 0,  31, 0xffffffff; // broadcast amax to all lanes

    mov.f32 %f4, 0f42FE0000;         // 127.0f
    div.rn.f32 %f5, %f2, %f4;        // scale = amax / 127.0f
    cvt.rn.f16.f32 %hf1, %f5;
    cvt.f32.f16 %f5, %hf1;           // exact f16-rounded scale

    add.u32 %r8, %r1, %r3;           // pos
    shr.u32 %r9, %r2, 5;             // blks_per_pos
    mul.lo.u32 %r10, %r9, 34;        // bytes_per_pos
    mul.lo.u32 %r11, %r8, %r10;
    mad.lo.u32 %r11, %r4, 34, %r11;
    cvt.u64.u32 %rd4, %r11;
    add.u64 %rd4, %rd1, %rd4;        // cache block ptr

    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra L_KVQ_QUANT;
    mov.b16 %hb1, %hf1;
    st.global.b16 [%rd4], %hb1;

L_KVQ_QUANT:
    setp.gt.f32 %p1, %f5, 0f00000000;
    @%p1 bra L_KVQ_NZ;
    mov.s32 %ri1, 0;
    bra L_KVQ_STORE;
L_KVQ_NZ:
    div.rn.f32 %f6, %f1, %f5;
    cvt.rni.s32.f32 %ri1, %f6;
    min.s32 %ri1, %ri1, 127;
    max.s32 %ri1, %ri1, -127;
L_KVQ_STORE:
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd5, %rd4, %rd5;
    st.global.s8 [%rd5 + 2], %ri1;
    ret;
}

// -----------------------------------------------------------------------------
// gqa_attention_kv_q8_0(out, q, k_q8, v_q8, scores, s_stride, base_pos, nqh, nkvh, hd, scale)
// Grid: (batch * nqh, 1, 1), Block: (128, 1, 1)
// Supports both decode (batch=1, base_pos=seq_len-1) and causal prefill (batch>=1)!
// -----------------------------------------------------------------------------
.visible .entry gqa_attention_kv_q8_0(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_scores,
    .param .u32 p_s_stride,
    .param .u32 p_base_pos,
    .param .u32 p_qh,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 s_redq[128];
    .shared .align 4 .f32 s_maxq;
    .shared .align 4 .f32 s_invq;
    .reg .u64 %rd<22>;
    .reg .u32 %r<26>;
    .reg .s32 %ri<4>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .f32 %f<14>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_q];
    ld.param.u64 %rd3, [p_k];
    ld.param.u64 %rd4, [p_v];
    ld.param.u64 %rd5, [p_scores];
    ld.param.u32 %r1, [p_s_stride];
    ld.param.u32 %r2, [p_base_pos];
    ld.param.u32 %r3, [p_qh];
    ld.param.u32 %r4, [p_kvh];
    ld.param.u32 %r5, [p_hd];
    ld.param.f32 %f1, [p_scale];

    mov.u32 %r6, %ctaid.x;           // gid = b * nqh + h
    mov.u32 %r7, %tid.x;             // tid 0..127
    div.u32 %r8, %r6, %r3;           // b
    rem.u32 %r9, %r6, %r3;           // h
    div.u32 %r10, %r3, %r4;          // group
    div.u32 %r11, %r9, %r10;         // kv_h
    add.u32 %r12, %r2, %r8;
    add.u32 %r12, %r12, 1;           // causal seq_len = base_pos + b + 1

    // q_head = q + (b*nqh + h) * hd * 4
    mul.lo.u32 %r13, %r6, %r5;
    cvt.u64.u32 %rd6, %r13; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;        // q_head
    add.u64 %rd8, %rd1, %rd6;        // out_head

    mul.lo.u32 %r14, %r6, %r1;
    cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd5, %rd9;        // scores_head

    // Q8_0 stride per pos = (nkvh * hd / 32) * 34; per kv_h offset = (kv_h * hd / 32) * 34
    mul.lo.u32 %r15, %r4, %r5;
    shr.u32 %r15, %r15, 5;
    mul.lo.u32 %r15, %r15, 34;       // kv_pos_bytes
    mul.lo.u32 %r16, %r11, %r5;
    shr.u32 %r16, %r16, 5;
    mul.lo.u32 %r16, %r16, 34;
    cvt.u64.u32 %rd10, %r16;         // kv_head_byte_off

    mov.f32 %f2, 0fFF800000;
    mov.u32 %r17, %r7;
L_GQAQ_P1:
    setp.ge.u32 %p1, %r17, %r12;
    @%p1 bra L_GQAQ_P1_RED;
    mul.lo.u32 %r18, %r17, %r15;
    cvt.u64.u32 %rd11, %r18;
    add.u64 %rd11, %rd3, %rd11;
    add.u64 %rd11, %rd11, %rd10;     // k_head_q8_t

    mov.f32 %f3, 0f00000000;
    mov.u32 %r19, 0;                 // d
L_GQAQ_DOT:
    setp.ge.u32 %p2, %r19, %r5;
    @%p2 bra L_GQAQ_DOT_DONE;
    shr.u32 %r20, %r19, 5;           // blk idx
    and.b32 %r21, %r19, 31;          // off in blk
    mul.lo.u32 %r22, %r20, 34;
    cvt.u64.u32 %rd12, %r22;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.b16 %hb1, [%rd12];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f4, %hf1;
    cvt.u64.u32 %rd13, %r21;
    add.u64 %rd13, %rd12, %rd13;
    ld.global.s8 %ri1, [%rd13 + 2];
    cvt.rn.f32.s32 %f5, %ri1;
    mul.f32 %f5, %f5, %f4;

    cvt.u64.u32 %rd14, %r19; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd7, %rd14;
    ld.global.f32 %f6, [%rd14];
    fma.rn.f32 %f3, %f5, %f6, %f3;
    add.u32 %r19, %r19, 1;
    bra L_GQAQ_DOT;

L_GQAQ_DOT_DONE:
    mul.f32 %f3, %f3, %f1;
    cvt.u64.u32 %rd15, %r17; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd9, %rd15;
    st.global.f32 [%rd15], %f3;
    max.f32 %f2, %f2, %f3;
    add.u32 %r17, %r17, 128;
    bra L_GQAQ_P1;

L_GQAQ_P1_RED:
    mov.u64 %rd16, s_redq;
    cvt.u64.u32 %rd17, %r7; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd16, %rd17;
    st.shared.f32 [%rd18], %f2;
    bar.sync 0;
    mov.u32 %r23, 64;
L_GQAQ_MT:
    setp.eq.u32 %p1, %r23, 0;
    @%p1 bra L_GQAQ_MD;
    setp.ge.u32 %p2, %r7, %r23;
    @%p2 bra L_GQAQ_MN;
    add.u32 %r24, %r7, %r23;
    cvt.u64.u32 %rd19, %r24; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;
    ld.shared.f32 %f4, [%rd18]; ld.shared.f32 %f5, [%rd19];
    max.f32 %f4, %f4, %f5; st.shared.f32 [%rd18], %f4;
L_GQAQ_MN:
    bar.sync 0; shr.u32 %r23, %r23, 1; bra L_GQAQ_MT;
L_GQAQ_MD:
    setp.ne.u32 %p1, %r7, 0; @%p1 bra L_GQAQ_MS;
    ld.shared.f32 %f7, [s_redq]; st.shared.f32 [s_maxq], %f7;
L_GQAQ_MS:
    bar.sync 0; ld.shared.f32 %f7, [s_maxq];

    mov.f32 %f8, 0f00000000;
    mov.u32 %r17, %r7;
L_GQAQ_P2:
    setp.ge.u32 %p1, %r17, %r12;
    @%p1 bra L_GQAQ_P2R;
    cvt.u64.u32 %rd15, %r17; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd9, %rd15;
    ld.global.f32 %f4, [%rd15];
    sub.f32 %f4, %f4, %f7;
    mul.f32 %f4, %f4, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f4;
    st.global.f32 [%rd15], %f4;
    add.f32 %f8, %f8, %f4;
    add.u32 %r17, %r17, 128;
    bra L_GQAQ_P2;

L_GQAQ_P2R:
    st.shared.f32 [%rd18], %f8;
    bar.sync 0;
    mov.u32 %r23, 64;
L_GQAQ_ST:
    setp.eq.u32 %p1, %r23, 0; @%p1 bra L_GQAQ_SD;
    setp.ge.u32 %p2, %r7, %r23; @%p2 bra L_GQAQ_SN;
    add.u32 %r24, %r7, %r23;
    cvt.u64.u32 %rd19, %r24; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;
    ld.shared.f32 %f4, [%rd18]; ld.shared.f32 %f5, [%rd19];
    add.f32 %f4, %f4, %f5; st.shared.f32 [%rd18], %f4;
L_GQAQ_SN:
    bar.sync 0; shr.u32 %r23, %r23, 1; bra L_GQAQ_ST;
L_GQAQ_SD:
    setp.ne.u32 %p1, %r7, 0; @%p1 bra L_GQAQ_SS;
    ld.shared.f32 %f9, [s_redq];
    mov.f32 %f10, 0f3F800000; div.rn.f32 %f9, %f10, %f9;
    st.shared.f32 [s_invq], %f9;
L_GQAQ_SS:
    bar.sync 0; ld.shared.f32 %f9, [s_invq];

    mov.u32 %r19, %r7;
L_GQAQ_DL:
    setp.ge.u32 %p1, %r19, %r5;
    @%p1 bra L_GQAQ_DONE;
    shr.u32 %r20, %r19, 5;
    and.b32 %r21, %r19, 31;
    mul.lo.u32 %r22, %r20, 34;
    mov.f32 %f11, 0f00000000;
    mov.u32 %r25, 0;
L_GQAQ_VL:
    setp.ge.u32 %p2, %r25, %r12;
    @%p2 bra L_GQAQ_VD;
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd9, %rd15;
    ld.global.f32 %f4, [%rd15];

    mul.lo.u32 %r18, %r25, %r15;
    cvt.u64.u32 %rd11, %r18;
    add.u64 %rd11, %rd4, %rd11;
    add.u64 %rd11, %rd11, %rd10;
    cvt.u64.u32 %rd12, %r22;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.b16 %hb1, [%rd12];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f5, %hf1;
    cvt.u64.u32 %rd13, %r21;
    add.u64 %rd13, %rd12, %rd13;
    ld.global.s8 %ri1, [%rd13 + 2];
    cvt.rn.f32.s32 %f6, %ri1;
    mul.f32 %f6, %f6, %f5;
    fma.rn.f32 %f11, %f4, %f6, %f11;
    add.u32 %r25, %r25, 1;
    bra L_GQAQ_VL;

L_GQAQ_VD:
    mul.f32 %f11, %f11, %f9;
    cvt.u64.u32 %rd14, %r19; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd8, %rd14;
    st.global.f32 [%rd14], %f11;
    add.u32 %r19, %r19, 128;
    bra L_GQAQ_DL;

L_GQAQ_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// gqa_attention_prefill_f32(out, q, k_cache, v_cache, scores, s_stride, base_pos, qh, kvh, hd, scale)
// Grid: (batch * qh, 1, 1), Block: (128, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry gqa_attention_prefill_f32(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_scores,
    .param .u32 p_s_stride,
    .param .u32 p_base_pos,
    .param .u32 p_qh,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 s_redp[128];
    .shared .align 4 .f32 s_maxp;
    .shared .align 4 .f32 s_invp;
    .reg .u64 %rd<22>;
    .reg .u32 %r<26>;
    .reg .f32 %f<12>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_q];
    ld.param.u64 %rd3, [p_k];
    ld.param.u64 %rd4, [p_v];
    ld.param.u64 %rd5, [p_scores];
    ld.param.u32 %r1, [p_s_stride];
    ld.param.u32 %r2, [p_base_pos];
    ld.param.u32 %r3, [p_qh];
    ld.param.u32 %r4, [p_kvh];
    ld.param.u32 %r5, [p_hd];
    ld.param.f32 %f1, [p_scale];

    mov.u32 %r6, %ctaid.x;           // gid = b * qh + h
    mov.u32 %r7, %tid.x;
    div.u32 %r8, %r6, %r3;           // b
    rem.u32 %r9, %r6, %r3;           // h
    div.u32 %r10, %r3, %r4;          // group
    div.u32 %r11, %r9, %r10;         // kv_h
    add.u32 %r12, %r2, %r8;
    add.u32 %r12, %r12, 1;           // seq_len = base_pos + b + 1
    mul.lo.u32 %r13, %r4, %r5;       // kv_stride

    mul.lo.u32 %r14, %r6, %r5;
    cvt.u64.u32 %rd6, %r14; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;        // q_head
    add.u64 %rd8, %rd1, %rd6;        // out_head

    mul.lo.u32 %r15, %r6, %r1;
    cvt.u64.u32 %rd9, %r15; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd5, %rd9;        // scores_head

    mul.lo.u32 %r16, %r11, %r5;
    cvt.u64.u32 %rd10, %r16; shl.b64 %rd10, %rd10, 2;

    mov.f32 %f2, 0fFF800000;
    mov.u32 %r17, %r7;
L_GQAP_P1:
    setp.ge.u32 %p1, %r17, %r12;
    @%p1 bra L_GQAP_P1R;
    mul.lo.u32 %r18, %r17, %r13;
    cvt.u64.u32 %rd11, %r18; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11; add.u64 %rd11, %rd11, %rd10;

    mov.f32 %f3, 0f00000000;
    mov.u32 %r19, 0;
L_GQAP_DOT:
    setp.ge.u32 %p2, %r19, %r5;
    @%p2 bra L_GQAP_DD;
    cvt.u64.u32 %rd12, %r19; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd7, %rd12; add.u64 %rd14, %rd11, %rd12;
    ld.global.f32 %f4, [%rd13]; ld.global.f32 %f5, [%rd14];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r19, %r19, 1;
    bra L_GQAP_DOT;
L_GQAP_DD:
    mul.f32 %f3, %f3, %f1;
    cvt.u64.u32 %rd15, %r17; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd9, %rd15;
    st.global.f32 [%rd15], %f3;
    max.f32 %f2, %f2, %f3;
    add.u32 %r17, %r17, 128;
    bra L_GQAP_P1;

L_GQAP_P1R:
    mov.u64 %rd16, s_redp;
    cvt.u64.u32 %rd17, %r7; shl.b64 %rd17, %rd17, 2; add.u64 %rd18, %rd16, %rd17;
    st.shared.f32 [%rd18], %f2; bar.sync 0;
    mov.u32 %r20, 64;
L_GQAP_MT:
    setp.eq.u32 %p1, %r20, 0; @%p1 bra L_GQAP_MD;
    setp.ge.u32 %p2, %r7, %r20; @%p2 bra L_GQAP_MN;
    add.u32 %r21, %r7, %r20; cvt.u64.u32 %rd19, %r21; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;
    ld.shared.f32 %f4, [%rd18]; ld.shared.f32 %f5, [%rd19]; max.f32 %f4, %f4, %f5; st.shared.f32 [%rd18], %f4;
L_GQAP_MN:
    bar.sync 0; shr.u32 %r20, %r20, 1; bra L_GQAP_MT;
L_GQAP_MD:
    setp.ne.u32 %p1, %r7, 0; @%p1 bra L_GQAP_MS;
    ld.shared.f32 %f6, [s_redp]; st.shared.f32 [s_maxp], %f6;
L_GQAP_MS:
    bar.sync 0; ld.shared.f32 %f6, [s_maxp];

    mov.f32 %f7, 0f00000000;
    mov.u32 %r17, %r7;
L_GQAP_P2:
    setp.ge.u32 %p1, %r17, %r12; @%p1 bra L_GQAP_P2R;
    cvt.u64.u32 %rd15, %r17; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd9, %rd15;
    ld.global.f32 %f4, [%rd15];
    sub.f32 %f4, %f4, %f6; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;
    st.global.f32 [%rd15], %f4; add.f32 %f7, %f7, %f4;
    add.u32 %r17, %r17, 128; bra L_GQAP_P2;
L_GQAP_P2R:
    st.shared.f32 [%rd18], %f7; bar.sync 0;
    mov.u32 %r20, 64;
L_GQAP_ST:
    setp.eq.u32 %p1, %r20, 0; @%p1 bra L_GQAP_SD;
    setp.ge.u32 %p2, %r7, %r20; @%p2 bra L_GQAP_SN;
    add.u32 %r21, %r7, %r20; cvt.u64.u32 %rd19, %r21; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;
    ld.shared.f32 %f4, [%rd18]; ld.shared.f32 %f5, [%rd19]; add.f32 %f4, %f4, %f5; st.shared.f32 [%rd18], %f4;
L_GQAP_SN:
    bar.sync 0; shr.u32 %r20, %r20, 1; bra L_GQAP_ST;
L_GQAP_SD:
    setp.ne.u32 %p1, %r7, 0; @%p1 bra L_GQAP_SS;
    ld.shared.f32 %f8, [s_redp]; mov.f32 %f9, 0f3F800000; div.rn.f32 %f8, %f9, %f8;
    st.shared.f32 [s_invp], %f8;
L_GQAP_SS:
    bar.sync 0; ld.shared.f32 %f8, [s_invp];

    mov.u32 %r19, %r7;
L_GQAP_DL:
    setp.ge.u32 %p1, %r19, %r5; @%p1 bra L_GQAP_DONE;
    mov.f32 %f10, 0f00000000;
    mov.u32 %r22, 0;
L_GQAP_VL:
    setp.ge.u32 %p2, %r22, %r12; @%p2 bra L_GQAP_VD;
    cvt.u64.u32 %rd15, %r22; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd9, %rd15;
    ld.global.f32 %f4, [%rd15];
    mul.lo.u32 %r18, %r22, %r13;
    cvt.u64.u32 %rd11, %r18; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd4, %rd11; add.u64 %rd11, %rd11, %rd10;
    cvt.u64.u32 %rd12, %r19; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    ld.global.f32 %f5, [%rd11];
    fma.rn.f32 %f10, %f4, %f5, %f10;
    add.u32 %r22, %r22, 1; bra L_GQAP_VL;
L_GQAP_VD:
    mul.f32 %f10, %f10, %f8;
    cvt.u64.u32 %rd12, %r19; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd8, %rd12;
    st.global.f32 [%rd13], %f10;
    add.u32 %r19, %r19, 128; bra L_GQAP_DL;
L_GQAP_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// Batched GEMM prefill kernels (batch <= 8 tokens processed per single weight load):
// Out[b * out_dim + row] = dot(W[row, :], X[b * in_dim + :]) for b in 0..batch-1
// Supported: gemm_bf16_b8, gemm_f16_b8, gemm_f32_b8, gemm_aq8_0_b8, gemm_aq4_0_b8,
//            gemm_gguf_q4_k_b8, gemm_gguf_q6_k_b8
// -----------------------------------------------------------------------------
.visible .entry gemm_bf16_b8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_batch,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .u16 %rs<2>;
    .reg .f32 %fa<8>, %fx<8>, %fw, %ft;
    .reg .pred %p<12>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_out_dim];
    ld.param.u32 %r3, [p_in_dim];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;             // warp_id
    and.b32 %r6, %r4, 31;            // lane
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r8, %r7, 8, %r5;     // row
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra L_GBF_DONE;

    cvt.u64.u32 %rd4, %r8;
    cvt.u64.u32 %rd5, %r3;
    mul.lo.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd2, %rd2, %rd6;        // weight row ptr
    shl.b64 %rd7, %rd5, 2;           // x row stride in bytes = in_dim * 4

    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000; mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000; mov.f32 %fa7, 0f00000000;

    setp.gt.u32 %p2, %r1, 1; setp.gt.u32 %p3, %r1, 2;
    setp.gt.u32 %p4, %r1, 3; setp.gt.u32 %p5, %r1, 4;
    setp.gt.u32 %p6, %r1, 5; setp.gt.u32 %p7, %r1, 6;
    setp.gt.u32 %p8, %r1, 7;

    mov.u32 %r9, %r6;
L_GBF_LOOP:
    setp.ge.u32 %p9, %r9, %r3;
    @%p9 bra L_GBF_RED;

    cvt.u64.u32 %rd8, %r9;
    shl.b64 %rd9, %rd8, 1; add.u64 %rd9, %rd2, %rd9;
    ld.global.u16 %rs0, [%rd9];
    cvt.u32.u16 %r10, %rs0; shl.b32 %r10, %r10, 16; mov.b32 %fw, %r10;

    shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd3, %rd10;
    ld.global.f32 %fx0, [%rd10]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd10, %rd10, %rd7;
    @%p2 ld.global.f32 %fx1, [%rd10]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd10, %rd10, %rd7;
    @%p3 ld.global.f32 %fx2, [%rd10]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd10, %rd10, %rd7;
    @%p4 ld.global.f32 %fx3, [%rd10]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd10, %rd10, %rd7;
    @%p5 ld.global.f32 %fx4, [%rd10]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd10, %rd10, %rd7;
    @%p6 ld.global.f32 %fx5, [%rd10]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd10, %rd10, %rd7;
    @%p7 ld.global.f32 %fx6, [%rd10]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd10, %rd10, %rd7;
    @%p8 ld.global.f32 %fx7, [%rd10]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;

    add.u32 %r9, %r9, 32;
    bra L_GBF_LOOP;

L_GBF_RED:
    shfl.sync.down.b32 %ft, %fa0, 16, 31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 8,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 4,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 2,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 1,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;

    shfl.sync.down.b32 %ft, %fa1, 16, 31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 8,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 4,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 2,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 1,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;

    shfl.sync.down.b32 %ft, %fa2, 16, 31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 8,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 4,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 2,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 1,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;

    shfl.sync.down.b32 %ft, %fa3, 16, 31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 8,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 4,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 2,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 1,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;

    shfl.sync.down.b32 %ft, %fa4, 16, 31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 8,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 4,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 2,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 1,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;

    shfl.sync.down.b32 %ft, %fa5, 16, 31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 8,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 4,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 2,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 1,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;

    shfl.sync.down.b32 %ft, %fa6, 16, 31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 8,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 4,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 2,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 1,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;

    shfl.sync.down.b32 %ft, %fa7, 16, 31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 8,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 4,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 2,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 1,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;

    setp.ne.u32 %p9, %r6, 0;
    @%p9 bra L_GBF_DONE;

    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2; // out row stride = out_dim * 4
    shl.b64 %rd12, %rd4, 2; add.u64 %rd12, %rd1, %rd12;
    st.global.f32 [%rd12], %fa0;
    @%p2 add.u64 %rd12, %rd12, %rd11; @%p2 st.global.f32 [%rd12], %fa1;
    @%p3 add.u64 %rd12, %rd12, %rd11; @%p3 st.global.f32 [%rd12], %fa2;
    @%p4 add.u64 %rd12, %rd12, %rd11; @%p4 st.global.f32 [%rd12], %fa3;
    @%p5 add.u64 %rd12, %rd12, %rd11; @%p5 st.global.f32 [%rd12], %fa4;
    @%p6 add.u64 %rd12, %rd12, %rd11; @%p6 st.global.f32 [%rd12], %fa5;
    @%p7 add.u64 %rd12, %rd12, %rd11; @%p7 st.global.f32 [%rd12], %fa6;
    @%p8 add.u64 %rd12, %rd12, %rd11; @%p8 st.global.f32 [%rd12], %fa7;
L_GBF_DONE:
    ret;
}

.visible .entry gemm_aq8_0_b8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_batch,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .b16 %hb<2>;
    .reg .f16 %hf<2>;
    .reg .s32 %ri<2>;
    .reg .f32 %fa<8>, %fx<8>, %fw, %fs, %ft;
    .reg .pred %p<12>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_out_dim];
    ld.param.u32 %r3, [p_in_dim];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r8, %r7, 8, %r5;
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra L_GA8_DONE;

    shr.u32 %r9, %r3, 5;
    mul.lo.u32 %r10, %r9, 34;
    cvt.u64.u32 %rd4, %r8;
    cvt.u64.u32 %rd5, %r10;
    mul.lo.u64 %rd6, %rd4, %rd5;
    add.u64 %rd2, %rd2, %rd6;

    cvt.u64.u32 %rd7, %r3;
    shl.b64 %rd7, %rd7, 2;

    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000; mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000; mov.f32 %fa7, 0f00000000;

    setp.gt.u32 %p2, %r1, 1; setp.gt.u32 %p3, %r1, 2;
    setp.gt.u32 %p4, %r1, 3; setp.gt.u32 %p5, %r1, 4;
    setp.gt.u32 %p6, %r1, 5; setp.gt.u32 %p7, %r1, 6;
    setp.gt.u32 %p8, %r1, 7;

    mov.u32 %r11, 0;
L_GA8_BLK:
    setp.ge.u32 %p9, %r11, %r9;
    @%p9 bra L_GA8_RED;

    mul.lo.u32 %r12, %r11, 34;
    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.b16 %hb0, [%rd8];
    mov.b16 %hf0, %hb0;
    cvt.f32.f16 %fs, %hf0;

    cvt.u64.u32 %rd9, %r6;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.s8 %ri0, [%rd9 + 2];
    cvt.rn.f32.s32 %fw, %ri0;
    mul.f32 %fw, %fw, %fs;

    shl.b32 %r13, %r11, 5;
    add.u32 %r13, %r13, %r6;
    cvt.u64.u32 %rd10, %r13;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;

    ld.global.f32 %fx0, [%rd10]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd10, %rd10, %rd7;
    @%p2 ld.global.f32 %fx1, [%rd10]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd10, %rd10, %rd7;
    @%p3 ld.global.f32 %fx2, [%rd10]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd10, %rd10, %rd7;
    @%p4 ld.global.f32 %fx3, [%rd10]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd10, %rd10, %rd7;
    @%p5 ld.global.f32 %fx4, [%rd10]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd10, %rd10, %rd7;
    @%p6 ld.global.f32 %fx5, [%rd10]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd10, %rd10, %rd7;
    @%p7 ld.global.f32 %fx6, [%rd10]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd10, %rd10, %rd7;
    @%p8 ld.global.f32 %fx7, [%rd10]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;

    add.u32 %r11, %r11, 1;
    bra L_GA8_BLK;

L_GA8_RED:
    shfl.sync.down.b32 %ft, %fa0, 16, 31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 8,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 4,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 2,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 1,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;

    shfl.sync.down.b32 %ft, %fa1, 16, 31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 8,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 4,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 2,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 1,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;

    shfl.sync.down.b32 %ft, %fa2, 16, 31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 8,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 4,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 2,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 1,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;

    shfl.sync.down.b32 %ft, %fa3, 16, 31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 8,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 4,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 2,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 1,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;

    shfl.sync.down.b32 %ft, %fa4, 16, 31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 8,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 4,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 2,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 1,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;

    shfl.sync.down.b32 %ft, %fa5, 16, 31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 8,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 4,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 2,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 1,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;

    shfl.sync.down.b32 %ft, %fa6, 16, 31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 8,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 4,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 2,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 1,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;

    shfl.sync.down.b32 %ft, %fa7, 16, 31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 8,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 4,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 2,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 1,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;

    setp.ne.u32 %p9, %r6, 0;
    @%p9 bra L_GA8_DONE;

    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;
    shl.b64 %rd12, %rd4, 2; add.u64 %rd12, %rd1, %rd12;
    st.global.f32 [%rd12], %fa0;
    @%p2 add.u64 %rd12, %rd12, %rd11; @%p2 st.global.f32 [%rd12], %fa1;
    @%p3 add.u64 %rd12, %rd12, %rd11; @%p3 st.global.f32 [%rd12], %fa2;
    @%p4 add.u64 %rd12, %rd12, %rd11; @%p4 st.global.f32 [%rd12], %fa3;
    @%p5 add.u64 %rd12, %rd12, %rd11; @%p5 st.global.f32 [%rd12], %fa4;
    @%p6 add.u64 %rd12, %rd12, %rd11; @%p6 st.global.f32 [%rd12], %fa5;
    @%p7 add.u64 %rd12, %rd12, %rd11; @%p7 st.global.f32 [%rd12], %fa6;
    @%p8 add.u64 %rd12, %rd12, %rd11; @%p8 st.global.f32 [%rd12], %fa7;
L_GA8_DONE:
    ret;
}

.visible .entry gemm_aq4_0_b8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_batch,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<20>;
    .reg .b16 %hb<2>;
    .reg .f16 %hf<2>;
    .reg .s32 %ri<2>;
    .reg .f32 %fa<8>, %fx<8>, %fw, %fs, %ft;
    .reg .pred %p<12>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_out_dim];
    ld.param.u32 %r3, [p_in_dim];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r8, %r7, 8, %r5;
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra L_GA4_DONE;

    shr.u32 %r9, %r3, 5;
    mul.lo.u32 %r10, %r9, 18;
    cvt.u64.u32 %rd4, %r8;
    cvt.u64.u32 %rd5, %r10;
    mul.lo.u64 %rd6, %rd4, %rd5;
    add.u64 %rd2, %rd2, %rd6;

    cvt.u64.u32 %rd7, %r3;
    shl.b64 %rd7, %rd7, 2;

    and.b32 %r14, %r6, 15;
    shr.u32 %r15, %r6, 4;
    shl.b32 %r15, %r15, 2;

    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000; mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000; mov.f32 %fa7, 0f00000000;

    setp.gt.u32 %p2, %r1, 1; setp.gt.u32 %p3, %r1, 2;
    setp.gt.u32 %p4, %r1, 3; setp.gt.u32 %p5, %r1, 4;
    setp.gt.u32 %p6, %r1, 5; setp.gt.u32 %p7, %r1, 6;
    setp.gt.u32 %p8, %r1, 7;

    mov.u32 %r11, 0;
L_GA4_BLK:
    setp.ge.u32 %p9, %r11, %r9;
    @%p9 bra L_GA4_RED;

    mul.lo.u32 %r12, %r11, 18;
    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.b16 %hb0, [%rd8];
    mov.b16 %hf0, %hb0;
    cvt.f32.f16 %fs, %hf0;

    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r16, [%rd9 + 2];
    shr.u32 %r16, %r16, %r15;
    and.b32 %r16, %r16, 15;
    sub.s32 %ri0, %r16, 8;
    cvt.rn.f32.s32 %fw, %ri0;
    mul.f32 %fw, %fw, %fs;

    shl.b32 %r13, %r11, 5;
    add.u32 %r13, %r13, %r6;
    cvt.u64.u32 %rd10, %r13;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;

    ld.global.f32 %fx0, [%rd10]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd10, %rd10, %rd7;
    @%p2 ld.global.f32 %fx1, [%rd10]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd10, %rd10, %rd7;
    @%p3 ld.global.f32 %fx2, [%rd10]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd10, %rd10, %rd7;
    @%p4 ld.global.f32 %fx3, [%rd10]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd10, %rd10, %rd7;
    @%p5 ld.global.f32 %fx4, [%rd10]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd10, %rd10, %rd7;
    @%p6 ld.global.f32 %fx5, [%rd10]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd10, %rd10, %rd7;
    @%p7 ld.global.f32 %fx6, [%rd10]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd10, %rd10, %rd7;
    @%p8 ld.global.f32 %fx7, [%rd10]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;

    add.u32 %r11, %r11, 1;
    bra L_GA4_BLK;

L_GA4_RED:
    shfl.sync.down.b32 %ft, %fa0, 16, 31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 8,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 4,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 2,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 1,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;

    shfl.sync.down.b32 %ft, %fa1, 16, 31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 8,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 4,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 2,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 1,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;

    shfl.sync.down.b32 %ft, %fa2, 16, 31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 8,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 4,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 2,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 1,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;

    shfl.sync.down.b32 %ft, %fa3, 16, 31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 8,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 4,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 2,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 1,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;

    shfl.sync.down.b32 %ft, %fa4, 16, 31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 8,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 4,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 2,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 1,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;

    shfl.sync.down.b32 %ft, %fa5, 16, 31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 8,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 4,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 2,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 1,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;

    shfl.sync.down.b32 %ft, %fa6, 16, 31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 8,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 4,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 2,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 1,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;

    shfl.sync.down.b32 %ft, %fa7, 16, 31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 8,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 4,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 2,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 1,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;

    setp.ne.u32 %p9, %r6, 0;
    @%p9 bra L_GA4_DONE;

    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;
    shl.b64 %rd12, %rd4, 2; add.u64 %rd12, %rd1, %rd12;
    st.global.f32 [%rd12], %fa0;
    @%p2 add.u64 %rd12, %rd12, %rd11; @%p2 st.global.f32 [%rd12], %fa1;
    @%p3 add.u64 %rd12, %rd12, %rd11; @%p3 st.global.f32 [%rd12], %fa2;
    @%p4 add.u64 %rd12, %rd12, %rd11; @%p4 st.global.f32 [%rd12], %fa3;
    @%p5 add.u64 %rd12, %rd12, %rd11; @%p5 st.global.f32 [%rd12], %fa4;
    @%p6 add.u64 %rd12, %rd12, %rd11; @%p6 st.global.f32 [%rd12], %fa5;
    @%p7 add.u64 %rd12, %rd12, %rd11; @%p7 st.global.f32 [%rd12], %fa6;
    @%p8 add.u64 %rd12, %rd12, %rd11; @%p8 st.global.f32 [%rd12], %fa7;
L_GA4_DONE:
    ret;
}

.visible .entry gemm_f32_b8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_batch,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .f32 %fa<8>, %fx<8>, %fw, %ft;
    .reg .pred %p<12>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_out_dim];
    ld.param.u32 %r3, [p_in_dim];

    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x; mad.lo.u32 %r8, %r7, 8, %r5;
    setp.ge.u32 %p1, %r8, %r2; @%p1 bra L_GF32_DONE;

    cvt.u64.u32 %rd4, %r8; cvt.u64.u32 %rd5, %r3;
    mul.lo.u64 %rd6, %rd4, %rd5; shl.b64 %rd6, %rd6, 2; add.u64 %rd2, %rd2, %rd6;
    shl.b64 %rd7, %rd5, 2;

    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000; mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000; mov.f32 %fa7, 0f00000000;
    setp.gt.u32 %p2, %r1, 1; setp.gt.u32 %p3, %r1, 2;
    setp.gt.u32 %p4, %r1, 3; setp.gt.u32 %p5, %r1, 4;
    setp.gt.u32 %p6, %r1, 5; setp.gt.u32 %p7, %r1, 6;
    setp.gt.u32 %p8, %r1, 7;

    mov.u32 %r9, %r6;
L_GF32_LOOP:
    setp.ge.u32 %p9, %r9, %r3; @%p9 bra L_GF32_RED;
    cvt.u64.u32 %rd8, %r9; shl.b64 %rd9, %rd8, 2;
    add.u64 %rd10, %rd2, %rd9; ld.global.f32 %fw, [%rd10];
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %fx0, [%rd10]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd10, %rd10, %rd7; @%p2 ld.global.f32 %fx1, [%rd10]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd10, %rd10, %rd7; @%p3 ld.global.f32 %fx2, [%rd10]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd10, %rd10, %rd7; @%p4 ld.global.f32 %fx3, [%rd10]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd10, %rd10, %rd7; @%p5 ld.global.f32 %fx4, [%rd10]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd10, %rd10, %rd7; @%p6 ld.global.f32 %fx5, [%rd10]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd10, %rd10, %rd7; @%p7 ld.global.f32 %fx6, [%rd10]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd10, %rd10, %rd7; @%p8 ld.global.f32 %fx7, [%rd10]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;
    add.u32 %r9, %r9, 32; bra L_GF32_LOOP;

L_GF32_RED:
    shfl.sync.down.b32 %ft, %fa0, 16, 31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 8,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 4,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 2,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 1,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;

    shfl.sync.down.b32 %ft, %fa1, 16, 31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 8,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 4,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 2,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 1,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;

    shfl.sync.down.b32 %ft, %fa2, 16, 31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 8,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 4,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 2,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 1,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;

    shfl.sync.down.b32 %ft, %fa3, 16, 31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 8,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 4,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 2,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 1,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;

    shfl.sync.down.b32 %ft, %fa4, 16, 31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 8,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 4,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 2,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 1,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;

    shfl.sync.down.b32 %ft, %fa5, 16, 31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 8,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 4,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 2,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 1,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;

    shfl.sync.down.b32 %ft, %fa6, 16, 31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 8,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 4,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 2,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 1,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;

    shfl.sync.down.b32 %ft, %fa7, 16, 31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 8,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 4,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 2,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 1,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;

    setp.ne.u32 %p9, %r6, 0; @%p9 bra L_GF32_DONE;
    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;
    shl.b64 %rd12, %rd4, 2; add.u64 %rd12, %rd1, %rd12;
    st.global.f32 [%rd12], %fa0;
    @%p2 add.u64 %rd12, %rd12, %rd11; @%p2 st.global.f32 [%rd12], %fa1;
    @%p3 add.u64 %rd12, %rd12, %rd11; @%p3 st.global.f32 [%rd12], %fa2;
    @%p4 add.u64 %rd12, %rd12, %rd11; @%p4 st.global.f32 [%rd12], %fa3;
    @%p5 add.u64 %rd12, %rd12, %rd11; @%p5 st.global.f32 [%rd12], %fa4;
    @%p6 add.u64 %rd12, %rd12, %rd11; @%p6 st.global.f32 [%rd12], %fa5;
    @%p7 add.u64 %rd12, %rd12, %rd11; @%p7 st.global.f32 [%rd12], %fa6;
    @%p8 add.u64 %rd12, %rd12, %rd11; @%p8 st.global.f32 [%rd12], %fa7;
L_GF32_DONE:
    ret;
}

.visible .entry gemm_f16_b8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_batch,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .b16 %hb<2>;
    .reg .f16 %hf<2>;
    .reg .f32 %fa<8>, %fx<8>, %fw, %ft;
    .reg .pred %p<12>;

    ld.param.u64 %rd1, [p_out]; ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_batch]; ld.param.u32 %r2, [p_out_dim]; ld.param.u32 %r3, [p_in_dim];

    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x; mad.lo.u32 %r8, %r7, 8, %r5;
    setp.ge.u32 %p1, %r8, %r2; @%p1 bra L_GF16_DONE;

    cvt.u64.u32 %rd4, %r8; cvt.u64.u32 %rd5, %r3;
    mul.lo.u64 %rd6, %rd4, %rd5; shl.b64 %rd6, %rd6, 1; add.u64 %rd2, %rd2, %rd6;
    shl.b64 %rd7, %rd5, 2;

    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000; mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000; mov.f32 %fa7, 0f00000000;
    setp.gt.u32 %p2, %r1, 1; setp.gt.u32 %p3, %r1, 2;
    setp.gt.u32 %p4, %r1, 3; setp.gt.u32 %p5, %r1, 4;
    setp.gt.u32 %p6, %r1, 5; setp.gt.u32 %p7, %r1, 6;
    setp.gt.u32 %p8, %r1, 7;

    mov.u32 %r9, %r6;
L_GF16_LOOP:
    setp.ge.u32 %p9, %r9, %r3; @%p9 bra L_GF16_RED;
    cvt.u64.u32 %rd8, %r9; shl.b64 %rd9, %rd8, 1; add.u64 %rd9, %rd2, %rd9;
    ld.global.b16 %hb0, [%rd9]; mov.b16 %hf0, %hb0; cvt.f32.f16 %fw, %hf0;
    shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd3, %rd10;
    ld.global.f32 %fx0, [%rd10]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd10, %rd10, %rd7; @%p2 ld.global.f32 %fx1, [%rd10]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd10, %rd10, %rd7; @%p3 ld.global.f32 %fx2, [%rd10]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd10, %rd10, %rd7; @%p4 ld.global.f32 %fx3, [%rd10]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd10, %rd10, %rd7; @%p5 ld.global.f32 %fx4, [%rd10]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd10, %rd10, %rd7; @%p6 ld.global.f32 %fx5, [%rd10]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd10, %rd10, %rd7; @%p7 ld.global.f32 %fx6, [%rd10]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd10, %rd10, %rd7; @%p8 ld.global.f32 %fx7, [%rd10]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;
    add.u32 %r9, %r9, 32; bra L_GF16_LOOP;

L_GF16_RED:
    shfl.sync.down.b32 %ft, %fa0, 16, 31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 8,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 4,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 2,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.down.b32 %ft, %fa0, 1,  31, 0xffffffff; add.f32 %fa0, %fa0, %ft;

    shfl.sync.down.b32 %ft, %fa1, 16, 31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 8,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 4,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 2,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.down.b32 %ft, %fa1, 1,  31, 0xffffffff; add.f32 %fa1, %fa1, %ft;

    shfl.sync.down.b32 %ft, %fa2, 16, 31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 8,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 4,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 2,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.down.b32 %ft, %fa2, 1,  31, 0xffffffff; add.f32 %fa2, %fa2, %ft;

    shfl.sync.down.b32 %ft, %fa3, 16, 31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 8,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 4,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 2,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.down.b32 %ft, %fa3, 1,  31, 0xffffffff; add.f32 %fa3, %fa3, %ft;

    shfl.sync.down.b32 %ft, %fa4, 16, 31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 8,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 4,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 2,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;
    shfl.sync.down.b32 %ft, %fa4, 1,  31, 0xffffffff; add.f32 %fa4, %fa4, %ft;

    shfl.sync.down.b32 %ft, %fa5, 16, 31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 8,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 4,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 2,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;
    shfl.sync.down.b32 %ft, %fa5, 1,  31, 0xffffffff; add.f32 %fa5, %fa5, %ft;

    shfl.sync.down.b32 %ft, %fa6, 16, 31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 8,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 4,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 2,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;
    shfl.sync.down.b32 %ft, %fa6, 1,  31, 0xffffffff; add.f32 %fa6, %fa6, %ft;

    shfl.sync.down.b32 %ft, %fa7, 16, 31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 8,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 4,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 2,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;
    shfl.sync.down.b32 %ft, %fa7, 1,  31, 0xffffffff; add.f32 %fa7, %fa7, %ft;

    setp.ne.u32 %p9, %r6, 0; @%p9 bra L_GF16_DONE;
    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;
    shl.b64 %rd12, %rd4, 2; add.u64 %rd12, %rd1, %rd12;
    st.global.f32 [%rd12], %fa0;
    @%p2 add.u64 %rd12, %rd12, %rd11; @%p2 st.global.f32 [%rd12], %fa1;
    @%p3 add.u64 %rd12, %rd12, %rd11; @%p3 st.global.f32 [%rd12], %fa2;
    @%p4 add.u64 %rd12, %rd12, %rd11; @%p4 st.global.f32 [%rd12], %fa3;
    @%p5 add.u64 %rd12, %rd12, %rd11; @%p5 st.global.f32 [%rd12], %fa4;
    @%p6 add.u64 %rd12, %rd12, %rd11; @%p6 st.global.f32 [%rd12], %fa5;
    @%p7 add.u64 %rd12, %rd12, %rd11; @%p7 st.global.f32 [%rd12], %fa6;
    @%p8 add.u64 %rd12, %rd12, %rd11; @%p8 st.global.f32 [%rd12], %fa7;
L_GF16_DONE:
    ret;
}

.visible .entry kv_store_batch_f32(
    .param .u64 p_cache,
    .param .u64 p_src,
    .param .u32 p_base_pos,
    .param .u32 p_kv_dim,
    .param .u64 p_decode_pos
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<10>;
    .reg .f32 %f<2>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_cache];
    ld.param.u64 %rd2, [p_src];
    ld.param.u32 %r1, [p_base_pos];
    // Eager callers supply immediate values. Graph replay reads the current KV slot.
    .reg .u64 pos_ptr;
    .reg .pred dynamic_pos;
    ld.param.u64 pos_ptr, [p_decode_pos];
    setp.ne.u64 dynamic_pos, pos_ptr, 0;
    @dynamic_pos ld.global.u32 %r1, [pos_ptr];
    ld.param.u32 %r2, [p_kv_dim];

    mov.u32 %r3, %ctaid.x;           // token b
    mov.u32 %r4, %ctaid.y;           // chunk
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r4, 256, %r5;   // idx in kv_dim
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra L_KVSF_DONE;

    mad.lo.u32 %r7, %r3, %r2, %r6;
    cvt.u64.u32 %rd3, %r7; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.f32 %f0, [%rd3];

    add.u32 %r8, %r1, %r3;
    mad.lo.u32 %r9, %r8, %r2, %r6;
    cvt.u64.u32 %rd4, %r9; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    st.global.f32 [%rd4], %f0;
L_KVSF_DONE:
    ret;
}

.visible .entry gemm_gguf_q4_k_b8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_batch,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<20>;
    .reg .u32 %r<28>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .f32 %fa<8>, %fx<8>, %fw, %f<10>;
    .reg .pred %p<12>;

    ld.param.u64 %rd1, [p_out]; ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_batch]; ld.param.u32 %r2, [p_out_dim]; ld.param.u32 %r3, [p_in_dim];

    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x; mad.lo.u32 %r8, %r7, 8, %r5;
    setp.ge.u32 %p1, %r8, %r2; @%p1 bra L_GQ4KB_DONE;

    shr.u32 %r9, %r3, 8; mul.lo.u32 %r10, %r9, 144;
    cvt.u64.u32 %rd4, %r8; cvt.u64.u32 %rd5, %r10;
    mul.lo.u64 %rd6, %rd4, %rd5; add.u64 %rd2, %rd2, %rd6;
    cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 2;

    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000; mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000; mov.f32 %fa7, 0f00000000;
    setp.gt.u32 %p2, %r1, 1; setp.gt.u32 %p3, %r1, 2;
    setp.gt.u32 %p4, %r1, 3; setp.gt.u32 %p5, %r1, 4;
    setp.gt.u32 %p6, %r1, 5; setp.gt.u32 %p7, %r1, 6;
    setp.gt.u32 %p8, %r1, 7;

    mov.u32 %r11, 0;
L_GQ4KB_BLK:
    setp.ge.u32 %p9, %r11, %r9; @%p9 bra L_GQ4KB_RED;
    mul.lo.u32 %r12, %r11, 144; cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd2, %rd8;
    ld.global.b16 %hb0, [%rd8]; mov.b16 %hf0, %hb0; cvt.f32.f16 %f0, %hf0;
    ld.global.b16 %hb1, [%rd8 + 2]; mov.b16 %hf1, %hb1; cvt.f32.f16 %f1, %hf1;
    shl.b32 %r13, %r11, 8;
    mov.u32 %r14, 0;
L_GQ4KB_SB:
    setp.ge.u32 %p9, %r14, 8; @%p9 bra L_GQ4KB_NBLK;
    setp.lt.u32 %p10, %r14, 4; @%p10 bra L_GQ4KB_L4;
    add.u32 %r15, %r14, 8; cvt.u64.u32 %rd9, %r15; add.u64 %rd9, %rd8, %rd9; ld.global.u8 %r16, [%rd9];
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd8, %rd10; ld.global.u8 %r17, [%rd10];
    add.u32 %r18, %r14, 4; cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd8, %rd11; ld.global.u8 %r19, [%rd11];
    and.b32 %r20, %r16, 15; shr.u32 %r17, %r17, 6; shl.b32 %r17, %r17, 4; or.b32 %r20, %r20, %r17;
    shr.u32 %r21, %r16, 4;  shr.u32 %r19, %r19, 6; shl.b32 %r19, %r19, 4; or.b32 %r21, %r21, %r19;
    bra L_GQ4KB_QV;
L_GQ4KB_L4:
    add.u32 %r15, %r14, 4; cvt.u64.u32 %rd9, %r15; add.u64 %rd9, %rd8, %rd9; ld.global.u8 %r20, [%rd9]; and.b32 %r20, %r20, 63;
    add.u32 %r15, %r14, 8; cvt.u64.u32 %rd10, %r15; add.u64 %rd10, %rd8, %rd10; ld.global.u8 %r21, [%rd10]; and.b32 %r21, %r21, 63;
L_GQ4KB_QV:
    cvt.rn.f32.u32 %f2, %r20; mul.f32 %f2, %f2, %f0;
    cvt.rn.f32.u32 %f3, %r21; mul.f32 %f3, %f3, %f1;
    shr.u32 %r22, %r14, 1; and.b32 %r23, %r14, 1;
    shl.b32 %r24, %r22, 5; add.u32 %r24, %r24, %r6; add.u32 %r24, %r24, 16;
    cvt.u64.u32 %rd12, %r24; add.u64 %rd12, %rd8, %rd12; ld.global.u8 %r25, [%rd12];
    shl.b32 %r26, %r23, 2; shr.u32 %r25, %r25, %r26; and.b32 %r25, %r25, 15;
    cvt.rn.f32.u32 %fw, %r25; mul.f32 %fw, %fw, %f2; sub.f32 %fw, %fw, %f3;

    shl.b32 %r27, %r14, 5; add.u32 %r27, %r27, %r13; add.u32 %r27, %r27, %r6;
    cvt.u64.u32 %rd13, %r27; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;
    ld.global.f32 %fx0, [%rd13]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd13, %rd13, %rd7; @%p2 ld.global.f32 %fx1, [%rd13]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd13, %rd13, %rd7; @%p3 ld.global.f32 %fx2, [%rd13]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd13, %rd13, %rd7; @%p4 ld.global.f32 %fx3, [%rd13]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd13, %rd13, %rd7; @%p5 ld.global.f32 %fx4, [%rd13]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd13, %rd13, %rd7; @%p6 ld.global.f32 %fx5, [%rd13]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd13, %rd13, %rd7; @%p7 ld.global.f32 %fx6, [%rd13]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd13, %rd13, %rd7; @%p8 ld.global.f32 %fx7, [%rd13]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;
    add.u32 %r14, %r14, 1; bra L_GQ4KB_SB;
L_GQ4KB_NBLK:
    add.u32 %r11, %r11, 1; bra L_GQ4KB_BLK;

L_GQ4KB_RED:
    shfl.sync.down.b32 %f9, %fa0, 16, 31, 0xffffffff; add.f32 %fa0, %fa0, %f9;
    shfl.sync.down.b32 %f9, %fa0, 8,  31, 0xffffffff; add.f32 %fa0, %fa0, %f9;
    shfl.sync.down.b32 %f9, %fa0, 4,  31, 0xffffffff; add.f32 %fa0, %fa0, %f9;
    shfl.sync.down.b32 %f9, %fa0, 2,  31, 0xffffffff; add.f32 %fa0, %fa0, %f9;
    shfl.sync.down.b32 %f9, %fa0, 1,  31, 0xffffffff; add.f32 %fa0, %fa0, %f9;

    shfl.sync.down.b32 %f9, %fa1, 16, 31, 0xffffffff; add.f32 %fa1, %fa1, %f9;
    shfl.sync.down.b32 %f9, %fa1, 8,  31, 0xffffffff; add.f32 %fa1, %fa1, %f9;
    shfl.sync.down.b32 %f9, %fa1, 4,  31, 0xffffffff; add.f32 %fa1, %fa1, %f9;
    shfl.sync.down.b32 %f9, %fa1, 2,  31, 0xffffffff; add.f32 %fa1, %fa1, %f9;
    shfl.sync.down.b32 %f9, %fa1, 1,  31, 0xffffffff; add.f32 %fa1, %fa1, %f9;

    shfl.sync.down.b32 %f9, %fa2, 16, 31, 0xffffffff; add.f32 %fa2, %fa2, %f9;
    shfl.sync.down.b32 %f9, %fa2, 8,  31, 0xffffffff; add.f32 %fa2, %fa2, %f9;
    shfl.sync.down.b32 %f9, %fa2, 4,  31, 0xffffffff; add.f32 %fa2, %fa2, %f9;
    shfl.sync.down.b32 %f9, %fa2, 2,  31, 0xffffffff; add.f32 %fa2, %fa2, %f9;
    shfl.sync.down.b32 %f9, %fa2, 1,  31, 0xffffffff; add.f32 %fa2, %fa2, %f9;

    shfl.sync.down.b32 %f9, %fa3, 16, 31, 0xffffffff; add.f32 %fa3, %fa3, %f9;
    shfl.sync.down.b32 %f9, %fa3, 8,  31, 0xffffffff; add.f32 %fa3, %fa3, %f9;
    shfl.sync.down.b32 %f9, %fa3, 4,  31, 0xffffffff; add.f32 %fa3, %fa3, %f9;
    shfl.sync.down.b32 %f9, %fa3, 2,  31, 0xffffffff; add.f32 %fa3, %fa3, %f9;
    shfl.sync.down.b32 %f9, %fa3, 1,  31, 0xffffffff; add.f32 %fa3, %fa3, %f9;

    shfl.sync.down.b32 %f9, %fa4, 16, 31, 0xffffffff; add.f32 %fa4, %fa4, %f9;
    shfl.sync.down.b32 %f9, %fa4, 8,  31, 0xffffffff; add.f32 %fa4, %fa4, %f9;
    shfl.sync.down.b32 %f9, %fa4, 4,  31, 0xffffffff; add.f32 %fa4, %fa4, %f9;
    shfl.sync.down.b32 %f9, %fa4, 2,  31, 0xffffffff; add.f32 %fa4, %fa4, %f9;
    shfl.sync.down.b32 %f9, %fa4, 1,  31, 0xffffffff; add.f32 %fa4, %fa4, %f9;

    shfl.sync.down.b32 %f9, %fa5, 16, 31, 0xffffffff; add.f32 %fa5, %fa5, %f9;
    shfl.sync.down.b32 %f9, %fa5, 8,  31, 0xffffffff; add.f32 %fa5, %fa5, %f9;
    shfl.sync.down.b32 %f9, %fa5, 4,  31, 0xffffffff; add.f32 %fa5, %fa5, %f9;
    shfl.sync.down.b32 %f9, %fa5, 2,  31, 0xffffffff; add.f32 %fa5, %fa5, %f9;
    shfl.sync.down.b32 %f9, %fa5, 1,  31, 0xffffffff; add.f32 %fa5, %fa5, %f9;

    shfl.sync.down.b32 %f9, %fa6, 16, 31, 0xffffffff; add.f32 %fa6, %fa6, %f9;
    shfl.sync.down.b32 %f9, %fa6, 8,  31, 0xffffffff; add.f32 %fa6, %fa6, %f9;
    shfl.sync.down.b32 %f9, %fa6, 4,  31, 0xffffffff; add.f32 %fa6, %fa6, %f9;
    shfl.sync.down.b32 %f9, %fa6, 2,  31, 0xffffffff; add.f32 %fa6, %fa6, %f9;
    shfl.sync.down.b32 %f9, %fa6, 1,  31, 0xffffffff; add.f32 %fa6, %fa6, %f9;

    shfl.sync.down.b32 %f9, %fa7, 16, 31, 0xffffffff; add.f32 %fa7, %fa7, %f9;
    shfl.sync.down.b32 %f9, %fa7, 8,  31, 0xffffffff; add.f32 %fa7, %fa7, %f9;
    shfl.sync.down.b32 %f9, %fa7, 4,  31, 0xffffffff; add.f32 %fa7, %fa7, %f9;
    shfl.sync.down.b32 %f9, %fa7, 2,  31, 0xffffffff; add.f32 %fa7, %fa7, %f9;
    shfl.sync.down.b32 %f9, %fa7, 1,  31, 0xffffffff; add.f32 %fa7, %fa7, %f9;

    setp.ne.u32 %p9, %r6, 0; @%p9 bra L_GQ4KB_DONE;
    cvt.u64.u32 %rd14, %r2; shl.b64 %rd14, %rd14, 2;
    shl.b64 %rd15, %rd4, 2; add.u64 %rd15, %rd1, %rd15;
    st.global.f32 [%rd15], %fa0;
    @%p2 add.u64 %rd15, %rd15, %rd14; @%p2 st.global.f32 [%rd15], %fa1;
    @%p3 add.u64 %rd15, %rd15, %rd14; @%p3 st.global.f32 [%rd15], %fa2;
    @%p4 add.u64 %rd15, %rd15, %rd14; @%p4 st.global.f32 [%rd15], %fa3;
    @%p5 add.u64 %rd15, %rd15, %rd14; @%p5 st.global.f32 [%rd15], %fa4;
    @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.global.f32 [%rd15], %fa5;
    @%p7 add.u64 %rd15, %rd15, %rd14; @%p7 st.global.f32 [%rd15], %fa6;
    @%p8 add.u64 %rd15, %rd15, %rd14; @%p8 st.global.f32 [%rd15], %fa7;
L_GQ4KB_DONE:
    ret;
}

.visible .entry gemm_gguf_q6_k_b8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_batch,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<22>;
    .reg .u32 %r<28>;
    .reg .s32 %ri<6>;
    .reg .b16 %hb<2>;
    .reg .f16 %hf<2>;
    .reg .f32 %fa<8>, %fx<8>, %fw, %f<8>;
    .reg .pred %p<12>;

    ld.param.u64 %rd1, [p_out]; ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_batch]; ld.param.u32 %r2, [p_out_dim]; ld.param.u32 %r3, [p_in_dim];

    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x; mad.lo.u32 %r8, %r7, 8, %r5;
    setp.ge.u32 %p1, %r8, %r2; @%p1 bra L_GQ6KB_DONE;

    shr.u32 %r9, %r3, 8; mul.lo.u32 %r10, %r9, 210;
    cvt.u64.u32 %rd4, %r8; cvt.u64.u32 %rd5, %r10;
    mul.lo.u64 %rd6, %rd4, %rd5; add.u64 %rd2, %rd2, %rd6;
    cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 2;
    shr.u32 %r11, %r6, 4;            // is = lane / 16

    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000; mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000; mov.f32 %fa7, 0f00000000;
    setp.gt.u32 %p2, %r1, 1; setp.gt.u32 %p3, %r1, 2;
    setp.gt.u32 %p4, %r1, 3; setp.gt.u32 %p5, %r1, 4;
    setp.gt.u32 %p6, %r1, 5; setp.gt.u32 %p7, %r1, 6;
    setp.gt.u32 %p8, %r1, 7;

    mov.u32 %r12, 0;
L_GQ6KB_BLK:
    setp.ge.u32 %p9, %r12, %r9; @%p9 bra L_GQ6KB_RED;
    mul.lo.u32 %r13, %r12, 210; cvt.u64.u32 %rd8, %r13; add.u64 %rd8, %rd2, %rd8;
    ld.global.b16 %hb0, [%rd8 + 208]; mov.b16 %hf0, %hb0; cvt.f32.f16 %f0, %hf0;
    shl.b32 %r14, %r12, 8;
    mov.u32 %r15, 0;
L_GQ6KB_HALF:
    setp.ge.u32 %p9, %r15, 2; @%p9 bra L_GQ6KB_NBLK;
    mul.lo.u32 %r16, %r15, 64; add.u32 %r16, %r16, %r6;
    cvt.u64.u32 %rd9, %r16; add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r17, [%rd9]; ld.global.u8 %r18, [%rd9 + 32];

    mul.lo.u32 %r19, %r15, 32; add.u32 %r19, %r19, 128; add.u32 %r19, %r19, %r6;
    cvt.u64.u32 %rd10, %r19; add.u64 %rd10, %rd8, %rd10;
    ld.global.u8 %r20, [%rd10];

    mul.lo.u32 %r21, %r15, 8; add.u32 %r21, %r21, 192; add.u32 %r21, %r21, %r11;
    cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd8, %rd11;

    shl.b32 %r22, %r15, 7; add.u32 %r22, %r22, %r14; add.u32 %r22, %r22, %r6;
    cvt.u64.u32 %rd12, %r22; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    // qtr 0
    and.b32 %r23, %r17, 15; and.b32 %r24, %r20, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    sub.s32 %ri0, %r23, 32; cvt.rn.f32.s32 %fw, %ri0;
    ld.global.s8 %ri1, [%rd11]; cvt.rn.f32.s32 %f1, %ri1; mul.f32 %fw, %fw, %f1; mul.f32 %fw, %fw, %f0;
    mov.u64 %rd13, %rd12;
    ld.global.f32 %fx0, [%rd13]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd13, %rd13, %rd7; @%p2 ld.global.f32 %fx1, [%rd13]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd13, %rd13, %rd7; @%p3 ld.global.f32 %fx2, [%rd13]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd13, %rd13, %rd7; @%p4 ld.global.f32 %fx3, [%rd13]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd13, %rd13, %rd7; @%p5 ld.global.f32 %fx4, [%rd13]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd13, %rd13, %rd7; @%p6 ld.global.f32 %fx5, [%rd13]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd13, %rd13, %rd7; @%p7 ld.global.f32 %fx6, [%rd13]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd13, %rd13, %rd7; @%p8 ld.global.f32 %fx7, [%rd13]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;

    // qtr 1 (+32 elems = +128B in x)
    and.b32 %r23, %r18, 15; shr.u32 %r24, %r20, 2; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    sub.s32 %ri0, %r23, 32; cvt.rn.f32.s32 %fw, %ri0;
    ld.global.s8 %ri1, [%rd11 + 2]; cvt.rn.f32.s32 %f1, %ri1; mul.f32 %fw, %fw, %f1; mul.f32 %fw, %fw, %f0;
    add.u64 %rd13, %rd12, 128;
    ld.global.f32 %fx0, [%rd13]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd13, %rd13, %rd7; @%p2 ld.global.f32 %fx1, [%rd13]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd13, %rd13, %rd7; @%p3 ld.global.f32 %fx2, [%rd13]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd13, %rd13, %rd7; @%p4 ld.global.f32 %fx3, [%rd13]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd13, %rd13, %rd7; @%p5 ld.global.f32 %fx4, [%rd13]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd13, %rd13, %rd7; @%p6 ld.global.f32 %fx5, [%rd13]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd13, %rd13, %rd7; @%p7 ld.global.f32 %fx6, [%rd13]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd13, %rd13, %rd7; @%p8 ld.global.f32 %fx7, [%rd13]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;

    // qtr 2 (+256B in x)
    shr.u32 %r23, %r17, 4; shr.u32 %r24, %r20, 4; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    sub.s32 %ri0, %r23, 32; cvt.rn.f32.s32 %fw, %ri0;
    ld.global.s8 %ri1, [%rd11 + 4]; cvt.rn.f32.s32 %f1, %ri1; mul.f32 %fw, %fw, %f1; mul.f32 %fw, %fw, %f0;
    add.u64 %rd13, %rd12, 256;
    ld.global.f32 %fx0, [%rd13]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd13, %rd13, %rd7; @%p2 ld.global.f32 %fx1, [%rd13]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd13, %rd13, %rd7; @%p3 ld.global.f32 %fx2, [%rd13]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd13, %rd13, %rd7; @%p4 ld.global.f32 %fx3, [%rd13]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd13, %rd13, %rd7; @%p5 ld.global.f32 %fx4, [%rd13]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd13, %rd13, %rd7; @%p6 ld.global.f32 %fx5, [%rd13]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd13, %rd13, %rd7; @%p7 ld.global.f32 %fx6, [%rd13]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd13, %rd13, %rd7; @%p8 ld.global.f32 %fx7, [%rd13]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;

    // qtr 3 (+384B in x)
    shr.u32 %r23, %r18, 4; shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    sub.s32 %ri0, %r23, 32; cvt.rn.f32.s32 %fw, %ri0;
    ld.global.s8 %ri1, [%rd11 + 6]; cvt.rn.f32.s32 %f1, %ri1; mul.f32 %fw, %fw, %f1; mul.f32 %fw, %fw, %f0;
    add.u64 %rd13, %rd12, 384;
    ld.global.f32 %fx0, [%rd13]; fma.rn.f32 %fa0, %fw, %fx0, %fa0;
    @%p2 add.u64 %rd13, %rd13, %rd7; @%p2 ld.global.f32 %fx1, [%rd13]; @%p2 fma.rn.f32 %fa1, %fw, %fx1, %fa1;
    @%p3 add.u64 %rd13, %rd13, %rd7; @%p3 ld.global.f32 %fx2, [%rd13]; @%p3 fma.rn.f32 %fa2, %fw, %fx2, %fa2;
    @%p4 add.u64 %rd13, %rd13, %rd7; @%p4 ld.global.f32 %fx3, [%rd13]; @%p4 fma.rn.f32 %fa3, %fw, %fx3, %fa3;
    @%p5 add.u64 %rd13, %rd13, %rd7; @%p5 ld.global.f32 %fx4, [%rd13]; @%p5 fma.rn.f32 %fa4, %fw, %fx4, %fa4;
    @%p6 add.u64 %rd13, %rd13, %rd7; @%p6 ld.global.f32 %fx5, [%rd13]; @%p6 fma.rn.f32 %fa5, %fw, %fx5, %fa5;
    @%p7 add.u64 %rd13, %rd13, %rd7; @%p7 ld.global.f32 %fx6, [%rd13]; @%p7 fma.rn.f32 %fa6, %fw, %fx6, %fa6;
    @%p8 add.u64 %rd13, %rd13, %rd7; @%p8 ld.global.f32 %fx7, [%rd13]; @%p8 fma.rn.f32 %fa7, %fw, %fx7, %fa7;

    add.u32 %r15, %r15, 1; bra L_GQ6KB_HALF;
L_GQ6KB_NBLK:
    add.u32 %r12, %r12, 1; bra L_GQ6KB_BLK;

L_GQ6KB_RED:
    shfl.sync.down.b32 %f7, %fa0, 16, 31, 0xffffffff; add.f32 %fa0, %fa0, %f7;
    shfl.sync.down.b32 %f7, %fa0, 8,  31, 0xffffffff; add.f32 %fa0, %fa0, %f7;
    shfl.sync.down.b32 %f7, %fa0, 4,  31, 0xffffffff; add.f32 %fa0, %fa0, %f7;
    shfl.sync.down.b32 %f7, %fa0, 2,  31, 0xffffffff; add.f32 %fa0, %fa0, %f7;
    shfl.sync.down.b32 %f7, %fa0, 1,  31, 0xffffffff; add.f32 %fa0, %fa0, %f7;

    shfl.sync.down.b32 %f7, %fa1, 16, 31, 0xffffffff; add.f32 %fa1, %fa1, %f7;
    shfl.sync.down.b32 %f7, %fa1, 8,  31, 0xffffffff; add.f32 %fa1, %fa1, %f7;
    shfl.sync.down.b32 %f7, %fa1, 4,  31, 0xffffffff; add.f32 %fa1, %fa1, %f7;
    shfl.sync.down.b32 %f7, %fa1, 2,  31, 0xffffffff; add.f32 %fa1, %fa1, %f7;
    shfl.sync.down.b32 %f7, %fa1, 1,  31, 0xffffffff; add.f32 %fa1, %fa1, %f7;

    shfl.sync.down.b32 %f7, %fa2, 16, 31, 0xffffffff; add.f32 %fa2, %fa2, %f7;
    shfl.sync.down.b32 %f7, %fa2, 8,  31, 0xffffffff; add.f32 %fa2, %fa2, %f7;
    shfl.sync.down.b32 %f7, %fa2, 4,  31, 0xffffffff; add.f32 %fa2, %fa2, %f7;
    shfl.sync.down.b32 %f7, %fa2, 2,  31, 0xffffffff; add.f32 %fa2, %fa2, %f7;
    shfl.sync.down.b32 %f7, %fa2, 1,  31, 0xffffffff; add.f32 %fa2, %fa2, %f7;

    shfl.sync.down.b32 %f7, %fa3, 16, 31, 0xffffffff; add.f32 %fa3, %fa3, %f7;
    shfl.sync.down.b32 %f7, %fa3, 8,  31, 0xffffffff; add.f32 %fa3, %fa3, %f7;
    shfl.sync.down.b32 %f7, %fa3, 4,  31, 0xffffffff; add.f32 %fa3, %fa3, %f7;
    shfl.sync.down.b32 %f7, %fa3, 2,  31, 0xffffffff; add.f32 %fa3, %fa3, %f7;
    shfl.sync.down.b32 %f7, %fa3, 1,  31, 0xffffffff; add.f32 %fa3, %fa3, %f7;

    shfl.sync.down.b32 %f7, %fa4, 16, 31, 0xffffffff; add.f32 %fa4, %fa4, %f7;
    shfl.sync.down.b32 %f7, %fa4, 8,  31, 0xffffffff; add.f32 %fa4, %fa4, %f7;
    shfl.sync.down.b32 %f7, %fa4, 4,  31, 0xffffffff; add.f32 %fa4, %fa4, %f7;
    shfl.sync.down.b32 %f7, %fa4, 2,  31, 0xffffffff; add.f32 %fa4, %fa4, %f7;
    shfl.sync.down.b32 %f7, %fa4, 1,  31, 0xffffffff; add.f32 %fa4, %fa4, %f7;

    shfl.sync.down.b32 %f7, %fa5, 16, 31, 0xffffffff; add.f32 %fa5, %fa5, %f7;
    shfl.sync.down.b32 %f7, %fa5, 8,  31, 0xffffffff; add.f32 %fa5, %fa5, %f7;
    shfl.sync.down.b32 %f7, %fa5, 4,  31, 0xffffffff; add.f32 %fa5, %fa5, %f7;
    shfl.sync.down.b32 %f7, %fa5, 2,  31, 0xffffffff; add.f32 %fa5, %fa5, %f7;
    shfl.sync.down.b32 %f7, %fa5, 1,  31, 0xffffffff; add.f32 %fa5, %fa5, %f7;

    shfl.sync.down.b32 %f7, %fa6, 16, 31, 0xffffffff; add.f32 %fa6, %fa6, %f7;
    shfl.sync.down.b32 %f7, %fa6, 8,  31, 0xffffffff; add.f32 %fa6, %fa6, %f7;
    shfl.sync.down.b32 %f7, %fa6, 4,  31, 0xffffffff; add.f32 %fa6, %fa6, %f7;
    shfl.sync.down.b32 %f7, %fa6, 2,  31, 0xffffffff; add.f32 %fa6, %fa6, %f7;
    shfl.sync.down.b32 %f7, %fa6, 1,  31, 0xffffffff; add.f32 %fa6, %fa6, %f7;

    shfl.sync.down.b32 %f7, %fa7, 16, 31, 0xffffffff; add.f32 %fa7, %fa7, %f7;
    shfl.sync.down.b32 %f7, %fa7, 8,  31, 0xffffffff; add.f32 %fa7, %fa7, %f7;
    shfl.sync.down.b32 %f7, %fa7, 4,  31, 0xffffffff; add.f32 %fa7, %fa7, %f7;
    shfl.sync.down.b32 %f7, %fa7, 2,  31, 0xffffffff; add.f32 %fa7, %fa7, %f7;
    shfl.sync.down.b32 %f7, %fa7, 1,  31, 0xffffffff; add.f32 %fa7, %fa7, %f7;

    setp.ne.u32 %p9, %r6, 0; @%p9 bra L_GQ6KB_DONE;
    cvt.u64.u32 %rd14, %r2; shl.b64 %rd14, %rd14, 2;
    shl.b64 %rd15, %rd4, 2; add.u64 %rd15, %rd1, %rd15;
    st.global.f32 [%rd15], %fa0;
    @%p2 add.u64 %rd15, %rd15, %rd14; @%p2 st.global.f32 [%rd15], %fa1;
    @%p3 add.u64 %rd15, %rd15, %rd14; @%p3 st.global.f32 [%rd15], %fa2;
    @%p4 add.u64 %rd15, %rd15, %rd14; @%p4 st.global.f32 [%rd15], %fa3;
    @%p5 add.u64 %rd15, %rd15, %rd14; @%p5 st.global.f32 [%rd15], %fa4;
    @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.global.f32 [%rd15], %fa5;
    @%p7 add.u64 %rd15, %rd15, %rd14; @%p7 st.global.f32 [%rd15], %fa6;
    @%p8 add.u64 %rd15, %rd15, %rd14; @%p8 st.global.f32 [%rd15], %fa7;
L_GQ6KB_DONE:
    ret;
}
)ptx";

}  // namespace aether
