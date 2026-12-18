#pragma once

namespace aether {

// Clean-room PTX 7.5 kernels (sm_75+, JIT-compiled by the NVIDIA driver to native SASS, including Blackwell sm_120).
inline constexpr const char* kAetherCudaPtx = R"ptx(
.version 7.5
.target sm_75
.address_size 64

// -----------------------------------------------------------------------------
// rms_norm_{f32,bf16,f16}(out, x, weight, n, eps)
// Grid: (num_vecs, 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry rms_norm_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f64 p_eps
) {
    .shared .align 8 .f64 s_sum[256];
    .shared .align 4 .f32 s_inv;
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .f32 %f<8>;
    .reg .f64 %fd<8>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r1, [p_n];
    ld.param.f64 %fd1, [p_eps];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mul.lo.u32 %r4, %r2, %r1;
    cvt.u64.u32 %rd4, %r4;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd1, %rd1, %rd4;
    add.u64 %rd2, %rd2, %rd4;

    mov.f64 %fd2, 0d0000000000000000;
    mov.u32 %r5, %r3;
L_NORM_SUM_F32:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_NORM_RED_F32;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f1, [%rd6];
    cvt.f64.f32 %fd3, %f1;
    fma.rn.f64 %fd2, %fd3, %fd3, %fd2;
    add.u32 %r5, %r5, 256;
    bra L_NORM_SUM_F32;

L_NORM_RED_F32:
    mov.u64 %rd7, s_sum;
    cvt.u64.u32 %rd8, %r3;
    shl.b64 %rd8, %rd8, 3;
    add.u64 %rd9, %rd7, %rd8;
    st.shared.f64 [%rd9], %fd2;
    bar.sync 0;

    mov.u32 %r6, 128;
L_NORM_TREE_F32:
    setp.eq.u32 %p1, %r6, 0;
    @%p1 bra L_NORM_SCALE_F32;
    setp.ge.u32 %p2, %r3, %r6;
    @%p2 bra L_NORM_TREE_NEXT_F32;
    add.u32 %r7, %r3, %r6;
    cvt.u64.u32 %rd10, %r7;
    shl.b64 %rd10, %rd10, 3;
    add.u64 %rd10, %rd7, %rd10;
    ld.shared.f64 %fd4, [%rd9];
    ld.shared.f64 %fd5, [%rd10];
    add.f64 %fd4, %fd4, %fd5;
    st.shared.f64 [%rd9], %fd4;
L_NORM_TREE_NEXT_F32:
    bar.sync 0;
    shr.u32 %r6, %r6, 1;
    bra L_NORM_TREE_F32;

L_NORM_SCALE_F32:
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_NORM_APPLY_SYNC_F32;
    ld.shared.f64 %fd4, [s_sum];
    cvt.rn.f64.u32 %fd5, %r1;
    div.rn.f64 %fd4, %fd4, %fd5;
    add.f64 %fd4, %fd4, %fd1;
    sqrt.rn.f64 %fd4, %fd4;
    mov.f64 %fd6, 0d3FF0000000000000;
    div.rn.f64 %fd4, %fd6, %fd4;
    cvt.rn.f32.f64 %f2, %fd4;
    st.shared.f32 [s_inv], %f2;

L_NORM_APPLY_SYNC_F32:
    bar.sync 0;
    ld.shared.f32 %f2, [s_inv];
    mov.u32 %r5, %r3;
L_NORM_OUT_F32:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_NORM_DONE_F32;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd11, %rd5, 2;
    add.u64 %rd6, %rd2, %rd11;
    add.u64 %rd12, %rd3, %rd11;
    add.u64 %rd13, %rd1, %rd11;
    ld.global.f32 %f3, [%rd6];
    ld.global.f32 %f4, [%rd12];
    mul.f32 %f5, %f3, %f2;
    mul.f32 %f5, %f5, %f4;
    st.global.f32 [%rd13], %f5;
    add.u32 %r5, %r5, 256;
    bra L_NORM_OUT_F32;

L_NORM_DONE_F32:
    ret;
}

.visible .entry rms_norm_bf16(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f64 p_eps
) {
    .shared .align 8 .f64 s_sum[256];
    .shared .align 4 .f32 s_inv;
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .u16 %rs<4>;
    .reg .f32 %f<8>;
    .reg .f64 %fd<8>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r1, [p_n];
    ld.param.f64 %fd1, [p_eps];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mul.lo.u32 %r4, %r2, %r1;
    cvt.u64.u32 %rd4, %r4;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd1, %rd1, %rd4;
    add.u64 %rd2, %rd2, %rd4;

    mov.f64 %fd2, 0d0000000000000000;
    mov.u32 %r5, %r3;
L_NORM_SUM_BF16:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_NORM_RED_BF16;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f1, [%rd6];
    cvt.f64.f32 %fd3, %f1;
    fma.rn.f64 %fd2, %fd3, %fd3, %fd2;
    add.u32 %r5, %r5, 256;
    bra L_NORM_SUM_BF16;

L_NORM_RED_BF16:
    mov.u64 %rd7, s_sum;
    cvt.u64.u32 %rd8, %r3;
    shl.b64 %rd8, %rd8, 3;
    add.u64 %rd9, %rd7, %rd8;
    st.shared.f64 [%rd9], %fd2;
    bar.sync 0;

    mov.u32 %r6, 128;
L_NORM_TREE_BF16:
    setp.eq.u32 %p1, %r6, 0;
    @%p1 bra L_NORM_SCALE_BF16;
    setp.ge.u32 %p2, %r3, %r6;
    @%p2 bra L_NORM_TREE_NEXT_BF16;
    add.u32 %r7, %r3, %r6;
    cvt.u64.u32 %rd10, %r7;
    shl.b64 %rd10, %rd10, 3;
    add.u64 %rd10, %rd7, %rd10;
    ld.shared.f64 %fd4, [%rd9];
    ld.shared.f64 %fd5, [%rd10];
    add.f64 %fd4, %fd4, %fd5;
    st.shared.f64 [%rd9], %fd4;
L_NORM_TREE_NEXT_BF16:
    bar.sync 0;
    shr.u32 %r6, %r6, 1;
    bra L_NORM_TREE_BF16;

L_NORM_SCALE_BF16:
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_NORM_APPLY_SYNC_BF16;
    ld.shared.f64 %fd4, [s_sum];
    cvt.rn.f64.u32 %fd5, %r1;
    div.rn.f64 %fd4, %fd4, %fd5;
    add.f64 %fd4, %fd4, %fd1;
    sqrt.rn.f64 %fd4, %fd4;
    mov.f64 %fd6, 0d3FF0000000000000;
    div.rn.f64 %fd4, %fd6, %fd4;
    cvt.rn.f32.f64 %f2, %fd4;
    st.shared.f32 [s_inv], %f2;

L_NORM_APPLY_SYNC_BF16:
    bar.sync 0;
    ld.shared.f32 %f2, [s_inv];
    mov.u32 %r5, %r3;
L_NORM_OUT_BF16:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_NORM_DONE_BF16;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd11, %rd5, 2;
    shl.b64 %rd14, %rd5, 1;
    add.u64 %rd6, %rd2, %rd11;
    add.u64 %rd12, %rd3, %rd14;
    add.u64 %rd13, %rd1, %rd11;
    ld.global.f32 %f3, [%rd6];
    ld.global.u16 %rs1, [%rd12];
    cvt.u32.u16 %r8, %rs1;
    shl.b32 %r8, %r8, 16;
    mov.b32 %f4, %r8;
    mul.f32 %f5, %f3, %f2;
    mul.f32 %f5, %f5, %f4;
    st.global.f32 [%rd13], %f5;
    add.u32 %r5, %r5, 256;
    bra L_NORM_OUT_BF16;

L_NORM_DONE_BF16:
    ret;
}

.visible .entry rms_norm_f16(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f64 p_eps
) {
    .shared .align 8 .f64 s_sum[256];
    .shared .align 4 .f32 s_inv;
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .f32 %f<8>;
    .reg .f64 %fd<8>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r1, [p_n];
    ld.param.f64 %fd1, [p_eps];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mul.lo.u32 %r4, %r2, %r1;
    cvt.u64.u32 %rd4, %r4;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd1, %rd1, %rd4;
    add.u64 %rd2, %rd2, %rd4;

    mov.f64 %fd2, 0d0000000000000000;
    mov.u32 %r5, %r3;
L_NORM_SUM_F16:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_NORM_RED_F16;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f1, [%rd6];
    cvt.f64.f32 %fd3, %f1;
    fma.rn.f64 %fd2, %fd3, %fd3, %fd2;
    add.u32 %r5, %r5, 256;
    bra L_NORM_SUM_F16;

L_NORM_RED_F16:
    mov.u64 %rd7, s_sum;
    cvt.u64.u32 %rd8, %r3;
    shl.b64 %rd8, %rd8, 3;
    add.u64 %rd9, %rd7, %rd8;
    st.shared.f64 [%rd9], %fd2;
    bar.sync 0;

    mov.u32 %r6, 128;
L_NORM_TREE_F16:
    setp.eq.u32 %p1, %r6, 0;
    @%p1 bra L_NORM_SCALE_F16;
    setp.ge.u32 %p2, %r3, %r6;
    @%p2 bra L_NORM_TREE_NEXT_F16;
    add.u32 %r7, %r3, %r6;
    cvt.u64.u32 %rd10, %r7;
    shl.b64 %rd10, %rd10, 3;
    add.u64 %rd10, %rd7, %rd10;
    ld.shared.f64 %fd4, [%rd9];
    ld.shared.f64 %fd5, [%rd10];
    add.f64 %fd4, %fd4, %fd5;
    st.shared.f64 [%rd9], %fd4;
L_NORM_TREE_NEXT_F16:
    bar.sync 0;
    shr.u32 %r6, %r6, 1;
    bra L_NORM_TREE_F16;

L_NORM_SCALE_F16:
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_NORM_APPLY_SYNC_F16;
    ld.shared.f64 %fd4, [s_sum];
    cvt.rn.f64.u32 %fd5, %r1;
    div.rn.f64 %fd4, %fd4, %fd5;
    add.f64 %fd4, %fd4, %fd1;
    sqrt.rn.f64 %fd4, %fd4;
    mov.f64 %fd6, 0d3FF0000000000000;
    div.rn.f64 %fd4, %fd6, %fd4;
    cvt.rn.f32.f64 %f2, %fd4;
    st.shared.f32 [s_inv], %f2;

L_NORM_APPLY_SYNC_F16:
    bar.sync 0;
    ld.shared.f32 %f2, [s_inv];
    mov.u32 %r5, %r3;
L_NORM_OUT_F16:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_NORM_DONE_F16;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd11, %rd5, 2;
    shl.b64 %rd14, %rd5, 1;
    add.u64 %rd6, %rd2, %rd11;
    add.u64 %rd12, %rd3, %rd14;
    add.u64 %rd13, %rd1, %rd11;
    ld.global.f32 %f3, [%rd6];
    ld.global.b16 %hb1, [%rd12];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f4, %hf1;
    mul.f32 %f5, %f3, %f2;
    mul.f32 %f5, %f5, %f4;
    st.global.f32 [%rd13], %f5;
    add.u32 %r5, %r5, 256;
    bra L_NORM_OUT_F16;

L_NORM_DONE_F16:
    ret;
}

// -----------------------------------------------------------------------------
// rope_inplace_f32(vec, cos_sin_row, num_heads, head_dim)
// cos_sin_row layout: [head_dim] where cos = [2*i], sin = [2*i + 1]
// -----------------------------------------------------------------------------
.visible .entry rope_inplace_f32(
    .param .u64 p_vec,
    .param .u64 p_cs,
    .param .u32 p_heads,
    .param .u32 p_hd
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<12>;
    .reg .f32 %f<10>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_vec];
    ld.param.u64 %rd2, [p_cs];
    ld.param.u32 %r1, [p_heads];
    ld.param.u32 %r2, [p_hd];

    shr.u32 %r3, %r2, 1;             // half
    mul.lo.u32 %r4, %r1, %r3;        // total pairs
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r5, 256, %r6;   // gid
    setp.ge.u32 %p1, %r7, %r4;
    @%p1 bra L_ROPE_DONE;

    div.u32 %r8, %r7, %r3;           // h
    rem.u32 %r9, %r7, %r3;           // i
    mad.lo.u32 %r10, %r8, %r2, %r9;  // idx0 = h*head_dim + i
    add.u32 %r11, %r10, %r3;         // idx1 = idx0 + half

    cvt.u64.u32 %rd3, %r10;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;

    cvt.u64.u32 %rd4, %r11;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;

    cvt.u64.u32 %rd5, %r9;
    shl.b64 %rd5, %rd5, 3;           // 2*i*4
    add.u64 %rd5, %rd2, %rd5;

    ld.global.f32 %f1, [%rd3];       // x0
    ld.global.f32 %f2, [%rd4];       // x1
    ld.global.f32 %f3, [%rd5];       // c
    ld.global.f32 %f4, [%rd5 + 4];   // s

    mul.f32 %f5, %f1, %f3;
    mul.f32 %f6, %f2, %f4;
    sub.f32 %f7, %f5, %f6;           // x0*c - x1*s

    mul.f32 %f8, %f2, %f3;
    fma.rn.f32 %f9, %f1, %f4, %f8;   // x1*c + x0*s

    st.global.f32 [%rd3], %f7;
    st.global.f32 [%rd4], %f9;
L_ROPE_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// matvec_{f32,bf16,f16}(out, weight, x, out_dim, in_dim)
// 8 warps per 256-thread block = 8 output rows per block
// -----------------------------------------------------------------------------
.visible .entry matvec_f32(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<12>;
    .reg .f32 %f<8>;
    .reg .pred %p<3>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_out_dim];
    ld.param.u32 %r2, [p_in_dim];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;             // warp_id
    and.b32 %r5, %r3, 31;            // lane
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;     // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_MV_F32_DONE;

    cvt.u64.u32 %rd4, %r7;
    cvt.u64.u32 %rd5, %r2;
    mul.lo.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd2, %rd2, %rd6;        // weight row ptr

    mov.f32 %f1, 0f00000000;
    mov.u32 %r8, %r5;
L_MV_F32_LOOP:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_MV_F32_RED;
    cvt.u64.u32 %rd7, %r8;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd2, %rd7;
    add.u64 %rd9, %rd3, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f3, [%rd9];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r8, %r8, 32;
    bra L_MV_F32_LOOP;

L_MV_F32_RED:
    shfl.sync.down.b32 %f4, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_MV_F32_DONE;
    shl.b64 %rd10, %rd4, 2;
    add.u64 %rd10, %rd1, %rd10;
    st.global.f32 [%rd10], %f1;
L_MV_F32_DONE:
    ret;
}

.visible .entry matvec_bf16(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<12>;
    .reg .u16 %rs<4>;
    .reg .f32 %f<8>;
    .reg .pred %p<3>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_out_dim];
    ld.param.u32 %r2, [p_in_dim];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_MV_BF16_DONE;

    cvt.u64.u32 %rd4, %r7;
    cvt.u64.u32 %rd5, %r2;
    mul.lo.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd6, %rd6, 1;            // 2 bytes per bf16
    add.u64 %rd2, %rd2, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r8, %r5;
L_MV_BF16_LOOP:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_MV_BF16_RED;
    cvt.u64.u32 %rd7, %r8;
    shl.b64 %rd8, %rd7, 1;
    shl.b64 %rd9, %rd7, 2;
    add.u64 %rd8, %rd2, %rd8;
    add.u64 %rd9, %rd3, %rd9;
    ld.global.u16 %rs1, [%rd8];
    cvt.u32.u16 %r9, %rs1;
    shl.b32 %r9, %r9, 16;
    mov.b32 %f2, %r9;
    ld.global.f32 %f3, [%rd9];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r8, %r8, 32;
    bra L_MV_BF16_LOOP;

L_MV_BF16_RED:
    shfl.sync.down.b32 %f4, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_MV_BF16_DONE;
    shl.b64 %rd10, %rd4, 2;
    add.u64 %rd10, %rd1, %rd10;
    st.global.f32 [%rd10], %f1;
L_MV_BF16_DONE:
    ret;
}

.visible .entry matvec_f16(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<12>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .f32 %f<8>;
    .reg .pred %p<3>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_out_dim];
    ld.param.u32 %r2, [p_in_dim];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_MV_F16_DONE;

    cvt.u64.u32 %rd4, %r7;
    cvt.u64.u32 %rd5, %r2;
    mul.lo.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd2, %rd2, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r8, %r5;
L_MV_F16_LOOP:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_MV_F16_RED;
    cvt.u64.u32 %rd7, %r8;
    shl.b64 %rd8, %rd7, 1;
    shl.b64 %rd9, %rd7, 2;
    add.u64 %rd8, %rd2, %rd8;
    add.u64 %rd9, %rd3, %rd9;
    ld.global.b16 %hb1, [%rd8];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f2, %hf1;
    ld.global.f32 %f3, [%rd9];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r8, %r8, 32;
    bra L_MV_F16_LOOP;

L_MV_F16_RED:
    shfl.sync.down.b32 %f4, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_MV_F16_DONE;
    shl.b64 %rd10, %rd4, 2;
    add.u64 %rd10, %rd1, %rd10;
    st.global.f32 [%rd10], %f1;
L_MV_F16_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// add_inplace_f32, add_bias_{f32,bf16,f16}, swiglu_f32, copy_kv_f32
// -----------------------------------------------------------------------------
.visible .entry add_inplace_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<6>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_ADD_DONE;
    cvt.u64.u32 %rd3, %r4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd4], %f3;
L_ADD_DONE:
    ret;
}

.visible .entry add_bias_bf16(
    .param .u64 p_dst,
    .param .u64 p_bias,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .u16 %rs<2>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_bias];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_AB_BF16_DONE;
    cvt.u64.u32 %rd3, %r4;
    shl.b64 %rd4, %rd3, 2;
    shl.b64 %rd5, %rd3, 1;
    add.u64 %rd4, %rd1, %rd4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.f32 %f1, [%rd4];
    ld.global.u16 %rs1, [%rd5];
    cvt.u32.u16 %r5, %rs1;
    shl.b32 %r5, %r5, 16;
    mov.b32 %f2, %r5;
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd4], %f3;
L_AB_BF16_DONE:
    ret;
}

.visible .entry add_bias_f16(
    .param .u64 p_dst,
    .param .u64 p_bias,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .b16 %hb<2>;
    .reg .f16 %hf<2>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_bias];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_AB_F16_DONE;
    cvt.u64.u32 %rd3, %r4;
    shl.b64 %rd4, %rd3, 2;
    shl.b64 %rd5, %rd3, 1;
    add.u64 %rd4, %rd1, %rd4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.f32 %f1, [%rd4];
    ld.global.b16 %hb1, [%rd5];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f2, %hf1;
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd4], %f3;
L_AB_F16_DONE:
    ret;
}

.visible .entry swiglu_f32(
    .param .u64 p_out,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_n
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<6>;
    .reg .f32 %f<10>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_gate];
    ld.param.u64 %rd3, [p_up];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_SWI_DONE;
    cvt.u64.u32 %rd4, %r4;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd2, %rd4;
    add.u64 %rd6, %rd3, %rd4;
    add.u64 %rd7, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];       // g
    ld.global.f32 %f2, [%rd6];       // u
    neg.f32 %f3, %f1;
    mul.f32 %f4, %f3, 0f3FB8AA3B;    // -g * log2(e)
    ex2.approx.f32 %f5, %f4;         // exp(-g)
    add.f32 %f6, %f5, 0f3F800000;    // 1 + exp(-g)
    div.approx.f32 %f7, %f1, %f6;    // silu(g)
    mul.f32 %f8, %f7, %f2;
    st.global.f32 [%rd7], %f8;
L_SWI_DONE:
    ret;
}

.visible .entry embed_lookup_f32(
    .param .u64 p_out,
    .param .u64 p_tbl,
    .param .u32 p_row,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .f32 %f<2>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_tbl];
    ld.param.u32 %r1, [p_row];
    ld.param.u32 %r2, [p_n];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_EMB_F32_DONE;
    cvt.u64.u32 %rd3, %r1;
    cvt.u64.u32 %rd4, %r2;
    mul.lo.u64 %rd3, %rd3, %rd4;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd3, %rd3, %rd5;
    shl.b64 %rd3, %rd3, 2;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd3;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    st.global.f32 [%rd7], %f1;
L_EMB_F32_DONE:
    ret;
}

.visible .entry embed_lookup_bf16(
    .param .u64 p_out,
    .param .u64 p_tbl,
    .param .u32 p_row,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .u16 %rs<2>;
    .reg .f32 %f<2>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_tbl];
    ld.param.u32 %r1, [p_row];
    ld.param.u32 %r2, [p_n];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_EMB_BF16_DONE;
    cvt.u64.u32 %rd3, %r1;
    cvt.u64.u32 %rd4, %r2;
    mul.lo.u64 %rd3, %rd3, %rd4;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd3, %rd3, %rd5;
    shl.b64 %rd3, %rd3, 1;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd3;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.u16 %rs1, [%rd6];
    cvt.u32.u16 %r6, %rs1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    st.global.f32 [%rd7], %f1;
L_EMB_BF16_DONE:
    ret;
}

.visible .entry embed_lookup_f16(
    .param .u64 p_out,
    .param .u64 p_tbl,
    .param .u32 p_row,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .b16 %hb<2>;
    .reg .f16 %hf<2>;
    .reg .f32 %f<2>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_tbl];
    ld.param.u32 %r1, [p_row];
    ld.param.u32 %r2, [p_n];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_EMB_F16_DONE;
    cvt.u64.u32 %rd3, %r1;
    cvt.u64.u32 %rd4, %r2;
    mul.lo.u64 %rd3, %rd3, %rd4;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd3, %rd3, %rd5;
    shl.b64 %rd3, %rd3, 1;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd3;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.b16 %hb1, [%rd6];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f1, %hf1;
    st.global.f32 [%rd7], %f1;
L_EMB_F16_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// gqa_attention_f32(out, q, k_cache, v_cache, scores_buf, scores_stride,
//                   num_q_heads, num_kv_heads, head_dim, seq_len, scale)
// Grid: (num_q_heads, 1, 1), Block: (128, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry gqa_attention_f32(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_scores,
    .param .u32 p_s_stride,
    .param .u32 p_qh,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_seq,
    .param .f32 p_scale,
    .param .u64 p_decode_pos
) {
    .shared .align 4 .f32 s_red[128];
    .shared .align 4 .f32 s_max;
    .shared .align 4 .f32 s_inv_sum;
    .reg .u64 %rd<20>;
    .reg .u32 %r<22>;
    .reg .f32 %f<12>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_q];
    ld.param.u64 %rd3, [p_k];
    ld.param.u64 %rd4, [p_v];
    ld.param.u64 %rd5, [p_scores];
    ld.param.u32 %r1, [p_s_stride];
    ld.param.u32 %r2, [p_qh];
    ld.param.u32 %r3, [p_kvh];
    ld.param.u32 %r4, [p_hd];
    ld.param.u32 %r5, [p_seq];
    // Eager callers supply immediate values. Graph replay reads the current KV slot.
    .reg .u64 pos_ptr;
    .reg .pred dynamic_pos;
    ld.param.u64 pos_ptr, [p_decode_pos];
    setp.ne.u64 dynamic_pos, pos_ptr, 0;
    @dynamic_pos ld.global.u32 %r5, [pos_ptr];
    @dynamic_pos add.u32 %r5, %r5, 1;
    ld.param.f32 %f1, [p_scale];

    mov.u32 %r6, %ctaid.x;           // q_head h
    mov.u32 %r7, %tid.x;             // tid 0..127
    div.u32 %r8, %r2, %r3;           // group_size
    div.u32 %r9, %r6, %r8;           // kv_h = h / group_size
    mul.lo.u32 %r10, %r3, %r4;       // kv_stride = num_kv_heads * head_dim

    // q_head_ptr = q + h * head_dim * 4
    mul.lo.u32 %r11, %r6, %r4;
    cvt.u64.u32 %rd6, %r11;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;        // rd7 = q_head
    add.u64 %rd8, %rd1, %rd6;        // rd8 = out_head

    // scores_head = scores + h * scores_stride * 4
    mul.lo.u32 %r12, %r6, %r1;
    cvt.u64.u32 %rd9, %r12;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd5, %rd9;        // rd9 = scores_head

    // kv_head_off = kv_h * head_dim * 4
    mul.lo.u32 %r13, %r9, %r4;
    cvt.u64.u32 %rd10, %r13;
    shl.b64 %rd10, %rd10, 2;

    // Pass 1: scores[t] = dot(q_head, k[t]) * scale, local max
    mov.f32 %f2, 0fFF800000;         // -inf
    mov.u32 %r14, %r7;               // t = tid
L_GQA_P1:
    setp.ge.u32 %p1, %r14, %r5;
    @%p1 bra L_GQA_P1_RED;

    mul.lo.u32 %r15, %r14, %r10;
    cvt.u64.u32 %rd11, %r15;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    add.u64 %rd11, %rd11, %rd10;     // k_head_t

    mov.f32 %f3, 0f00000000;         // dot
    mov.u32 %r16, 0;
L_GQA_DOT:
    setp.ge.u32 %p2, %r16, %r4;
    @%p2 bra L_GQA_DOT_DONE;
    cvt.u64.u32 %rd12, %r16;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd7, %rd12;
    add.u64 %rd14, %rd11, %rd12;
    ld.global.f32 %f4, [%rd13];
    ld.global.f32 %f5, [%rd14];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r16, %r16, 1;
    bra L_GQA_DOT;

L_GQA_DOT_DONE:
    mul.f32 %f3, %f3, %f1;
    cvt.u64.u32 %rd15, %r14;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd9, %rd15;
    st.global.f32 [%rd15], %f3;
    max.f32 %f2, %f2, %f3;
    add.u32 %r14, %r14, 128;
    bra L_GQA_P1;

L_GQA_P1_RED:
    mov.u64 %rd16, s_red;
    cvt.u64.u32 %rd17, %r7;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd16, %rd17;
    st.shared.f32 [%rd18], %f2;
    bar.sync 0;

    mov.u32 %r17, 64;
L_GQA_MAX_TREE:
    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra L_GQA_MAX_DONE;
    setp.ge.u32 %p2, %r7, %r17;
    @%p2 bra L_GQA_MAX_NEXT;
    add.u32 %r18, %r7, %r17;
    cvt.u64.u32 %rd19, %r18;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd16, %rd19;
    ld.shared.f32 %f4, [%rd18];
    ld.shared.f32 %f5, [%rd19];
    max.f32 %f4, %f4, %f5;
    st.shared.f32 [%rd18], %f4;
L_GQA_MAX_NEXT:
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra L_GQA_MAX_TREE;

L_GQA_MAX_DONE:
    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra L_GQA_P2_SYNC;
    ld.shared.f32 %f6, [s_red];
    st.shared.f32 [s_max], %f6;
L_GQA_P2_SYNC:
    bar.sync 0;
    ld.shared.f32 %f6, [s_max];

    // Pass 2: exp(score - max), store back, sum
    mov.f32 %f7, 0f00000000;
    mov.u32 %r14, %r7;
L_GQA_P2:
    setp.ge.u32 %p1, %r14, %r5;
    @%p1 bra L_GQA_P2_RED;
    cvt.u64.u32 %rd15, %r14;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd9, %rd15;
    ld.global.f32 %f4, [%rd15];
    sub.f32 %f4, %f4, %f6;
    mul.f32 %f4, %f4, 0f3FB8AA3B;    // log2(e)
    ex2.approx.f32 %f4, %f4;
    st.global.f32 [%rd15], %f4;
    add.f32 %f7, %f7, %f4;
    add.u32 %r14, %r14, 128;
    bra L_GQA_P2;

L_GQA_P2_RED:
    st.shared.f32 [%rd18], %f7;
    bar.sync 0;
    mov.u32 %r17, 64;
L_GQA_SUM_TREE:
    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra L_GQA_SUM_DONE;
    setp.ge.u32 %p2, %r7, %r17;
    @%p2 bra L_GQA_SUM_NEXT;
    add.u32 %r18, %r7, %r17;
    cvt.u64.u32 %rd19, %r18;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd16, %rd19;
    ld.shared.f32 %f4, [%rd18];
    ld.shared.f32 %f5, [%rd19];
    add.f32 %f4, %f4, %f5;
    st.shared.f32 [%rd18], %f4;
L_GQA_SUM_NEXT:
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra L_GQA_SUM_TREE;

L_GQA_SUM_DONE:
    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra L_GQA_P3_SYNC;
    ld.shared.f32 %f8, [s_red];
    mov.f32 %f9, 0f3F800000;
    div.rn.f32 %f8, %f9, %f8;
    st.shared.f32 [s_inv_sum], %f8;
L_GQA_P3_SYNC:
    bar.sync 0;
    ld.shared.f32 %f8, [s_inv_sum];

    // Pass 3: weighted sum over V for each dimension d
    mov.u32 %r19, %r7;               // d = tid
L_GQA_D_LOOP:
    setp.ge.u32 %p1, %r19, %r4;
    @%p1 bra L_GQA_DONE;
    mov.f32 %f10, 0f00000000;
    mov.u32 %r20, 0;                 // t = 0
L_GQA_V_LOOP:
    setp.ge.u32 %p2, %r20, %r5;
    @%p2 bra L_GQA_V_DONE;
    cvt.u64.u32 %rd15, %r20;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd9, %rd15;
    ld.global.f32 %f4, [%rd15];      // unnormalized prob

    mul.lo.u32 %r21, %r20, %r10;
    cvt.u64.u32 %rd11, %r21;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd4, %rd11;
    add.u64 %rd11, %rd11, %rd10;     // v_head_t
    cvt.u64.u32 %rd12, %r19;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd11, %rd11, %rd12;
    ld.global.f32 %f5, [%rd11];
    fma.rn.f32 %f10, %f4, %f5, %f10;
    add.u32 %r20, %r20, 1;
    bra L_GQA_V_LOOP;

L_GQA_V_DONE:
    mul.f32 %f10, %f10, %f8;
    cvt.u64.u32 %rd12, %r19;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd8, %rd12;
    st.global.f32 [%rd13], %f10;
    add.u32 %r19, %r19, 128;
    bra L_GQA_D_LOOP;

L_GQA_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// Fused quantized matvec: matvec_aq8_0 & matvec_aq4_0 (group size 32)
// AQ8_0 block = 34 bytes: [f16 scale (2B), int8 q[32] (32B)]
// AQ4_0 block = 18 bytes: [f16 scale (2B), uint8 packed[16] (16B)] (lo nibble - 8, hi nibble - 8)
// -----------------------------------------------------------------------------
.visible .entry matvec_aq8_0(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .s32 %ri<4>;
    .reg .f32 %f<8>;
    .reg .pred %p<3>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_out_dim];
    ld.param.u32 %r2, [p_in_dim];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;             // warp_id
    and.b32 %r5, %r3, 31;            // lane 0..31 = element within 32-elem block!
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;     // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_AQ8_DONE;

    shr.u32 %r8, %r2, 5;             // num_blocks_per_row = in_dim / 32
    mul.lo.u32 %r9, %r8, 34;         // row_bytes
    cvt.u64.u32 %rd4, %r7;
    cvt.u64.u32 %rd5, %r9;
    mul.lo.u64 %rd6, %rd4, %rd5;
    add.u64 %rd2, %rd2, %rd6;        // row block ptr

    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;                 // block idx
L_AQ8_BLK:
    setp.ge.u32 %p2, %r10, %r8;
    @%p2 bra L_AQ8_RED;

    mul.lo.u32 %r11, %r10, 34;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd8, %rd2, %rd7;        // block ptr
    ld.global.b16 %hb1, [%rd8];
    mov.b16 %hf1, %hb1;
    cvt.f32.f16 %f2, %hf1;           // scale

    cvt.u64.u32 %rd9, %r5;
    add.u64 %rd10, %rd8, 2;
    add.u64 %rd10, %rd10, %rd9;
    ld.global.s8 %ri1, [%rd10];
    cvt.rn.f32.s32 %f3, %ri1;
    mul.f32 %f3, %f3, %f2;

    shl.b32 %r12, %r10, 5;
    add.u32 %r12, %r12, %r5;
    cvt.u64.u32 %rd11, %r12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f4, %f1;

    add.u32 %r10, %r10, 1;
    bra L_AQ8_BLK;

L_AQ8_RED:
    shfl.sync.down.b32 %f5, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_AQ8_DONE;
    shl.b64 %rd12, %rd4, 2;
    add.u64 %rd12, %rd1, %rd12;
    st.global.f32 [%rd12], %f1;
L_AQ8_DONE:
    ret;
}

.visible .entry matvec_aq4_0(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<18>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .s32 %ri<4>;
    .reg .f32 %f<10>;
    .reg .pred %p<4>;
    .reg .u32 word, index, bits, bytePos, remaining, evenIdx, oddIdx, evenShift, oddShift;
    .reg .f32 act<6>;
    .reg .u64 addr, offset;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_x];
    ld.param.u32 %r1, [p_out_dim];
    ld.param.u32 %r2, [p_in_dim];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;             // warp_id
    and.b32 %r5, %r3, 31;            // lane 0..31 -> covers 16 bytes (lo for 0..15, hi for 16..31)
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;     // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_AQ4_DONE;

    shr.u32 %r8, %r2, 5;             // num_blocks_per_row
    mul.lo.u32 %r9, %r8, 18;         // row_bytes
    cvt.u64.u32 %rd4, %r7;
    cvt.u64.u32 %rd5, %r9;
    mul.lo.u64 %rd6, %rd4, %rd5;
    add.u64 %rd2, %rd2, %rd6;

    and.b32 %r11, %r5, 15;           // byte index 0..15
    shr.u32 %r12, %r5, 4;            // 0 = low nibble, 1 = high nibble
    shl.b32 %r13, %r12, 2;           // shift = 0 or 4

    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;
L_AQ4_BLK:
    setp.ge.u32 %p2, %r10, %r8;
    @%p2 bra L_AQ4_RED;

    mul.wide.u32 %rd7, %r10, 18;
    add.u64 %rd8, %rd2, %rd7;
    mad.lo.u32 %r16, %r10, 32, %r5;
    mul.wide.u32 %rd11, %r16, 4;
    add.u64 %rd11, %rd3, %rd11;

    // Six 18-byte blocks fit in 27 lanes. A halfword-aligned
    // row peels one block. Odd addresses and tails use byte loads.
    sub.u32 remaining, %r8, %r10;
    setp.lt.u32 %p3, remaining, 6;
    @%p3 bra L_AQ4_SINGLE;
    and.b64 offset, %rd8, 3;
    setp.ne.u64 %p3, offset, 0;
    @%p3 bra L_AQ4_SINGLE;
    setp.lt.u32 %p3, %r5, 27;
    mul.wide.u32 offset, %r5, 4;
    add.u64 addr, %rd8, offset;
    mov.u32 word, 0;
    @%p3 ld.global.u32 word, [addr];
    // Even payloads start two bytes into a word, odd ones at byte 0.
    // Hoist both selectors out of the unrolled sequence.
    add.u32 bytePos, %r11, 2;
    shr.u32 evenIdx, bytePos, 2;
    and.b32 evenShift, bytePos, 3;
    mad.lo.u32 evenShift, evenShift, 8, %r13;
    shr.u32 oddIdx, %r11, 2;
    and.b32 oddShift, %r11, 3;
    mad.lo.u32 oddShift, oddShift, 8, %r13;
    ld.global.f32 act0, [%rd11+0];
    ld.global.f32 act1, [%rd11+128];
    ld.global.f32 act2, [%rd11+256];
    ld.global.f32 act3, [%rd11+384];
    ld.global.f32 act4, [%rd11+512];
    ld.global.f32 act5, [%rd11+640];
    )ptx"
// Scale word, half shift, payload word, byte selector and activation.
// Keep the six FMAs in ascending block order.
#define AETHER_AQ4_STEP(S, H, W, I, B, X) \
    "shfl.sync.idx.b32 bits, word, " #S ", 31, 0xffffffff;\n" \
    "shr.u32 bits, bits, " #H "; cvt.u16.u32 %hb1, bits; cvt.f32.f16 %f2, %hb1;\n" \
    "add.u32 index, " #I ", " #W "; shfl.sync.idx.b32 bits, word, index, 31, 0xffffffff;\n" \
    "bfe.u32 %r15, bits, " #B ", 4; sub.s32 %ri1, %r15, 8;\n" \
    "cvt.rn.f32.s32 %f3, %ri1; mul.f32 %f3, %f3, %f2;\n" \
    "fma.rn.f32 %f1, %f3, " #X ", %f1;\n"
    AETHER_AQ4_STEP(0,  0,  0, evenIdx, evenShift, act0)
    AETHER_AQ4_STEP(4, 16,  5, oddIdx,  oddShift,  act1)
    AETHER_AQ4_STEP(9,  0,  9, evenIdx, evenShift, act2)
    AETHER_AQ4_STEP(13,16, 14, oddIdx,  oddShift,  act3)
    AETHER_AQ4_STEP(18, 0, 18, evenIdx, evenShift, act4)
    AETHER_AQ4_STEP(22,16, 23, oddIdx,  oddShift,  act5)
#undef AETHER_AQ4_STEP
R"ptx(
    add.u32 %r10, %r10, 6;
    bra L_AQ4_BLK;

L_AQ4_SINGLE:
    ld.global.u8 bits, [%rd8];
    ld.global.u8 word, [%rd8+1];
    mad.lo.u32 bits, word, 256, bits;
    cvt.u16.u32 %hb1, bits;
    cvt.f32.f16 %f2, %hb1;
    cvt.u64.u32 %rd9, %r11;
    add.u64 %rd10, %rd8, %rd9;
    ld.global.u8 %r15, [%rd10+2];
    bfe.u32 %r15, %r15, %r13, 4;
    sub.s32 %ri1, %r15, 8;
    cvt.rn.f32.s32 %f3, %ri1;
    mul.f32 %f3, %f3, %f2;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u32 %r10, %r10, 1;
    bra L_AQ4_BLK;

L_AQ4_RED:
    shfl.sync.down.b32 %f5, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_AQ4_DONE;
    shl.b64 %rd12, %rd4, 2;
    add.u64 %rd12, %rd1, %rd12;
    st.global.f32 [%rd12], %f1;
L_AQ4_DONE:
    ret;
}

// AQ2_0: half scale, half minimum, 32 little-endian two-bit codes.
.visible .entry matvec_aq2_0(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<18>;
    .reg .b16 %hb<4>;
    .reg .f16 %hf<4>;
    .reg .s32 %ri<4>;
    .reg .f32 %f<10>;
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
    @%p1 bra L_AQ2_DONE;

    shr.u32 %r8, %r2, 5;             // num_blocks_per_row
    mul.lo.u32 %r9, %r8, 12;         // row_bytes
    cvt.u64.u32 %rd4, %r7;
    cvt.u64.u32 %rd5, %r9;
    mul.lo.u64 %rd6, %rd4, %rd5;
    add.u64 %rd2, %rd2, %rd6;


    shr.u32 %r11, %r5, 2;
    and.b32 %r12, %r5, 3;
    shl.b32 %r13, %r12, 1;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;
L_AQ2_BLK:
    ld.global.b16 %hb1, [%rd2];
    ld.global.b16 %hb2, [%rd2+2];
    cvt.f32.f16 %f2, %hb1;
    cvt.f32.f16 %f3, %hb2;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.u8 %r14, [%rd8+4];
    bfe.u32 %r15, %r14, %r13, 2;
    cvt.rn.f32.u32 %f4, %r15;
    fma.rn.f32 %f4, %f4, %f2, %f3;
    mad.lo.u32 %r16, %r10, 32, %r5;
    mul.wide.u32 %rd11, %r16, 4;
    add.u64 %rd11, %rd3, %rd11;
    ld.global.f32 %f6, [%rd11];
    fma.rn.f32 %f1, %f4, %f6, %f1;
    add.u64 %rd2, %rd2, 12;
    add.u32 %r10, %r10, 1;
    setp.lt.u32 %p2, %r10, %r8;
    @%p2 bra L_AQ2_BLK;


    shfl.sync.down.b32 %f5, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;
    shfl.sync.down.b32 %f5, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f5;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_AQ2_DONE;
    shl.b64 %rd12, %rd4, 2;
    add.u64 %rd12, %rd1, %rd12;
    st.global.f32 [%rd12], %f1;
L_AQ2_DONE:
    ret;
}
)ptx";

}  // namespace aether
