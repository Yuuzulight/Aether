#pragma once

namespace aether {

// Clean-room PTX 7.5 kernels for CUDA MoE accumulation (`axpy_f32`) and
// DeepSeek Engram conditional memory gating & depthwise causal ShortConv fusion.
inline constexpr const char* kAetherCudaEngramPtx = R"ptx(
.version 7.5
.target sm_75
.address_size 64

// A null scalar initializes an empty shared branch to zero.
.visible .entry shared_gate_f32(
    .param .u64 dst, .param .u64 scalar, .param .u32 n
) {
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<3>;
    .reg .pred %p;
    ld.param.u64 %rd1, [dst];
    ld.param.u64 %rd2, [scalar];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    setp.ge.u32 %p, %r2, %r1;
    @%p ret;
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd1, %rd1, %rd3;
    mov.f32 %f1, 0f00000000;
    setp.eq.u64 %p, %rd2, 0;
    @%p bra STORE_SHARED;
    ld.global.f32 %f2, [%rd2];
    mul.f32 %f2, %f2, 0fBFB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.f32 %f2, %f2;
    ld.global.f32 %f1, [%rd1];
    mul.f32 %f1, %f1, %f2;
STORE_SHARED:
    st.global.f32 [%rd1], %f1;
    ret;
}

// -----------------------------------------------------------------------------
// axpy_f32(dst, src, scale, n): dst[i] += scale * src[i]
// -----------------------------------------------------------------------------
.visible .entry axpy_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .f32 p_scale,
    .param .u32 p_n
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<5>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.f32 %f1, [p_scale];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_AX_DONE;

    cvt.u64.u32 %rd3, %r4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    fma.rn.f32 %f2, %f1, %f3, %f2;
    st.global.f32 [%rd4], %f2;
L_AX_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// engram_gate_dot_f32(alpha_out, h_norm, k_norm, n, inv_sqrt_d, use_sqrt_gate)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry engram_gate_dot_f32(
    .param .u64 p_alpha,
    .param .u64 p_h,
    .param .u64 p_k,
    .param .u32 p_n,
    .param .f32 p_inv_sqrt_d,
    .param .u32 p_use_sqrt
) {
    .shared .align 8 .f64 s_dot[256];
    .reg .u64 %rd<12>;
    .reg .u32 %r<8>;
    .reg .f32 %f<10>;
    .reg .f64 %fd<6>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_alpha];
    ld.param.u64 %rd2, [p_h];
    ld.param.u64 %rd3, [p_k];
    ld.param.u32 %r1, [p_n];
    ld.param.f32 %f1, [p_inv_sqrt_d];
    ld.param.u32 %r2, [p_use_sqrt];

    mov.u32 %r3, %tid.x;
    mov.f64 %fd1, 0d0000000000000000;
    mov.u32 %r4, %r3;
L_EG_SUM:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_EG_RED;
    cvt.u64.u32 %rd4, %r4;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd2, %rd4;
    add.u64 %rd6, %rd3, %rd4;
    ld.global.f32 %f2, [%rd5];
    ld.global.f32 %f3, [%rd6];
    cvt.f64.f32 %fd2, %f2;
    cvt.f64.f32 %fd3, %f3;
    fma.rn.f64 %fd1, %fd2, %fd3, %fd1;
    add.u32 %r4, %r4, 256;
    bra L_EG_SUM;

L_EG_RED:
    mov.u64 %rd7, s_dot;
    cvt.u64.u32 %rd8, %r3;
    shl.b64 %rd8, %rd8, 3;
    add.u64 %rd9, %rd7, %rd8;
    st.shared.f64 [%rd9], %fd1;
    bar.sync 0;

    mov.u32 %r5, 128;
L_EG_TREE:
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra L_EG_SIG;
    setp.ge.u32 %p2, %r3, %r5;
    @%p2 bra L_EG_NEXT;
    add.u32 %r6, %r3, %r5;
    cvt.u64.u32 %rd10, %r6;
    shl.b64 %rd10, %rd10, 3;
    add.u64 %rd10, %rd7, %rd10;
    ld.shared.f64 %fd4, [%rd9];
    ld.shared.f64 %fd5, [%rd10];
    add.f64 %fd4, %fd4, %fd5;
    st.shared.f64 [%rd9], %fd4;
L_EG_NEXT:
    bar.sync 0;
    shr.u32 %r5, %r5, 1;
    bra L_EG_TREE;

L_EG_SIG:
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_EG_DONE;
    ld.shared.f64 %fd4, [s_dot];
    cvt.rn.f32.f64 %f4, %fd4;
    mul.f32 %f4, %f4, %f1;

    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra L_EG_ACT;
    abs.f32 %f5, %f4;
    sqrt.rn.f32 %f5, %f5;
    setp.lt.f32 %p3, %f4, 0f00000000;
    neg.f32 %f6, %f5;
    selp.f32 %f4, %f6, %f5, %p3;

L_EG_ACT:
    neg.f32 %f6, %f4;
    max.f32 %f6, %f6, 0fC2B00000;
    min.f32 %f6, %f6, 0f42B00000;
    mul.f32 %f6, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f7, %f6;
    add.f32 %f7, 0f3F800000, %f7;
    div.rn.f32 %f8, 0f3F800000, %f7;
    st.global.f32 [%rd1], %f8;

L_EG_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// engram_scale_ptr_f32(out, v, alpha_ptr, n): out[i] = (*alpha_ptr) * v[i]
// -----------------------------------------------------------------------------
.visible .entry engram_scale_ptr_f32(
    .param .u64 p_out,
    .param .u64 p_v,
    .param .u64 p_alpha,
    .param .u32 p_n
) {
    .reg .u64 %rd<7>;
    .reg .u32 %r<5>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_alpha];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_ESC_DONE;

    ld.global.f32 %f1, [%rd3];
    cvt.u64.u32 %rd4, %r4;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd2, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    mul.f32 %f3, %f1, %f2;
    st.global.f32 [%rd6], %f3;
L_ESC_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// engram_shortconv_silu_add_f32(x, gated, conv_in, state, w, dim, kernel)
// Computes depthwise causal Conv1D(conv_in, state) -> SiLU, and adds
// (gated + silu(conv)) into x_inout.
// -----------------------------------------------------------------------------
.visible .entry engram_shortconv_silu_add_f32(
    .param .u64 p_x,
    .param .u64 p_gated,
    .param .u64 p_in,
    .param .u64 p_state,
    .param .u64 p_w,
    .param .u32 p_dim,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .u64 %rd<20>;
    .reg .u32 %r<11>;
    .reg .f32 %f<15>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_gated];
    ld.param.u64 %rd3, [p_in];
    ld.param.u64 %rd4, [p_state];
    ld.param.u64 %rd5, [p_w];
    ld.param.u32 %r1, [p_dim];
    ld.param.u32 %r2, [p_k];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_ESC_ADD_DONE;

    // Each thread owns one channel's persistent history across all rows.
    ld.param.u32 %r10, [p_batch];
    mul.wide.u32 %rd19, %r1, 4;
L_ESC_ROW:
    sub.u32 %r6, %r2, 1;             // hist_len = k - 1
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f1, [%rd8];       // cur = conv_in[c]

    cvt.u64.u32 %rd9, %r2;
    mul.lo.u64 %rd9, %rd6, %rd9;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd5, %rd9;       // w_ptr = w + c*k

    cvt.u64.u32 %rd11, %r6;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd10, %rd11;
    ld.global.f32 %f2, [%rd12];
    mul.f32 %f3, %f1, %f2;           // acc = cur * w[hist_len]

    setp.eq.u32 %p2, %r6, 0;
    @%p2 bra L_ESC_ADD_SILU;

    cvt.u64.u32 %rd13, %r6;
    mul.lo.u64 %rd13, %rd6, %rd13;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd4, %rd13;      // h_ptr = state + c*hist_len

    mov.u32 %r7, 0;
L_ESC_ADD_DOT:
    setp.ge.u32 %p3, %r7, %r6;
    @%p3 bra L_ESC_ADD_SHIFT_INIT;
    cvt.u64.u32 %rd15, %r7;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd14, %rd15;
    add.u64 %rd17, %rd10, %rd15;
    ld.global.f32 %f4, [%rd16];
    ld.global.f32 %f5, [%rd17];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r7, %r7, 1;
    bra L_ESC_ADD_DOT;

L_ESC_ADD_SHIFT_INIT:
    sub.u32 %r8, %r6, 1;
    mov.u32 %r7, 0;
L_ESC_ADD_SHIFT:
    setp.ge.u32 %p3, %r7, %r8;
    @%p3 bra L_ESC_ADD_STORE_CUR;
    cvt.u64.u32 %rd15, %r7;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd14, %rd15;
    ld.global.f32 %f4, [%rd16 + 4];
    st.global.f32 [%rd16], %f4;
    add.u32 %r7, %r7, 1;
    bra L_ESC_ADD_SHIFT;

L_ESC_ADD_STORE_CUR:
    cvt.u64.u32 %rd15, %r8;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd14, %rd15;
    st.global.f32 [%rd16], %f1;

L_ESC_ADD_SILU:
    neg.f32 %f6, %f3;
    max.f32 %f6, %f6, 0fC2B00000;
    min.f32 %f6, %f6, 0f42B00000;
    mul.f32 %f7, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f8, %f7;
    add.f32 %f9, 0f3F800000, %f8;
    div.rn.f32 %f10, 0f3F800000, %f9;
    mul.f32 %f11, %f3, %f10;         // silu(acc)

    add.u64 %rd18, %rd1, %rd7;       // &x[c]
    add.u64 %rd12, %rd2, %rd7;       // &gated[c]
    ld.global.f32 %f12, [%rd18];
    ld.global.f32 %f13, [%rd12];
    add.f32 %f14, %f12, %f13;
    add.f32 %f14, %f14, %f11;
    st.global.f32 [%rd18], %f14;

    add.u64 %rd1, %rd1, %rd19;
    add.u64 %rd2, %rd2, %rd19;
    add.u64 %rd3, %rd3, %rd19;
    sub.u32 %r10, %r10, 1;
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra L_ESC_ROW;
L_ESC_ADD_DONE:
    ret;
}
)ptx";

}  // namespace aether
