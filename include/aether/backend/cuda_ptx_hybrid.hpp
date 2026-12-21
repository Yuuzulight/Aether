#pragma once

namespace aether {

// Clean-room PTX 7.5 kernels for Qwen3.5 hybrid execution (partial/M-RoPE, gated attention,
// causal depthwise Conv1D+SiLU, Gated DeltaNet recurrent state update, and RMSNormGated).
inline constexpr const char* kAetherCudaHybridPtx = R"ptx(
.version 7.5
.target sm_75
.address_size 64

// -----------------------------------------------------------------------------
// rope_partial_f32(vec, cos_sin_row, num_heads, head_dim, rotary_dim)
// -----------------------------------------------------------------------------
.visible .entry rope_partial_f32(
    .param .u64 p_vec,
    .param .u64 p_cs,
    .param .u32 p_heads,
    .param .u32 p_hd,
    .param .u32 p_rdim,
    .param .u64 p_decode_pos
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<14>;
    .reg .f32 %f<10>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_vec];
    ld.param.u64 %rd2, [p_cs];
    ld.param.u32 %r1, [p_heads];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r12, [p_rdim];
    // Eager callers supply immediate values. Graph replay reads the current KV slot.
    .reg .u64 pos_ptr;
    .reg .pred dynamic_pos;
    ld.param.u64 pos_ptr, [p_decode_pos];
    setp.ne.u64 dynamic_pos, pos_ptr, 0;
    .reg .u32 slot;
    @dynamic_pos ld.global.u32 slot, [pos_ptr];
    @dynamic_pos mul.wide.u32 pos_ptr, slot, %r12;
    @dynamic_pos shl.b64 pos_ptr, pos_ptr, 2;
    @dynamic_pos add.u64 %rd2, %rd2, pos_ptr;

    shr.u32 %r3, %r12, 1;            // half = rotary_dim / 2
    mul.lo.u32 %r4, %r1, %r3;        // total pairs
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r5, 256, %r6;   // gid
    setp.ge.u32 %p1, %r7, %r4;
    @%p1 bra L_RP_DONE;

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
    shl.b64 %rd5, %rd5, 3;
    add.u64 %rd5, %rd2, %rd5;

    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    ld.global.f32 %f4, [%rd5 + 4];

    mul.f32 %f5, %f1, %f3;
    mul.f32 %f6, %f2, %f4;
    sub.f32 %f7, %f5, %f6;

    mul.f32 %f8, %f2, %f3;
    fma.rn.f32 %f9, %f1, %f4, %f8;

    st.global.f32 [%rd3], %f7;
    st.global.f32 [%rd4], %f9;
L_RP_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// split_q_gate_f32(q_out, gate_out, q_gate_in, num_heads, head_dim)
// De-interleaves per-head [Q_h (hd), Gate_h (hd)] into contiguous Q and Gate.
// -----------------------------------------------------------------------------
.visible .entry split_q_gate_f32(
    .param .u64 p_q,
    .param .u64 p_g,
    .param .u64 p_in,
    .param .u32 p_heads,
    .param .u32 p_hd
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<12>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_g];
    ld.param.u64 %rd3, [p_in];
    ld.param.u32 %r1, [p_heads];
    ld.param.u32 %r2, [p_hd];

    mul.lo.u32 %r3, %r1, %r2;        // total
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r4, 256, %r5;
    setp.ge.u32 %p1, %r6, %r3;
    @%p1 bra L_SQG_DONE;

    div.u32 %r7, %r6, %r2;           // h
    rem.u32 %r8, %r6, %r2;           // d
    shl.b32 %r9, %r2, 1;             // 2 * hd
    mad.lo.u32 %r10, %r7, %r9, %r8;  // src_q_idx = h * 2*hd + d
    add.u32 %r11, %r10, %r2;         // src_g_idx = src_q_idx + hd

    cvt.u64.u32 %rd4, %r10;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd3, %rd4;
    ld.global.f32 %f1, [%rd4];

    cvt.u64.u32 %rd5, %r11;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd3, %rd5;
    ld.global.f32 %f2, [%rd5];

    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd1, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    st.global.f32 [%rd7], %f1;
    st.global.f32 [%rd8], %f2;
L_SQG_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// mul_sigmoid_inplace_f32(dst, gate, n)
// -----------------------------------------------------------------------------
.visible .entry mul_sigmoid_inplace_f32(
    .param .u64 p_dst,
    .param .u64 p_gate,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .f32 %f<10>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_gate];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_MS_DONE;

    cvt.u64.u32 %rd3, %r4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;

    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    neg.f32 %f3, %f2;
    max.f32 %f3, %f3, 0fC2B00000;    // clamp(-g, -88.0, 88.0)
    min.f32 %f3, %f3, 0f42B00000;
    mul.f32 %f4, %f3, 0f3FB8AA3B;    // * log2(e)
    ex2.approx.f32 %f5, %f4;
    add.f32 %f6, 0f3F800000, %f5;
    div.rn.f32 %f7, 0f3F800000, %f6;
    mul.f32 %f8, %f1, %f7;
    st.global.f32 [%rd4], %f8;
L_MS_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// conv1d_silu_step_f32(qkv_inout, conv_state, conv_w, conv_dim, conv_kernel)
// -----------------------------------------------------------------------------
.visible .entry conv1d_silu_step_f32(
    .param .u64 p_qkv,
    .param .u64 p_state,
    .param .u64 p_w,
    .param .u32 p_dim,
    .param .u32 p_k
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<12>;
    .reg .f32 %f<12>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_qkv];
    ld.param.u64 %rd2, [p_state];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r1, [p_dim];
    ld.param.u32 %r2, [p_k];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;   // channel c
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_C1D_DONE;

    sub.u32 %r6, %r2, 1;             // hist_len = k - 1
    cvt.u64.u32 %rd4, %r5;
    shl.b64 %rd5, %rd4, 2;
    add.u64 %rd6, %rd1, %rd5;        // &qkv[c]
    ld.global.f32 %f1, [%rd6];       // cur = qkv[c]

    cvt.u64.u32 %rd7, %r2;
    mul.lo.u64 %rd7, %rd4, %rd7;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd3, %rd7;        // w_ptr = conv_w + c*k

    cvt.u64.u32 %rd9, %r6;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd8, %rd9;
    ld.global.f32 %f2, [%rd10];      // w[hist_len]
    mul.f32 %f3, %f1, %f2;           // acc = cur * w[hist_len]

    setp.eq.u32 %p2, %r6, 0;
    @%p2 bra L_C1D_SILU;

    cvt.u64.u32 %rd11, %r6;
    mul.lo.u64 %rd11, %rd4, %rd11;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd2, %rd11;      // h_ptr = conv_state + c*hist_len

    mov.u32 %r7, 0;
L_C1D_DOT:
    setp.ge.u32 %p3, %r7, %r6;
    @%p3 bra L_C1D_SHIFT_INIT;
    cvt.u64.u32 %rd13, %r7;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd12, %rd13;
    add.u64 %rd15, %rd8, %rd13;
    ld.global.f32 %f4, [%rd14];
    ld.global.f32 %f5, [%rd15];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r7, %r7, 1;
    bra L_C1D_DOT;

L_C1D_SHIFT_INIT:
    sub.u32 %r8, %r6, 1;             // hist_len - 1
    mov.u32 %r7, 0;
L_C1D_SHIFT:
    setp.ge.u32 %p3, %r7, %r8;
    @%p3 bra L_C1D_STORE_CUR;
    cvt.u64.u32 %rd13, %r7;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd12, %rd13;
    ld.global.f32 %f4, [%rd14 + 4];
    st.global.f32 [%rd14], %f4;
    add.u32 %r7, %r7, 1;
    bra L_C1D_SHIFT;

L_C1D_STORE_CUR:
    cvt.u64.u32 %rd13, %r8;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd12, %rd13;
    st.global.f32 [%rd14], %f1;

L_C1D_SILU:
    neg.f32 %f6, %f3;
    max.f32 %f6, %f6, 0fC2B00000;
    min.f32 %f6, %f6, 0f42B00000;
    mul.f32 %f7, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f8, %f7;
    add.f32 %f9, 0f3F800000, %f8;
    div.rn.f32 %f10, 0f3F800000, %f9;
    mul.f32 %f11, %f3, %f10;
    st.global.f32 [%rd6], %f11;
L_C1D_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// gated_delta_step_f32(out, s_state, qkv, alpha_in, beta_in, ssm_a, dt_bias,
//                      num_k_heads, num_v_heads, head_dim)
// Grid: (num_v_heads, 1, 1), Block: (256, 1, 1), head_dim <= 256
// -----------------------------------------------------------------------------
.visible .entry gated_delta_step_f32(
    .param .u64 p_out,
    .param .u64 p_s,
    .param .u64 p_qkv,
    .param .u64 p_alpha,
    .param .u64 p_beta,
    .param .u64 p_ssma,
    .param .u64 p_dt,
    .param .u32 p_kh,
    .param .u32 p_vh,
    .param .u32 p_hd,
    .param .u32 p_grouped
) {
    .shared .align 8 .f64 s_rq[256];
    .shared .align 8 .f64 s_rk[256];
    .shared .align 4 .f32 s_q[256];
    .shared .align 4 .f32 s_k[256];
    .shared .align 4 .f32 s_invq;
    .shared .align 4 .f32 s_invk;
    .shared .align 4 .f32 s_decay;
    .shared .align 4 .f32 s_beta;
    .reg .u64 %rd<20>;
    .reg .u32 %r<16>;
    .reg .f32 %f<20>;
    .reg .f64 %fd<10>;
    .reg .pred %p<5>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_s];
    ld.param.u64 %rd3, [p_qkv];
    ld.param.u64 %rd4, [p_alpha];
    ld.param.u64 %rd5, [p_beta];
    ld.param.u64 %rd6, [p_ssma];
    ld.param.u64 %rd7, [p_dt];
    ld.param.u32 %r1, [p_kh];
    ld.param.u32 %r2, [p_vh];
    ld.param.u32 %r3, [p_hd];

    mov.u32 %r4, %ctaid.x;           // h
    mov.u32 %r5, %tid.x;             // i
    .reg .pred grouped;
    .reg .u32 ratio;
    ld.param.u32 ratio, [p_grouped];
    setp.ne.u32 grouped, ratio, 0;
    div.u32 ratio, %r2, %r1;
    @grouped div.u32 %r6, %r4, ratio;
    @!grouped rem.u32 %r6, %r4, %r1;
    mul.lo.u32 %r7, %r1, %r3;        // key_dim

    mov.f32 %f1, 0f00000000;         // fq
    mov.f32 %f2, 0f00000000;         // fk
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra L_GD_WR_NORM;

    mad.lo.u32 %r8, %r6, %r3, %r5;   // kh * hd + i
    cvt.u64.u32 %rd8, %r8;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.f32 %f1, [%rd9];       // q[kh, i]

    add.u32 %r9, %r8, %r7;           // key_dim + kh * hd + i
    cvt.u64.u32 %rd10, %r9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.f32 %f2, [%rd11];      // k[kh, i]

L_GD_WR_NORM:
    cvt.f64.f32 %fd1, %f1;
    mul.f64 %fd2, %fd1, %fd1;
    cvt.f64.f32 %fd3, %f2;
    mul.f64 %fd4, %fd3, %fd3;

    mov.u64 %rd12, s_rq;
    mov.u64 %rd13, s_rk;
    cvt.u64.u32 %rd14, %r5;
    shl.b64 %rd14, %rd14, 3;
    add.u64 %rd15, %rd12, %rd14;
    add.u64 %rd16, %rd13, %rd14;
    st.shared.f64 [%rd15], %fd2;
    st.shared.f64 [%rd16], %fd4;
    bar.sync 0;

    mov.u32 %r10, 128;
L_GD_TREE:
    setp.eq.u32 %p2, %r10, 0;
    @%p2 bra L_GD_SCALARS;
    setp.ge.u32 %p3, %r5, %r10;
    @%p3 bra L_GD_TREE_NEXT;
    add.u32 %r11, %r5, %r10;
    cvt.u64.u32 %rd17, %r11;
    shl.b64 %rd17, %rd17, 3;
    add.u64 %rd18, %rd12, %rd17;
    add.u64 %rd19, %rd13, %rd17;
    ld.shared.f64 %fd5, [%rd15];
    ld.shared.f64 %fd6, [%rd18];
    add.f64 %fd5, %fd5, %fd6;
    st.shared.f64 [%rd15], %fd5;
    ld.shared.f64 %fd5, [%rd16];
    ld.shared.f64 %fd6, [%rd19];
    add.f64 %fd5, %fd5, %fd6;
    st.shared.f64 [%rd16], %fd5;
L_GD_TREE_NEXT:
    bar.sync 0;
    shr.u32 %r10, %r10, 1;
    bra L_GD_TREE;

L_GD_SCALARS:
    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_GD_POST_SCALARS;

    // inv_q = (1 / sqrt(sq_q + 1e-6)) / sqrt(hd), inv_k = 1 / sqrt(sq_k + 1e-6)
    ld.shared.f64 %fd5, [s_rq];
    add.f64 %fd5, %fd5, 0d3EB0C6F7A0B5ED8D;  // 1e-6
    sqrt.rn.f64 %fd5, %fd5;
    cvt.rn.f64.u32 %fd7, %r3;
    sqrt.rn.f64 %fd7, %fd7;
    mul.f64 %fd5, %fd5, %fd7;
    mov.f64 %fd8, 0d3FF0000000000000;
    div.rn.f64 %fd5, %fd8, %fd5;
    cvt.rn.f32.f64 %f3, %fd5;
    st.shared.f32 [s_invq], %f3;

    ld.shared.f64 %fd6, [s_rk];
    add.f64 %fd6, %fd6, 0d3EB0C6F7A0B5ED8D;
    sqrt.rn.f64 %fd6, %fd6;
    div.rn.f64 %fd6, %fd8, %fd6;
    cvt.rn.f32.f64 %f4, %fd6;
    st.shared.f32 [s_invk], %f4;

    // decay & beta for head h
    cvt.u64.u32 %rd8, %r4;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd4, %rd8;
    add.u64 %rd10, %rd5, %rd8;
    add.u64 %rd11, %rd6, %rd8;
    add.u64 %rd17, %rd7, %rd8;
    ld.global.f32 %f5, [%rd9];       // alpha_in[h]
    ld.global.f32 %f6, [%rd17];      // dt_bias[h]
    ld.global.f32 %f7, [%rd11];      // ssm_a[h]
    ld.global.f32 %f8, [%rd10];      // beta_in[h]

    add.f32 %f9, %f5, %f6;           // a_in
    setp.gt.f32 %p4, %f9, 0f41A00000; // > 20.0
    @%p4 bra L_GD_SP_LARGE;
    setp.lt.f32 %p4, %f9, 0fC2B00000; // < -88.0
    @%p4 bra L_GD_SP_ZERO;
    mul.f32 %f10, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f11, %f10;
    add.f32 %f11, %f11, 0f3F800000;
    lg2.approx.f32 %f12, %f11;
    mul.f32 %f9, %f12, 0f3F317218;   // * ln(2)
    bra L_GD_SP_DONE;
L_GD_SP_ZERO:
    mov.f32 %f9, 0f00000000;
L_GD_SP_LARGE:
L_GD_SP_DONE:
    mul.f32 %f10, %f7, %f9;          // ssm_a * softplus(a_in)
    max.f32 %f10, %f10, 0fC2B00000;
    min.f32 %f10, %f10, 0f42B00000;
    mul.f32 %f10, %f10, 0f3FB8AA3B;
    ex2.approx.f32 %f11, %f10;       // decay
    st.shared.f32 [s_decay], %f11;

    neg.f32 %f12, %f8;
    max.f32 %f12, %f12, 0fC2B00000;
    min.f32 %f12, %f12, 0f42B00000;
    mul.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f13, %f12;
    add.f32 %f14, 0f3F800000, %f13;
    div.rn.f32 %f15, 0f3F800000, %f14; // beta
    st.shared.f32 [s_beta], %f15;

L_GD_POST_SCALARS:
    bar.sync 0;

    setp.ge.u32 %p2, %r5, %r3;
    @%p2 bra L_GD_POST_NORM_VEC;
    ld.shared.f32 %f3, [s_invq];
    ld.shared.f32 %f4, [s_invk];
    mul.f32 %f5, %f1, %f3;
    mul.f32 %f6, %f2, %f4;
    mov.u64 %rd12, s_q;
    mov.u64 %rd13, s_k;
    cvt.u64.u32 %rd14, %r5;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd12, %rd14;
    add.u64 %rd16, %rd13, %rd14;
    st.shared.f32 [%rd15], %f5;
    st.shared.f32 [%rd16], %f6;

L_GD_POST_NORM_VEC:
    bar.sync 0;

    setp.ge.u32 %p2, %r5, %r3;
    @%p2 bra L_GD_DONE;

    ld.shared.f32 %f7, [s_decay];
    ld.shared.f32 %f8, [s_beta];

    // Load v_i = qkv[2*key_dim + h*hd + i]
    shl.b32 %r12, %r7, 1;            // 2 * key_dim
    mad.lo.u32 %r13, %r4, %r3, %r5;  // h * hd + i
    add.u32 %r14, %r12, %r13;
    cvt.u64.u32 %rd8, %r14;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.f32 %f9, [%rd9];       // v_i

    // S_row = s_state + ((h * hd + i) * hd) * 4
    mul.lo.u32 %r15, %r13, %r3;
    cvt.u64.u32 %rd10, %r15;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;

    mov.u64 %rd12, s_q;
    mov.u64 %rd13, s_k;
    cvt.f64.f32 %fd7, %f7;           // decay (f64)
    mov.f64 %fd1, 0d0000000000000000; // pred_sum
    mov.u32 %r10, 0;
L_GD_PRED:
    setp.ge.u32 %p3, %r10, %r3;
    @%p3 bra L_GD_ERR;
    cvt.u64.u32 %rd14, %r10;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd10, %rd14;
    add.u64 %rd16, %rd13, %rd14;
    ld.global.f32 %f10, [%rd15];
    ld.shared.f32 %f11, [%rd16];
    cvt.f64.f32 %fd2, %f10;
    mul.f64 %fd2, %fd2, %fd7;
    cvt.f64.f32 %fd3, %f11;
    fma.rn.f64 %fd1, %fd2, %fd3, %fd1;
    add.u32 %r10, %r10, 1;
    bra L_GD_PRED;

L_GD_ERR:
    cvt.rn.f32.f64 %f12, %fd1;       // pred
    sub.f32 %f13, %f9, %f12;         // err = v_i - pred
    mul.f32 %f14, %f8, %f13;         // beta_err = beta * err

    mov.f64 %fd1, 0d0000000000000000; // o_val
    mov.u32 %r10, 0;
L_GD_UPD:
    setp.ge.u32 %p3, %r10, %r3;
    @%p3 bra L_GD_STORE_OUT;
    cvt.u64.u32 %rd14, %r10;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd10, %rd14;
    add.u64 %rd16, %rd13, %rd14;
    add.u64 %rd17, %rd12, %rd14;
    ld.global.f32 %f10, [%rd15];
    ld.shared.f32 %f11, [%rd16];     // k[j]
    ld.shared.f32 %f15, [%rd17];     // q[j]
    mul.f32 %f16, %f10, %f7;         // S * decay
    fma.rn.f32 %f16, %f14, %f11, %f16; // + beta_err * k[j]
    st.global.f32 [%rd15], %f16;
    cvt.f64.f32 %fd2, %f16;
    cvt.f64.f32 %fd3, %f15;
    fma.rn.f64 %fd1, %fd2, %fd3, %fd1;
    add.u32 %r10, %r10, 1;
    bra L_GD_UPD;

L_GD_STORE_OUT:
    cvt.rn.f32.f64 %f17, %fd1;
    cvt.u64.u32 %rd18, %r13;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd19, %rd1, %rd18;
    st.global.f32 [%rd19], %f17;

L_GD_DONE:
    ret;
}

// -----------------------------------------------------------------------------
// rmsnorm_silu_gate_f32(out_inout, gate_z, weight_1d, num_heads, head_dim, eps)
// Grid: (num_heads, 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry rmsnorm_silu_gate_f32(
    .param .u64 p_out,
    .param .u64 p_z,
    .param .u64 p_w,
    .param .u32 p_hd,
    .param .f64 p_eps
) {
    .shared .align 8 .f64 s_sum[256];
    .shared .align 4 .f32 s_inv;
    .reg .u64 %rd<16>;
    .reg .u32 %r<12>;
    .reg .f32 %f<14>;
    .reg .f64 %fd<8>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_z];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r1, [p_hd];
    ld.param.f64 %fd1, [p_eps];

    mov.u32 %r2, %ctaid.x;           // head
    mov.u32 %r3, %tid.x;
    mul.lo.u32 %r4, %r2, %r1;
    cvt.u64.u32 %rd4, %r4;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd1, %rd1, %rd4;
    add.u64 %rd2, %rd2, %rd4;

    mov.f64 %fd2, 0d0000000000000000;
    mov.u32 %r5, %r3;
L_RSG_SUM:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_RSG_RED;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    cvt.f64.f32 %fd3, %f1;
    fma.rn.f64 %fd2, %fd3, %fd3, %fd2;
    add.u32 %r5, %r5, 256;
    bra L_RSG_SUM;

L_RSG_RED:
    mov.u64 %rd7, s_sum;
    cvt.u64.u32 %rd8, %r3;
    shl.b64 %rd8, %rd8, 3;
    add.u64 %rd9, %rd7, %rd8;
    st.shared.f64 [%rd9], %fd2;
    bar.sync 0;

    mov.u32 %r6, 128;
L_RSG_TREE:
    setp.eq.u32 %p1, %r6, 0;
    @%p1 bra L_RSG_INV;
    setp.ge.u32 %p2, %r3, %r6;
    @%p2 bra L_RSG_TREE_NEXT;
    add.u32 %r7, %r3, %r6;
    cvt.u64.u32 %rd10, %r7;
    shl.b64 %rd10, %rd10, 3;
    add.u64 %rd10, %rd7, %rd10;
    ld.shared.f64 %fd4, [%rd9];
    ld.shared.f64 %fd5, [%rd10];
    add.f64 %fd4, %fd4, %fd5;
    st.shared.f64 [%rd9], %fd4;
L_RSG_TREE_NEXT:
    bar.sync 0;
    shr.u32 %r6, %r6, 1;
    bra L_RSG_TREE;

L_RSG_INV:
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_RSG_SYNC;
    ld.shared.f64 %fd4, [s_sum];
    cvt.rn.f64.u32 %fd5, %r1;
    div.rn.f64 %fd4, %fd4, %fd5;
    add.f64 %fd4, %fd4, %fd1;
    sqrt.rn.f64 %fd4, %fd4;
    mov.f64 %fd6, 0d3FF0000000000000;
    div.rn.f64 %fd4, %fd6, %fd4;
    cvt.rn.f32.f64 %f2, %fd4;
    st.shared.f32 [s_inv], %f2;

L_RSG_SYNC:
    bar.sync 0;
    ld.shared.f32 %f2, [s_inv];
    mov.u32 %r5, %r3;
L_RSG_OUT:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_RSG_DONE;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd11, %rd2, %rd5;
    add.u64 %rd12, %rd3, %rd5;
    ld.global.f32 %f3, [%rd6];
    ld.global.f32 %f4, [%rd11];      // z
    ld.global.f32 %f5, [%rd12];      // weight[r]
    mul.f32 %f6, %f3, %f2;
    mul.f32 %f6, %f6, %f5;           // norm(x) * w

    neg.f32 %f7, %f4;
    max.f32 %f7, %f7, 0fC2B00000;
    min.f32 %f7, %f7, 0f42B00000;
    mul.f32 %f8, %f7, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f8;
    add.f32 %f10, 0f3F800000, %f9;
    div.rn.f32 %f11, 0f3F800000, %f10;
    mul.f32 %f12, %f4, %f11;         // silu(z)
    mul.f32 %f13, %f6, %f12;
    st.global.f32 [%rd6], %f13;
    add.u32 %r5, %r5, 256;
    bra L_RSG_OUT;

L_RSG_DONE:
    ret;
}
)ptx";

}  // namespace aether
