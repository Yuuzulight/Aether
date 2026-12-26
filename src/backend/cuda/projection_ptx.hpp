#pragma once

#include <sstream>

namespace aether {

// Vector headers need 16-byte alignment, scalar headers need four. Keep scales
// local here: per-subblock shuffles slowed both Qwen3 models. Lanes reuse four
// packed bytes across eight FMAs, in the same order as matvec_gguf_q4_k.
inline std::string q4k_decode_ptx(bool grouped = false, bool vector_header = true, bool q5 = false) {
  const int stride = q5 ? 176 : 144;
  std::ostringstream p;
  p << "\n.visible .entry " << (q5 ? "matvec_q5k" : grouped ? "group_q4k" : "matvec_q4k_unrolled")
    << (vector_header ? "" : "_scalar") << R"((
  .param .u64 dst, .param .u64 weights, .param .u64 src,
  .param .u32 rows, .param .u32 cols)";
  if (grouped) p << R"(,
  .param .u64 dst2, .param .u64 weights2, .param .u32 rows2,
  .param .u64 dst3, .param .u64 weights3)";
  p << R"() {
  .reg .u32 tid,lane,row,n,blocks,warp,scales,mins,high,sc,mn,q,tmp,dm,qh,packed<4>;
  .reg .u64 w,x,y,off,ptr;
  .reg .b16 hd,hm;
  .reg .f32 d,m,a,v,s,b,f,act<8>;
  .reg .pred done;
  ld.param.u64 x,[src]; ld.param.u64 w,[weights]; ld.param.u64 y,[dst];
  ld.param.u32 n,[rows]; ld.param.u32 blocks,[cols]; shr.u32 blocks,blocks,8;
  mov.u32 tid,%tid.x; and.b32 lane,tid,31; shr.u32 warp,tid,5;
  mov.u32 row,%ctaid.x;
)";
  // Small standalone matrices can use fewer warps per CTA. Each warp
  // still owns one row and preserves the original lane reduction order.
  if (!grouped && vector_header && !q5)
    p << "  mov.u32 tmp,%ntid.x; shr.u32 tmp,tmp,5; mad.lo.u32 row,row,tmp,warp;\n";
  else
    p << "  mad.lo.u32 row,row,8,warp;\n";
  // Concatenate row ranges without copying weights or changing the reduction.
  if (grouped) p << R"(
  setp.lt.u32 done,row,n; @done bra SELECTED;
  sub.u32 row,row,n;
  ld.param.u32 n,[rows2]; ld.param.u64 w,[weights2]; ld.param.u64 y,[dst2];
  setp.lt.u32 done,row,n; @done bra SELECTED;
  sub.u32 row,row,n;
  ld.param.u64 w,[weights3]; ld.param.u64 y,[dst3];
SELECTED:
)";
  p << R"(
  setp.ge.u32 done,row,n; @done ret;
  mul.lo.u32 tmp,blocks,)" << stride << R"(; mul.wide.u32 off,row,tmp; add.u64 w,w,off;
  mul.wide.u32 off,lane,4; add.u64 x,x,off;
  cvt.u64.u32 off,lane; add.u64 ptr,w,off;
  mov.f32 a,0f00000000;
BLOCK:
)";
  if (vector_header) p << R"(
  ld.global.v4.u32 {dm,scales,mins,high},[w];
  mov.b32 {hd,hm},dm;
)";
  else p << R"(
  ld.global.b16 hd,[w]; ld.global.b16 hm,[w+2];
  ld.global.u32 scales,[w+4]; ld.global.u32 mins,[w+8]; ld.global.u32 high,[w+12];
)";
  p << R"(
  cvt.f32.f16 d,hd; cvt.f32.f16 m,hm;
)";
  // Q5_K adds one high bit per subblock in each lane before the nibbles.
  if (q5) p << "  ld.global.u8 qh,[ptr+16];\n";
  for (int i = 0; i < 4; ++i)
    p << "  ld.global.u8 packed" << i << ",[ptr+" << (stride - 128) + i * 32 << "];\n";
  for (int i = 0; i < 8; ++i)
    p << "  ld.global.f32 act" << i << ",[x+" << i * 128 << "];\n";
  for (int i = 0; i < 8; ++i) {
    // Upper subblocks combine four low bits with two bits from the first four.
    if (i == 4) p << R"(
  shr.u32 scales,scales,2; and.b32 scales,scales,0x30303030;
  shr.u32 mins,mins,2; and.b32 mins,mins,0x30303030;
  and.b32 tmp,high,0x0f0f0f0f; or.b32 scales,scales,tmp;
  shr.u32 high,high,4; and.b32 high,high,0x0f0f0f0f; or.b32 mins,mins,high;
)";
    p << "  bfe.u32 sc,scales," << i % 4 * 8 << ",6; bfe.u32 mn,mins," << i % 4 * 8 << ",6;\n"
      << "  bfe.u32 q,packed" << i / 2 << "," << i % 2 * 4 << ",4;\n";
    if (q5)
      p << "  bfe.u32 tmp,qh," << i << ",1; mad.lo.u32 q,tmp,16,q;\n";
    p << "  cvt.rn.f32.u32 s,sc; mul.rn.f32 s,s,d; cvt.rn.f32.u32 b,mn; mul.rn.f32 b,b,m;\n"
      << "  cvt.rn.f32.u32 f,q; mul.rn.f32 f,f,s; sub.rn.f32 f,f,b;\n"
      << "  fma.rn.f32 a,f,act" << i << ",a;\n";
  }
  p << R"(
  add.u64 w,w,)" << stride << "; add.u64 ptr,ptr," << stride << R"(; add.u64 x,x,1024;
  sub.u32 blocks,blocks,1; setp.ne.u32 done,blocks,0; @done bra BLOCK;
)";
  for (int d = 16; d; d /= 2)
    p << "  shfl.sync.down.b32 v,a," << d << ",31,0xffffffff; add.f32 a,a,v;\n";
  p << R"(
  mul.wide.u32 off,row,4; add.u64 y,y,off;
  setp.eq.u32 done,lane,0; @done st.global.f32 [y],a;
  ret;
}
)";
  return p.str();
}

// Generate specializations before driver JIT so the batch accumulators stay
// in registers and the inner loop has no format switches. One warp per row.
inline std::string projection_ptx() {
  std::ostringstream p;
  p << R"(
.version 7.5
.target sm_75
.address_size 64

// One warp converts 32 activations to [float scale, 32 signed bytes].
.visible .entry pack_x(.param .u64 dst, .param .u64 src) {
  .reg .u32 t,b,i,q;
  .reg .u64 x,y,z;
  .reg .f32 a,m,s,v;
  .reg .pred first,zero;
  ld.param.u64 x,[src]; ld.param.u64 y,[dst];
  mov.u32 t,%tid.x; mov.u32 b,%ctaid.x;
  mad.lo.u32 i,b,32,t; mul.wide.u32 z,i,4; add.u64 x,x,z;
  ld.global.f32 a,[x]; abs.f32 m,a;
)";
  for (int d = 16; d; d /= 2)
    p << "  shfl.sync.bfly.b32 v,m," << d << ",31,0xffffffff; max.f32 m,m,v;\n";
  p << R"(
  div.rn.f32 s,m,0f42fe0000;
  setp.eq.f32 zero,s,0f00000000;
  selp.f32 v,0f3f800000,s,zero;
  div.rn.f32 v,a,v; cvt.rni.sat.s8.f32 q,v;
  mul.wide.u32 z,b,36; add.u64 y,y,z;
  setp.eq.u32 first,t,0; @first st.global.f32 [y],s;
  cvt.u64.u32 z,t; add.u64 y,y,z; st.global.u8 [y+4],q;
  ret;
}
)";

  for (int type : {2, 12, 14}) {
    const int block = type == 2 ? 32 : 256;
    const int bytes = type == 2 ? 18 : type == 12 ? 144 : 210;
    for (int batch : {1, 32, 64}) {
      const bool dot = batch == 1;
      p << ".visible .entry proj_" << type << "_" << batch << R"((
  .param .u64 dst, .param .u64 weights, .param .u64 src,
  .param .u32 rows, .param .u32 cols) {
  .reg .u32 tid,lane,warp,row,n,k,i,u,h,g,idx,tmp,lo,hi,sc,mn,shift,q,q1,act,sum;
  .reg .u64 x,y,w,base,ptr,off,stride;
  .reg .b16 half;
  .reg .f32 scale,bias,val,v,s,a<64>;
  .reg .pred done,tail,upper;
  .shared .align 4 .b8 tile[)" << (dot ? 4 : batch * 128) << R"(];
  ld.param.u64 x,[src]; ld.param.u64 y,[dst]; ld.param.u64 w,[weights];
  ld.param.u32 n,[rows]; ld.param.u32 k,[cols];
  mov.u32 tid,%tid.x; and.b32 lane,tid,31; shr.u32 warp,tid,5;
  mov.u32 row,%ctaid.x; mad.lo.u32 row,row,8,warp;
  setp.ge.u32 tail,row,n;
)";
      // Tail warps still participate in both block barriers.
      p << (dot ? "  @tail ret;\n" : "  @tail mov.u32 row,0;\n");
      p << "  shr.u32 tmp,k," << (block == 32 ? 5 : 8) << "; mul.lo.u32 tmp,tmp," << bytes
        << "; mul.wide.u32 off,row,tmp; add.u64 w,w,off;\n";
      for (int b = 0; b < batch; ++b) p << "  mov.f32 a" << b << ",0f00000000;\n";
      if (dot) p << "  shl.b32 i,lane,2;\n";
      else p << "  mov.u32 i,lane; mul.wide.u32 stride,k,32;\n";
      p << "LOOP:\n  setp.ge.u32 done,i,k; @done bra REDUCE;\n"
        << "  shr.u32 tmp,i," << (block == 32 ? 5 : 8) << "; mul.wide.u32 off,tmp," << bytes
        << "; add.u64 base,w,off;\n";
      if (type == 2) {
        p << R"(
  ld.global.b16 half,[base]; cvt.f32.f16 scale,half;
  and.b32 idx,i,15; and.b32 shift,i,16; shr.u32 shift,shift,2;
  add.u32 idx,idx,2;
)";
      } else if (type == 12) {
        // sc/mn share high bits with the second four subblocks.
        p << R"(
  ld.global.b16 half,[base]; cvt.f32.f16 scale,half;
  ld.global.b16 half,[base+2]; cvt.f32.f16 bias,half;
  shr.u32 g,i,5; and.b32 g,g,7; and.b32 tmp,g,3;
  cvt.u64.u32 off,tmp; add.u64 ptr,base,off;
  ld.global.u8 sc,[ptr+4]; ld.global.u8 mn,[ptr+8]; ld.global.u8 tmp,[ptr+12];
  setp.ge.u32 upper,g,4;
  @upper shr.u32 sc,sc,6; @upper shl.b32 sc,sc,4;
  @upper and.b32 u,tmp,15; @upper or.b32 sc,sc,u;
  @upper shr.u32 mn,mn,6; @upper shl.b32 mn,mn,4;
  @upper shr.u32 tmp,tmp,4; @upper or.b32 mn,mn,tmp;
  and.b32 sc,sc,63; and.b32 mn,mn,63;
  cvt.rn.f32.u32 v,sc; mul.f32 scale,scale,v;
  cvt.rn.f32.u32 v,mn; mul.f32 bias,bias,v;
  shr.u32 idx,g,1; and.b32 u,i,31; mad.lo.u32 idx,idx,32,u;
  add.u32 idx,idx,16; and.b32 shift,g,1; shl.b32 shift,shift,2;
)";
      } else {
        p << R"(
  ld.global.b16 half,[base+208]; cvt.f32.f16 scale,half;
  shr.u32 tmp,i,4; and.b32 tmp,tmp,15;
  cvt.u64.u32 off,tmp; add.u64 ptr,base,off; ld.global.s8 sc,[ptr+192];
  cvt.rn.f32.s32 v,sc; mul.f32 scale,scale,v;
  and.b32 h,i,128; shr.u32 h,h,1; and.b32 idx,i,63; add.u32 idx,idx,h;
  and.b32 shift,i,64; shr.u32 shift,shift,4;
)";
      }
      // Only two-byte alignment is guaranteed for packed weights.
      auto load = [&](const char* reg) {
        p << "  cvt.u64.u32 off,idx; add.u64 ptr,base,off;\n";
        if (!dot) {
          p << "  ld.global.u8 " << reg << ",[ptr];\n";
        } else {
          p << "  ld.global.u16 " << reg << ",[ptr]; ld.global.u16 q1,[ptr+2];\n"
            << "  shl.b32 q1,q1,16; or.b32 " << reg << "," << reg << ",q1;\n";
        }
      };
      load("lo");
      p << "  shr.u32 lo,lo,shift; and.b32 q,lo," << (dot ? "0x0f0f0f0f" : "15") << ";\n";
      if (type == 14) {
        p << "  shr.u32 h,h,1; and.b32 idx,i,31; add.u32 idx,idx,h; add.u32 idx,idx,128;\n";
        load("hi");
        p << "  and.b32 shift,i,96; shr.u32 shift,shift,4; shr.u32 hi,hi,shift; and.b32 hi,hi,"
          << (dot ? "0x03030303" : "3") << "; shl.b32 hi,hi,4; or.b32 q,q,hi;\n";
      }
      if (dot) {
        p << R"(
  shr.u32 tmp,i,5; mul.wide.u32 off,tmp,36; add.u64 ptr,x,off;
  ld.global.f32 s,[ptr]; and.b32 tmp,i,31; cvt.u64.u32 off,tmp;
  add.u64 ptr,ptr,off; ld.global.u32 act,[ptr+4];
  dp4a.s32.s32 q,q,act,0; dp4a.s32.s32 sum,0x01010101,act,0;
)";
        if (type != 12) p << "  mad.lo.s32 q,sum," << (type == 2 ? -8 : -32) << ",q;\n";
        p << "  cvt.rn.f32.s32 val,q; mul.f32 val,val,scale;\n";
        if (type == 12) p << "  cvt.rn.f32.s32 v,sum; mul.f32 v,v,bias; sub.f32 val,val,v;\n";
        p << "  fma.rn.f32 a0,val,s,a0; add.u32 i,i,128; bra LOOP;\n";
      } else {
        if (type != 12) p << "  sub.s32 q,q," << (type == 2 ? 8 : 32) << ";\n";
        p << "  cvt.rn.f32.s32 val,q; mul.f32 val,val,scale;\n";
        if (type == 12) p << "  sub.f32 val,val,bias;\n";
        // Eight warps cooperatively stage a [batch,32] activation tile.
        p << R"(
  mad.lo.u32 tmp,warp,k,i; mul.wide.u32 off,tmp,4; add.u64 ptr,x,off;
  mov.u32 idx,tile; mad.lo.u32 u,tid,4,idx; mad.lo.u32 idx,lane,4,idx;
  bar.sync 0;
)";
        for (int b = 0; b < batch; b += 8)
          p << "  ld.global.f32 v,[ptr]; st.shared.f32 [u+" << b*128 << "],v; add.u64 ptr,ptr,stride;\n";
        p << "  bar.sync 0;\n";
        for (int b = 0; b < batch; ++b)
          p << "  ld.shared.f32 v,[idx+" << b*128 << "]; fma.rn.f32 a" << b << ",val,v,a" << b << ";\n";
        p << "  add.u32 i,i,32; bra LOOP;\n";
      }
      p << "REDUCE:\n  @tail ret; setp.eq.u32 done,lane,0; mul.wide.u32 off,row,4; add.u64 y,y,off; mul.wide.u32 stride,n,4;\n";
      for (int b = 0; b < batch; ++b) {
        for (int d = 16; d; d /= 2)
          p << "  shfl.sync.down.b32 v,a" << b << "," << d << ",31,0xffffffff; add.f32 a" << b << ",a" << b << ",v;\n";
        p << "  @done st.global.f32 [y],a" << b << "; add.u64 y,y,stride;\n";
      }
      p << "  ret;\n}\n";
    }
  }
  return p.str();
}

}  // namespace aether
