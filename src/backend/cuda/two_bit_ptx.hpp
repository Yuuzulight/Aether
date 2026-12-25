#pragma once

namespace aether {
// One CTA per row, processing 256 columns at a time. Both branches keep the
// matrix packed until use. Only the final reduction and FWHT cross warps.
inline constexpr char kTwoBitPtx[] = R"ptx(
.visible .entry packed_two_bit(
    .param .u64 W, .param .u64 Y, .param .u64 X,
    .param .u32 N, .param .u32 pitch, .param .u32 transform
) {
    .shared .align 4 .b32 scratch[256];
    .reg .u64 w,y,x,ptr,off,sm;
    .reg .u32 tid,row,n,stride,mode,col,index,bitpos,bytepos,code;
    .reg .u32 state,prev,prior,seed,stage,partner,lane,base;
    .reg .f32 value,scale,tmp,level,jitter,acc,other;
    .reg .b16 h;
    .reg .pred trellis,dot,valid,p;
    ld.param.u64 w,[W];
    ld.param.u64 y,[Y];
    ld.param.u64 x,[X];
    ld.param.u32 n,[N];
    ld.param.u32 stride,[pitch];
    ld.param.u32 mode,[transform];
    mov.u32 tid,%tid.x;
    mov.u32 row,%ctaid.x;
    mad.wide.u32 w,row,stride,w;
    setp.ne.u32 trellis,mode,0;
    setp.ne.u64 dot,x,0;
    selp.u32 index,1,n,dot;
    mul.wide.u32 off,row,index;
    shl.b64 off,off,2;
    add.u64 y,y,off;
    mov.u64 sm,scratch;
    mad.wide.u32 sm,tid,4,sm;
    and.b32 lane,tid,31;
    and.b32 bitpos,tid,3;
    shl.b32 bitpos,bitpos,1;
    mov.f32 acc,0f00000000;
    mov.u32 base,0;
TILE:
    add.u32 col,base,tid;
    setp.lt.u32 valid,col,n;
    @trellis bra FWHT;
    @!valid bra NEXT;
    shr.u32 index,col,5;
    mad.wide.u32 ptr,index,12,w;
    ld.global.b16 h,[ptr];
    cvt.f32.f16 scale,h;
    ld.global.b16 h,[ptr+2];
    cvt.f32.f16 tmp,h;
    shr.u32 bytepos,lane,2;
    mad.wide.u32 ptr,bytepos,1,ptr;
    ld.global.u8 code,[ptr+4];
    bfe.u32 code,code,bitpos,2;
    cvt.rn.f32.u32 value,code;
    fma.rn.f32 value,value,scale,tmp;
    bra USE;

FWHT:
    ld.global.f32 scale,[w];
    ld.global.u8 seed,[w+4];
    shr.u32 bytepos,tid,2;
    mad.wide.u32 ptr,bytepos,1,w;
    ld.global.u8 code,[ptr+8];
    ld.global.u8 prev,[ptr+7];
    // At t>=2 state = (symbol[t-1] ^ (symbol[t-2]<<1)) & 3.
    // Byte 7 is inside the header. Override the first two boundary states.
    shl.b32 code,code,8;
    or.b32 code,code,prev;
    shr.u32 code,code,bitpos;
    bfe.u32 prev,code,6,2;
    bfe.u32 prior,code,4,2;
    bfe.u32 code,code,8,2;
    setp.eq.u32 p,tid,1;
    @p mov.u32 prior,seed;
    shl.b32 prior,prior,1;
    xor.b32 state,prev,prior;
    setp.eq.u32 p,tid,0;
    @p mov.u32 state,seed;
    and.b32 state,state,3;
    setp.eq.u32 p,code,0;
    selp.f32 level,0fbfc154ca,0fbee7d567,p;
    setp.eq.u32 p,code,2;
    @p mov.f32 level,0f3ee7d567;
    setp.eq.u32 p,code,3;
    @p mov.f32 level,0f3fc154ca;
    cvt.rn.f32.u32 jitter,state;
    sub.rn.f32 jitter,jitter,0f3fc00000;
    mul.rn.f32 jitter,jitter,0f3d23d70a;
    mul.rn.f32 jitter,jitter,scale;
    mul.rn.f32 value,level,scale;
    add.rn.f32 value,value,jitter;
    add.u64 w,w,72;
    mov.u32 stage,1;
BUTTERFLY:
    xor.b32 partner,tid,stage;
    setp.ge.u32 p,stage,32;
    @!p bra LOCAL;
    st.shared.f32 [sm],value;
    bar.sync 0;
    mov.u64 ptr,scratch;
    mad.wide.u32 ptr,partner,4,ptr;
    ld.shared.f32 other,[ptr];
    bar.sync 0;
    bra COMBINE;
LOCAL:
    shfl.sync.bfly.b32 other,value,stage,31,0xffffffff;
COMBINE:
    setp.gt.u32 p,tid,partner;
    @p neg.f32 value,value;
    add.rn.f32 value,other,value;
    shl.b32 stage,stage,1;
    setp.lt.u32 p,stage,256;
    @p bra BUTTERFLY;
    mul.rn.f32 value,value,0f3d800000;
    @!valid bra NEXT;
USE:
    @dot bra PRODUCT;
    mad.wide.u32 ptr,col,4,y;
    st.global.f32 [ptr],value;
    bra NEXT;
PRODUCT:
    mad.wide.u32 ptr,col,4,x;
    ld.global.f32 tmp,[ptr];
    fma.rn.f32 acc,value,tmp,acc;
NEXT:
    add.u32 base,base,256;
    setp.lt.u32 p,base,n;
    @p bra TILE;
    @!dot ret;
    mov.u32 stage,16;
REDUCE:
    shfl.sync.down.b32 other,acc,stage,31,0xffffffff;
    add.f32 acc,acc,other;
    shr.u32 stage,stage,1;
    setp.ne.u32 p,stage,0;
    @p bra REDUCE;
    setp.eq.u32 p,lane,0;
    @p st.shared.f32 [sm],acc;
    bar.sync 0;
    setp.ne.u32 p,tid,0;
    @p ret;
    mov.u32 index,1;
FINISH:
    ld.shared.f32 other,[sm+128];
    add.f32 acc,acc,other;
    add.u64 sm,sm,128;
    add.u32 index,index,1;
    setp.lt.u32 p,index,8;
    @p bra FINISH;
    st.global.f32 [y],acc;
    ret;
}
)ptx";
}  // namespace aether
