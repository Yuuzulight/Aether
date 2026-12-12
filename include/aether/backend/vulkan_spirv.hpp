#pragma once

#include <cstdint>
#include <span>

namespace aether {

// Clean-room SPIR-V 1.0 compute binaries (GLCompute, LocalSize 64x1x1) using Logical + GLSL450
// and PushConstant element count (`struct { uint32_t n; }`) for bounds checking.

inline constexpr uint32_t kSpirvMagic = 0x07230203u;
inline constexpr uint32_t kSpirvVersion10 = 0x00010000u;

// DescriptorSet 0:
//   binding 0: SSBO src { float data[]; }
//   binding 1: SSBO dst { float data[]; }  (updated in-place: dst[i] += src[i])
// PushConstant: struct { uint32_t n; }
inline constexpr uint32_t kSpvAddInplaceF32[] = {
    0x07230203u, 0x00010000u, 0x00000000u, 35u, 0u,
    // OpCapability Shader
    (2u << 16) | 17u, 1u,
    // OpMemoryModel Logical GLSL450
    (3u << 16) | 14u, 0u, 1u,
    // OpEntryPoint GLCompute %4 "main" %11
    (6u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0x00000000u, 11u,
    // OpExecutionMode %4 LocalSize 64 1 1
    (6u << 16) | 16u, 4u, 17u, 64u, 1u, 1u,
    // Decorations
    (4u << 16) | 71u, 6u, 6u, 4u,       // ArrayStride 4 on %6
    (5u << 16) | 72u, 7u, 0u, 35u, 0u,  // Member 0 Offset 0 on %7
    (3u << 16) | 71u, 7u, 3u,           // BufferBlock on %7
    (4u << 16) | 71u, 9u, 34u, 0u,      // DescriptorSet 0 on %9 (src)
    (4u << 16) | 71u, 9u, 33u, 0u,      // Binding 0 on %9
    (4u << 16) | 71u, 10u, 34u, 0u,     // DescriptorSet 0 on %10 (dst)
    (4u << 16) | 71u, 10u, 33u, 1u,     // Binding 1 on %10
    (4u << 16) | 71u, 11u, 11u, 28u,    // BuiltIn GlobalInvocationId on %11
    (5u << 16) | 72u, 31u, 0u, 35u, 0u, // Member 0 Offset 0 on %31
    (3u << 16) | 71u, 31u, 2u,          // Block on %31 (PushConstant)
    // Types & Constants
    (2u << 16) | 19u, 1u,               // %1 = void
    (4u << 16) | 21u, 2u, 32u, 0u,      // %2 = u32
    (3u << 16) | 33u, 3u, 1u,           // %3 = void()
    (3u << 16) | 22u, 5u, 32u,          // %5 = f32
    (3u << 16) | 29u, 6u, 5u,           // %6 = float[]
    (3u << 16) | 30u, 7u, 6u,           // %7 = struct { float[]; }
    (4u << 16) | 32u, 8u, 2u, 7u,       // %8 = ptr(Uniform, %7)
    (4u << 16) | 23u, 12u, 2u, 3u,      // %12 = uvec3
    (4u << 16) | 32u, 13u, 2u, 5u,      // %13 = ptr(Uniform, f32)
    (4u << 16) | 32u, 14u, 1u, 12u,     // %14 = ptr(Input, uvec3)
    (4u << 16) | 32u, 15u, 1u, 2u,      // %15 = ptr(Input, u32)
    (2u << 16) | 20u, 16u,              // %16 = bool
    (4u << 16) | 43u, 2u, 17u, 0u,      // %17 = const u32 0
    (3u << 16) | 30u, 31u, 2u,          // %31 = struct { u32 }
    (4u << 16) | 32u, 32u, 9u, 31u,     // %32 = ptr(PushConstant, %31)
    (4u << 16) | 32u, 33u, 9u, 2u,      // %33 = ptr(PushConstant, u32)
    // Variables
    (4u << 16) | 59u, 8u, 9u, 2u,       // %9 = src
    (4u << 16) | 59u, 8u, 10u, 2u,      // %10 = dst
    (4u << 16) | 59u, 14u, 11u, 1u,     // %11 = gl_GlobalInvocationID
    (4u << 16) | 59u, 32u, 34u, 9u,     // %34 = push_constant { n }
    // Function %4
    (5u << 16) | 54u, 1u, 4u, 0u, 3u,   // OpFunction %1 %4 None %3
    (2u << 16) | 248u, 19u,             // %19 = OpLabel
    (5u << 16) | 65u, 15u, 20u, 11u, 17u,    // %20 = &gid.x
    (4u << 16) | 61u, 2u, 21u, 20u,          // %21 = gid.x
    (5u << 16) | 65u, 33u, 18u, 34u, 17u,    // %18 = &pc.n
    (4u << 16) | 61u, 2u, 22u, 18u,          // %22 = pc.n
    (5u << 16) | 176u, 16u, 23u, 21u, 22u,   // %23 = (i < n)
    (3u << 16) | 247u, 24u, 0u,              // OpSelectionMerge %24 None
    (4u << 16) | 250u, 23u, 25u, 24u,        // OpBranchConditional %23 %25 %24
    (2u << 16) | 248u, 25u,                  // %25 = OpLabel
    (6u << 16) | 65u, 13u, 26u, 10u, 17u, 21u,  // %26 = &dst[i]
    (6u << 16) | 65u, 13u, 27u, 9u, 17u, 21u,   // %27 = &src[i]
    (4u << 16) | 61u, 5u, 28u, 26u,          // %28 = dst[i]
    (4u << 16) | 61u, 5u, 29u, 27u,          // %29 = src[i]
    (5u << 16) | 129u, 5u, 30u, 28u, 29u,    // %30 = dst[i] + src[i]
    (3u << 16) | 62u, 26u, 30u,              // OpStore %26 %30
    (2u << 16) | 249u, 24u,                  // OpBranch %24
    (2u << 16) | 248u, 24u,                  // %24 = OpLabel
    (1u << 16) | 253u,                       // OpReturn
    (1u << 16) | 56u,                        // OpFunctionEnd
};

// DescriptorSet 0:
//   binding 0: SSBO gate { float data[]; }
//   binding 1: SSBO up   { float data[]; }
//   binding 2: SSBO out  { float data[]; } (out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i])
// PushConstant: struct { uint32_t n; }
inline constexpr uint32_t kSpvSwigluF32[] = {
    0x07230203u, 0x00010000u, 0x00000000u, 44u, 0u,
    // OpCapability Shader
    (2u << 16) | 17u, 1u,
    // %18 = OpExtInstImport "GLSL.std.450"
    (6u << 16) | 11u, 18u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0x00000000u,
    // OpMemoryModel Logical GLSL450
    (3u << 16) | 14u, 0u, 1u,
    // OpEntryPoint GLCompute %4 "main" %11
    (6u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0x00000000u, 11u,
    // OpExecutionMode %4 LocalSize 64 1 1
    (6u << 16) | 16u, 4u, 17u, 64u, 1u, 1u,
    // Decorations
    (4u << 16) | 71u, 6u, 6u, 4u,       // ArrayStride 4 on %6
    (5u << 16) | 72u, 7u, 0u, 35u, 0u,  // Member 0 Offset 0 on %7
    (3u << 16) | 71u, 7u, 3u,           // BufferBlock on %7
    (4u << 16) | 71u, 9u, 34u, 0u,      // DescriptorSet 0 on %9 (gate)
    (4u << 16) | 71u, 9u, 33u, 0u,      // Binding 0 on %9
    (4u << 16) | 71u, 10u, 34u, 0u,     // DescriptorSet 0 on %10 (up)
    (4u << 16) | 71u, 10u, 33u, 1u,     // Binding 1 on %10
    (4u << 16) | 71u, 19u, 34u, 0u,     // DescriptorSet 0 on %19 (out)
    (4u << 16) | 71u, 19u, 33u, 2u,     // Binding 2 on %19
    (4u << 16) | 71u, 11u, 11u, 28u,    // BuiltIn GlobalInvocationId on %11
    (5u << 16) | 72u, 38u, 0u, 35u, 0u, // Member 0 Offset 0 on %38
    (3u << 16) | 71u, 38u, 2u,          // Block on %38 (PushConstant)
    // Types & Constants
    (2u << 16) | 19u, 1u,               // %1 = void
    (4u << 16) | 21u, 2u, 32u, 0u,      // %2 = u32
    (3u << 16) | 33u, 3u, 1u,           // %3 = void()
    (3u << 16) | 22u, 5u, 32u,          // %5 = f32
    (3u << 16) | 29u, 6u, 5u,           // %6 = float[]
    (3u << 16) | 30u, 7u, 6u,           // %7 = struct { float[]; }
    (4u << 16) | 32u, 8u, 2u, 7u,       // %8 = ptr(Uniform, %7)
    (4u << 16) | 23u, 12u, 2u, 3u,      // %12 = uvec3
    (4u << 16) | 32u, 13u, 2u, 5u,      // %13 = ptr(Uniform, f32)
    (4u << 16) | 32u, 14u, 1u, 12u,     // %14 = ptr(Input, uvec3)
    (4u << 16) | 32u, 15u, 1u, 2u,      // %15 = ptr(Input, u32)
    (2u << 16) | 20u, 16u,              // %16 = bool
    (4u << 16) | 43u, 2u, 17u, 0u,      // %17 = const u32 0
    (4u << 16) | 43u, 5u, 20u, 0x3F800000u,  // %20 = const f32 1.0f
    (3u << 16) | 30u, 38u, 2u,          // %38 = struct { u32 }
    (4u << 16) | 32u, 39u, 9u, 38u,     // %39 = ptr(PushConstant, %38)
    (4u << 16) | 32u, 40u, 9u, 2u,      // %40 = ptr(PushConstant, u32)
    // Variables
    (4u << 16) | 59u, 8u, 9u, 2u,       // %9 = gate
    (4u << 16) | 59u, 8u, 10u, 2u,      // %10 = up
    (4u << 16) | 59u, 8u, 19u, 2u,      // %19 = out
    (4u << 16) | 59u, 14u, 11u, 1u,     // %11 = gl_GlobalInvocationID
    (4u << 16) | 59u, 39u, 41u, 9u,     // %41 = push_constant { n }
    // Function %4
    (5u << 16) | 54u, 1u, 4u, 0u, 3u,   // OpFunction %1 %4 None %3
    (2u << 16) | 248u, 21u,             // %21 = OpLabel
    (5u << 16) | 65u, 15u, 22u, 11u, 17u,    // %22 = &gid.x
    (4u << 16) | 61u, 2u, 23u, 22u,          // %23 = gid.x
    (5u << 16) | 65u, 40u, 42u, 41u, 17u,    // %42 = &pc.n
    (4u << 16) | 61u, 2u, 24u, 42u,          // %24 = pc.n
    (5u << 16) | 176u, 16u, 25u, 23u, 24u,   // %25 = (i < n)
    (3u << 16) | 247u, 26u, 0u,              // OpSelectionMerge %26 None
    (4u << 16) | 250u, 25u, 27u, 26u,        // OpBranchConditional %25 %27 %26
    (2u << 16) | 248u, 27u,                  // %27 = OpLabel
    (6u << 16) | 65u, 13u, 28u, 9u, 17u, 23u,   // %28 = &gate[i]
    (6u << 16) | 65u, 13u, 29u, 10u, 17u, 23u,  // %29 = &up[i]
    (6u << 16) | 65u, 13u, 30u, 19u, 17u, 23u,  // %30 = &out[i]
    (4u << 16) | 61u, 5u, 31u, 28u,          // %31 = gate[i]
    (4u << 16) | 61u, 5u, 32u, 29u,          // %32 = up[i]
    (4u << 16) | 127u, 5u, 33u, 31u,         // %33 = -gate[i]
    (6u << 16) | 12u, 5u, 34u, 18u, 27u, 33u,   // %34 = exp(-gate[i])
    (5u << 16) | 129u, 5u, 35u, 20u, 34u,    // %35 = 1.0f + exp(-gate[i])
    (5u << 16) | 136u, 5u, 36u, 31u, 35u,    // %36 = silu = gate[i] / (1 + exp(-gate[i]))
    (5u << 16) | 133u, 5u, 37u, 36u, 32u,    // %37 = silu * up[i]
    (3u << 16) | 62u, 30u, 37u,              // OpStore %30 %37
    (2u << 16) | 249u, 26u,                  // OpBranch %26
    (2u << 16) | 248u, 26u,                  // %26 = OpLabel
    (1u << 16) | 253u,                       // OpReturn
    (1u << 16) | 56u,                        // OpFunctionEnd
};

inline bool validate_spirv_module(std::span<const uint32_t> words) {
  if (words.size() < 5) return false;
  if (words[0] != kSpirvMagic || words[1] < kSpirvVersion10 || words[3] <= 1u) return false;
  size_t idx = 5;
  while (idx < words.size()) {
    const uint32_t op_word = words[idx];
    const uint32_t wc = op_word >> 16;
    if (wc == 0 || idx + wc > words.size()) return false;
    idx += wc;
  }
  return idx == words.size();
}

}  // namespace aether
