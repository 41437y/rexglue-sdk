/**
 * @file        gpu/xenos/d3d12/temporal_upscaler.cpp
 * @brief       NVIDIA DLSS on the image that a chosen guest draw writes
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/d3d12/temporal_upscaler.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>

#include <rex/logging/log_category.h>
#include "gpu/xenos/d3d12/command_processor.h"
#include "gpu/xenos/d3d12/render_target_cache.h"
#include "gpu/xenos/d3d12/shader.h"
#include "gpu/xenos/d3d12/texture_cache.h"
#include "gpu/xenos/host/d3d12/d3d12_objects.h"
#include "gpu/xenos/host/d3d12/d3d12_settings.h"

#if REX_GPU_HAS_DLSS
#include <nvsdk_ngx.h>
#include <nvsdk_ngx_helpers.h>
#endif

namespace rex::gpu::d3d12 {

namespace {

/**
 * Converts the motion vectors of the title to pixels toward the previous frame, in R16G16_FLOAT,
 * as DLSS takes them. Compiled at run time with the D3DCompiler of Windows.
 */
constexpr char kConversionShaderSource[] = R"(
Texture2D<float4> source : register(t0);
Texture2DArray<float> depth : register(t1);
RWTexture2D<float2> dest : register(u0);
cbuffer constants : register(b0) {
  float2 scale;
  float bias;
  uint swap_xy;
  uint width;
  uint height;
  uint reject_extremes;
  uint dead_zone;
  // From the current frame's clip space (x, y, depth, 1) to the previous frame's.
  float4 reproject[4];
  float saturated;  // 0: no reprojection.
  float depth_a;    // Clip space depth = depth_a + depth_b * texture depth.
  float depth_b;
  float padding;
};
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) {
    return;
  }
  float4 texel = source.Load(int3(id.xy, 0));
  float2 motion = swap_xy ? texel.yx : texel.xy;
  // A channel at 0 or 1 is the clear value of the texture (or motion past what it can store),
  // where the title wrote no motion: taken as still, not as the largest motion.
  if (reject_extremes != 0 &&
      (any(motion < 0.5 / 255.0) || any(motion > 254.5 / 255.0))) {
    motion = bias;
  }
  // Still is 0.5, halfway between the 8 bit codes 127 and 128: a still or nearly still pixel lands
  // on either, by rounding, from one frame and one pixel to the next. Both mean no motion.
  if (dead_zone != 0) {
    float2 code = motion * 255.0;
    motion = abs(code - 127.5) < 0.75 ? bias : motion;
  }
  float2 result = (motion - bias) * scale;
  // The title's vectors are cut at what the texture holds: where they are, the camera motion from
  // the depth replaces them if it is larger the same way (moving objects keep their own).
  if (saturated > 0.0 && length(motion - bias) >= saturated) {
    float z = depth_a + depth_b * depth.Load(int4(id.xy, 0, 0));
    float2 ndc = float2((float(id.x) + 0.5) / float(width) * 2.0 - 1.0,
                        1.0 - (float(id.y) + 0.5) / float(height) * 2.0);
    float4 previous = ndc.x * reproject[0] + ndc.y * reproject[1] + z * reproject[2] +
                      reproject[3];
    if (previous.w > 1.0e-6) {
      float2 previous_pixel = float2((previous.x / previous.w + 1.0) * 0.5 * float(width),
                                     (1.0 - previous.y / previous.w) * 0.5 * float(height));
      float2 camera = previous_pixel - (float2(id.xy) + 0.5);
      if (dot(camera, result) > 0.0 && dot(camera, camera) > dot(result, result)) {
        result = camera;
      }
    }
  }
  dest[id.xy] = result;
}
)";

/**
 * dlss = upscale: the image to present, from the DLSS output and the front buffer. A front buffer
 * pixel that still equals the scene DLSS received is scene, any other is HUD (or a later full
 * screen effect) and is taken from the front buffer, stretched bilinearly. Comparing with the
 * scene in both red and blue orders keeps the test right before the order is known; the counts
 * tell which order the front buffer has.
 *
 * With frame generation, the image without the HUD goes to hudless as well: the DLSS output, or
 * without DLSS the scene itself (then upscaled is the scene, at the render size).
 */
constexpr char kComposeShaderSource[] = R"(
Texture2D<float4> front_buffer : register(t0);
Texture2D<float4> scene : register(t1);
Texture2D<float4> upscaled : register(t2);
RWTexture2D<float4> dest : register(u0);
RWByteAddressBuffer counters : register(u1);
RWTexture2D<float4> hudless : register(u2);
cbuffer constants : register(b0) {
  uint2 output_size;
  uint2 render_size;
  float threshold;
  uint swap_red_blue;
  uint count;
  uint write_hudless;
};
float Difference(float3 a, float3 b) {
  float3 d = abs(a - b);
  return max(d.x, max(d.y, d.z));
}
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= output_size.x || id.y >= output_size.y) {
    return;
  }
  float2 position =
      (float2(id.xy) + 0.5) * float2(render_size) / float2(output_size) - 0.5;
  int2 base = int2(floor(position));
  float2 weight = position - float2(base);
  float4 front = float4(0.0, 0.0, 0.0, 0.0);
  float hud = 0.0;
  [unroll] for (uint i = 0; i < 4; ++i) {
    int2 offset = int2(i & 1, i >> 1);
    int2 texel = clamp(base + offset, int2(0, 0), int2(render_size) - 1);
    float4 f = front_buffer.Load(int3(texel, 0));
    float3 s = scene.Load(int3(texel, 0)).rgb;
    float same = Difference(f.rgb, s);
    float swapped = Difference(f.rgb, s.bgr);
    float w = (offset.x != 0 ? weight.x : 1.0 - weight.x) *
              (offset.y != 0 ? weight.y : 1.0 - weight.y);
    front += f * w;
    hud += (min(same, swapped) > threshold ? 1.0 : 0.0) * w;
    if (i == 0 && count != 0 && ((id.x | id.y) & 7) == 0) {
      counters.InterlockedAdd(0, same <= threshold ? 1u : 0u);
      counters.InterlockedAdd(4, swapped <= threshold ? 1u : 0u);
      counters.InterlockedAdd(8, min(same, swapped) > threshold ? 1u : 0u);
      counters.InterlockedAdd(12, 1u);
    }
  }
  float4 dlss = upscaled.Load(int3(id.xy, 0));
  if (swap_red_blue != 0) {
    dlss = dlss.bgra;
  }
  dest[id.xy] = lerp(dlss, front, saturate(hud));
  if (write_hudless != 0) {
    hudless[id.xy] = float4(dlss.rgb, 1.0);
  }
}
)";

struct [[maybe_unused]] ComposeConstants {
  u32 output_size[2];
  u32 render_size[2];
  f32 threshold;
  u32 swap_red_blue;
  u32 count;
  u32 write_hudless;
};
static_assert(sizeof(ComposeConstants) == 8 * sizeof(u32));

constexpr DXGI_FORMAT kComposedFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;

/**
 * dlss = upscale: the DLSS image brought back to the render resolution, for the render target.
 * What the title draws after the scene (HUD, full screen effects) then lands on a steady image,
 * not on the jittered one, and a front buffer pixel taken instead of the DLSS image does not
 * shake. A bilinear tap at the render pixel center averages the 2x2 output pixels at 2x.
 */
constexpr char kDownsampleShaderSource[] = R"(
Texture2D<float4> upscaled : register(t0);
RWTexture2D<float4> dest : register(u0);
SamplerState linear_clamp : register(s0);
cbuffer constants : register(b0) {
  uint2 render_size;
};
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= render_size.x || id.y >= render_size.y) {
    return;
  }
  float2 uv = (float2(id.xy) + 0.5) / float2(render_size);
  dest[id.xy] = upscaled.SampleLevel(linear_clamp, uv, 0.0);
}
)";

[[maybe_unused]] constexpr u64 kMaxSwapsBetweenEvaluations = 4;

struct [[maybe_unused]] ConversionConstants {
  f32 scale[2];
  f32 bias;
  u32 swap_xy;
  u32 width;
  u32 height;
  u32 reject_extremes;
  u32 dead_zone;
  f32 reproject[16];
  f32 saturated;
  f32 depth_a;
  f32 depth_b;
  f32 padding;
};
static_assert(sizeof(ConversionConstants) == 28 * sizeof(u32));

/** Inverse of a 4x4 matrix (row-major), false if singular. */
bool Invert4x4(const f64* m, f64* out) {
  f64 a[4][8];
  for (u32 r = 0; r < 4; ++r) {
    for (u32 c = 0; c < 4; ++c) {
      a[r][c] = m[r * 4 + c];
      a[r][c + 4] = r == c ? 1.0 : 0.0;
    }
  }
  for (u32 c = 0; c < 4; ++c) {
    u32 pivot = c;
    for (u32 r = c + 1; r < 4; ++r) {
      if (std::abs(a[r][c]) > std::abs(a[pivot][c])) {
        pivot = r;
      }
    }
    if (std::abs(a[pivot][c]) < 1.0e-12) {
      return false;
    }
    if (pivot != c) {
      for (u32 k = 0; k < 8; ++k) {
        std::swap(a[c][k], a[pivot][k]);
      }
    }
    const f64 inv = 1.0 / a[c][c];
    for (u32 k = 0; k < 8; ++k) {
      a[c][k] *= inv;
    }
    for (u32 r = 0; r < 4; ++r) {
      if (r != c) {
        const f64 f = a[r][c];
        for (u32 k = 0; k < 8; ++k) {
          a[r][k] -= f * a[c][k];
        }
      }
    }
  }
  for (u32 r = 0; r < 4; ++r) {
    for (u32 c = 0; c < 4; ++c) {
      out[r * 4 + c] = a[r][c + 4];
    }
  }
  return true;
}

using D3DCompileFunction = HRESULT(WINAPI*)(LPCVOID data, SIZE_T size, LPCSTR source_name,
                                            const D3D_SHADER_MACRO* defines, ID3DInclude* include,
                                            LPCSTR entry_point, LPCSTR target, UINT flags1,
                                            UINT flags2, ID3DBlob** code, ID3DBlob** errors);

/** Hashes separated by commas or spaces; false if a part is not a hash. */
bool ParseHashList(const std::string& text, std::vector<u64>& hashes_out) {
  hashes_out.clear();
  std::string digits;
  for (char ch : text + ",") {
    if (std::isxdigit(static_cast<unsigned char>(ch))) {
      digits.push_back(ch);
    } else if (ch == ',' || std::isspace(static_cast<unsigned char>(ch))) {
      if (!digits.empty()) {
        if (digits.size() > 16) {
          return false;
        }
        hashes_out.push_back(std::strtoull(digits.c_str(), nullptr, 16));
      }
      digits.clear();
    } else {
      return false;
    }
  }
  return !hashes_out.empty();
}

bool ParseHash(const std::string& text, u64& hash_out) {
  std::string digits;
  for (char ch : text) {
    if (std::isxdigit(static_cast<unsigned char>(ch))) {
      digits.push_back(ch);
    } else if (!std::isspace(static_cast<unsigned char>(ch))) {
      return false;
    }
  }
  if (digits.empty() || digits.size() > 16) {
    return false;
  }
  hash_out = std::strtoull(digits.c_str(), nullptr, 16);
  return true;
}

/** A format that can be written as an unordered access view, for the output of DLSS. */
[[maybe_unused]] DXGI_FORMAT GetTypedOutputFormat(DXGI_FORMAT format) {
  switch (format) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
      return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
      return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R11G11B10_FLOAT:
      return DXGI_FORMAT_R11G11B10_FLOAT;
    default:
      return DXGI_FORMAT_UNKNOWN;
  }
}

[[maybe_unused]] bool IsTypeless(DXGI_FORMAT format) {
  return format == DXGI_FORMAT_R8G8B8A8_TYPELESS || format == DXGI_FORMAT_R10G10B10A2_TYPELESS ||
         format == DXGI_FORMAT_R16G16B16A16_TYPELESS;
}

#if REX_GPU_HAS_DLSS
/** NVSDK_NGX_FAILED without its signed and unsigned comparison. */
bool NgxFailed(NVSDK_NGX_Result result) {
  return (static_cast<u32>(result) & 0xFFF00000u) == static_cast<u32>(NVSDK_NGX_Result_Fail);
}
#endif

}  // namespace

TemporalUpscaler::TemporalUpscaler(D3D12CommandProcessor& command_processor,
                                   D3D12RenderTargetCache& render_target_cache,
                                   D3D12TextureCache& texture_cache)
    : command_processor_(command_processor),
      render_target_cache_(render_target_cache),
      texture_cache_(texture_cache) {}

TemporalUpscaler::~TemporalUpscaler() {
  Shutdown();
}

bool TemporalUpscaler::IsBuiltIn() {
#if REX_GPU_HAS_DLSS
  return true;
#else
  return false;
#endif
}

void TemporalUpscaler::PublishAvailability() {
  InitializeNgx();
  // The driver owns the settings, the command processor only sees them as const.
  auto& status = const_cast<D3D12Settings&>(command_processor_.GetD3D12Settings()).dlss_status;
  (void)status.Set(SettingLayer::kRuntime, std::string(ngx_status_));
}

void TemporalUpscaler::OnSwap() {
  ++frame_index_;
  evaluated_this_frame_ = false;
  if (command_processor_.GetD3D12Provider().GetFrameGeneration().WantsPrepare()) {
    if (++stats_fg_swaps_ >= 600) {
      REXGPU_INFO("Frame generation: of the last 600 guest frames, {} reached the trigger draw "
                  "and {} were prepared",
                  stats_fg_triggers_, stats_fg_prepared_);
      stats_fg_swaps_ = 0;
      stats_fg_triggers_ = 0;
      stats_fg_prepared_ = 0;
    }
  }
  WriteTraceDump();
}

u32 TemporalUpscaler::GetTextureLodBiasEighths() const {
  if (!targets_upscale_ || !targets_width_ || !WantsJitter()) {
    return 0;
  }
  const f64 ratio = f64(targets_output_width_) / f64(targets_width_);
  const f64 bias = std::log2(ratio) -
                   command_processor_.GetD3D12Settings().dlss_texture_lod_bias.Get();
  return static_cast<u32>(std::clamp(std::lround(bias * 8.0), 0l, 31l));
}

void TemporalUpscaler::DumpForTrace(ID3D12Resource* scene, D3D12_RESOURCE_STATES* scene_state,
                                    ID3D12Resource* depth) {
  if (!command_processor_.IsMemoryTraceActive()) {
    dump_armed_ = true;
    return;
  }
  if (!dump_armed_ || dump_pending_) {
    return;
  }
  dump_armed_ = false;
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  DeferredCommandList& command_list = command_processor_.GetDeferredCommandList();
  D3D12_RESOURCE_STATES depth_state =
      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
  ID3D12Resource* sources[3] = {motion_vectors_, scene_state ? scene : nullptr, depth};
  D3D12_RESOURCE_STATES* states[3] = {&motion_vectors_state_, scene_state, &depth_state};
  for (u32 i = 0; i < 3; ++i) {
    gpu::d3d12::objects::ReleaseAndNull(dump_buffers_[i]);
    if (!sources[i]) {
      continue;
    }
    const D3D12_RESOURCE_DESC desc = sources[i]->GetDesc();
    UINT64 size = 0;
    device->GetCopyableFootprints(&desc, 0, 1, 0, &dump_layouts_[i], nullptr, nullptr, &size);
    D3D12_RESOURCE_DESC buffer_desc = {};
    buffer_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer_desc.Width = size;
    buffer_desc.Height = 1;
    buffer_desc.DepthOrArraySize = 1;
    buffer_desc.MipLevels = 1;
    buffer_desc.SampleDesc.Count = 1;
    buffer_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesReadback,
                                               D3D12_HEAP_FLAG_NONE, &buffer_desc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&dump_buffers_[i])))) {
      continue;
    }
    dump_formats_[i] = desc.Format;
    const D3D12_RESOURCE_STATES old_state = *states[i];
    command_processor_.PushTransitionBarrier(sources[i], old_state,
                                             D3D12_RESOURCE_STATE_COPY_SOURCE);
    command_processor_.SubmitBarriers();
    D3D12_TEXTURE_COPY_LOCATION dest = {};
    dest.pResource = dump_buffers_[i];
    dest.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dest.PlacedFootprint = dump_layouts_[i];
    D3D12_TEXTURE_COPY_LOCATION source = {};
    source.pResource = sources[i];
    source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    command_list.D3DCopyTextureRegion(&dest, 0, 0, 0, &source, nullptr);
    command_processor_.PushTransitionBarrier(sources[i], D3D12_RESOURCE_STATE_COPY_SOURCE,
                                             old_state);
    command_processor_.SubmitBarriers();
  }
  dump_pending_ = true;
  dump_submission_ = command_processor_.GetCurrentSubmission();
}

void TemporalUpscaler::WriteTraceDump() {
  if (!dump_pending_ || command_processor_.GetCompletedSubmission() < dump_submission_) {
    return;
  }
  dump_pending_ = false;
  static const char* const kNames[3] = {"dlss_dump_motion.bin", "dlss_dump_scene.bin",
                                        "dlss_dump_depth.bin"};
  for (u32 i = 0; i < 3; ++i) {
    if (!dump_buffers_[i]) {
      continue;
    }
    const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& layout = dump_layouts_[i];
    void* mapping = nullptr;
    D3D12_RANGE read_range = {0, size_t(layout.Footprint.RowPitch) * layout.Footprint.Height};
    if (SUCCEEDED(dump_buffers_[i]->Map(0, &read_range, &mapping))) {
      FILE* file = nullptr;
      if (fopen_s(&file, kNames[i], "wb") == 0 && file) {
        // Header: "DLSSDUMP", DXGI format, width, height, row pitch in bytes, then the rows.
        const u32 header[4] = {u32(dump_formats_[i]), layout.Footprint.Width,
                               layout.Footprint.Height, layout.Footprint.RowPitch};
        std::fwrite("DLSSDUMP", 1, 8, file);
        std::fwrite(header, sizeof(header), 1, file);
        std::fwrite(mapping, 1, read_range.End, file);
        std::fclose(file);
        REXGPU_INFO("DLSS: wrote {} ({}x{}, format {})", kNames[i], layout.Footprint.Width,
                    layout.Footprint.Height, u32(dump_formats_[i]));
      }
      D3D12_RANGE no_write = {0, 0};
      dump_buffers_[i]->Unmap(0, &no_write);
    }
    gpu::d3d12::objects::ReleaseAndNull(dump_buffers_[i]);
  }
}

void TemporalUpscaler::OnDraw(const D3D12Shader* pixel_shader) {
  if (!pixel_shader || evaluated_this_frame_) {
    return;
  }
  const D3D12Settings& settings = command_processor_.GetD3D12Settings();
  // The draw after which the scene is complete serves DLSS and frame generation alike.
  const bool dlss_on = settings.dlss.Get() != "off";
  const bool frame_generation_on =
      command_processor_.GetD3D12Provider().GetFrameGeneration().WantsPrepare();
  if (!dlss_on && !frame_generation_on) {
    return;
  }
  CaptureDepth(*pixel_shader);
  const auto& trigger = settings.dlss_after_pixel_shader;
  if (trigger.GetGeneration() != trigger_generation_) {
    trigger_generation_ = trigger.GetGeneration();
    trigger_valid_ = ParseHashList(trigger.Get(), trigger_hashes_);
    if (!trigger_valid_ && !trigger.Get().empty()) {
      REXGPU_WARN("DLSS: gpu.d3d12.dlss_after_pixel_shader '{}' is not a shader hash",
                  trigger.Get());
    }
  }
  if (!trigger_valid_ || std::find(trigger_hashes_.begin(), trigger_hashes_.end(),
                                   pixel_shader->GetUcodeDataHash()) == trigger_hashes_.end()) {
    return;
  }
  evaluated_this_frame_ = true;
  ++stats_fg_triggers_;
  i32 depth_fetch = settings.dlss_depth_fetch.Get();
  i32 motion_fetch = settings.dlss_motion_fetch.Get();
  if (depth_fetch < 0 || motion_fetch < 0) {
    if (!warned_inputs_) {
      warned_inputs_ = true;
      REXGPU_WARN("DLSS: gpu.d3d12.dlss_depth_fetch and dlss_motion_fetch must be set");
    }
    return;
  }
  if (dlss_on && InitializeNgx()) {
    frame_generation_scene_frame_ = UINT64_MAX;
    Run(static_cast<u32>(depth_fetch), static_cast<u32>(motion_fetch));
  } else if (frame_generation_on) {
    RunFrameGenerationOnly(static_cast<u32>(depth_fetch), static_cast<u32>(motion_fetch));
  }
}

void TemporalUpscaler::CaptureDepth(const D3D12Shader& pixel_shader) {
  const D3D12Settings& settings = command_processor_.GetD3D12Settings();
  const auto& setting = settings.dlss_depth_pixel_shader;
  if (setting.GetGeneration() != depth_shader_generation_) {
    depth_shader_generation_ = setting.GetGeneration();
    if (!ParseHash(setting.Get(), depth_shader_hash_)) {
      depth_shader_hash_ = 0;
    }
  }
  if (!depth_shader_hash_ || depth_copy_frame_ == frame_index_ ||
      pixel_shader.GetUcodeDataHash() != depth_shader_hash_) {
    return;
  }
  constexpr D3D12_RESOURCE_STATES kTextureState =
      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
  u32 width, height;
  ID3D12Resource* depth = texture_cache_.RequestActiveTexture(
      static_cast<u32>(settings.dlss_depth_pixel_shader_fetch.Get()),
      D3D12_RESOURCE_STATE_COPY_SOURCE, width, height);
  if (!depth || !width || !height) {
    if (!warned_depth_copy_) {
      warned_depth_copy_ = true;
      REXGPU_WARN("DLSS / frame generation: the draw of dlss_depth_pixel_shader has no texture at "
                  "fetch constant {}",
                  settings.dlss_depth_pixel_shader_fetch.Get());
    }
    return;
  }
  const D3D12_RESOURCE_DESC depth_desc = depth->GetDesc();
  if (depth_copy_) {
    const D3D12_RESOURCE_DESC copy_desc = depth_copy_->GetDesc();
    if (copy_desc.Format != depth_desc.Format || copy_desc.Width != width ||
        copy_desc.Height != height) {
      command_processor_.AwaitPreviousSubmissions();
      gpu::d3d12::objects::ReleaseAndNull(depth_copy_);
    }
  }
  if (!depth_copy_) {
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width;
    desc.Height = height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = depth_desc.Format;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    if (FAILED(command_processor_.GetD3D12Provider().GetDevice()->CreateCommittedResource(
            &gpu::d3d12::objects::kHeapPropertiesDefault, D3D12_HEAP_FLAG_NONE, &desc,
            kTextureState, nullptr, IID_PPV_ARGS(&depth_copy_)))) {
      REXGPU_ERROR("DLSS / frame generation: creating the {}x{} depth copy failed", width, height);
      depth_copy_ = nullptr;
      return;
    }
    depth_copy_->SetName(L"DLSS Depth Copy");
  }
  command_processor_.PushTransitionBarrier(depth_copy_, kTextureState,
                                           D3D12_RESOURCE_STATE_COPY_DEST);
  command_processor_.SubmitBarriers();
  D3D12_TEXTURE_COPY_LOCATION dest = {};
  dest.pResource = depth_copy_;
  dest.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  D3D12_TEXTURE_COPY_LOCATION source = {};
  source.pResource = depth;
  source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  D3D12_BOX box = {0, 0, 0, width, height, 1};
  command_processor_.GetDeferredCommandList().D3DCopyTextureRegion(&dest, 0, 0, 0, &source, &box);
  command_processor_.PushTransitionBarrier(depth_copy_, D3D12_RESOURCE_STATE_COPY_DEST,
                                           kTextureState);
  command_processor_.SubmitBarriers();
  depth_copy_width_ = width;
  depth_copy_height_ = height;
  depth_copy_frame_ = frame_index_;
}

ID3D12Resource* TemporalUpscaler::GetDepth(u32 depth_fetch, u32& width_out, u32& height_out) {
  if (depth_copy_ && depth_copy_frame_ == frame_index_) {
    width_out = depth_copy_width_;
    height_out = depth_copy_height_;
    return depth_copy_;
  }
  constexpr D3D12_RESOURCE_STATES kTextureState =
      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
  return texture_cache_.RequestActiveTexture(depth_fetch, kTextureState, width_out, height_out);
}

bool TemporalUpscaler::EnsureMotionVectors(u32 width, u32 height) {
  if (motion_vectors_ && targets_width_ == width && targets_height_ == height) {
    return true;
  }
  if (motion_vectors_) {
    command_processor_.AwaitPreviousSubmissions();
  }
  ReleaseTargets();
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = width;
  desc.Height = height;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = DXGI_FORMAT_R16G16_FLOAT;
  desc.SampleDesc.Count = 1;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  motion_vectors_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  if (FAILED(command_processor_.GetD3D12Provider().GetDevice()->CreateCommittedResource(
          &gpu::d3d12::objects::kHeapPropertiesDefault, D3D12_HEAP_FLAG_NONE, &desc,
          motion_vectors_state_, nullptr, IID_PPV_ARGS(&motion_vectors_)))) {
    REXGPU_ERROR("Frame generation: creating the {}x{} motion vector texture failed", width,
                 height);
    return false;
  }
  motion_vectors_->SetName(L"Frame Generation Motion Vectors");
  targets_width_ = width;
  targets_height_ = height;
  return true;
}

void TemporalUpscaler::RunFrameGenerationOnly(u32 depth_fetch, u32 motion_fetch) {
  if (!InitializeConversionPass()) {
    return;
  }
  constexpr D3D12_RESOURCE_STATES kTextureState =
      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
  u32 width, height, motion_width, motion_height;
  ID3D12Resource* depth = GetDepth(depth_fetch, width, height);
  ID3D12Resource* motion_source = texture_cache_.RequestActiveTexture(
      motion_fetch, kTextureState, motion_width, motion_height);
  if (!depth || !motion_source || !width || !height) {
    if (!warned_inputs_) {
      warned_inputs_ = true;
      REXGPU_WARN("Frame generation: the draw has no texture at fetch constant {} (depth) or {} "
                  "(motion)",
                  depth_fetch, motion_fetch);
    }
    return;
  }
  // The scene before the HUD, kept for the image without the HUD that frame generation gets at the
  // swap: the render target as the trigger draw left it.
  ID3D12Resource* color = nullptr;
  DXGI_FORMAT scene_format = DXGI_FORMAT_UNKNOWN;
  if (InitializeComposePass()) {
    color = render_target_cache_.RequestLastDrawColorRenderTarget(
        0, D3D12_RESOURCE_STATE_COPY_SOURCE);
    if (color) {
      D3D12_RESOURCE_DESC color_desc = color->GetDesc();
      scene_format = GetTypedOutputFormat(color_desc.Format);
      if (scene_format == DXGI_FORMAT_UNKNOWN || color_desc.SampleDesc.Count != 1 ||
          color_desc.Width < width || color_desc.Height < height) {
        if (!warned_scene_copy_) {
          warned_scene_copy_ = true;
          REXGPU_WARN("Frame generation: the render target ({}x{}, format {}) cannot be copied, "
                      "the HUD is generated with the scene",
                      static_cast<u64>(color_desc.Width), color_desc.Height,
                      static_cast<u32>(color_desc.Format));
        }
        render_target_cache_.RequestLastDrawColorRenderTarget(0,
                                                              D3D12_RESOURCE_STATE_RENDER_TARGET);
        color = nullptr;
      }
    }
  }
  upscaled_frame_ = UINT64_MAX;
  if (color) {
    const bool targets_change = !output_ || !targets_upscale_ || targets_width_ != width ||
                                targets_height_ != height || targets_output_width_ != width ||
                                targets_output_height_ != height || output_format_ != scene_format;
    if (targets_change && motion_vectors_) {
      command_processor_.AwaitPreviousSubmissions();
    }
    if (!EnsureTargets(width, height, width, height, scene_format, true)) {
      render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
      return;
    }
    command_processor_.PushTransitionBarrier(scene_, scene_state_, D3D12_RESOURCE_STATE_COPY_DEST);
    scene_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    command_processor_.SubmitBarriers();
    D3D12_TEXTURE_COPY_LOCATION scene_dest = {};
    scene_dest.pResource = scene_;
    scene_dest.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION scene_source = {};
    scene_source.pResource = color;
    scene_source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_BOX scene_box = {0, 0, 0, width, height, 1};
    command_processor_.GetDeferredCommandList().D3DCopyTextureRegion(&scene_dest, 0, 0, 0,
                                                                    &scene_source, &scene_box);
    render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
    command_processor_.PushTransitionBarrier(scene_, scene_state_,
                                             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    scene_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    frame_generation_scene_frame_ = frame_index_;
    upscaled_width_ = width;
    upscaled_height_ = height;
  } else {
    // Only the motion vectors.
    if (output_) {
      command_processor_.AwaitPreviousSubmissions();
      ReleaseTargets();
    }
    if (!EnsureMotionVectors(width, height)) {
      return;
    }
  }
  if (!ConvertMotionVectors(motion_source, depth, width, height)) {
    return;
  }
  const bool reset = !frame_generation_frames_ ||
                     frame_index_ - frame_generation_last_frame_ > kMaxSwapsBetweenEvaluations;
  PrepareFrameGeneration(depth, width, height, 0.0f, 0.0f, reset);
}

void TemporalUpscaler::PrepareFrameGeneration(ID3D12Resource* depth, u32 width, u32 height,
                                              f32 jitter_x, f32 jitter_y, bool reset) {
  gpu::d3d12::FfxFrameGeneration& frame_generation =
      command_processor_.GetD3D12Provider().GetFrameGeneration();
  if (!frame_generation.WantsPrepare()) {
    return;
  }
  ++frame_generation_frames_;
  ++stats_fg_prepared_;
  frame_generation_last_frame_ = frame_index_;
  gpu::d3d12::FfxFrameGeneration::PrepareInputs inputs = {};
  inputs.depth = depth;
  inputs.motion_vectors = motion_vectors_;
  inputs.render_width = width;
  inputs.render_height = height;
  inputs.jitter_x = jitter_x;
  inputs.jitter_y = jitter_y;
  inputs.reset = reset;
  f32 matrix[16];
  if (command_processor_.GetCameraViewProjection(matrix)) {
    inputs.camera_valid = DecomposeViewProjection(matrix, inputs);
  }
  command_processor_.GetDeferredCommandList().ExecuteCallback(
      [&frame_generation, inputs](ID3D12GraphicsCommandList* d3d_command_list) {
        frame_generation.Prepare(d3d_command_list, inputs);
      });
  command_processor_.InvalidateCommandListStateAfterCallback();
}

bool TemporalUpscaler::DecomposeViewProjection(
    const f32* m, gpu::d3d12::FfxFrameGeneration::PrepareInputs& inputs) {
  // Row vectors, rows 0 to 2 rotate (and project), row 3 translates; clip w is view depth.
  auto column = [m](u32 c, f32* out) {
    for (u32 r = 0; r < 3; ++r) {
      out[r] = m[r * 4 + c];
    }
  };
  auto length = [](const f32* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
  f32 x[3], y[3], z[3], w[3];
  column(0, x);
  column(1, y);
  column(2, z);
  column(3, w);
  const f32 px = length(x), py = length(y), pz = length(z), pw = length(w);
  if (px <= 0.0f || py <= 0.0f || pw <= 0.0f) {
    return false;
  }
  // w_clip = s * z_view and z_clip = A * z_view + B (Direct3D: z_clip / w_clip is 0 at the near
  // plane, 1 at the far one).
  const f32 s = pw, big_a = pz;
  const f32 big_b = m[14] - big_a * (m[15] / s);
  if (big_a <= s) {
    return false;
  }
  const f32 near_plane = -big_b / big_a;
  const f32 far_plane = big_b / (s - big_a);
  if (!(near_plane > 0.0f) || !(far_plane > near_plane)) {
    return false;
  }
  inputs.camera_near = near_plane;
  inputs.camera_far = far_plane;
  inputs.camera_fov_vertical = 2.0f * std::atan(s / py);
  const f32 tx = m[12] / px, ty = m[13] / py, tz = m[15] / pw;
  for (u32 i = 0; i < 3; ++i) {
    inputs.camera_right[i] = x[i] / px;
    inputs.camera_up[i] = y[i] / py;
    inputs.camera_forward[i] = w[i] / pw;
    inputs.camera_position[i] =
        -(inputs.camera_right[i] * tx + inputs.camera_up[i] * ty + inputs.camera_forward[i] * tz);
  }
  return true;
}

bool TemporalUpscaler::InitializeConversionPass() {
  if (conversion_tried_) {
    return conversion_ready_;
  }
  conversion_tried_ = true;
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();

  HMODULE compiler = LoadLibraryW(L"d3dcompiler_47.dll");
  if (!compiler) {
    REXGPU_ERROR("DLSS: d3dcompiler_47.dll is missing, motion vectors cannot be converted");
    return false;
  }
  auto compile = reinterpret_cast<D3DCompileFunction>(
      reinterpret_cast<void*>(GetProcAddress(compiler, "D3DCompile")));
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  HRESULT compiled =
      compile ? compile(kConversionShaderSource, sizeof(kConversionShaderSource) - 1,
                        "dlss_motion_vectors", nullptr, nullptr, "main", "cs_5_0",
                        (1 << 15) /* D3DCOMPILE_OPTIMIZATION_LEVEL3 */, 0, &code, &errors)
              : E_FAIL;
  if (FAILED(compiled) || !code) {
    REXGPU_ERROR("DLSS: compiling the motion vector conversion failed: {}",
                 errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no D3DCompile");
    if (errors) {
      errors->Release();
    }
    if (code) {
      code->Release();
    }
    FreeLibrary(compiler);
    return false;
  }
  if (errors) {
    errors->Release();
  }

  // t0 motion vectors, u0 converted vectors, b0 constants, t1 depth (parameter 3).
  D3D12_DESCRIPTOR_RANGE ranges[3] = {};
  ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  ranges[0].NumDescriptors = 1;
  ranges[0].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  ranges[1].NumDescriptors = 1;
  ranges[1].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  ranges[2].NumDescriptors = 1;
  ranges[2].BaseShaderRegister = 1;
  ranges[2].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  D3D12_ROOT_PARAMETER parameters[4] = {};
  for (u32 i = 0; i < 2; ++i) {
    parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[i].DescriptorTable.NumDescriptorRanges = 1;
    parameters[i].DescriptorTable.pDescriptorRanges = &ranges[i];
    parameters[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  parameters[2].Constants.ShaderRegister = 0;
  parameters[2].Constants.Num32BitValues = sizeof(ConversionConstants) / sizeof(u32);
  parameters[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  parameters[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  parameters[3].DescriptorTable.NumDescriptorRanges = 1;
  parameters[3].DescriptorTable.pDescriptorRanges = &ranges[2];
  parameters[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC root_signature_desc = {};
  root_signature_desc.NumParameters = 4;
  root_signature_desc.pParameters = parameters;
  ID3DBlob* root_signature_blob = nullptr;
  ID3DBlob* root_signature_errors = nullptr;
  if (FAILED(D3D12SerializeRootSignature(&root_signature_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                         &root_signature_blob, &root_signature_errors)) ||
      FAILED(device->CreateRootSignature(0, root_signature_blob->GetBufferPointer(),
                                         root_signature_blob->GetBufferSize(),
                                         IID_PPV_ARGS(&conversion_root_signature_)))) {
    REXGPU_ERROR("DLSS: creating the motion vector conversion root signature failed");
  }
  if (root_signature_blob) {
    root_signature_blob->Release();
  }
  if (root_signature_errors) {
    root_signature_errors->Release();
  }
  if (conversion_root_signature_) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc = {};
    pipeline_desc.pRootSignature = conversion_root_signature_;
    pipeline_desc.CS.pShaderBytecode = code->GetBufferPointer();
    pipeline_desc.CS.BytecodeLength = code->GetBufferSize();
    if (FAILED(device->CreateComputePipelineState(&pipeline_desc,
                                                  IID_PPV_ARGS(&conversion_pipeline_)))) {
      REXGPU_ERROR("DLSS: creating the motion vector conversion pipeline failed");
    }
  }
  code->Release();
  FreeLibrary(compiler);
  conversion_ready_ = conversion_root_signature_ && conversion_pipeline_;
  return conversion_ready_;
}

bool TemporalUpscaler::InitializeComposePass() {
  if (compose_tried_) {
    return compose_ready_;
  }
  compose_tried_ = true;
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  HMODULE compiler = LoadLibraryW(L"d3dcompiler_47.dll");
  if (!compiler) {
    REXGPU_ERROR("DLSS: d3dcompiler_47.dll is missing, the upscaled image cannot be composed");
    return false;
  }
  auto compile = reinterpret_cast<D3DCompileFunction>(
      reinterpret_cast<void*>(GetProcAddress(compiler, "D3DCompile")));
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  HRESULT compiled =
      compile ? compile(kComposeShaderSource, sizeof(kComposeShaderSource) - 1, "dlss_compose",
                        nullptr, nullptr, "main", "cs_5_0",
                        (1 << 15) /* D3DCOMPILE_OPTIMIZATION_LEVEL3 */, 0, &code, &errors)
              : E_FAIL;
  if (FAILED(compiled) || !code) {
    REXGPU_ERROR("DLSS: compiling the composition of the upscaled image failed: {}",
                 errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no D3DCompile");
    if (errors) {
      errors->Release();
    }
    if (code) {
      code->Release();
    }
    FreeLibrary(compiler);
    return false;
  }
  if (errors) {
    errors->Release();
  }

  // t0 front buffer, t1 scene, t2 DLSS output, u0 composed image (one table each), u1 counters
  // (root view), b0 constants, u2 image without the HUD (table, parameter 6).
  D3D12_DESCRIPTOR_RANGE ranges[5] = {};
  for (u32 i = 0; i < 5; ++i) {
    ranges[i].RangeType = i < 3 ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV : D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[i].NumDescriptors = 1;
    ranges[i].BaseShaderRegister = i < 3 ? i : (i == 3 ? 0 : 2);
    ranges[i].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  }
  D3D12_ROOT_PARAMETER parameters[7] = {};
  for (u32 i = 0; i < 4; ++i) {
    parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[i].DescriptorTable.NumDescriptorRanges = 1;
    parameters[i].DescriptorTable.pDescriptorRanges = &ranges[i];
    parameters[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  parameters[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  parameters[6].DescriptorTable.NumDescriptorRanges = 1;
  parameters[6].DescriptorTable.pDescriptorRanges = &ranges[4];
  parameters[6].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  parameters[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  parameters[4].Descriptor.ShaderRegister = 1;
  parameters[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  parameters[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  parameters[5].Constants.ShaderRegister = 0;
  parameters[5].Constants.Num32BitValues = sizeof(ComposeConstants) / sizeof(u32);
  parameters[5].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC root_signature_desc = {};
  root_signature_desc.NumParameters = 7;
  root_signature_desc.pParameters = parameters;
  ID3DBlob* root_signature_blob = nullptr;
  ID3DBlob* root_signature_errors = nullptr;
  if (FAILED(D3D12SerializeRootSignature(&root_signature_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                         &root_signature_blob, &root_signature_errors)) ||
      FAILED(device->CreateRootSignature(0, root_signature_blob->GetBufferPointer(),
                                         root_signature_blob->GetBufferSize(),
                                         IID_PPV_ARGS(&compose_root_signature_)))) {
    REXGPU_ERROR("DLSS: creating the composition root signature failed");
  }
  if (root_signature_blob) {
    root_signature_blob->Release();
  }
  if (root_signature_errors) {
    root_signature_errors->Release();
  }
  if (compose_root_signature_) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc = {};
    pipeline_desc.pRootSignature = compose_root_signature_;
    pipeline_desc.CS.pShaderBytecode = code->GetBufferPointer();
    pipeline_desc.CS.BytecodeLength = code->GetBufferSize();
    if (FAILED(device->CreateComputePipelineState(&pipeline_desc,
                                                  IID_PPV_ARGS(&compose_pipeline_)))) {
      REXGPU_ERROR("DLSS: creating the composition pipeline failed");
    }
  }
  code->Release();
  FreeLibrary(compiler);
  compose_ready_ = compose_root_signature_ && compose_pipeline_;
  return compose_ready_;
}

bool TemporalUpscaler::InitializeDownsamplePass() {
  if (downsample_tried_) {
    return downsample_ready_;
  }
  downsample_tried_ = true;
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  HMODULE compiler = LoadLibraryW(L"d3dcompiler_47.dll");
  if (!compiler) {
    return false;
  }
  auto compile = reinterpret_cast<D3DCompileFunction>(
      reinterpret_cast<void*>(GetProcAddress(compiler, "D3DCompile")));
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  HRESULT compiled =
      compile ? compile(kDownsampleShaderSource, sizeof(kDownsampleShaderSource) - 1,
                        "dlss_downsample", nullptr, nullptr, "main", "cs_5_0",
                        (1 << 15) /* D3DCOMPILE_OPTIMIZATION_LEVEL3 */, 0, &code, &errors)
              : E_FAIL;
  if (errors) {
    if (FAILED(compiled)) {
      REXGPU_ERROR("DLSS: compiling the downsampling pass failed: {}",
                   static_cast<const char*>(errors->GetBufferPointer()));
    }
    errors->Release();
  }
  if (FAILED(compiled) || !code) {
    if (code) {
      code->Release();
    }
    FreeLibrary(compiler);
    return false;
  }
  D3D12_DESCRIPTOR_RANGE ranges[2] = {};
  ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  ranges[0].NumDescriptors = 1;
  ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  ranges[1].NumDescriptors = 1;
  D3D12_ROOT_PARAMETER parameters[3] = {};
  for (u32 i = 0; i < 2; ++i) {
    parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[i].DescriptorTable.NumDescriptorRanges = 1;
    parameters[i].DescriptorTable.pDescriptorRanges = &ranges[i];
    parameters[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  parameters[2].Constants.Num32BitValues = 2;
  parameters[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_STATIC_SAMPLER_DESC sampler = {};
  sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.MaxLOD = D3D12_FLOAT32_MAX;
  sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC root_signature_desc = {};
  root_signature_desc.NumParameters = 3;
  root_signature_desc.pParameters = parameters;
  root_signature_desc.NumStaticSamplers = 1;
  root_signature_desc.pStaticSamplers = &sampler;
  ID3DBlob* blob = nullptr;
  ID3DBlob* blob_errors = nullptr;
  if (SUCCEEDED(D3D12SerializeRootSignature(&root_signature_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                            &blob, &blob_errors))) {
    device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                IID_PPV_ARGS(&downsample_root_signature_));
  }
  if (blob) {
    blob->Release();
  }
  if (blob_errors) {
    blob_errors->Release();
  }
  if (downsample_root_signature_) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc = {};
    pipeline_desc.pRootSignature = downsample_root_signature_;
    pipeline_desc.CS.pShaderBytecode = code->GetBufferPointer();
    pipeline_desc.CS.BytecodeLength = code->GetBufferSize();
    device->CreateComputePipelineState(&pipeline_desc, IID_PPV_ARGS(&downsample_pipeline_));
  }
  code->Release();
  FreeLibrary(compiler);
  downsample_ready_ = downsample_root_signature_ && downsample_pipeline_;
  if (!downsample_ready_) {
    REXGPU_ERROR("DLSS: creating the downsampling pass failed");
  }
  return downsample_ready_;
}

bool TemporalUpscaler::InitializeNgx() {
  if (ngx_tried_) {
    return ngx_ready_;
  }
  ngx_tried_ = true;
#if REX_GPU_HAS_DLSS
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  // NGX writes its logs there and looks for nvngx_dlss.dll next to the executable.
  NVSDK_NGX_Result result = NVSDK_NGX_D3D12_Init_with_ProjectID(
      "c2c0a8f6-5a1e-4c4b-9d0e-726578676c75", NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0.13", L".", device);
  if (NgxFailed(result)) {
    REXGPU_WARN("DLSS: NGX is not available (0x{:08X}): not an NVIDIA GPU, or the driver is old",
                static_cast<u32>(result));
    return false;
  }
  result = NVSDK_NGX_D3D12_GetCapabilityParameters(&ngx_parameters_);
  if (NgxFailed(result) || !ngx_parameters_) {
    REXGPU_WARN("DLSS: NGX capability parameters are not available (0x{:08X})",
                static_cast<u32>(result));
    NVSDK_NGX_D3D12_Shutdown1(device);
    ngx_parameters_ = nullptr;
    return false;
  }
  int needs_driver = 0;
  NVSDK_NGX_Parameter_GetI(ngx_parameters_, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver,
                           &needs_driver);
  int available = 0;
  result = NVSDK_NGX_Parameter_GetI(ngx_parameters_,
                                    NVSDK_NGX_Parameter_SuperSampling_Available, &available);
  if (NgxFailed(result) || !available) {
    // NGX finds nvngx_dlss.dll next to the executable: without it, no GPU offers DLSS.
    wchar_t exe_path[MAX_PATH] = {};
    DWORD exe_path_length = GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
    std::wstring dll_path(exe_path, exe_path_length);
    dll_path = dll_path.substr(0, dll_path.find_last_of(L"\\/") + 1) + L"nvngx_dlss.dll";
    const bool dll_present = GetFileAttributesW(dll_path.c_str()) != INVALID_FILE_ATTRIBUTES;
    REXGPU_WARN("DLSS: not available on this GPU{}{}",
                needs_driver ? ", the NVIDIA driver needs an update" : "",
                dll_present ? "" : " (nvngx_dlss.dll is not next to the executable)");
    ngx_status_ = !dll_present ? "not_installed" : (needs_driver ? "needs_driver" : "unavailable");
    NVSDK_NGX_D3D12_DestroyParameters(ngx_parameters_);
    ngx_parameters_ = nullptr;
    NVSDK_NGX_D3D12_Shutdown1(device);
    return false;
  }
  REXGPU_INFO("DLSS: available");
  ngx_ready_ = true;
  ngx_status_ = "available";
  return true;
#else
  ngx_status_ = "not_built";
  return false;
#endif
}

bool TemporalUpscaler::EnsureTargets(u32 width, u32 height, u32 output_width,
                                     u32 output_height, DXGI_FORMAT output_format, bool upscale) {
  if (motion_vectors_ && output_ && targets_width_ == width && targets_height_ == height &&
      targets_output_width_ == output_width && targets_output_height_ == output_height &&
      output_format_ == output_format && targets_upscale_ == upscale) {
    return true;
  }
  ReleaseTargets();
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = width;
  desc.Height = height;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  auto create = [&](ID3D12Resource*& resource, D3D12_RESOURCE_STATES& state,
                    D3D12_RESOURCE_STATES initial_state, const wchar_t* name) -> bool {
    state = initial_state;
    if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesDefault,
                                               D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&resource)))) {
      REXGPU_ERROR("DLSS: creating a {}x{} texture failed", static_cast<u64>(desc.Width),
                   desc.Height);
      return false;
    }
    resource->SetName(name);
    return true;
  };
  desc.Format = DXGI_FORMAT_R16G16_FLOAT;
  if (!create(motion_vectors_, motion_vectors_state_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
              L"DLSS Motion Vectors")) {
    ReleaseTargets();
    return false;
  }
  if (upscale) {
    desc.Format = output_format;
    if (!create(scene_, scene_state_, D3D12_RESOURCE_STATE_COPY_DEST, L"DLSS Scene")) {
      ReleaseTargets();
      return false;
    }
    desc.Width = output_width;
    desc.Height = output_height;
    desc.Format = kComposedFormat;
    if (!create(composed_, composed_state_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                L"DLSS Composed")) {
      ReleaseTargets();
      return false;
    }
    if (!create(hudless_, hudless_state_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                L"Frame Generation HUD-less Image")) {
      ReleaseTargets();
      return false;
    }
  }
  desc.Width = output_width;
  desc.Height = output_height;
  desc.Format = output_format;
  if (!create(output_, output_state_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, L"DLSS Output")) {
    ReleaseTargets();
    return false;
  }
  targets_width_ = width;
  targets_height_ = height;
  targets_output_width_ = output_width;
  targets_output_height_ = output_height;
  targets_upscale_ = upscale;
  output_format_ = output_format;
  return true;
}

void TemporalUpscaler::ReleaseTargets() {
  gpu::d3d12::objects::ReleaseAndNull(motion_vectors_);
  gpu::d3d12::objects::ReleaseAndNull(output_);
  gpu::d3d12::objects::ReleaseAndNull(scene_);
  gpu::d3d12::objects::ReleaseAndNull(composed_);
  gpu::d3d12::objects::ReleaseAndNull(hudless_);
  frame_generation_scene_frame_ = UINT64_MAX;
  targets_width_ = 0;
  targets_height_ = 0;
  targets_output_width_ = 0;
  targets_output_height_ = 0;
  targets_upscale_ = false;
  output_format_ = DXGI_FORMAT_UNKNOWN;
  upscaled_frame_ = UINT64_MAX;
}

bool TemporalUpscaler::GetUpscaleOutputSize(u32 width, u32 height, u32& output_width_out,
                                            u32& output_height_out) const {
  output_width_out = width;
  output_height_out = height;
  const D3D12Settings& settings = command_processor_.GetD3D12Settings();
  if (settings.dlss.Get() != "upscale" || !width || !height) {
    return false;
  }
  f64 factor = settings.dlss_output_scale.Get();
  if (factor <= 0.0) {
    u32 screen_width, screen_height;
    command_processor_.GetGuestOutputSizeOnSurface(screen_width, screen_height);
    if (!screen_width || !screen_height) {
      return false;
    }
    // The image keeps the render aspect ratio; the presenter fits it on screen.
    factor = std::min(f64(screen_width) / f64(width), f64(screen_height) / f64(height));
  }
  // DLSS upscales by up to 3 per axis (Ultra Performance).
  factor = std::min(factor, 3.0);
  if (factor < 1.05) {
    return false;
  }
  output_width_out = static_cast<u32>(std::lround(f64(width) * factor));
  output_height_out = static_cast<u32>(std::lround(f64(height) * factor));
  return true;
}

bool TemporalUpscaler::EnsureCounters() {
  if (counters_) {
    return true;
  }
  if (counters_failed_) {
    return false;
  }
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = 4 * sizeof(u32);
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  bool ok = SUCCEEDED(device->CreateCommittedResource(
      &gpu::d3d12::objects::kHeapPropertiesDefault, D3D12_HEAP_FLAG_NONE, &desc,
      D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&counters_)));
  desc.Flags = D3D12_RESOURCE_FLAG_NONE;
  ok = ok && SUCCEEDED(device->CreateCommittedResource(
                 &gpu::d3d12::objects::kHeapPropertiesUpload, D3D12_HEAP_FLAG_NONE, &desc,
                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&counters_zero_)));
  for (u32 i = 0; ok && i < kCounterSlots; ++i) {
    ok = SUCCEEDED(device->CreateCommittedResource(
        &gpu::d3d12::objects::kHeapPropertiesReadback, D3D12_HEAP_FLAG_NONE, &desc,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&counters_readback_[i])));
    counters_pending_[i] = false;
  }
  void* zero_mapping = nullptr;
  D3D12_RANGE no_read = {0, 0};
  if (ok && SUCCEEDED(counters_zero_->Map(0, &no_read, &zero_mapping))) {
    std::memset(zero_mapping, 0, 4 * sizeof(u32));
    counters_zero_->Unmap(0, nullptr);
  } else {
    ok = false;
  }
  if (!ok) {
    REXGPU_WARN("DLSS: the HUD test counters could not be created, red and blue stay as they are");
    ReleaseCounters();
    counters_failed_ = true;
    return false;
  }
  return true;
}

void TemporalUpscaler::ReadCounters() {
  const u64 completed = command_processor_.GetCompletedSubmission();
  for (u32 i = 0; i < kCounterSlots; ++i) {
    if (!counters_pending_[i] || counters_submission_[i] > completed) {
      continue;
    }
    counters_pending_[i] = false;
    D3D12_RANGE read_range = {0, 4 * sizeof(u32)};
    void* mapping = nullptr;
    if (FAILED(counters_readback_[i]->Map(0, &read_range, &mapping))) {
      continue;
    }
    u32 counts[4];
    std::memcpy(counts, mapping, sizeof(counts));
    D3D12_RANGE no_write = {0, 0};
    counters_readback_[i]->Unmap(0, &no_write);
    stats_matching_ += counts[0];
    stats_matching_swapped_ += counts[1];
    stats_hud_ += counts[2];
    stats_sampled_ += counts[3];
    // Gray pixels match in both orders; a clear majority of one order decides.
    if (counts[3] >= 256) {
      if (!swap_red_blue_ && counts[1] > counts[0] * 2 + counts[3] / 16) {
        swap_red_blue_ = true;
        REXGPU_INFO("DLSS: the front buffer has red and blue swapped from the render target");
      } else if (swap_red_blue_ && counts[0] > counts[1] * 2 + counts[3] / 16) {
        swap_red_blue_ = false;
        REXGPU_INFO("DLSS: the front buffer has red and blue in the render target order");
      }
    }
  }
}

void TemporalUpscaler::ReleaseCounters() {
  gpu::d3d12::objects::ReleaseAndNull(counters_);
  gpu::d3d12::objects::ReleaseAndNull(counters_zero_);
  for (u32 i = 0; i < kCounterSlots; ++i) {
    gpu::d3d12::objects::ReleaseAndNull(counters_readback_[i]);
    counters_pending_[i] = false;
  }
}

bool TemporalUpscaler::ConvertMotionVectors(ID3D12Resource* motion_source, ID3D12Resource* depth,
                                            u32 width, u32 height) {
  // Motion vectors: title encoding to pixels toward the previous frame.
  const D3D12Settings& settings = command_processor_.GetD3D12Settings();
  DeferredCommandList& command_list = command_processor_.GetDeferredCommandList();
  gpu::d3d12::objects::DescriptorCPUGPUHandlePair descriptors[3];
  if (!command_processor_.RequestOneUseSingleViewDescriptors(3, descriptors)) {
    return false;
  }
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc = {};
  srv_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  D3D12_RESOURCE_DESC motion_source_desc = motion_source->GetDesc();
  switch (motion_source_desc.Format) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
      srv_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      break;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
      srv_desc.Format = DXGI_FORMAT_R16G16B16A16_UNORM;
      break;
    default:
      srv_desc.Format = motion_source_desc.Format;
      break;
  }
  srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
  srv_desc.Texture2DArray.MostDetailedMip = 0;
  srv_desc.Texture2DArray.MipLevels = 1;
  srv_desc.Texture2DArray.FirstArraySlice = 0;
  srv_desc.Texture2DArray.ArraySize = 1;
  device->CreateShaderResourceView(motion_source, &srv_desc, descriptors[0].first);
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav_desc = {};
  uav_desc.Format = DXGI_FORMAT_R16G16_FLOAT;
  uav_desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  device->CreateUnorderedAccessView(motion_vectors_, nullptr, &uav_desc, descriptors[1].first);

  const f32 scale_x = f32(texture_cache_.GetDrawResolutionScaleX());
  const f32 scale_y = f32(texture_cache_.GetDrawResolutionScaleY());
  ConversionConstants constants = {};
  constants.scale[0] = f32(settings.dlss_motion_scale_x.Get()) * scale_x;
  constants.scale[1] = f32(settings.dlss_motion_scale_y.Get()) * scale_y;
  constants.bias = f32(settings.dlss_motion_bias.Get());
  constants.swap_xy = settings.dlss_motion_swap_xy.Get() ? 1 : 0;
  constants.width = width;
  constants.height = height;
  constants.reject_extremes = settings.dlss_motion_reject_extremes.Get() ? 1 : 0;
  constants.dead_zone = settings.dlss_motion_dead_zone.Get() ? 1 : 0;

  // Camera motion for the vectors the title had to cut: current clip space to the previous one,
  // inverse(current view-projection) * previous view-projection, row vectors.
  f32 current_matrix[16], previous_matrix[16];
  const f64 saturated = settings.dlss_motion_saturated.Get();
  bool reproject = depth && saturated > 0.0 &&
                   command_processor_.GetCameraViewProjection(current_matrix) &&
                   command_processor_.GetPreviousCameraViewProjection(previous_matrix);
  if (reproject) {
    f64 current_d[16], inverse[16];
    for (u32 i = 0; i < 16; ++i) {
      current_d[i] = current_matrix[i];
    }
    reproject = Invert4x4(current_d, inverse);
    if (reproject) {
      for (u32 r = 0; r < 4; ++r) {
        for (u32 c = 0; c < 4; ++c) {
          f64 sum = 0.0;
          for (u32 k = 0; k < 4; ++k) {
            sum += inverse[r * 4 + k] * f64(previous_matrix[k * 4 + c]);
          }
          constants.reproject[r * 4 + c] = f32(sum);
        }
      }
    }
  }
  D3D12_SHADER_RESOURCE_VIEW_DESC depth_srv = {};
  depth_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  depth_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
  depth_srv.Texture2DArray.MipLevels = 1;
  depth_srv.Texture2DArray.ArraySize = 1;
  if (reproject) {
    switch (depth->GetDesc().Format) {
      case DXGI_FORMAT_R32_TYPELESS:
      case DXGI_FORMAT_R32_FLOAT:
        depth_srv.Format = DXGI_FORMAT_R32_FLOAT;
        break;
      case DXGI_FORMAT_R24G8_TYPELESS:
      case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        depth_srv.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        break;
      case DXGI_FORMAT_R32G8X24_TYPELESS:
      case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        depth_srv.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        break;
      default:
        reproject = false;
        if (!warned_reproject_format_) {
          warned_reproject_format_ = true;
          REXGPU_WARN("DLSS / frame generation: depth format {} cannot be read for the camera "
                      "motion",
                      u32(depth->GetDesc().Format));
        }
        break;
    }
  }
  if (reproject) {
    device->CreateShaderResourceView(depth, &depth_srv, descriptors[2].first);
    constants.saturated = f32(saturated);
    // The depth texture holds 1 - clip space depth with dlss_depth_inverted.
    const bool inverted = settings.dlss_depth_inverted.Get();
    constants.depth_a = inverted ? 1.0f : 0.0f;
    constants.depth_b = inverted ? -1.0f : 1.0f;
  } else {
    depth_srv.Format = DXGI_FORMAT_R32_FLOAT;
    device->CreateShaderResourceView(nullptr, &depth_srv, descriptors[2].first);
  }

  command_processor_.PushTransitionBarrier(motion_vectors_, motion_vectors_state_,
                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  motion_vectors_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  command_list.D3DSetComputeRootSignature(conversion_root_signature_);
  command_list.D3DSetComputeRootDescriptorTable(0, descriptors[0].second);
  command_list.D3DSetComputeRootDescriptorTable(1, descriptors[1].second);
  command_list.D3DSetComputeRoot32BitConstants(2, sizeof(constants) / sizeof(u32), &constants, 0);
  command_list.D3DSetComputeRootDescriptorTable(3, descriptors[2].second);
  command_processor_.SetExternalPipeline(conversion_pipeline_);
  command_processor_.SubmitBarriers();
  command_list.D3DDispatch((width + 7) / 8, (height + 7) / 8, 1);
  command_processor_.PushTransitionBarrier(motion_vectors_, motion_vectors_state_,
                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  motion_vectors_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  command_processor_.SubmitBarriers();
  return true;
}

void TemporalUpscaler::Run(u32 depth_fetch, u32 motion_fetch) {
  if (!InitializeConversionPass()) {
    return;
  }
#if REX_GPU_HAS_DLSS
  const D3D12Settings& settings = command_processor_.GetD3D12Settings();
  constexpr D3D12_RESOURCE_STATES kTextureState =
      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

  u32 width, height, motion_width, motion_height;
  ID3D12Resource* depth = GetDepth(depth_fetch, width, height);
  ID3D12Resource* motion_source = texture_cache_.RequestActiveTexture(
      motion_fetch, kTextureState, motion_width, motion_height);
  if (!depth || !motion_source || !width || !height) {
    if (!warned_inputs_) {
      warned_inputs_ = true;
      REXGPU_WARN("DLSS: the draw has no texture at fetch constant {} (depth) or {} (motion)",
                  depth_fetch, motion_fetch);
    }
    return;
  }
  ID3D12Resource* color = render_target_cache_.RequestLastDrawColorRenderTarget(
      0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  if (!color) {
    if (!warned_inputs_) {
      warned_inputs_ = true;
      REXGPU_WARN("DLSS: the draw has no host color render target");
    }
    return;
  }
  D3D12_RESOURCE_DESC color_desc = color->GetDesc();
  DXGI_FORMAT output_format = GetTypedOutputFormat(color_desc.Format);
  if (output_format == DXGI_FORMAT_UNKNOWN || IsTypeless(color_desc.Format) ||
      color_desc.SampleDesc.Count != 1 || color_desc.Width < width ||
      color_desc.Height < height) {
    if (!warned_inputs_) {
      warned_inputs_ = true;
      REXGPU_WARN("DLSS: the render target ({}x{}, format {}, {} samples) cannot be used",
                  static_cast<u64>(color_desc.Width), color_desc.Height,
                  static_cast<u32>(color_desc.Format), color_desc.SampleDesc.Count);
    }
    render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
    return;
  }
  u32 output_width, output_height;
  const bool upscale = GetUpscaleOutputSize(width, height, output_width, output_height) &&
                       InitializeComposePass() && InitializeDownsamplePass();
  if (!upscale) {
    output_width = width;
    output_height = height;
  }
  const f64 ratio = f64(output_width) / f64(width);
  // DLSS asks for about 8 jitter phases per output pixel covered by a render pixel.
  jitter_phase_count_ =
      upscale ? std::clamp(static_cast<u32>(std::ceil(8.0 * ratio * ratio)), 16u, 72u) : 16u;
  NVSDK_NGX_PerfQuality_Value quality = NVSDK_NGX_PerfQuality_Value_DLAA;
  const char* quality_name = "DLAA";
  if (upscale) {
    if (ratio >= 2.6) {
      quality = NVSDK_NGX_PerfQuality_Value_UltraPerformance;
      quality_name = "Ultra Performance";
    } else if (ratio >= 1.85) {
      quality = NVSDK_NGX_PerfQuality_Value_MaxPerf;
      quality_name = "Performance";
    } else if (ratio >= 1.6) {
      quality = NVSDK_NGX_PerfQuality_Value_Balanced;
      quality_name = "Balanced";
    } else {
      quality = NVSDK_NGX_PerfQuality_Value_MaxQuality;
      quality_name = "Quality";
    }
  }
  u32 flags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
  if (settings.dlss_depth_inverted.Get()) {
    flags |= NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
  }
  bool recreate = !dlss_feature_ || feature_width_ != width || feature_height_ != height ||
                  feature_output_width_ != output_width ||
                  feature_output_height_ != output_height || feature_flags_ != flags;
  bool targets_change = targets_width_ != width || targets_height_ != height ||
                        targets_output_width_ != output_width ||
                        targets_output_height_ != output_height ||
                        output_format_ != output_format || targets_upscale_ != upscale;
  if ((recreate && dlss_feature_) || (targets_change && motion_vectors_)) {
    // The GPU may still use the old feature or textures from the previous frame.
    command_processor_.AwaitPreviousSubmissions();
  }
  if (!EnsureTargets(width, height, output_width, output_height, output_format, upscale)) {
    render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
    return;
  }

  // dlss = upscale: DLSS reads a copy of the scene, which the HUD test needs too, and the render
  // target goes straight back to the title.
  ID3D12Resource* input = color;
  if (upscale) {
    render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_COPY_SOURCE);
    command_processor_.PushTransitionBarrier(scene_, scene_state_, D3D12_RESOURCE_STATE_COPY_DEST);
    scene_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    command_processor_.SubmitBarriers();
    D3D12_TEXTURE_COPY_LOCATION scene_dest = {};
    scene_dest.pResource = scene_;
    scene_dest.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION scene_source = {};
    scene_source.pResource = color;
    scene_source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_BOX scene_box = {0, 0, 0, width, height, 1};
    command_processor_.GetDeferredCommandList().D3DCopyTextureRegion(&scene_dest, 0, 0, 0,
                                                                    &scene_source, &scene_box);
    render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
    command_processor_.PushTransitionBarrier(scene_, scene_state_,
                                             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    scene_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    input = scene_;
  }

  DeferredCommandList& command_list = command_processor_.GetDeferredCommandList();
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  if (!ConvertMotionVectors(motion_source, depth, width, height)) {
    render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
    return;
  }
  command_processor_.PushTransitionBarrier(output_, output_state_,
                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  output_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  command_processor_.SubmitBarriers();
  DumpForTrace(input, input == scene_ ? &scene_state_ : nullptr, depth);

  // DLSS itself, on the real command list.
  // A title may present each of its frames several times (30 frames per second over 60 swaps), so
  // only a long gap, such as a loading screen, means that the history is stale.
  bool reset = recreate || !evaluated_ ||
               frame_index_ - last_evaluated_frame_ > kMaxSwapsBetweenEvaluations;
  last_evaluated_frame_ = frame_index_;
  evaluated_ = true;
  f32 jitter_x, jitter_y;
  command_processor_.GetTemporalJitter(jitter_x, jitter_y);
  if (!command_processor_.GetJitteredDrawsThisFrame()) {
    // The scene was drawn without the jitter (no MSAA, for instance): telling DLSS otherwise makes
    // it shift the image back and forth.
    jitter_x = 0.0f;
    jitter_y = 0.0f;
  }
  if (settings.dlss_jitter_negate.Get()) {
    jitter_x = -jitter_x;
    jitter_y = -jitter_y;
  }
  jitter_x *= f32(settings.dlss_jitter_scale_x.Get());
  jitter_y *= f32(settings.dlss_jitter_scale_y.Get());
  // Frame generation reads the same depth and motion vectors, at the render resolution.
  PrepareFrameGeneration(depth, width, height, jitter_x, jitter_y, reset);
  ++stats_evaluations_;
  stats_resets_ += reset ? 1 : 0;
  if (stats_evaluations_ == 1) {
    stats_first_frame_ = frame_index_;
  }
  if (stats_evaluations_ >= 300) {
    REXGPU_INFO("DLSS: {} evaluations over {} guest swaps, {} with the history reset, jitter "
                "now {:.3f} {:.3f}",
                stats_evaluations_, frame_index_ - stats_first_frame_ + 1, stats_resets_,
                jitter_x, jitter_y);
    stats_evaluations_ = 0;
    stats_resets_ = 0;
  }
  ID3D12Resource* motion_vectors = motion_vectors_;
  ID3D12Resource* output = output_;
  command_list.ExecuteCallback([this, recreate, reset, flags, width, height, output_width,
                                output_height, quality, quality_name, jitter_x, jitter_y, input,
                                depth, motion_vectors,
                                output](ID3D12GraphicsCommandList* d3d_command_list) {
    if (recreate) {
      if (dlss_feature_) {
        NVSDK_NGX_D3D12_ReleaseFeature(dlss_feature_);
        dlss_feature_ = nullptr;
      }
      NVSDK_NGX_DLSS_Create_Params create_params = {};
      create_params.Feature.InWidth = width;
      create_params.Feature.InHeight = height;
      create_params.Feature.InTargetWidth = output_width;
      create_params.Feature.InTargetHeight = output_height;
      create_params.Feature.InPerfQualityValue = quality;
      create_params.InFeatureCreateFlags = static_cast<int>(flags);
      NVSDK_NGX_Result result = NGX_D3D12_CREATE_DLSS_EXT(d3d_command_list, 1, 1, &dlss_feature_,
                                                          ngx_parameters_, &create_params);
      if (NgxFailed(result)) {
        dlss_feature_ = nullptr;
        if (!dlss_feature_failed_) {
          dlss_feature_failed_ = true;
          REXGPU_ERROR("DLSS: creating the {}x{} to {}x{} feature failed (0x{:08X})", width,
                       height, output_width, output_height, static_cast<u32>(result));
        }
        return;
      }
      feature_width_ = width;
      feature_height_ = height;
      feature_output_width_ = output_width;
      feature_output_height_ = output_height;
      feature_flags_ = flags;
      if (output_width == width && output_height == height) {
        REXGPU_INFO("DLSS: DLAA at {}x{}", width, height);
      } else {
        REXGPU_INFO("DLSS: upscaling {}x{} to {}x{} ({} mode)", width, height, output_width,
                    output_height, quality_name);
      }
    }
    if (!dlss_feature_) {
      return;
    }
    NVSDK_NGX_D3D12_DLSS_Eval_Params eval_params = {};
    eval_params.Feature.pInColor = input;
    eval_params.Feature.pInOutput = output;
    eval_params.pInDepth = depth;
    eval_params.pInMotionVectors = motion_vectors;
    eval_params.InJitterOffsetX = jitter_x;
    eval_params.InJitterOffsetY = jitter_y;
    eval_params.InRenderSubrectDimensions.Width = width;
    eval_params.InRenderSubrectDimensions.Height = height;
    eval_params.InReset = reset ? 1 : 0;
    eval_params.InMVScaleX = 1.0f;
    eval_params.InMVScaleY = 1.0f;
    NVSDK_NGX_Result result =
        NGX_D3D12_EVALUATE_DLSS_EXT(d3d_command_list, dlss_feature_, ngx_parameters_, &eval_params);
    if (NgxFailed(result) && !dlss_feature_failed_) {
      dlss_feature_failed_ = true;
      REXGPU_ERROR("DLSS: evaluation failed (0x{:08X})", static_cast<u32>(result));
    }
  });
  // NGX leaves its own root signature, pipeline and descriptor heaps bound.
  command_processor_.InvalidateCommandListStateAfterCallback();

  if (upscale) {
    // The DLSS image, brought back to the render resolution, into scene_ and the render target:
    // the title then draws its HUD on a steady image, and scene_ holds what the render target has
    // before the HUD, for the test at the swap. The full size image is composed at the swap.
    command_processor_.PushTransitionBarrier(output_, output_state_,
                                             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    output_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    command_processor_.PushTransitionBarrier(scene_, scene_state_,
                                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    scene_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    gpu::d3d12::objects::DescriptorCPUGPUHandlePair downsample_descriptors[2];
    if (command_processor_.RequestOneUseSingleViewDescriptors(2, downsample_descriptors)) {
      D3D12_SHADER_RESOURCE_VIEW_DESC downsample_srv = {};
      downsample_srv.Format = output_format;
      downsample_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
      downsample_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      downsample_srv.Texture2D.MipLevels = 1;
      device->CreateShaderResourceView(output_, &downsample_srv, downsample_descriptors[0].first);
      D3D12_UNORDERED_ACCESS_VIEW_DESC downsample_uav = {};
      downsample_uav.Format = output_format;
      downsample_uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
      device->CreateUnorderedAccessView(scene_, nullptr, &downsample_uav,
                                        downsample_descriptors[1].first);
      const u32 render_size[2] = {width, height};
      command_list.D3DSetComputeRootSignature(downsample_root_signature_);
      command_list.D3DSetComputeRootDescriptorTable(0, downsample_descriptors[0].second);
      command_list.D3DSetComputeRootDescriptorTable(1, downsample_descriptors[1].second);
      command_list.D3DSetComputeRoot32BitConstants(2, 2, render_size, 0);
      command_processor_.SetExternalPipeline(downsample_pipeline_);
      command_processor_.SubmitBarriers();
      command_list.D3DDispatch((width + 7) / 8, (height + 7) / 8, 1);
      command_processor_.PushTransitionBarrier(scene_, scene_state_,
                                               D3D12_RESOURCE_STATE_COPY_SOURCE);
      scene_state_ = D3D12_RESOURCE_STATE_COPY_SOURCE;
      render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_COPY_DEST);
      command_processor_.SubmitBarriers();
      D3D12_TEXTURE_COPY_LOCATION steady_dest = {};
      steady_dest.pResource = color;
      steady_dest.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      D3D12_TEXTURE_COPY_LOCATION steady_source = {};
      steady_source.pResource = scene_;
      steady_source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      D3D12_BOX steady_box = {0, 0, 0, width, height, 1};
      command_list.D3DCopyTextureRegion(&steady_dest, 0, 0, 0, &steady_source, &steady_box);
      render_target_cache_.RequestLastDrawColorRenderTarget(0,
                                                            D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    command_processor_.PushTransitionBarrier(scene_, scene_state_,
                                             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    scene_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    command_processor_.SubmitBarriers();
    upscaled_frame_ = frame_index_;
    upscaled_width_ = width;
    upscaled_height_ = height;
    return;
  }
  upscaled_frame_ = UINT64_MAX;

  // The result back into the render target, where the title draws its HUD next.
  command_processor_.PushTransitionBarrier(output_, output_state_,
                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
  output_state_ = D3D12_RESOURCE_STATE_COPY_SOURCE;
  render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_COPY_DEST);
  command_processor_.SubmitBarriers();
  D3D12_TEXTURE_COPY_LOCATION copy_dest = {};
  copy_dest.pResource = color;
  copy_dest.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  copy_dest.SubresourceIndex = 0;
  D3D12_TEXTURE_COPY_LOCATION copy_source = {};
  copy_source.pResource = output_;
  copy_source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  copy_source.SubresourceIndex = 0;
  D3D12_BOX copy_box = {0, 0, 0, width, height, 1};
  command_list.D3DCopyTextureRegion(&copy_dest, 0, 0, 0, &copy_source, &copy_box);
  render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
#else
  (void)depth_fetch;
  (void)motion_fetch;
#endif
}

bool TemporalUpscaler::ComposeForSwap(ID3D12Resource* front_buffer,
                                      const D3D12_SHADER_RESOURCE_VIEW_DESC& front_buffer_srv,
                                      u32 front_buffer_width, u32 front_buffer_height,
                                      SwapImages& images_out) {
  images_out = SwapImages();
  // OnSwap has already counted this swap: the frame just finished is frame_index_ - 1. A title
  // may present the same frame several times, which composes the same image again.
  if (!front_buffer || !composed_ || !scene_ || !output_ || !compose_ready_) {
    return false;
  }
  const bool frame_generation =
      command_processor_.GetD3D12Provider().GetFrameGeneration().WantsPrepare();
  // dlss = upscale: the DLSS image with the HUD. Frame generation without DLSS: only the scene,
  // as the image without the HUD, and the front buffer is presented as usual.
  const bool upscale = upscaled_frame_ != UINT64_MAX &&
                       frame_index_ - upscaled_frame_ <= kMaxSwapsBetweenEvaluations &&
                       command_processor_.GetD3D12Settings().dlss.Get() == "upscale";
  const bool scene_only =
      !upscale && frame_generation && frame_generation_scene_frame_ != UINT64_MAX &&
      frame_index_ - frame_generation_scene_frame_ <= kMaxSwapsBetweenEvaluations;
  if (!upscale && !scene_only) {
    return false;
  }
  const bool write_hudless = frame_generation && hudless_;
  if (front_buffer_width != upscaled_width_ || front_buffer_height != upscaled_height_) {
    static bool size_warned = false;
    if (!size_warned) {
      size_warned = true;
      REXGPU_WARN("DLSS / frame generation: the front buffer ({}x{}) is not the size of the scene "
                  "({}x{}), it is presented as is",
                  front_buffer_width, front_buffer_height, upscaled_width_, upscaled_height_);
    }
    return false;
  }
  if (!EnsureCounters()) {
    return false;
  }
  ReadCounters();

  gpu::d3d12::objects::DescriptorCPUGPUHandlePair descriptors[5];
  if (!command_processor_.RequestOneUseSingleViewDescriptors(5, descriptors)) {
    return false;
  }
  ID3D12Device* device = command_processor_.GetD3D12Provider().GetDevice();
  device->CreateShaderResourceView(front_buffer, &front_buffer_srv, descriptors[0].first);
  D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc = {};
  srv_desc.Format = output_format_;
  srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  srv_desc.Texture2D.MipLevels = 1;
  device->CreateShaderResourceView(scene_, &srv_desc, descriptors[1].first);
  ID3D12Resource* upscaled = upscale ? output_ : scene_;
  device->CreateShaderResourceView(upscaled, &srv_desc, descriptors[2].first);
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav_desc = {};
  uav_desc.Format = kComposedFormat;
  uav_desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  device->CreateUnorderedAccessView(composed_, nullptr, &uav_desc, descriptors[3].first);
  // Without frame generation the shader writes nothing there: a null view.
  device->CreateUnorderedAccessView(write_hudless ? hudless_ : nullptr, nullptr, &uav_desc,
                                    descriptors[4].first);

  DeferredCommandList& command_list = command_processor_.GetDeferredCommandList();
  // A buffer returns to the common state at the end of each submission, and each swap ends one.
  counters_state_ = D3D12_RESOURCE_STATE_COMMON;
  const u32 slot = counters_next_slot_;
  const bool count = !counters_pending_[slot];
  if (count) {
    command_processor_.PushTransitionBarrier(counters_, counters_state_,
                                             D3D12_RESOURCE_STATE_COPY_DEST);
    counters_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    command_processor_.SubmitBarriers();
    command_list.D3DCopyBufferRegion(counters_, 0, counters_zero_, 0, 4 * sizeof(u32));
  }
  command_processor_.PushTransitionBarrier(counters_, counters_state_,
                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  counters_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  command_processor_.PushTransitionBarrier(scene_, scene_state_,
                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  scene_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  command_processor_.PushTransitionBarrier(output_, output_state_,
                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  output_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  command_processor_.PushTransitionBarrier(composed_, composed_state_,
                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  composed_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  if (write_hudless) {
    command_processor_.PushTransitionBarrier(hudless_, hudless_state_,
                                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    hudless_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  }

  ComposeConstants constants = {};
  constants.output_size[0] = targets_output_width_;
  constants.output_size[1] = targets_output_height_;
  constants.render_size[0] = upscaled_width_;
  constants.render_size[1] = upscaled_height_;
  constants.threshold = f32(command_processor_.GetD3D12Settings().dlss_hud_threshold.Get());
  constants.swap_red_blue = swap_red_blue_ ? 1 : 0;
  constants.count = count ? 1 : 0;
  constants.write_hudless = write_hudless ? 1 : 0;
  command_list.D3DSetComputeRootSignature(compose_root_signature_);
  for (u32 i = 0; i < 4; ++i) {
    command_list.D3DSetComputeRootDescriptorTable(i, descriptors[i].second);
  }
  command_list.D3DSetComputeRootUnorderedAccessView(4, counters_->GetGPUVirtualAddress());
  command_list.D3DSetComputeRoot32BitConstants(5, sizeof(constants) / sizeof(u32), &constants, 0);
  command_list.D3DSetComputeRootDescriptorTable(6, descriptors[4].second);
  command_processor_.SetExternalPipeline(compose_pipeline_);
  command_processor_.SubmitBarriers();
  command_list.D3DDispatch((targets_output_width_ + 7) / 8, (targets_output_height_ + 7) / 8, 1);

  command_processor_.PushTransitionBarrier(composed_, composed_state_,
                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                                               D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  composed_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
  if (write_hudless) {
    command_processor_.PushTransitionBarrier(hudless_, hudless_state_,
                                             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    hudless_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  }
  if (count) {
    command_processor_.PushTransitionBarrier(counters_, counters_state_,
                                             D3D12_RESOURCE_STATE_COPY_SOURCE);
    counters_state_ = D3D12_RESOURCE_STATE_COPY_SOURCE;
    command_processor_.SubmitBarriers();
    command_list.D3DCopyBufferRegion(counters_readback_[slot], 0, counters_, 0, 4 * sizeof(u32));
    counters_pending_[slot] = true;
    counters_submission_[slot] = command_processor_.GetCurrentSubmission();
    counters_next_slot_ = (slot + 1) % kCounterSlots;
  }
  command_processor_.SubmitBarriers();

  if (++stats_compositions_ >= 600) {
    stats_compositions_ = 0;
    if (stats_sampled_) {
      REXGPU_INFO("DLSS: {:.1f}% of the image kept from the title (HUD or effects), red and blue "
                  "{}, scene matching {:.1f}% as is and {:.1f}% swapped",
                  100.0 * f64(stats_hud_) / f64(stats_sampled_),
                  swap_red_blue_ ? "swapped" : "as is",
                  100.0 * f64(stats_matching_) / f64(stats_sampled_),
                  100.0 * f64(stats_matching_swapped_) / f64(stats_sampled_));
    }
    stats_matching_ = 0;
    stats_matching_swapped_ = 0;
    stats_hud_ = 0;
    stats_sampled_ = 0;
  }

  D3D12_SHADER_RESOURCE_VIEW_DESC composed_srv = {};
  composed_srv.Format = kComposedFormat;
  composed_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  composed_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  composed_srv.Texture2D.MipLevels = 1;
  if (upscale) {
    images_out.composed = composed_;
    images_out.composed_srv = composed_srv;
    images_out.composed_width = targets_output_width_;
    images_out.composed_height = targets_output_height_;
  }
  if (write_hudless) {
    images_out.hudless = hudless_;
    images_out.hudless_srv = composed_srv;
  }
  return images_out.composed || images_out.hudless;
}

void TemporalUpscaler::Shutdown() {
#if REX_GPU_HAS_DLSS
  if (dlss_feature_) {
    NVSDK_NGX_D3D12_ReleaseFeature(dlss_feature_);
    dlss_feature_ = nullptr;
  }
  if (ngx_parameters_) {
    NVSDK_NGX_D3D12_DestroyParameters(ngx_parameters_);
    ngx_parameters_ = nullptr;
  }
  if (ngx_ready_) {
    NVSDK_NGX_D3D12_Shutdown1(command_processor_.GetD3D12Provider().GetDevice());
    ngx_ready_ = false;
  }
#endif
  ngx_tried_ = false;
  ReleaseTargets();
  gpu::d3d12::objects::ReleaseAndNull(depth_copy_);
  depth_copy_frame_ = UINT64_MAX;
  ReleaseCounters();
  counters_failed_ = false;
  for (ID3D12Resource*& buffer : dump_buffers_) {
    gpu::d3d12::objects::ReleaseAndNull(buffer);
  }
  dump_pending_ = false;
  gpu::d3d12::objects::ReleaseAndNull(compose_pipeline_);
  gpu::d3d12::objects::ReleaseAndNull(downsample_pipeline_);
  gpu::d3d12::objects::ReleaseAndNull(downsample_root_signature_);
  downsample_tried_ = false;
  downsample_ready_ = false;
  gpu::d3d12::objects::ReleaseAndNull(compose_root_signature_);
  compose_tried_ = false;
  compose_ready_ = false;
  gpu::d3d12::objects::ReleaseAndNull(conversion_pipeline_);
  gpu::d3d12::objects::ReleaseAndNull(conversion_root_signature_);
  conversion_tried_ = false;
  conversion_ready_ = false;
}

}  // namespace rex::gpu::d3d12
