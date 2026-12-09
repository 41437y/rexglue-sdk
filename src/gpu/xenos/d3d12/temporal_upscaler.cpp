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

#include <cctype>
#include <cmath>
#include <cstdlib>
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
RWTexture2D<float2> dest : register(u0);
cbuffer constants : register(b0) {
  float2 scale;
  float bias;
  uint swap_xy;
  uint width;
  uint height;
  uint padding0;
  uint padding1;
};
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) {
    return;
  }
  float4 texel = source.Load(int3(id.xy, 0));
  float2 motion = swap_xy ? texel.yx : texel.xy;
  dest[id.xy] = (motion - bias) * scale;
}
)";

[[maybe_unused]] constexpr u64 kMaxSwapsBetweenEvaluations = 4;

struct [[maybe_unused]] ConversionConstants {
  f32 scale[2];
  f32 bias;
  u32 swap_xy;
  u32 width;
  u32 height;
  u32 padding[2];
};
static_assert(sizeof(ConversionConstants) == 8 * sizeof(u32));

using D3DCompileFunction = HRESULT(WINAPI*)(LPCVOID data, SIZE_T size, LPCSTR source_name,
                                            const D3D_SHADER_MACRO* defines, ID3DInclude* include,
                                            LPCSTR entry_point, LPCSTR target, UINT flags1,
                                            UINT flags2, ID3DBlob** code, ID3DBlob** errors);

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
}

void TemporalUpscaler::OnDraw(const D3D12Shader* pixel_shader) {
  if (!pixel_shader || evaluated_this_frame_) {
    return;
  }
  const D3D12Settings& settings = command_processor_.GetD3D12Settings();
  if (settings.dlss.Get() == "off") {
    return;
  }
  const auto& trigger = settings.dlss_after_pixel_shader;
  if (trigger.GetGeneration() != trigger_generation_) {
    trigger_generation_ = trigger.GetGeneration();
    trigger_valid_ = ParseHash(trigger.Get(), trigger_hash_);
    if (!trigger_valid_ && !trigger.Get().empty()) {
      REXGPU_WARN("DLSS: gpu.d3d12.dlss_after_pixel_shader '{}' is not a shader hash",
                  trigger.Get());
    }
  }
  if (!trigger_valid_ || pixel_shader->GetUcodeDataHash() != trigger_hash_) {
    return;
  }
  evaluated_this_frame_ = true;
  i32 depth_fetch = settings.dlss_depth_fetch.Get();
  i32 motion_fetch = settings.dlss_motion_fetch.Get();
  if (depth_fetch < 0 || motion_fetch < 0) {
    if (!warned_inputs_) {
      warned_inputs_ = true;
      REXGPU_WARN("DLSS: gpu.d3d12.dlss_depth_fetch and dlss_motion_fetch must be set");
    }
    return;
  }
  Run(static_cast<u32>(depth_fetch), static_cast<u32>(motion_fetch));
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

  D3D12_DESCRIPTOR_RANGE ranges[2] = {};
  ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  ranges[0].NumDescriptors = 1;
  ranges[0].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  ranges[1].NumDescriptors = 1;
  ranges[1].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  D3D12_ROOT_PARAMETER parameters[3] = {};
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
  D3D12_ROOT_SIGNATURE_DESC root_signature_desc = {};
  root_signature_desc.NumParameters = 3;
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

bool TemporalUpscaler::EnsureTargets(u32 width, u32 height, DXGI_FORMAT output_format) {
  if (motion_vectors_ && output_ && targets_width_ == width && targets_height_ == height &&
      output_format_ == output_format) {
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
  desc.Format = DXGI_FORMAT_R16G16_FLOAT;
  motion_vectors_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesDefault,
                                             D3D12_HEAP_FLAG_NONE, &desc, motion_vectors_state_,
                                             nullptr, IID_PPV_ARGS(&motion_vectors_)))) {
    REXGPU_ERROR("DLSS: creating the {}x{} motion vector texture failed", width, height);
    ReleaseTargets();
    return false;
  }
  motion_vectors_->SetName(L"DLSS Motion Vectors");
  desc.Format = output_format;
  output_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesDefault,
                                             D3D12_HEAP_FLAG_NONE, &desc, output_state_, nullptr,
                                             IID_PPV_ARGS(&output_)))) {
    REXGPU_ERROR("DLSS: creating the {}x{} output texture failed", width, height);
    ReleaseTargets();
    return false;
  }
  output_->SetName(L"DLSS Output");
  targets_width_ = width;
  targets_height_ = height;
  output_format_ = output_format;
  return true;
}

void TemporalUpscaler::ReleaseTargets() {
  gpu::d3d12::objects::ReleaseAndNull(motion_vectors_);
  gpu::d3d12::objects::ReleaseAndNull(output_);
  targets_width_ = 0;
  targets_height_ = 0;
  output_format_ = DXGI_FORMAT_UNKNOWN;
}

void TemporalUpscaler::Run(u32 depth_fetch, u32 motion_fetch) {
  if (!InitializeNgx() || !InitializeConversionPass()) {
    return;
  }
#if REX_GPU_HAS_DLSS
  const D3D12Settings& settings = command_processor_.GetD3D12Settings();
  constexpr D3D12_RESOURCE_STATES kTextureState =
      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

  u32 width, height, motion_width, motion_height;
  ID3D12Resource* depth =
      texture_cache_.RequestActiveTexture(depth_fetch, kTextureState, width, height);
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
  u32 flags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
  if (settings.dlss_depth_inverted.Get()) {
    flags |= NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
  }
  bool recreate = !dlss_feature_ || feature_width_ != width || feature_height_ != height ||
                  feature_flags_ != flags;
  bool targets_change = targets_width_ != width || targets_height_ != height ||
                        output_format_ != output_format;
  if ((recreate && dlss_feature_) || (targets_change && motion_vectors_)) {
    // The GPU may still use the old feature or textures from the previous frame.
    command_processor_.AwaitPreviousSubmissions();
  }
  if (!EnsureTargets(width, height, output_format)) {
    render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
    return;
  }

  // Motion vectors: title encoding to pixels toward the previous frame.
  DeferredCommandList& command_list = command_processor_.GetDeferredCommandList();
  gpu::d3d12::objects::DescriptorCPUGPUHandlePair descriptors[2];
  if (!command_processor_.RequestOneUseSingleViewDescriptors(2, descriptors)) {
    render_target_cache_.RequestLastDrawColorRenderTarget(0, D3D12_RESOURCE_STATE_RENDER_TARGET);
    return;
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

  command_processor_.PushTransitionBarrier(motion_vectors_, motion_vectors_state_,
                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  motion_vectors_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  command_processor_.PushTransitionBarrier(output_, output_state_,
                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  output_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  command_list.D3DSetComputeRootSignature(conversion_root_signature_);
  command_list.D3DSetComputeRootDescriptorTable(0, descriptors[0].second);
  command_list.D3DSetComputeRootDescriptorTable(1, descriptors[1].second);
  command_list.D3DSetComputeRoot32BitConstants(2, sizeof(constants) / sizeof(u32), &constants, 0);
  command_processor_.SetExternalPipeline(conversion_pipeline_);
  command_processor_.SubmitBarriers();
  command_list.D3DDispatch((width + 7) / 8, (height + 7) / 8, 1);
  command_processor_.PushTransitionBarrier(motion_vectors_, motion_vectors_state_,
                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  motion_vectors_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  command_processor_.SubmitBarriers();

  // DLSS itself, on the real command list.
  // A title may present each of its frames several times (30 frames per second over 60 swaps), so
  // only a long gap, such as a loading screen, means that the history is stale.
  bool reset = recreate || frame_index_ - last_evaluated_frame_ > kMaxSwapsBetweenEvaluations;
  last_evaluated_frame_ = frame_index_;
  f32 jitter_x, jitter_y;
  command_processor_.GetTemporalJitter(jitter_x, jitter_y);
  if (settings.dlss_jitter_negate.Get()) {
    jitter_x = -jitter_x;
    jitter_y = -jitter_y;
  }
  jitter_x *= f32(settings.dlss_jitter_scale_x.Get());
  jitter_y *= f32(settings.dlss_jitter_scale_y.Get());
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
  command_list.ExecuteCallback([this, recreate, reset, flags, width, height, jitter_x, jitter_y,
                                color, depth, motion_vectors,
                                output](ID3D12GraphicsCommandList* d3d_command_list) {
    if (recreate) {
      if (dlss_feature_) {
        NVSDK_NGX_D3D12_ReleaseFeature(dlss_feature_);
        dlss_feature_ = nullptr;
      }
      NVSDK_NGX_DLSS_Create_Params create_params = {};
      create_params.Feature.InWidth = width;
      create_params.Feature.InHeight = height;
      create_params.Feature.InTargetWidth = width;
      create_params.Feature.InTargetHeight = height;
      create_params.Feature.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_DLAA;
      create_params.InFeatureCreateFlags = static_cast<int>(flags);
      NVSDK_NGX_Result result = NGX_D3D12_CREATE_DLSS_EXT(d3d_command_list, 1, 1, &dlss_feature_,
                                                          ngx_parameters_, &create_params);
      if (NgxFailed(result)) {
        dlss_feature_ = nullptr;
        if (!dlss_feature_failed_) {
          dlss_feature_failed_ = true;
          REXGPU_ERROR("DLSS: creating the {}x{} feature failed (0x{:08X})", width, height,
                       static_cast<u32>(result));
        }
        return;
      }
      feature_width_ = width;
      feature_height_ = height;
      feature_flags_ = flags;
      REXGPU_INFO("DLSS: DLAA at {}x{}", width, height);
    }
    if (!dlss_feature_) {
      return;
    }
    NVSDK_NGX_D3D12_DLSS_Eval_Params eval_params = {};
    eval_params.Feature.pInColor = color;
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
  gpu::d3d12::objects::ReleaseAndNull(conversion_pipeline_);
  gpu::d3d12::objects::ReleaseAndNull(conversion_root_signature_);
  conversion_tried_ = false;
  conversion_ready_ = false;
}

}  // namespace rex::gpu::d3d12
