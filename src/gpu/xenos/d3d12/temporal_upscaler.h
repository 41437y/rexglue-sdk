/**
 * @file        gpu/xenos/d3d12/temporal_upscaler.h
 * @brief       NVIDIA DLSS on the image that a chosen guest draw writes
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/types.h>
#include "gpu/xenos/host/d3d12/d3d12_api.h"

struct NVSDK_NGX_Handle;
struct NVSDK_NGX_Parameter;

namespace rex::gpu::d3d12 {

class D3D12CommandProcessor;
class D3D12RenderTargetCache;
class D3D12Shader;
class D3D12TextureCache;

/**
 * Runs NVIDIA DLSS right after the guest draw whose pixel shader the gpu.d3d12.dlss_* settings
 * name, on the image that draw wrote to its first color render target, and writes the result back
 * there, so what the title draws next (its HUD) lands on top.
 *
 * The inputs come from that draw: the textures bound to two of its fetch constants give the depth
 * and the motion vectors, which a small compute pass converts to pixels in R16G16_FLOAT. The jitter
 * is the one the command processor applies to the scene draws (gpu.d3d12.temporal_jitter).
 *
 * Without DLSS in the build (REX_GPU_HAS_DLSS), on a GPU other than an NVIDIA RTX one or with a
 * driver too old, nothing runs and the image is left as it was.
 */
class TemporalUpscaler {
 public:
  TemporalUpscaler(D3D12CommandProcessor& command_processor,
                   D3D12RenderTargetCache& render_target_cache, D3D12TextureCache& texture_cache);
  ~TemporalUpscaler();

  TemporalUpscaler(const TemporalUpscaler&) = delete;
  TemporalUpscaler& operator=(const TemporalUpscaler&) = delete;

  /** True when this build has DLSS support compiled in. */
  static bool IsBuiltIn();

  /**
   * Initializes NGX and writes gpu.d3d12.dlss_status, so that a menu can offer DLSS only where it
   * runs. Called once when the command processor starts.
   */
  void PublishAvailability();

  /** Called after each guest draw that went to the host, with its pixel shader (may be null). */
  void OnDraw(const D3D12Shader* pixel_shader);
  /** Called at each guest frame swap. */
  void OnSwap();
  /** Releases everything, with the GPU idle. */
  void Shutdown();

 private:
  bool InitializeNgx();
  bool InitializeConversionPass();
  bool EnsureTargets(u32 width, u32 height, DXGI_FORMAT output_format);
  void ReleaseTargets();
  void Run(u32 depth_fetch, u32 motion_fetch);

  D3D12CommandProcessor& command_processor_;
  D3D12RenderTargetCache& render_target_cache_;
  D3D12TextureCache& texture_cache_;

  // Parsed gpu.d3d12.dlss_after_pixel_shader.
  u64 trigger_generation_ = UINT64_MAX;
  u64 trigger_hash_ = 0;
  bool trigger_valid_ = false;

  bool evaluated_this_frame_ = false;
  u64 frame_index_ = 0;
  u64 last_evaluated_frame_ = 0;
  u32 stats_evaluations_ = 0;
  u32 stats_resets_ = 0;
  u64 stats_first_frame_ = 0;

  bool ngx_tried_ = false;
  bool ngx_ready_ = false;
  /** Value for gpu.d3d12.dlss_status after InitializeNgx. */
  const char* ngx_status_ = "unavailable";
  bool conversion_tried_ = false;
  bool conversion_ready_ = false;
  bool warned_inputs_ = false;
  NVSDK_NGX_Parameter* ngx_parameters_ = nullptr;
  NVSDK_NGX_Handle* dlss_feature_ = nullptr;
  bool dlss_feature_failed_ = false;
  u32 feature_width_ = 0;
  u32 feature_height_ = 0;
  u32 feature_flags_ = 0;

  ID3D12RootSignature* conversion_root_signature_ = nullptr;
  ID3D12PipelineState* conversion_pipeline_ = nullptr;

  ID3D12Resource* motion_vectors_ = nullptr;
  D3D12_RESOURCE_STATES motion_vectors_state_ = D3D12_RESOURCE_STATE_COMMON;
  ID3D12Resource* output_ = nullptr;
  D3D12_RESOURCE_STATES output_state_ = D3D12_RESOURCE_STATE_COMMON;
  DXGI_FORMAT output_format_ = DXGI_FORMAT_UNKNOWN;
  u32 targets_width_ = 0;
  u32 targets_height_ = 0;
};

}  // namespace rex::gpu::d3d12
