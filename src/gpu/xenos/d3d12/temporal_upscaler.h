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

#include <vector>

#include <string>

#include <rex/types.h>
#include "gpu/xenos/host/d3d12/d3d12_api.h"
#include "gpu/xenos/host/d3d12/ffx_frame_generation.h"

struct NVSDK_NGX_Handle;
struct NVSDK_NGX_Parameter;

namespace rex::gpu::d3d12 {

class D3D12CommandProcessor;
class D3D12RenderTargetCache;
class D3D12Shader;
class D3D12TextureCache;

/**
 * Runs NVIDIA DLSS right after the guest draw whose pixel shader the gpu.d3d12.dlss_* settings
 * name, on the image that draw wrote to its first color render target.
 *
 * With dlss = dlaa, the result goes back into that render target, so what the title draws next
 * (its HUD) lands on top. With dlss = upscale, the render target is left as it is and DLSS writes a
 * larger image, at the size of the game image on screen. At the frame swap, ComposeForSwap puts
 * that image together with the HUD: where the front buffer still equals the scene that DLSS
 * received, the pixel comes from DLSS, elsewhere (HUD, or a later full screen effect) from the
 * front buffer, stretched. The HUD keeps the render resolution.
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
  /** Called at each guest frame swap, before ComposeForSwap. */
  void OnSwap();
  /** Images ComposeForSwap writes for the swap, each in a shader resource state. */
  struct SwapImages {
    /** The image to present instead of the front buffer (dlss = upscale), or null. */
    ID3D12Resource* composed = nullptr;
    D3D12_SHADER_RESOURCE_VIEW_DESC composed_srv = {};
    u32 composed_width = 0;
    u32 composed_height = 0;
    /**
     * The same image without the HUD, for frame generation, or null. Its size is the size of the
     * image presented: composed if there is one, the front buffer otherwise.
     */
    ID3D12Resource* hudless = nullptr;
    D3D12_SHADER_RESOURCE_VIEW_DESC hudless_srv = {};
  };
  /**
   * With dlss = upscale and a DLSS image from the frame just finished, writes the image to present
   * (DLSS output with the HUD of the front buffer). With frame generation, writes also the image
   * without the HUD, from the scene of the frame. Returns false when it wrote nothing, and the
   * front buffer is presented as usual.
   */
  bool ComposeForSwap(ID3D12Resource* front_buffer,
                      const D3D12_SHADER_RESOURCE_VIEW_DESC& front_buffer_srv,
                      u32 front_buffer_width, u32 front_buffer_height, SwapImages& images_out);
  /**
   * Whether the title draws the scene DLSS works on: jitter only helps then, and elsewhere (menus,
   * loading screens) it would shake the image. A frame without the scene keeps the jitter for a
   * few swaps, as a title may present a frame several times.
   */
  bool WantsJitter() const {
    return evaluated_ && frame_index_ - last_evaluated_frame_ <= kJitterGraceSwaps;
  }
  /**
   * Negative texture LOD bias for the scene draws, in eighths of a mip level: log2 of the output to
   * render ratio while DLSS upscales, plus dlss_texture_lod_bias, 0 otherwise.
   */
  u32 GetTextureLodBiasEighths() const;
  /** Number of jitter phases for the current output to render ratio. */
  u32 GetJitterPhaseCount() const { return jitter_phase_count_; }
  /** Releases everything, with the GPU idle. */
  void Shutdown();

 private:
  bool InitializeNgx();
  bool InitializeConversionPass();
  bool InitializeComposePass();
  bool InitializeDownsamplePass();
  bool EnsureTargets(u32 width, u32 height, u32 output_width, u32 output_height,
                     DXGI_FORMAT output_format, bool upscale);
  void ReleaseTargets();
  bool EnsureCounters();
  void ReadCounters();
  void ReleaseCounters();
  /** Output size for dlss = upscale, false when no larger than the render size. */
  bool GetUpscaleOutputSize(u32 width, u32 height, u32& output_width_out,
                            u32& output_height_out) const;
  void Run(u32 depth_fetch, u32 motion_fetch);
  // Motion vectors from the title's texture to motion_vectors_ (R16G16_FLOAT, render pixels).
  bool ConvertMotionVectors(ID3D12Resource* motion_source, ID3D12Resource* depth, u32 width,
                            u32 height);
  // Copies the depth at the draw of dlss_depth_pixel_shader.
  void CaptureDepth(const D3D12Shader& pixel_shader);
  // The depth for this frame: the copy if there is one, else the texture of the trigger draw.
  ID3D12Resource* GetDepth(u32 depth_fetch, u32& width_out, u32& height_out);
  // Without DLSS: the motion vectors only, when the scene cannot be copied.
  bool EnsureMotionVectors(u32 width, u32 height);
  void RunFrameGenerationOnly(u32 depth_fetch, u32 motion_fetch);
  // Gives the frame's depth, motion vectors and camera to AMD frame generation, if it is on.
  void PrepareFrameGeneration(ID3D12Resource* depth, u32 width, u32 height, f32 jitter_x,
                              f32 jitter_y, bool reset);
  // Camera of a view-projection matrix (row vectors), false if it does not look like one.
  static bool DecomposeViewProjection(const f32* matrix,
                                      gpu::d3d12::FfxFrameGeneration::PrepareInputs& inputs);
  // While the memory trace runs, the motion vectors DLSS gets and its input image are written to
  // dlss_dump_motion.bin, dlss_dump_scene.bin and dlss_dump_depth.bin in the working directory,
  // once per trace.
  void DumpForTrace(ID3D12Resource* scene, D3D12_RESOURCE_STATES* scene_state,
                    ID3D12Resource* depth);
  void WriteTraceDump();

  D3D12CommandProcessor& command_processor_;
  D3D12RenderTargetCache& render_target_cache_;
  D3D12TextureCache& texture_cache_;

  // Parsed gpu.d3d12.dlss_after_pixel_shader.
  u64 trigger_generation_ = UINT64_MAX;
  std::vector<u64> trigger_hashes_;
  bool trigger_valid_ = false;
  // dlss_depth_pixel_shader: the depth copied at that draw, for the frame frame_index_ it was
  // copied in.
  u64 depth_shader_generation_ = UINT64_MAX;
  u64 depth_shader_hash_ = 0;
  ID3D12Resource* depth_copy_ = nullptr;
  u32 depth_copy_width_ = 0;
  u32 depth_copy_height_ = 0;
  u64 depth_copy_frame_ = UINT64_MAX;
  bool warned_depth_copy_ = false;

  bool evaluated_this_frame_ = false;
  u64 frame_index_ = 0;
  u64 last_evaluated_frame_ = 0;
  bool evaluated_ = false;
  u64 frame_generation_frames_ = 0;
  u64 frame_generation_last_frame_ = 0;
  bool dump_armed_ = true;
  bool dump_pending_ = false;
  u64 dump_submission_ = 0;
  ID3D12Resource* dump_buffers_[3] = {};
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT dump_layouts_[3] = {};
  DXGI_FORMAT dump_formats_[3] = {};
  u32 stats_evaluations_ = 0;
  // Frame generation: over 600 guest frames, how many reached the trigger draw and were prepared.
  u32 stats_fg_swaps_ = 0;
  u32 stats_fg_triggers_ = 0;
  u32 stats_fg_prepared_ = 0;
  u32 stats_resets_ = 0;
  u64 stats_first_frame_ = 0;

  bool ngx_tried_ = false;
  bool ngx_ready_ = false;
  /** Value for gpu.d3d12.dlss_status after InitializeNgx. */
  const char* ngx_status_ = "unavailable";
  bool conversion_tried_ = false;
  bool conversion_ready_ = false;
  bool warned_inputs_ = false;
  bool warned_scene_copy_ = false;
  bool warned_reproject_format_ = false;
  NVSDK_NGX_Parameter* ngx_parameters_ = nullptr;
  NVSDK_NGX_Handle* dlss_feature_ = nullptr;
  bool dlss_feature_failed_ = false;
  u32 feature_width_ = 0;
  u32 feature_height_ = 0;
  u32 feature_output_width_ = 0;
  u32 feature_output_height_ = 0;
  u32 feature_flags_ = 0;
  u32 jitter_phase_count_ = 16;
  static constexpr u64 kJitterGraceSwaps = 8;

  ID3D12RootSignature* conversion_root_signature_ = nullptr;
  ID3D12PipelineState* conversion_pipeline_ = nullptr;

  ID3D12Resource* motion_vectors_ = nullptr;
  D3D12_RESOURCE_STATES motion_vectors_state_ = D3D12_RESOURCE_STATE_COMMON;
  ID3D12Resource* output_ = nullptr;
  D3D12_RESOURCE_STATES output_state_ = D3D12_RESOURCE_STATE_COMMON;
  DXGI_FORMAT output_format_ = DXGI_FORMAT_UNKNOWN;
  u32 targets_width_ = 0;
  u32 targets_height_ = 0;
  u32 targets_output_width_ = 0;
  u32 targets_output_height_ = 0;
  bool targets_upscale_ = false;

  // dlss = upscale: the scene as DLSS received it, for the HUD test, and the composed image.
  ID3D12Resource* scene_ = nullptr;
  D3D12_RESOURCE_STATES scene_state_ = D3D12_RESOURCE_STATE_COMMON;
  ID3D12Resource* composed_ = nullptr;
  D3D12_RESOURCE_STATES composed_state_ = D3D12_RESOURCE_STATE_COMMON;
  // Frame generation: the presented image without the HUD, at the size of composed_.
  ID3D12Resource* hudless_ = nullptr;
  D3D12_RESOURCE_STATES hudless_state_ = D3D12_RESOURCE_STATE_COMMON;
  /** Frame generation without DLSS: frame_index_ of the last scene copy, UINT64_MAX for none. */
  u64 frame_generation_scene_frame_ = UINT64_MAX;
  /** frame_index_ of the last upscaled DLSS image, UINT64_MAX for none. */
  u64 upscaled_frame_ = UINT64_MAX;
  u32 upscaled_width_ = 0;
  u32 upscaled_height_ = 0;

  bool compose_tried_ = false;
  bool compose_ready_ = false;
  ID3D12RootSignature* compose_root_signature_ = nullptr;
  ID3D12PipelineState* compose_pipeline_ = nullptr;
  bool downsample_tried_ = false;
  bool downsample_ready_ = false;
  ID3D12RootSignature* downsample_root_signature_ = nullptr;
  ID3D12PipelineState* downsample_pipeline_ = nullptr;

  // Pixel counts of the HUD test, read back a few frames later: they tell whether the render target
  // and the front buffer have their red and blue in the same order, and how much is HUD.
  static constexpr u32 kCounterSlots = 3;
  ID3D12Resource* counters_ = nullptr;
  D3D12_RESOURCE_STATES counters_state_ = D3D12_RESOURCE_STATE_COMMON;
  ID3D12Resource* counters_zero_ = nullptr;
  ID3D12Resource* counters_readback_[kCounterSlots] = {};
  u64 counters_submission_[kCounterSlots] = {};
  bool counters_pending_[kCounterSlots] = {};
  bool counters_failed_ = false;
  u32 counters_next_slot_ = 0;
  bool swap_red_blue_ = false;
  u64 stats_matching_ = 0;
  u64 stats_matching_swapped_ = 0;
  u64 stats_hud_ = 0;
  u64 stats_sampled_ = 0;
  u32 stats_compositions_ = 0;
};

}  // namespace rex::gpu::d3d12
