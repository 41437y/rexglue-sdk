/**
 * @file        gpu/xenos/host/d3d12/ffx_frame_generation.h
 *
 * @brief       AMD FSR frame generation (FidelityFX API) shared by the presenter and the
 *              command processor.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <chrono>
#include <mutex>
#include <utility>

#include <rex/types.h>

#include "gpu/xenos/host/d3d12/d3d12_api.h"

namespace rex::gpu::d3d12 {

class D3D12Provider;

/**
 * AMD FSR frame generation through the FidelityFX API. The signed AMD DLLs
 * (amd_fidelityfx_loader_dx12.dll and amd_fidelityfx_framegeneration_dx12.dll, next to the
 * executable) are loaded at run time: without them, nothing changes.
 *
 * Two threads use it:
 * - the presenter creates the swap chain through AMD's replacement (frame pacing and generated
 *   frames) and configures frame generation before each present;
 * - the command processor gives, for each guest frame, the depth, the motion vectors and the
 *   camera (Prepare).
 * A frame is generated only for a presented frame that was prepared: the frame IDs must follow
 * each other, as AMD's API asks.
 */
class FfxFrameGeneration {
 public:
  explicit FfxFrameGeneration(D3D12Provider& provider);
  ~FfxFrameGeneration();
  FfxFrameGeneration(const FfxFrameGeneration&) = delete;
  FfxFrameGeneration& operator=(const FfxFrameGeneration&) = delete;

  /** available, not_installed (DLLs missing), failed (DLLs present but unusable). */
  const char* GetStatus();
  /** Whether frame generation is asked for (gpu.d3d12.frame_generation) and the DLLs work. */
  bool IsWanted();

  // --- Presenter (paint thread) ---------------------------------------------------------------

  /**
   * Creates the swap chain through AMD's frame generation swap chain. Returns false (and nothing
   * is created) on failure, then the presenter creates a plain one.
   */
  bool CreateSwapChainForHwnd(HWND hwnd, DXGI_SWAP_CHAIN_DESC1& desc, IDXGISwapChain1** out);
  /** Before the swap chain is released or resized: destroys the frame generation context. */
  void ReleaseSwapChainResources();
  /** Before the AMD swap chain's buffers are resized: waits for its presents, drops the context. */
  void BeforeSwapChainResize();
  /** Size of the swap chain buffers, after creation or resize. */
  void SetSwapChainSize(u32 width, u32 height, DXGI_FORMAT format);
  /**
   * Presents on the AMD swap chain, generating a frame before it if the frame was prepared. The
   * rectangle is where the guest image is in the back buffer (without the letterbox). hudless, if
   * not null, is the back buffer without the HUD (same size and format, in
   * D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, kept until the present has completed): AMD
   * then keeps what differs, the HUD, out of the generated frame.
   */
  HRESULT ConfigureAndPresent(IDXGISwapChain* swap_chain, i32 rect_x, i32 rect_y, u32 rect_width,
                              u32 rect_height, ID3D12Resource* hudless, UINT sync_interval,
                              UINT present_flags);
  bool IsSwapChainActive() const { return swap_chain_context_ != nullptr; }

  // --- Command processor (GPU emulation thread) -----------------------------------------------

  struct PrepareInputs {
    ID3D12Resource* depth;
    ID3D12Resource* motion_vectors;  // R16G16_FLOAT, render pixels, current to previous.
    u32 render_width;
    u32 render_height;
    f32 jitter_x;  // Render pixels.
    f32 jitter_y;
    bool camera_valid;
    f32 camera_near;
    f32 camera_far;
    f32 camera_fov_vertical;  // Radians.
    f32 camera_position[3];
    f32 camera_up[3];
    f32 camera_right[3];
    f32 camera_forward[3];
    bool reset;
  };
  /** Whether Prepare should be called this frame (the AMD swap chain is in use). */
  bool WantsPrepare() const { return swap_chain_context_ != nullptr; }
  /** Records the preparation of a frame on the command list. */
  void Prepare(ID3D12GraphicsCommandList* command_list, const PrepareInputs& inputs);

 private:
  bool Load();
  bool EnsureContext(u32 render_width, u32 render_height);
  void DestroyContext();

  D3D12Provider& provider_;
  std::mutex mutex_;

  bool load_tried_ = false;
  const char* status_ = "not_installed";
  HMODULE loader_module_ = nullptr;
  struct Functions;
  Functions* functions_ = nullptr;

  void* swap_chain_context_ = nullptr;  // ffxContext of the swap chain.
  void* context_ = nullptr;             // ffxContext of frame generation.
  u32 display_width_ = 0;
  u32 display_height_ = 0;
  DXGI_FORMAT display_format_ = DXGI_FORMAT_UNKNOWN;
  u32 context_display_width_ = 0;
  u32 context_display_height_ = 0;
  u32 context_render_width_ = 0;
  u32 context_render_height_ = 0;

  // Frame ID of the last prepared frame, and whether it awaits its present.
  u64 frame_id_ = 0;
  bool prepared_pending_ = false;
  std::chrono::steady_clock::time_point last_prepare_time_{};
  std::pair<void*, void*> dispatch_call_{};
  u64 presents_ = 0;
  u64 generated_presents_ = 0;
  u64 hudless_presents_ = 0;
  u64 prepared_frames_ = 0;
  u32 window_presents_ = 0;
  u32 window_generated_ = 0;
  i32 published_percent_ = 0;
};

}  // namespace rex::gpu::d3d12
