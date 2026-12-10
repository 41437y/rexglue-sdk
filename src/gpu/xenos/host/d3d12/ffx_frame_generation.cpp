/**
 * @file        gpu/xenos/host/d3d12/ffx_frame_generation.cpp
 *
 * @brief       AMD FSR frame generation (FidelityFX API) shared by the presenter and the
 *              command processor.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/host/d3d12/ffx_frame_generation.h"

#include <cstring>
#include <string>

#include <rex/logging/log_category.h>
#include "gpu/xenos/host/d3d12/d3d12_provider.h"

// AMD FSR SDK API headers (MIT, thirdparty/fidelityfx). The loader header picks its Windows path
// from _WINDOWS.
#ifndef _WINDOWS
#define _WINDOWS
#endif
#include <Kits/FidelityFX/api/include/dx12/ffx_api_dx12.h>
#include <Kits/FidelityFX/api/include/ffx_api.h>
#include <Kits/FidelityFX/api/include/ffx_api_loader.h>
#include <Kits/FidelityFX/framegeneration/include/dx12/ffx_api_framegeneration_dx12.h>
#include <Kits/FidelityFX/framegeneration/include/ffx_framegeneration.h>

namespace rex::gpu::d3d12 {

struct FfxFrameGeneration::Functions {
  ffxFunctions ffx;
};

namespace {

FfxApiResource Resource(ID3D12Resource* resource, uint32_t state) {
  FfxApiResource result{};
  result.resource = resource;
  result.state = state;
  if (!resource) {
    return result;
  }
  const D3D12_RESOURCE_DESC desc = resource->GetDesc();
  result.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
  result.description.format = ffxApiGetSurfaceFormatDX12(desc.Format);
  result.description.width = static_cast<uint32_t>(desc.Width);
  result.description.height = desc.Height;
  result.description.depth = desc.DepthOrArraySize;
  result.description.mipCount = desc.MipLevels;
  result.description.flags = FFX_API_RESOURCE_FLAGS_NONE;
  result.description.usage = FFX_API_RESOURCE_USAGE_READ_ONLY;
  return result;
}

ffxReturnCode_t DispatchFrameGeneration(ffxDispatchDescFrameGeneration* params, void* user) {
  auto* call = static_cast<std::pair<void*, void*>*>(user);
  return static_cast<ffxFunctions*>(call->first)
      ->Dispatch(static_cast<ffxContext*>(call->second), &params->header);
}

void LogMessage(uint32_t type, const wchar_t* message) {
  std::string text;
  for (const wchar_t* c = message; c && *c; ++c) {
    text.push_back(*c < 128 ? static_cast<char>(*c) : '?');
  }
  if (type == FFX_API_MESSAGE_TYPE_ERROR) {
    REXGPU_ERROR("FSR frame generation: {}", text);
  } else {
    REXGPU_WARN("FSR frame generation: {}", text);
  }
}

}  // namespace

FfxFrameGeneration::FfxFrameGeneration(D3D12Provider& provider) : provider_(provider) {}

FfxFrameGeneration::~FfxFrameGeneration() {
  ReleaseSwapChainResources();
  delete functions_;
  if (loader_module_) {
    FreeLibrary(loader_module_);
  }
}

bool FfxFrameGeneration::Load() {
  if (load_tried_) {
    return functions_ != nullptr;
  }
  load_tried_ = true;
  // Next to the executable only, never from the search path.
  wchar_t path[MAX_PATH];
  DWORD length = GetModuleFileNameW(nullptr, path, MAX_PATH);
  std::wstring directory(path, length);
  directory.resize(directory.find_last_of(L"\\/") + 1);
  const std::wstring loader_path = directory + L"amd_fidelityfx_loader_dx12.dll";
  const std::wstring generation_path = directory + L"amd_fidelityfx_framegeneration_dx12.dll";
  if (GetFileAttributesW(loader_path.c_str()) == INVALID_FILE_ATTRIBUTES ||
      GetFileAttributesW(generation_path.c_str()) == INVALID_FILE_ATTRIBUTES) {
    status_ = "not_installed";
    REXGPU_INFO("FSR frame generation: the AMD DLLs are not next to the executable");
    return false;
  }
  loader_module_ = LoadLibraryExW(loader_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (!loader_module_) {
    status_ = "failed";
    REXGPU_ERROR("FSR frame generation: loading amd_fidelityfx_loader_dx12.dll failed ({})",
                 GetLastError());
    return false;
  }
  functions_ = new Functions{};
  ffxLoadFunctions(&functions_->ffx, loader_module_);
  if (!functions_->ffx.CreateContext || !functions_->ffx.DestroyContext ||
      !functions_->ffx.Configure || !functions_->ffx.Query || !functions_->ffx.Dispatch) {
    status_ = "failed";
    REXGPU_ERROR("FSR frame generation: amd_fidelityfx_loader_dx12.dll lacks the FidelityFX API");
    delete functions_;
    functions_ = nullptr;
    return false;
  }
  ffxConfigureDescGlobalDebug debug{};
  debug.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG;
  debug.effectId = FFX_API_EFFECT_ID_FRAMEGENERATION;
  debug.fpMessage = &LogMessage;
  debug.debugLevel = FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_WARNINGS;
  functions_->ffx.Configure(nullptr, &debug.header);
  status_ = "available";
  REXGPU_INFO("FSR frame generation: available");
  return true;
}

const char* FfxFrameGeneration::GetStatus() {
  std::lock_guard lock(mutex_);
  Load();
  return status_;
}

bool FfxFrameGeneration::IsWanted() {
  if (provider_.GetSettings().frame_generation.Get() != "fsr") {
    return false;
  }
  std::lock_guard lock(mutex_);
  return Load();
}

bool FfxFrameGeneration::CreateSwapChainForHwnd(HWND hwnd, DXGI_SWAP_CHAIN_DESC1& desc,
                                                IDXGISwapChain1** out) {
  *out = nullptr;
  if (!IsWanted()) {
    return false;
  }
  std::lock_guard lock(mutex_);
  ffxCreateContextDescFrameGenerationSwapChainForHwndDX12 create{};
  create.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_FOR_HWND_DX12;
  ffxCreateContextDescFrameGenerationSwapChainVersionDX12 version{};
  version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_DX12;
  version.version = FFX_FRAMEGENERATION_SWAPCHAIN_DX12_VERSION;
  create.header.pNext = &version.header;
  IDXGISwapChain4* swap_chain = nullptr;
  create.swapchain = &swap_chain;
  create.hwnd = hwnd;
  create.desc = &desc;
  create.fullscreenDesc = nullptr;
  create.dxgiFactory = provider_.GetDXGIFactory();
  create.gameQueue = provider_.GetDirectQueue();
  ffxContext context = nullptr;
  const ffxReturnCode_t result = functions_->ffx.CreateContext(&context, &create.header, nullptr);
  if (result != FFX_API_RETURN_OK || !swap_chain) {
    REXGPU_ERROR("FSR frame generation: creating the swap chain failed ({}), frames are not "
                 "generated",
                 result);
    if (context) {
      functions_->ffx.DestroyContext(&context, nullptr);
    }
    return false;
  }
  swap_chain_context_ = context;
  *out = swap_chain;  // IDXGISwapChain4 derives from IDXGISwapChain1.
  prepared_pending_ = false;
  REXGPU_INFO("FSR frame generation: swap chain created ({}x{})", desc.Width, desc.Height);
  return true;
}

void FfxFrameGeneration::ReleaseSwapChainResources() {
  std::lock_guard lock(mutex_);
  if (!functions_) {
    return;
  }
  if (swap_chain_context_) {
    ffxDispatchDescFrameGenerationSwapChainWaitForPresentsDX12 wait{};
    wait.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WAIT_FOR_PRESENTS_DX12;
    functions_->ffx.Dispatch(&swap_chain_context_, &wait.header);
  }
  DestroyContext();
  // The swap chain context belongs to the swap chain: releasing the swap chain destroys it.
  swap_chain_context_ = nullptr;
  display_width_ = 0;
  display_height_ = 0;
  prepared_pending_ = false;
}

void FfxFrameGeneration::BeforeSwapChainResize() {
  std::lock_guard lock(mutex_);
  if (!functions_ || !swap_chain_context_) {
    return;
  }
  ffxDispatchDescFrameGenerationSwapChainWaitForPresentsDX12 wait{};
  wait.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WAIT_FOR_PRESENTS_DX12;
  functions_->ffx.Dispatch(&swap_chain_context_, &wait.header);
  DestroyContext();
  prepared_pending_ = false;
}

void FfxFrameGeneration::SetSwapChainSize(u32 width, u32 height, DXGI_FORMAT format) {
  std::lock_guard lock(mutex_);
  display_width_ = width;
  display_height_ = height;
  display_format_ = format;
}

void FfxFrameGeneration::DestroyContext() {
  if (!context_ || !functions_) {
    return;
  }
  // Turn generation off before destroying, as AMD's shutdown sequence asks.
  ffxConfigureDescFrameGeneration off{};
  off.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
  off.frameGenerationEnabled = false;
  functions_->ffx.Configure(&context_, &off.header);
  functions_->ffx.DestroyContext(&context_, nullptr);
  context_ = nullptr;
}

bool FfxFrameGeneration::EnsureContext(u32 render_width, u32 render_height) {
  if (!swap_chain_context_ || !display_width_ || !display_height_) {
    return false;
  }
  if (context_ && context_display_width_ == display_width_ &&
      context_display_height_ == display_height_ && context_render_width_ >= render_width &&
      context_render_height_ >= render_height) {
    return true;
  }
  DestroyContext();
  ffxCreateContextDescFrameGeneration create{};
  create.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
  ffxCreateContextDescFrameGenerationVersion version{};
  version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
  version.version = FFX_FRAMEGENERATION_VERSION;
  ffxCreateBackendDX12Desc backend{};
  backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
  backend.device = provider_.GetDevice();
  create.header.pNext = &version.header;
  version.header.pNext = &backend.header;
  // Motion vectors at render resolution, without jitter; depth 0 near and 1 far, or the other way
  // with dlss_depth_inverted.
  create.flags = provider_.GetSettings().dlss_depth_inverted.Get()
                     ? FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED
                     : 0u;
  create.displaySize = {display_width_, display_height_};
  create.maxRenderSize = {std::max(render_width, display_width_),
                          std::max(render_height, display_height_)};
  create.backBufferFormat = ffxApiGetSurfaceFormatDX12(display_format_);
  const ffxReturnCode_t result = functions_->ffx.CreateContext(&context_, &create.header, nullptr);
  if (result != FFX_API_RETURN_OK) {
    REXGPU_ERROR("FSR frame generation: creating the context failed ({})", result);
    context_ = nullptr;
    return false;
  }
  context_display_width_ = display_width_;
  context_display_height_ = display_height_;
  context_render_width_ = create.maxRenderSize.width;
  context_render_height_ = create.maxRenderSize.height;
  REXGPU_INFO("FSR frame generation: context for {}x{} rendered at up to {}x{}", display_width_,
              display_height_, context_render_width_, context_render_height_);
  return true;
}

void FfxFrameGeneration::Prepare(ID3D12GraphicsCommandList* command_list,
                                 const PrepareInputs& inputs) {
  std::lock_guard lock(mutex_);
  if (!EnsureContext(inputs.render_width, inputs.render_height)) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  f32 delta_ms = 1000.0f / 60.0f;
  if (last_prepare_time_.time_since_epoch().count()) {
    delta_ms = std::chrono::duration<f32, std::milli>(now - last_prepare_time_).count();
  }
  last_prepare_time_ = now;

  ffxDispatchDescFrameGenerationPrepareV2 prepare{};
  prepare.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
  prepare.frameID = ++frame_id_;
  prepare.flags = 0;
  prepare.commandList = command_list;
  prepare.renderSize = {inputs.render_width, inputs.render_height};
  prepare.jitterOffset = {inputs.jitter_x, inputs.jitter_y};
  // Already in render pixels.
  prepare.motionVectorScale = {1.0f, 1.0f};
  prepare.frameTimeDelta = delta_ms;
  prepare.reset = inputs.reset;
  prepare.cameraNear = inputs.camera_valid ? inputs.camera_near : 0.1f;
  prepare.cameraFar = inputs.camera_valid ? inputs.camera_far : 10000.0f;
  prepare.cameraFovAngleVertical = inputs.camera_valid ? inputs.camera_fov_vertical : 1.0f;
  prepare.viewSpaceToMetersFactor = 1.0f;
  prepare.depth = Resource(inputs.depth, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
  prepare.motionVectors = Resource(inputs.motion_vectors, FFX_API_RESOURCE_STATE_COMPUTE_READ);
  if (inputs.camera_valid) {
    std::memcpy(prepare.cameraPosition, inputs.camera_position, sizeof(prepare.cameraPosition));
    std::memcpy(prepare.cameraUp, inputs.camera_up, sizeof(prepare.cameraUp));
    std::memcpy(prepare.cameraRight, inputs.camera_right, sizeof(prepare.cameraRight));
    std::memcpy(prepare.cameraForward, inputs.camera_forward, sizeof(prepare.cameraForward));
  }
  const ffxReturnCode_t result = functions_->ffx.Dispatch(&context_, &prepare.header);
  if (result != FFX_API_RETURN_OK) {
    REXGPU_ERROR("FSR frame generation: preparing frame {} failed ({})", frame_id_, result);
    return;
  }
  prepared_pending_ = true;
  ++prepared_frames_;
}

HRESULT FfxFrameGeneration::ConfigureAndPresent(IDXGISwapChain* swap_chain, i32 rect_x,
                                                i32 rect_y, u32 rect_width, u32 rect_height,
                                                ID3D12Resource* hudless, UINT sync_interval,
                                                UINT present_flags) {
  std::lock_guard lock(mutex_);
  const bool generate = context_ && prepared_pending_ &&
                        provider_.GetSettings().frame_generation.Get() == "fsr";
  // The swap chain may call the generation callback while presenting: keep its argument alive.
  dispatch_call_.first = &functions_->ffx;
  dispatch_call_.second = &context_;
  if (context_) {
    ffxConfigureDescFrameGeneration config{};
    config.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
    config.swapChain = swap_chain;
    config.presentCallback = nullptr;
    config.presentCallbackUserContext = nullptr;
    config.frameGenerationCallback = &DispatchFrameGeneration;
    config.frameGenerationCallbackUserContext = &dispatch_call_;
    config.frameGenerationEnabled = generate;
    config.allowAsyncWorkloads = false;
    config.HUDLessColor = generate && hudless
                              ? Resource(hudless, FFX_API_RESOURCE_STATE_COMPUTE_READ)
                              : FfxApiResource{};
    config.flags = provider_.GetSettings().frame_generation_debug.Get()
                       ? (FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_TEAR_LINES |
                          FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_PACING_LINES)
                       : 0u;
    config.onlyPresentGenerated = false;
    config.generationRect = {rect_x, rect_y, static_cast<int32_t>(rect_width),
                             static_cast<int32_t>(rect_height)};
    config.frameID = frame_id_;
    const ffxReturnCode_t result = functions_->ffx.Configure(&context_, &config.header);
    if (result != FFX_API_RETURN_OK) {
      REXGPU_ERROR("FSR frame generation: configuring frame {} failed ({})", frame_id_, result);
    }
  }
  prepared_pending_ = false;
  const HRESULT present_result = swap_chain->Present(sync_interval, present_flags);
  ++presents_;
  // For frame counters: presents followed by a generated frame, over the last 60 presents.
  window_generated_ += generate ? 1 : 0;
  if (++window_presents_ >= 60) {
    const i32 percent = static_cast<i32>(window_generated_ * 100 / window_presents_);
    window_presents_ = 0;
    window_generated_ = 0;
    if (percent != published_percent_) {
      published_percent_ = percent;
      // The driver owns the settings, they are const here.
      (void)const_cast<D3D12Settings&>(provider_.GetSettings())
          .frame_generation_generated_percent.Set(SettingLayer::kRuntime, percent);
    }
  }
  if (generate) {
    ++generated_presents_;
    if (hudless) {
      ++hudless_presents_;
    }
  }
  if (presents_ % 600 == 0) {
    REXGPU_INFO("FSR frame generation: {} of the last 600 presents with a generated frame, {} of "
                "them with the image without the HUD; {} frames prepared",
                generated_presents_, hudless_presents_, prepared_frames_);
    prepared_frames_ = 0;
    generated_presents_ = 0;
    hudless_presents_ = 0;
  }
  return present_result;
}

}  // namespace rex::gpu::d3d12
