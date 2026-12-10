/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>
#include <utility>

#include <rex/assert.h>
#include <rex/logging/log_category.h>
#include <rex/math.h>
#include "gpu/xenos/host/d3d12/d3d12_presenter.h"
#include "gpu/xenos/host/d3d12/d3d12_provider.h"
#include "gpu/xenos/host/d3d12/ffx_frame_generation.h"
#include "gpu/xenos/host/d3d12/d3d12_objects.h"
#include <rex/utility.h>
#include <rex/settings_registry.h>

#include "gpu/xenos/host/present_policy.h"

namespace rex::gpu::d3d12 {

namespace shaders {
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_bilinear_dither_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_bilinear_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_ffx_cas_resample_dither_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_ffx_cas_resample_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_ffx_cas_sharpen_dither_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_ffx_cas_sharpen_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_ffx_fsr_easu_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_ffx_fsr_rcas_dither_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_ffx_fsr_rcas_ps.h"
#include "gpu/xenos/host/shaders/bytecode/d3d12_5_1/guest_output_triangle_strip_rect_vs.h"
}  // namespace shaders

D3D12Presenter::~D3D12Presenter() {
  paint_context_.AwaitSwapChainUsageCompletion();
  guest_output_resource_refresher_submission_tracker_.Shutdown();
  ui_submission_tracker_.Shutdown();
}

gpu::Surface::TypeFlags D3D12Presenter::GetSupportedSurfaceTypes() const {
  gpu::Surface::TypeFlags types = 0;
#if WINAPI_FAMILY_PARTITION(WINAPI_PARTITION_DESKTOP | WINAPI_PARTITION_GAMES)
  types |= gpu::Surface::kTypeFlagWin32HWND;
#endif
  return types;
}

Presenter::SurfacePaintConnectResult
D3D12Presenter::ConnectOrReconnectPaintingToSurfaceFromUIThread(gpu::Surface& new_surface,
                                                                u32 new_surface_width,
                                                                u32 new_surface_height,
                                                                bool was_paintable,
                                                                bool& is_vsync_implicit_out) {
  u32 new_swap_chain_width =
      std::min(new_surface_width, static_cast<u32>(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION));
  u32 new_swap_chain_height =
      std::min(new_surface_height, static_cast<u32>(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION));

  if (paint_context_.swap_chain) {
    if (was_paintable && paint_context_.swap_chain_width == new_swap_chain_width &&
        paint_context_.swap_chain_height == new_swap_chain_height) {
      is_vsync_implicit_out = IsVsyncImplicit(
          ChoosePresentSync(GetPaintConnectionVsync(), paint_context_.swap_chain_allows_tearing));
      return SurfacePaintConnectResult::kSuccessUnchanged;
    }
    paint_context_.AwaitSwapChainUsageCompletion();
    if (paint_context_.frame_generation) {
      paint_context_.frame_generation->BeforeSwapChainResize();
    }
    // ResizeBuffers cannot toggle the tearing flag, so reuse the value from swap chain creation.
    for (Microsoft::WRL::ComPtr<ID3D12Resource>& swap_chain_buffer_ref :
         paint_context_.swap_chain_buffers) {
      swap_chain_buffer_ref.Reset();
    }
    for (Microsoft::WRL::ComPtr<ID3D12Resource>& hudless_texture_ref :
         paint_context_.hudless_textures) {
      hudless_texture_ref.Reset();
    }
    bool swap_chain_resized = SUCCEEDED(paint_context_.swap_chain->ResizeBuffers(
        0, static_cast<UINT>(new_swap_chain_width), static_cast<UINT>(new_swap_chain_height),
        DXGI_FORMAT_UNKNOWN,
        paint_context_.swap_chain_allows_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0));
    if (swap_chain_resized) {
      for (u32 i = 0; i < PaintContext::kSwapChainBufferCount; ++i) {
        if (FAILED(paint_context_.swap_chain->GetBuffer(
                i, IID_PPV_ARGS(&paint_context_.swap_chain_buffers[i])))) {
          swap_chain_resized = false;
          break;
        }
      }
      if (swap_chain_resized) {
        paint_context_.swap_chain_width = new_swap_chain_width;
        paint_context_.swap_chain_height = new_swap_chain_height;
        if (paint_context_.frame_generation) {
          paint_context_.frame_generation->SetSwapChainSize(
              new_swap_chain_width, new_swap_chain_height, kSwapChainFormat);
        }
      }
    }
    if (!swap_chain_resized) {
      REXUI_ERROR("D3D12Presenter: Failed to resize a swap chain");
      paint_context_.DestroySwapChain();
    }
  }

  if (!paint_context_.swap_chain) {
    gpu::Surface::TypeIndex surface_type = new_surface.GetType();
    DXGI_SWAP_CHAIN_DESC1 swap_chain_desc;
    swap_chain_desc.Width = static_cast<UINT>(new_swap_chain_width);
    swap_chain_desc.Height = static_cast<UINT>(new_swap_chain_height);
    swap_chain_desc.Format = kSwapChainFormat;
    swap_chain_desc.Stereo = FALSE;
    swap_chain_desc.SampleDesc.Count = 1;
    swap_chain_desc.SampleDesc.Quality = 0;
    swap_chain_desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    swap_chain_desc.BufferCount = static_cast<UINT>(PaintContext::kSwapChainBufferCount);
    // DXGI_SCALING_STRETCH makes content shake while resizing, so stretch only when needed.
    swap_chain_desc.Scaling =
        (new_swap_chain_width == new_surface_width && new_swap_chain_height == new_surface_height)
            ? DXGI_SCALING_NONE
            : DXGI_SCALING_STRETCH;
    swap_chain_desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    swap_chain_desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    swap_chain_desc.Flags = 0;
    if (provider_.GetSettings().allow_tearing.Get() && dxgi_supports_tearing_) {
      swap_chain_desc.Flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    }
    IDXGIFactory2* dxgi_factory = provider_.GetDXGIFactory();
    ID3D12CommandQueue* direct_queue = provider_.GetDirectQueue();
    Microsoft::WRL::ComPtr<IDXGISwapChain1> swap_chain_1;
    switch (surface_type) {
#if WINAPI_FAMILY_PARTITION(WINAPI_PARTITION_DESKTOP | WINAPI_PARTITION_GAMES)
      case gpu::Surface::kTypeIndexWin32HWND: {
        HWND surface_hwnd =
            static_cast<HWND>(static_cast<const gpu::NativeSurface&>(new_surface).GetHWND());
        // AMD FSR frame generation replaces the swap chain when asked for and available.
        FfxFrameGeneration& frame_generation = provider_.GetFrameGeneration();
        if (frame_generation.CreateSwapChainForHwnd(surface_hwnd, swap_chain_desc,
                                                    swap_chain_1.GetAddressOf())) {
          paint_context_.frame_generation = &frame_generation;
        } else if (FAILED(dxgi_factory->CreateSwapChainForHwnd(direct_queue, surface_hwnd,
                                                               &swap_chain_desc, nullptr, nullptr,
                                                               &swap_chain_1))) {
          REXUI_FAIL(SurfacePaintConnectResult::kFailure,
                     "D3D12Presenter: Failed to create a swap chain for the HWND");
        }
        // DXGI fullscreen does not support ALLOW_TEARING, so disable Alt+Enter handling.
        dxgi_factory->MakeWindowAssociation(surface_hwnd, DXGI_MWA_NO_ALT_ENTER);
      } break;
#endif
      default:
        REX_UNHANDLED_CASE(surface_type);
        REXUI_FAIL(SurfacePaintConnectResult::kFailureSurfaceUnusable,
                   "D3D12Presenter: Tried to create a swap chain for an unsupported "
                   "ReXGlue surface type");
    }
    if (FAILED(swap_chain_1->QueryInterface(IID_PPV_ARGS(&paint_context_.swap_chain)))) {
      REXUI_FAIL(SurfacePaintConnectResult::kFailure,
                 "D3D12Presenter: Failed to get version 3 of the swap chain "
                 "interface");
    }
    // Any failure from here on must call DestroySwapChain before returning.
    paint_context_.swap_chain_width = new_swap_chain_width;
    paint_context_.swap_chain_height = new_swap_chain_height;
    if (paint_context_.frame_generation) {
      paint_context_.frame_generation->SetSwapChainSize(new_swap_chain_width,
                                                        new_swap_chain_height, kSwapChainFormat);
    }
    paint_context_.swap_chain_allows_tearing =
        (swap_chain_desc.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0;
    for (u32 i = 0; i < PaintContext::kSwapChainBufferCount; ++i) {
      if (FAILED(paint_context_.swap_chain->GetBuffer(
              i, IID_PPV_ARGS(&paint_context_.swap_chain_buffers[i])))) {
        REXUI_ERROR("D3D12Presenter: Failed to get buffer {} of a {}-buffer swap chain", i,
                    PaintContext::kSwapChainBufferCount);
        paint_context_.DestroySwapChain();
        return SurfacePaintConnectResult::kFailure;
      }
    }
  }

  ID3D12Device* device = provider_.GetDevice();

  D3D12_CPU_DESCRIPTOR_HANDLE rtv_heap_start =
      paint_context_.rtv_heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_RENDER_TARGET_VIEW_DESC rtv_desc;
  rtv_desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
  rtv_desc.Texture2D.MipSlice = 0;
  rtv_desc.Texture2D.PlaneSlice = 0;
  for (u32 i = 0; i < PaintContext::kSwapChainBufferCount; ++i) {
    ID3D12Resource* swap_chain_buffer = paint_context_.swap_chain_buffers[i].Get();
    rtv_desc.Format = kSwapChainFormat;
    device->CreateRenderTargetView(
        swap_chain_buffer, &rtv_desc,
        provider_.OffsetRTVDescriptor(rtv_heap_start, PaintContext::kRTVIndexSwapChainBuffer0 + i));
  }

  is_vsync_implicit_out = IsVsyncImplicit(
      ChoosePresentSync(GetPaintConnectionVsync(), paint_context_.swap_chain_allows_tearing));
  return SurfacePaintConnectResult::kSuccess;
}

void D3D12Presenter::DriverDisconnectPaintingFromSurface() {
  paint_context_.DestroySwapChain();
}

bool D3D12Presenter::DriverRefreshGuestOutput(
    u32 mailbox_index, u32 frontbuffer_width, u32 frontbuffer_height,
    rex::MoveOnlyFunction<bool(GuestOutputRefreshContext& context)> refresher,
    bool& is_8bpc_out_ref) {
  REX_ASSERT(frontbuffer_width != 0);
  REX_ASSERT(frontbuffer_height != 0);
  std::pair<UINT64, Microsoft::WRL::ComPtr<ID3D12Resource>>& guest_output_resource_ref =
      guest_output_resources_[mailbox_index];
  if (guest_output_resource_ref.second) {
    D3D12_RESOURCE_DESC guest_output_resource_current_desc =
        guest_output_resource_ref.second->GetDesc();
    if (guest_output_resource_current_desc.Width != frontbuffer_width ||
        guest_output_resource_current_desc.Height != frontbuffer_height) {
      guest_output_resource_refresher_submission_tracker_.AwaitSubmissionCompletion(
          guest_output_resource_ref.first);
      guest_output_resource_ref.second.Reset();
    }
  }
  if (!guest_output_resource_ref.second) {
    ID3D12Device* device = provider_.GetDevice();
    D3D12_RESOURCE_DESC guest_output_resource_new_desc;
    guest_output_resource_new_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    guest_output_resource_new_desc.Alignment = 0;
    guest_output_resource_new_desc.Width = frontbuffer_width;
    guest_output_resource_new_desc.Height = frontbuffer_height;
    guest_output_resource_new_desc.DepthOrArraySize = 1;
    guest_output_resource_new_desc.MipLevels = 1;
    guest_output_resource_new_desc.Format = kGuestOutputFormat;
    guest_output_resource_new_desc.SampleDesc.Count = 1;
    guest_output_resource_new_desc.SampleDesc.Quality = 0;
    guest_output_resource_new_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    guest_output_resource_new_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(device->CreateCommittedResource(
            &objects::kHeapPropertiesDefault, provider_.GetHeapFlagCreateNotZeroed(),
            &guest_output_resource_new_desc, kGuestOutputInternalState, nullptr,
            IID_PPV_ARGS(&guest_output_resource_ref.second)))) {
      REXUI_FAIL(false, "D3D12Presenter: Failed to create the guest output {}x{} texture",
                 frontbuffer_width, frontbuffer_height);
    }
  }
  D3D12GuestOutputRefreshContext context(is_8bpc_out_ref, guest_output_resource_ref.second.Get(),
                                         this, mailbox_index);
  guest_output_hudless_valid_[mailbox_index] = false;
  bool refresher_succeeded = refresher(context);
  guest_output_hudless_valid_[mailbox_index] =
      refresher_succeeded && context.IsHudlessWritten();
  // The refresher may submit commands referencing the resource even when it returns false.
  guest_output_resource_ref.first =
      guest_output_resource_refresher_submission_tracker_.GetCurrentSubmission();
  guest_output_resource_refresher_submission_tracker_.NextSubmission();
  return refresher_succeeded;
}

ID3D12Resource* D3D12Presenter::EnsureGuestOutputHudlessResource(
    u32 mailbox_index, ID3D12Resource* guest_output_resource) {
  if (!guest_output_resource) {
    return nullptr;
  }
  const D3D12_RESOURCE_DESC guest_output_desc = guest_output_resource->GetDesc();
  Microsoft::WRL::ComPtr<ID3D12Resource>& hudless_ref =
      guest_output_hudless_resources_[mailbox_index];
  if (hudless_ref) {
    const D3D12_RESOURCE_DESC hudless_desc = hudless_ref->GetDesc();
    if (hudless_desc.Width == guest_output_desc.Width &&
        hudless_desc.Height == guest_output_desc.Height) {
      return hudless_ref.Get();
    }
    // The refresh of the main output of this mailbox has already awaited the last one, and a
    // paint that reads it holds its own reference.
    hudless_ref.Reset();
  }
  D3D12_RESOURCE_DESC desc = guest_output_desc;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  if (FAILED(provider_.GetDevice()->CreateCommittedResource(
          &objects::kHeapPropertiesDefault, provider_.GetHeapFlagCreateNotZeroed(), &desc,
          kGuestOutputInternalState, nullptr, IID_PPV_ARGS(&hudless_ref)))) {
    REXUI_ERROR("D3D12Presenter: Failed to create the {}x{} guest output without the HUD",
                static_cast<u64>(desc.Width), desc.Height);
    hudless_ref.Reset();
    return nullptr;
  }
  hudless_ref->SetName(L"Guest Output Without HUD");
  return hudless_ref.Get();
}

void D3D12Presenter::PaintContext::DestroySwapChain() {
  if (!swap_chain) {
    return;
  }
  AwaitSwapChainUsageCompletion();
  if (frame_generation) {
    frame_generation->ReleaseSwapChainResources();
    frame_generation = nullptr;
  }
  for (Microsoft::WRL::ComPtr<ID3D12Resource>& swap_chain_buffer_ref : swap_chain_buffers) {
    swap_chain_buffer_ref.Reset();
  }
  for (Microsoft::WRL::ComPtr<ID3D12Resource>& hudless_texture_ref : hudless_textures) {
    hudless_texture_ref.Reset();
  }
  for (Microsoft::WRL::ComPtr<ID3D12Resource>& hudless_ref : hudless_guest_output_paint_refs) {
    hudless_ref.Reset();
  }
  swap_chain.Reset();
  swap_chain_allows_tearing = false;
  swap_chain_height = 0;
  swap_chain_width = 0;
}

Presenter::PaintResult D3D12Presenter::DriverPaintAndPresent(bool execute_ui_drawers) {
  UINT64 current_paint_submission = paint_context_.paint_submission_tracker.GetCurrentSubmission();
  UINT64 command_allocator_count = static_cast<UINT64>(paint_context_.command_allocators.size());
  if (current_paint_submission >= command_allocator_count) {
    paint_context_.paint_submission_tracker.AwaitSubmissionCompletion(current_paint_submission -
                                                                      command_allocator_count);
  }
  ID3D12CommandAllocator* command_allocator =
      paint_context_.command_allocators[current_paint_submission % command_allocator_count].Get();
  command_allocator->Reset();
  ID3D12GraphicsCommandList* command_list = paint_context_.command_list.Get();
  command_list->Reset(command_allocator, nullptr);

  ID3D12Device* device = provider_.GetDevice();

  D3D12_CPU_DESCRIPTOR_HANDLE rtv_heap_start =
      paint_context_.rtv_heap->GetCPUDescriptorHandleForHeapStart();
  UINT back_buffer_index = paint_context_.swap_chain->GetCurrentBackBufferIndex();
  D3D12_CPU_DESCRIPTOR_HANDLE back_buffer_rtv = provider_.OffsetRTVDescriptor(
      rtv_heap_start, PaintContext::kRTVIndexSwapChainBuffer0 + back_buffer_index);
  ID3D12Resource* back_buffer = paint_context_.swap_chain_buffers[back_buffer_index].Get();
  bool back_buffer_acquired = false;
  bool back_buffer_bound = false;
  bool back_buffer_clear_needed = true;
  constexpr f32 kBackBufferClearColor[] = {0.0f, 0.0f, 0.0f, 1.0f};

  // Where the guest image lands in the back buffer, for frame generation.
  i32 generation_rect_x = 0;
  i32 generation_rect_y = 0;
  u32 generation_rect_width = paint_context_.swap_chain_width;
  u32 generation_rect_height = paint_context_.swap_chain_height;

  GuestOutputProperties guest_output_properties;
  GuestOutputPaintConfig guest_output_paint_config;
  Microsoft::WRL::ComPtr<ID3D12Resource> guest_output_resource;
  Microsoft::WRL::ComPtr<ID3D12Resource> guest_output_hudless_resource;
  {
    u32 guest_output_mailbox_index;
    std::unique_lock<std::mutex> guest_output_consumer_lock(ConsumeGuestOutput(
        guest_output_mailbox_index, &guest_output_properties, &guest_output_paint_config));
    if (guest_output_mailbox_index != UINT32_MAX) {
      guest_output_resource = guest_output_resources_[guest_output_mailbox_index].second;
      if (paint_context_.frame_generation &&
          guest_output_hudless_valid_[guest_output_mailbox_index]) {
        guest_output_hudless_resource =
            guest_output_hudless_resources_[guest_output_mailbox_index];
      }
    }
  }
  // Frame generation: the image without the HUD, painted like the back buffer, for AMD to tell
  // the HUD apart.
  ID3D12Resource* hudless_texture = nullptr;

  if (guest_output_resource) {
    GuestOutputPaintFlow guest_output_flow = GetGuestOutputPaintFlow(
        guest_output_properties, paint_context_.swap_chain_width, paint_context_.swap_chain_height,
        D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION, D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION,
        guest_output_paint_config);

    // Every pass needs its pipeline, the last one for the swap chain format and the others for
    // the intermediate format.
    for (size_t i = 0; i < guest_output_flow.effect_count; ++i) {
      size_t effect_index = static_cast<size_t>(guest_output_flow.effects[i]);
      bool is_final_effect = i + 1 >= guest_output_flow.effect_count;
      if (!(is_final_effect ? guest_output_paint_pipelines_[effect_index]
                            : guest_output_paint_intermediate_pipelines_[effect_index])) {
        guest_output_flow.effect_count = 0;
        break;
      }
    }

    if (guest_output_flow.effect_count) {
      // Keep the intermediate images at the sizes this flow needs and drop the unneeded ones.
      for (size_t i = 0; i < paint_context_.guest_output_intermediate_textures.size(); ++i) {
        std::pair<u32, u32> intermediate_needed_size(0, 0);
        if (i + 1 < guest_output_flow.effect_count) {
          intermediate_needed_size = guest_output_flow.effect_output_sizes[i];
        }
        Microsoft::WRL::ComPtr<ID3D12Resource>& intermediate_texture_ref =
            paint_context_.guest_output_intermediate_textures[i];
        std::pair<u32, u32> intermediate_current_size(0, 0);
        if (intermediate_texture_ref) {
          D3D12_RESOURCE_DESC intermediate_current_desc = intermediate_texture_ref->GetDesc();
          intermediate_current_size.first = static_cast<u32>(intermediate_current_desc.Width);
          intermediate_current_size.second = intermediate_current_desc.Height;
        }
        if (intermediate_current_size == intermediate_needed_size) {
          continue;
        }
        if (intermediate_texture_ref) {
          // Its views are about to be overwritten or it is about to be released.
          paint_context_.paint_submission_tracker.AwaitSubmissionCompletion(
              paint_context_.guest_output_intermediate_texture_last_usage);
          intermediate_texture_ref.Reset();
        }
        if (!intermediate_needed_size.first || !intermediate_needed_size.second) {
          continue;
        }
        D3D12_RESOURCE_DESC intermediate_desc = {};
        intermediate_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        intermediate_desc.Width = intermediate_needed_size.first;
        intermediate_desc.Height = intermediate_needed_size.second;
        intermediate_desc.DepthOrArraySize = 1;
        intermediate_desc.MipLevels = 1;
        intermediate_desc.Format = kGuestOutputIntermediateFormat;
        intermediate_desc.SampleDesc.Count = 1;
        intermediate_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        intermediate_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        // Created as a shader resource, the first pass writing it transitions it.
        if (FAILED(device->CreateCommittedResource(
                &objects::kHeapPropertiesDefault, provider_.GetHeapFlagCreateNotZeroed(),
                &intermediate_desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr,
                IID_PPV_ARGS(&intermediate_texture_ref)))) {
          REXUI_ERROR("D3D12Presenter: Failed to create a {}x{} guest output intermediate image",
                      intermediate_needed_size.first, intermediate_needed_size.second);
          guest_output_flow.effect_count = 0;
          break;
        }
        D3D12_SHADER_RESOURCE_VIEW_DESC intermediate_srv_desc;
        intermediate_srv_desc.Format = kGuestOutputIntermediateFormat;
        intermediate_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        intermediate_srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        intermediate_srv_desc.Texture2D.MostDetailedMip = 0;
        intermediate_srv_desc.Texture2D.MipLevels = 1;
        intermediate_srv_desc.Texture2D.PlaneSlice = 0;
        intermediate_srv_desc.Texture2D.ResourceMinLODClamp = 0.0f;
        device->CreateShaderResourceView(
            intermediate_texture_ref.Get(), &intermediate_srv_desc,
            provider_.OffsetViewDescriptor(
                paint_context_.view_heap->GetCPUDescriptorHandleForHeapStart(),
                PaintContext::kViewIndexGuestOutputIntermediate0SRV + static_cast<u32>(i)));
        D3D12_RENDER_TARGET_VIEW_DESC intermediate_rtv_desc;
        intermediate_rtv_desc.Format = kGuestOutputIntermediateFormat;
        intermediate_rtv_desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
        intermediate_rtv_desc.Texture2D.MipSlice = 0;
        intermediate_rtv_desc.Texture2D.PlaneSlice = 0;
        device->CreateRenderTargetView(
            intermediate_texture_ref.Get(), &intermediate_rtv_desc,
            provider_.OffsetRTVDescriptor(
                rtv_heap_start,
                PaintContext::kRTVIndexGuestOutputIntermediate0 + static_cast<u32>(i)));
      }
      if (guest_output_flow.effect_count > 1) {
        paint_context_.guest_output_intermediate_texture_last_usage = current_paint_submission;
      }
    }

    if (guest_output_flow.effect_count) {
      ID3D12DescriptorHeap* view_heap = paint_context_.view_heap.Get();
      D3D12_CPU_DESCRIPTOR_HANDLE view_heap_cpu_start =
          view_heap->GetCPUDescriptorHandleForHeapStart();

      size_t guest_output_resource_paint_ref_index = SIZE_MAX;
      size_t guest_output_resource_paint_ref_new_index = SIZE_MAX;
      for (size_t i = 0; i < paint_context_.guest_output_resource_paint_refs.size(); ++i) {
        const std::pair<UINT64, Microsoft::WRL::ComPtr<ID3D12Resource>>&
            guest_output_resource_paint_ref = paint_context_.guest_output_resource_paint_refs[i];
        if (guest_output_resource_paint_ref.second == guest_output_resource) {
          guest_output_resource_paint_ref_index = i;
          break;
        }
        if (guest_output_resource_paint_ref_new_index == SIZE_MAX &&
            (!guest_output_resource_paint_ref.second || !guest_output_resource_paint_ref.first)) {
          guest_output_resource_paint_ref_new_index = i;
        }
      }
      if (guest_output_resource_paint_ref_index == SIZE_MAX) {
        if (guest_output_resource_paint_ref_new_index == SIZE_MAX) {
          guest_output_resource_paint_ref_new_index = 0;
          for (size_t i = 1; i < paint_context_.guest_output_resource_paint_refs.size(); ++i) {
            if (paint_context_.guest_output_resource_paint_refs[i].first <
                paint_context_
                    .guest_output_resource_paint_refs[guest_output_resource_paint_ref_new_index]
                    .first) {
              guest_output_resource_paint_ref_new_index = i;
            }
          }
          paint_context_.paint_submission_tracker.AwaitSubmissionCompletion(
              paint_context_
                  .guest_output_resource_paint_refs[guest_output_resource_paint_ref_new_index]
                  .first);
        }
        guest_output_resource_paint_ref_index = guest_output_resource_paint_ref_new_index;
        paint_context_.guest_output_resource_paint_refs[guest_output_resource_paint_ref_index] =
            std::make_pair(static_cast<UINT64>(0), guest_output_resource);
        D3D12_SHADER_RESOURCE_VIEW_DESC guest_output_resource_srv_desc;
        guest_output_resource_srv_desc.Format = kGuestOutputFormat;
        guest_output_resource_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        guest_output_resource_srv_desc.Shader4ComponentMapping =
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        guest_output_resource_srv_desc.Texture2D.MostDetailedMip = 0;
        guest_output_resource_srv_desc.Texture2D.MipLevels = 1;
        guest_output_resource_srv_desc.Texture2D.PlaneSlice = 0;
        guest_output_resource_srv_desc.Texture2D.ResourceMinLODClamp = 0.0f;
        device->CreateShaderResourceView(
            guest_output_resource.Get(), &guest_output_resource_srv_desc,
            provider_.OffsetViewDescriptor(
                view_heap_cpu_start, PaintContext::kViewIndexGuestOutput0SRV +
                                         static_cast<u32>(guest_output_resource_paint_ref_index)));
      }

      paint_context_.guest_output_resource_paint_refs[guest_output_resource_paint_ref_index].first =
          current_paint_submission;

      command_list->SetDescriptorHeaps(1, &view_heap);

      D3D12_GPU_DESCRIPTOR_HANDLE view_heap_gpu_start =
          view_heap->GetGPUDescriptorHandleForHeapStart();

      // The passes from the guest output to final_resource (the back buffer, or the image without
      // the HUD), through the intermediate images.
      auto paint_effects = [&](UINT source_view_index, ID3D12Resource* final_resource,
                               D3D12_CPU_DESCRIPTOR_HANDLE final_rtv) {
        for (size_t i = 0; i < guest_output_flow.effect_count; ++i) {
          bool is_final_effect = i + 1 >= guest_output_flow.effect_count;
          GuestOutputPaintEffect effect = guest_output_flow.effects[i];

          ID3D12Resource* effect_dest_resource;
          if (is_final_effect && final_resource != back_buffer) {
            effect_dest_resource = final_resource;
            command_list->OMSetRenderTargets(1, &final_rtv, TRUE, nullptr);
            back_buffer_bound = false;
          } else if (is_final_effect) {
            effect_dest_resource = back_buffer;
            if (!back_buffer_acquired) {
              D3D12_RESOURCE_BARRIER barrier_present_to_rtv;
              barrier_present_to_rtv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
              barrier_present_to_rtv.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
              barrier_present_to_rtv.Transition.pResource = back_buffer;
              barrier_present_to_rtv.Transition.Subresource =
                  D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
              barrier_present_to_rtv.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
              barrier_present_to_rtv.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
              command_list->ResourceBarrier(1, &barrier_present_to_rtv);
              back_buffer_acquired = true;
            }
            if (!back_buffer_bound) {
              command_list->OMSetRenderTargets(1, &back_buffer_rtv, TRUE, nullptr);
              back_buffer_bound = true;
            }
          } else {
            effect_dest_resource = paint_context_.guest_output_intermediate_textures[i].Get();
            D3D12_RESOURCE_BARRIER barrier_srv_to_rtv;
            barrier_srv_to_rtv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier_srv_to_rtv.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
            barrier_srv_to_rtv.Transition.pResource = effect_dest_resource;
            barrier_srv_to_rtv.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barrier_srv_to_rtv.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            barrier_srv_to_rtv.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
            command_list->ResourceBarrier(1, &barrier_srv_to_rtv);
            command_list->DiscardResource(effect_dest_resource, nullptr);
            D3D12_CPU_DESCRIPTOR_HANDLE intermediate_rtv = provider_.OffsetRTVDescriptor(
                rtv_heap_start,
                PaintContext::kRTVIndexGuestOutputIntermediate0 + static_cast<u32>(i));
            command_list->OMSetRenderTargets(1, &intermediate_rtv, TRUE, nullptr);
            back_buffer_bound = false;
          }

          D3D12_RESOURCE_DESC effect_dest_desc = effect_dest_resource->GetDesc();
          D3D12_VIEWPORT viewport;
          viewport.TopLeftX = 0.0f;
          viewport.TopLeftY = 0.0f;
          viewport.Width = static_cast<f32>(effect_dest_desc.Width);
          viewport.Height = static_cast<f32>(effect_dest_desc.Height);
          viewport.MinDepth = 0.0f;
          viewport.MaxDepth = 1.0f;
          command_list->RSSetViewports(1, &viewport);
          D3D12_RECT scissor;
          scissor.left = 0;
          scissor.top = 0;
          scissor.right = static_cast<LONG>(effect_dest_desc.Width);
          scissor.bottom = static_cast<LONG>(effect_dest_desc.Height);
          command_list->RSSetScissorRects(1, &scissor);

          command_list->SetPipelineState(
              is_final_effect
                  ? guest_output_paint_pipelines_[static_cast<size_t>(effect)].Get()
                  : guest_output_paint_intermediate_pipelines_[static_cast<size_t>(effect)].Get());
          GuestOutputPaintRootSignatureIndex guest_output_paint_root_signature_index =
              GetGuestOutputPaintRootSignatureIndex(effect);
          command_list->SetGraphicsRootSignature(
              guest_output_paint_root_signatures_[static_cast<size_t>(
                                                      guest_output_paint_root_signature_index)]
                  .Get());

          UINT effect_src_view_index =
              i ? static_cast<UINT>(PaintContext::kViewIndexGuestOutputIntermediate0SRV + (i - 1))
                : source_view_index;
          command_list->SetGraphicsRootDescriptorTable(
              static_cast<UINT>(GuestOutputPaintRootParameter::kSource),
              provider_.OffsetViewDescriptor(view_heap_gpu_start, effect_src_view_index));

          i32 effect_rect_x, effect_rect_y;
          guest_output_flow.GetEffectOutputOffset(i, effect_rect_x, effect_rect_y);
          GuestOutputPaintRectangleConstants effect_rect_constants;
          f32 effect_x_to_ndc = 2.0f / viewport.Width;
          f32 effect_y_to_ndc = 2.0f / viewport.Height;
          effect_rect_constants.x = -1.0f + static_cast<f32>(effect_rect_x) * effect_x_to_ndc;
          effect_rect_constants.y = 1.0f - static_cast<f32>(effect_rect_y) * effect_y_to_ndc;
          effect_rect_constants.width =
              static_cast<f32>(guest_output_flow.effect_output_sizes[i].first) * effect_x_to_ndc;
          effect_rect_constants.height =
              -static_cast<f32>(guest_output_flow.effect_output_sizes[i].second) * effect_y_to_ndc;
          command_list->SetGraphicsRoot32BitConstants(
              static_cast<UINT>(GuestOutputPaintRootParameter::kRectangle),
              sizeof(effect_rect_constants) / sizeof(u32), &effect_rect_constants, 0);

          UINT effect_constants_size = 0;
          union {
            BilinearConstants bilinear;
            CasSharpenConstants cas_sharpen;
            CasResampleConstants cas_resample;
            FsrEasuConstants fsr_easu;
            FsrRcasConstants fsr_rcas;
          } effect_constants;
          switch (guest_output_paint_root_signature_index) {
            case kGuestOutputPaintRootSignatureIndexBilinear:
              effect_constants_size = sizeof(effect_constants.bilinear);
              effect_constants.bilinear.Initialize(guest_output_flow, i);
              break;
            case kGuestOutputPaintRootSignatureIndexCasSharpen:
              effect_constants_size = sizeof(effect_constants.cas_sharpen);
              effect_constants.cas_sharpen.Initialize(guest_output_flow, i,
                                                      guest_output_paint_config);
              break;
            case kGuestOutputPaintRootSignatureIndexCasResample:
              effect_constants_size = sizeof(effect_constants.cas_resample);
              effect_constants.cas_resample.Initialize(guest_output_flow, i,
                                                       guest_output_paint_config);
              break;
            case kGuestOutputPaintRootSignatureIndexFsrEasu:
              effect_constants_size = sizeof(effect_constants.fsr_easu);
              effect_constants.fsr_easu.Initialize(guest_output_flow, i);
              break;
            case kGuestOutputPaintRootSignatureIndexFsrRcas:
              effect_constants_size = sizeof(effect_constants.fsr_rcas);
              effect_constants.fsr_rcas.Initialize(guest_output_flow, i, guest_output_paint_config);
              break;
            default:
              break;
          }
          if (effect_constants_size) {
            command_list->SetGraphicsRoot32BitConstants(
                static_cast<UINT>(GuestOutputPaintRootParameter::kEffectConstants),
                effect_constants_size / sizeof(u32), &effect_constants, 0);
          }

          command_list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
          command_list->DrawInstanced(4, 1, 0, 0);

          if (!is_final_effect) {
            // The image is the source of the next pass.
            D3D12_RESOURCE_BARRIER barrier_rtv_to_srv;
            barrier_rtv_to_srv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier_rtv_to_srv.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
            barrier_rtv_to_srv.Transition.pResource = effect_dest_resource;
            barrier_rtv_to_srv.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barrier_rtv_to_srv.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            barrier_rtv_to_srv.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            command_list->ResourceBarrier(1, &barrier_rtv_to_srv);
          }
        }

      };
      paint_effects(static_cast<UINT>(PaintContext::kViewIndexGuestOutput0SRV +
                                      guest_output_resource_paint_ref_index),
                    back_buffer, back_buffer_rtv);

      generation_rect_x = guest_output_flow.output_x;
      generation_rect_y = guest_output_flow.output_y;
      generation_rect_width =
          guest_output_flow.effect_output_sizes[guest_output_flow.effect_count - 1].first;
      generation_rect_height =
          guest_output_flow.effect_output_sizes[guest_output_flow.effect_count - 1].second;

      if (guest_output_flow.letterbox_clear_rectangle_count) {
        D3D12_RECT letterbox_clear_d3d12_rectangles[GuestOutputPaintFlow::kMaxClearRectangles];
        for (size_t i = 0; i < guest_output_flow.letterbox_clear_rectangle_count; ++i) {
          D3D12_RECT& letterbox_clear_d3d12_rectangle = letterbox_clear_d3d12_rectangles[i];
          const GuestOutputPaintFlow::ClearRectangle& letterbox_clear_rectangle =
              guest_output_flow.letterbox_clear_rectangles[i];
          letterbox_clear_d3d12_rectangle.left = static_cast<LONG>(letterbox_clear_rectangle.x);
          letterbox_clear_d3d12_rectangle.top = static_cast<LONG>(letterbox_clear_rectangle.y);
          letterbox_clear_d3d12_rectangle.right =
              static_cast<LONG>(letterbox_clear_rectangle.x) +
              static_cast<LONG>(letterbox_clear_rectangle.width);
          letterbox_clear_d3d12_rectangle.bottom =
              static_cast<LONG>(letterbox_clear_rectangle.y) +
              static_cast<LONG>(letterbox_clear_rectangle.height);
        }
        command_list->ClearRenderTargetView(
            back_buffer_rtv, kBackBufferClearColor,
            static_cast<UINT>(guest_output_flow.letterbox_clear_rectangle_count),
            letterbox_clear_d3d12_rectangles);
      }
      back_buffer_clear_needed = false;

      if (guest_output_hudless_resource) {
        const u32 hudless_index = back_buffer_index;
        Microsoft::WRL::ComPtr<ID3D12Resource>& hudless_texture_ref =
            paint_context_.hudless_textures[hudless_index];
        if (hudless_texture_ref) {
          const D3D12_RESOURCE_DESC hudless_desc = hudless_texture_ref->GetDesc();
          if (hudless_desc.Width != paint_context_.swap_chain_width ||
              hudless_desc.Height != paint_context_.swap_chain_height) {
            paint_context_.AwaitSwapChainUsageCompletion();
            hudless_texture_ref.Reset();
          }
        }
        D3D12_CPU_DESCRIPTOR_HANDLE hudless_rtv = provider_.OffsetRTVDescriptor(
            rtv_heap_start, PaintContext::kRTVIndexHudless0 + hudless_index);
        if (!hudless_texture_ref) {
          D3D12_RESOURCE_DESC hudless_desc = {};
          hudless_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
          hudless_desc.Width = paint_context_.swap_chain_width;
          hudless_desc.Height = paint_context_.swap_chain_height;
          hudless_desc.DepthOrArraySize = 1;
          hudless_desc.MipLevels = 1;
          hudless_desc.Format = kSwapChainFormat;
          hudless_desc.SampleDesc.Count = 1;
          hudless_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
          hudless_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
          if (SUCCEEDED(device->CreateCommittedResource(
                  &objects::kHeapPropertiesDefault, provider_.GetHeapFlagCreateNotZeroed(),
                  &hudless_desc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                  IID_PPV_ARGS(&hudless_texture_ref)))) {
            hudless_texture_ref->SetName(L"Frame Generation HUD-less Back Buffer");
            D3D12_RENDER_TARGET_VIEW_DESC hudless_rtv_desc = {};
            hudless_rtv_desc.Format = kSwapChainFormat;
            hudless_rtv_desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            device->CreateRenderTargetView(hudless_texture_ref.Get(), &hudless_rtv_desc,
                                           hudless_rtv);
          } else {
            REXUI_ERROR("D3D12Presenter: Failed to create the {}x{} image without the HUD",
                        paint_context_.swap_chain_width, paint_context_.swap_chain_height);
            hudless_texture_ref.Reset();
          }
        }
        if (hudless_texture_ref) {
          // This slot was last read by the paint that used the same command allocator, which has
          // completed.
          const u32 hudless_view_slot =
              static_cast<u32>(current_paint_submission % command_allocator_count);
          paint_context_.hudless_guest_output_paint_refs[hudless_view_slot] =
              guest_output_hudless_resource;
          D3D12_SHADER_RESOURCE_VIEW_DESC hudless_srv_desc = {};
          hudless_srv_desc.Format = kGuestOutputFormat;
          hudless_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
          hudless_srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
          hudless_srv_desc.Texture2D.MipLevels = 1;
          const UINT hudless_view_index =
              static_cast<UINT>(PaintContext::kViewIndexHudlessGuestOutput0SRV + hudless_view_slot);
          device->CreateShaderResourceView(
              guest_output_hudless_resource.Get(), &hudless_srv_desc,
              provider_.OffsetViewDescriptor(view_heap_cpu_start, hudless_view_index));
          hudless_texture = hudless_texture_ref.Get();
          D3D12_RESOURCE_BARRIER hudless_barrier;
          hudless_barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
          hudless_barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
          hudless_barrier.Transition.pResource = hudless_texture;
          hudless_barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
          hudless_barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
          hudless_barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
          command_list->ResourceBarrier(1, &hudless_barrier);
          paint_effects(hudless_view_index, hudless_texture, hudless_rtv);
          if (guest_output_flow.letterbox_clear_rectangle_count) {
            D3D12_RECT hudless_clear_rectangles[GuestOutputPaintFlow::kMaxClearRectangles];
            for (size_t i = 0; i < guest_output_flow.letterbox_clear_rectangle_count; ++i) {
              const GuestOutputPaintFlow::ClearRectangle& rectangle =
                  guest_output_flow.letterbox_clear_rectangles[i];
              hudless_clear_rectangles[i].left = static_cast<LONG>(rectangle.x);
              hudless_clear_rectangles[i].top = static_cast<LONG>(rectangle.y);
              hudless_clear_rectangles[i].right =
                  static_cast<LONG>(rectangle.x) + static_cast<LONG>(rectangle.width);
              hudless_clear_rectangles[i].bottom =
                  static_cast<LONG>(rectangle.y) + static_cast<LONG>(rectangle.height);
            }
            command_list->ClearRenderTargetView(
                hudless_rtv, kBackBufferClearColor,
                static_cast<UINT>(guest_output_flow.letterbox_clear_rectangle_count),
                hudless_clear_rectangles);
          }
          hudless_barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
          hudless_barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
          command_list->ResourceBarrier(1, &hudless_barrier);
        }
      }
    }
  }

  // Read the completed submission after the guest output waits above so it is current.
  UINT64 completed_paint_submission =
      paint_context_.paint_submission_tracker.GetCompletedSubmission();
  for (std::pair<UINT64, Microsoft::WRL::ComPtr<ID3D12Resource>>& guest_output_resource_paint_ref :
       paint_context_.guest_output_resource_paint_refs) {
    if (!guest_output_resource_paint_ref.second ||
        guest_output_resource_paint_ref.second == guest_output_resource) {
      continue;
    }
    if (completed_paint_submission >= guest_output_resource_paint_ref.first) {
      guest_output_resource_paint_ref.second.Reset();
    }
  }

  if (!back_buffer_acquired) {
    D3D12_RESOURCE_BARRIER barrier_present_to_rtv;
    barrier_present_to_rtv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier_present_to_rtv.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier_present_to_rtv.Transition.pResource = back_buffer;
    barrier_present_to_rtv.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier_present_to_rtv.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    barrier_present_to_rtv.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    command_list->ResourceBarrier(1, &barrier_present_to_rtv);
    back_buffer_acquired = true;
  }

  if (back_buffer_clear_needed) {
    command_list->ClearRenderTargetView(back_buffer_rtv, kBackBufferClearColor, 0, nullptr);
    back_buffer_clear_needed = false;
  }

  if (execute_ui_drawers) {
    if (!back_buffer_bound) {
      command_list->OMSetRenderTargets(1, &back_buffer_rtv, TRUE, nullptr);
      back_buffer_bound = true;
    }
    D3D12OverlayDrawContext ui_draw_context(*this, paint_context_.swap_chain_width,
                                            paint_context_.swap_chain_height, command_list,
                                            ui_submission_tracker_.GetCurrentSubmission(),
                                            ui_submission_tracker_.GetCompletedSubmission());
    ExecuteOverlayLayersFromUIThread(ui_draw_context);
  }

  D3D12_RESOURCE_BARRIER barrier_rtv_to_present;
  barrier_rtv_to_present.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier_rtv_to_present.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  barrier_rtv_to_present.Transition.pResource = back_buffer;
  barrier_rtv_to_present.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  barrier_rtv_to_present.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
  barrier_rtv_to_present.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
  command_list->ResourceBarrier(1, &barrier_rtv_to_present);

  command_list->Close();
  ID3D12CommandList* execute_command_list = command_list;
  provider_.GetDirectQueue()->ExecuteCommandLists(1, &execute_command_list);
  if (execute_ui_drawers) {
    ui_submission_tracker_.NextSubmission();
  }
  paint_context_.paint_submission_tracker.NextSubmission();
  const PresentSync present_sync =
      ChoosePresentSync(GetPaintConnectionVsync(), paint_context_.swap_chain_allows_tearing);
  UINT present_flags = 0;
  if (present_sync.sync_interval == 0) {
    present_flags =
        DXGI_PRESENT_RESTART | (present_sync.allow_tearing ? DXGI_PRESENT_ALLOW_TEARING : 0);
  }
  HRESULT present_result =
      paint_context_.frame_generation
          ? paint_context_.frame_generation->ConfigureAndPresent(
                paint_context_.swap_chain.Get(), generation_rect_x, generation_rect_y,
                generation_rect_width, generation_rect_height, hudless_texture,
                present_sync.sync_interval, present_flags)
          : paint_context_.swap_chain->Present(present_sync.sync_interval, present_flags);
  // Present may enqueue work internally even when it fails.
  paint_context_.present_submission_tracker.NextSubmission();
  switch (present_result) {
    case DXGI_ERROR_DEVICE_REMOVED:
      return PaintResult::kGPULostExternally;
    case DXGI_ERROR_DEVICE_RESET:
      return PaintResult::kGPULostResponsible;
    default:
      return SUCCEEDED(present_result) ? PaintResult::kPresented : PaintResult::kNotPresented;
  }
}

bool D3D12Presenter::InitializeSurfaceIndependent() {
  {
    Microsoft::WRL::ComPtr<IDXGIFactory5> dxgi_factory_5;
    if (SUCCEEDED(provider_.GetDXGIFactory()->QueryInterface(IID_PPV_ARGS(&dxgi_factory_5)))) {
      BOOL tearing_feature_data;
      dxgi_supports_tearing_ = SUCCEEDED(dxgi_factory_5->CheckFeatureSupport(
                                   DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing_feature_data,
                                   sizeof(tearing_feature_data))) &&
                               tearing_feature_data;
    }
  }

  ID3D12Device* device = provider_.GetDevice();

  D3D12_ROOT_PARAMETER
  guest_output_paint_root_parameters[static_cast<UINT>(GuestOutputPaintRootParameter::kCount)];
  D3D12_DESCRIPTOR_RANGE guest_output_paint_root_descriptor_range_source;
  guest_output_paint_root_descriptor_range_source.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  guest_output_paint_root_descriptor_range_source.NumDescriptors = 1;
  guest_output_paint_root_descriptor_range_source.BaseShaderRegister = 0;
  guest_output_paint_root_descriptor_range_source.RegisterSpace = 0;
  guest_output_paint_root_descriptor_range_source.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& guest_output_paint_root_parameter_source =
        guest_output_paint_root_parameters[static_cast<UINT>(
            GuestOutputPaintRootParameter::kSource)];
    guest_output_paint_root_parameter_source.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    guest_output_paint_root_parameter_source.DescriptorTable.NumDescriptorRanges = 1;
    guest_output_paint_root_parameter_source.DescriptorTable.pDescriptorRanges =
        &guest_output_paint_root_descriptor_range_source;
    guest_output_paint_root_parameter_source.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  }
  {
    D3D12_ROOT_PARAMETER& guest_output_paint_root_parameter_rect =
        guest_output_paint_root_parameters[static_cast<UINT>(
            GuestOutputPaintRootParameter::kRectangle)];
    guest_output_paint_root_parameter_rect.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    guest_output_paint_root_parameter_rect.Constants.ShaderRegister = 0;
    guest_output_paint_root_parameter_rect.Constants.RegisterSpace = 0;
    guest_output_paint_root_parameter_rect.Constants.Num32BitValues =
        sizeof(GuestOutputPaintRectangleConstants) / sizeof(u32);
    guest_output_paint_root_parameter_rect.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
  }
  D3D12_ROOT_PARAMETER& guest_output_paint_root_parameter_effect_constants =
      guest_output_paint_root_parameters[static_cast<UINT>(
          GuestOutputPaintRootParameter::kEffectConstants)];
  guest_output_paint_root_parameter_effect_constants.ParameterType =
      D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  guest_output_paint_root_parameter_effect_constants.Constants.ShaderRegister = 0;
  guest_output_paint_root_parameter_effect_constants.Constants.RegisterSpace = 0;
  guest_output_paint_root_parameter_effect_constants.ShaderVisibility =
      D3D12_SHADER_VISIBILITY_PIXEL;
  D3D12_STATIC_SAMPLER_DESC guest_output_paint_root_sampler;
  guest_output_paint_root_sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  guest_output_paint_root_sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  guest_output_paint_root_sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  guest_output_paint_root_sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  guest_output_paint_root_sampler.MipLODBias = 0.0f;
  guest_output_paint_root_sampler.MaxAnisotropy = 1;
  guest_output_paint_root_sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  guest_output_paint_root_sampler.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK;
  guest_output_paint_root_sampler.MinLOD = 0.0f;
  guest_output_paint_root_sampler.MaxLOD = 0.0f;
  guest_output_paint_root_sampler.ShaderRegister = 0;
  guest_output_paint_root_sampler.RegisterSpace = 0;
  guest_output_paint_root_sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  D3D12_ROOT_SIGNATURE_DESC guest_output_paint_root_signature_desc;
  guest_output_paint_root_signature_desc.NumParameters =
      static_cast<UINT>(GuestOutputPaintRootParameter::kCount);
  guest_output_paint_root_signature_desc.pParameters = guest_output_paint_root_parameters;
  guest_output_paint_root_signature_desc.NumStaticSamplers = 1;
  guest_output_paint_root_signature_desc.pStaticSamplers = &guest_output_paint_root_sampler;
  guest_output_paint_root_signature_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  guest_output_paint_root_parameter_effect_constants.Constants.Num32BitValues =
      sizeof(BilinearConstants) / sizeof(u32);
  {
    ID3D12RootSignature* guest_output_paint_root_signature =
        objects::CreateRootSignature(provider_, guest_output_paint_root_signature_desc);
    if (!guest_output_paint_root_signature) {
      REXUI_FAIL(false,
                 "D3D12Presenter: Failed to create the guest output bilinear "
                 "filtering presentation root signature");
    }
    *(guest_output_paint_root_signatures_[kGuestOutputPaintRootSignatureIndexBilinear]
          .ReleaseAndGetAddressOf()) = guest_output_paint_root_signature;
  }
  // FSR EASU samples bilinearly too, the CAS and RCAS passes only load texels.
  struct FfxRootSignature {
    GuestOutputPaintRootSignatureIndex index;
    UINT constants_size;
    bool needs_sampler;
    const char* name;
  };
  const FfxRootSignature ffx_root_signatures[] = {
      {kGuestOutputPaintRootSignatureIndexFsrEasu, sizeof(FsrEasuConstants), true,
       "AMD FidelityFX FSR EASU"},
      {kGuestOutputPaintRootSignatureIndexFsrRcas, sizeof(FsrRcasConstants), false,
       "AMD FidelityFX FSR RCAS"},
      {kGuestOutputPaintRootSignatureIndexCasSharpen, sizeof(CasSharpenConstants), false,
       "AMD FidelityFX CAS"},
      {kGuestOutputPaintRootSignatureIndexCasResample, sizeof(CasResampleConstants), false,
       "resampling AMD FidelityFX CAS"},
  };
  for (const FfxRootSignature& ffx_root_signature : ffx_root_signatures) {
    guest_output_paint_root_signature_desc.NumStaticSamplers =
        ffx_root_signature.needs_sampler ? 1 : 0;
    guest_output_paint_root_parameter_effect_constants.Constants.Num32BitValues =
        ffx_root_signature.constants_size / sizeof(u32);
    ID3D12RootSignature* guest_output_paint_root_signature =
        objects::CreateRootSignature(provider_, guest_output_paint_root_signature_desc);
    if (!guest_output_paint_root_signature) {
      REXUI_FAIL(false, "D3D12Presenter: Failed to create the guest output {} root signature",
                 ffx_root_signature.name);
    }
    *(guest_output_paint_root_signatures_[ffx_root_signature.index].ReleaseAndGetAddressOf()) =
        guest_output_paint_root_signature;
  }

  auto guest_output_paint_pipeline_desc = objects::BuildGraphicsPipelineStateDesc();
  guest_output_paint_pipeline_desc.VS.pShaderBytecode = shaders::kGuestOutputTriangleStripRectVS;
  guest_output_paint_pipeline_desc.VS.BytecodeLength =
      sizeof(shaders::kGuestOutputTriangleStripRectVS);
  guest_output_paint_pipeline_desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
      D3D12_COLOR_WRITE_ENABLE_ALL;
  guest_output_paint_pipeline_desc.SampleMask = UINT_MAX;
  guest_output_paint_pipeline_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  guest_output_paint_pipeline_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  guest_output_paint_pipeline_desc.RasterizerState.DepthClipEnable = TRUE;
  guest_output_paint_pipeline_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  guest_output_paint_pipeline_desc.NumRenderTargets = 1;
  guest_output_paint_pipeline_desc.SampleDesc.Count = 1;
  for (size_t i = 0; i < static_cast<size_t>(GuestOutputPaintEffect::kCount); ++i) {
    GuestOutputPaintEffect guest_output_paint_effect = static_cast<GuestOutputPaintEffect>(i);
    switch (guest_output_paint_effect) {
      case GuestOutputPaintEffect::kBilinear:
        guest_output_paint_pipeline_desc.PS.pShaderBytecode = shaders::kGuestOutputBilinearPS;
        guest_output_paint_pipeline_desc.PS.BytecodeLength =
            sizeof(shaders::kGuestOutputBilinearPS);
        break;
      case GuestOutputPaintEffect::kBilinearDither:
        guest_output_paint_pipeline_desc.PS.pShaderBytecode = shaders::kGuestOutputBilinearDitherPS;
        guest_output_paint_pipeline_desc.PS.BytecodeLength =
            sizeof(shaders::kGuestOutputBilinearDitherPS);
        break;
#define REX_GUEST_OUTPUT_PS(effect_name, bytecode)                                  \
  case GuestOutputPaintEffect::effect_name:                                         \
    guest_output_paint_pipeline_desc.PS.pShaderBytecode = shaders::bytecode;        \
    guest_output_paint_pipeline_desc.PS.BytecodeLength = sizeof(shaders::bytecode); \
    break;
        REX_GUEST_OUTPUT_PS(kCasSharpen, kGuestOutputFFXCASSharpenPS)
        REX_GUEST_OUTPUT_PS(kCasSharpenDither, kGuestOutputFFXCASSharpenDitherPS)
        REX_GUEST_OUTPUT_PS(kCasResample, kGuestOutputFFXCASResamplePS)
        REX_GUEST_OUTPUT_PS(kCasResampleDither, kGuestOutputFFXCASResampleDitherPS)
        REX_GUEST_OUTPUT_PS(kFsrEasu, kGuestOutputFFXFSREASUPS)
        REX_GUEST_OUTPUT_PS(kFsrRcas, kGuestOutputFFXFSRRCASPS)
        REX_GUEST_OUTPUT_PS(kFsrRcasDither, kGuestOutputFFXFSRRCASDitherPS)
#undef REX_GUEST_OUTPUT_PS
      default:
        continue;
    }
    guest_output_paint_pipeline_desc.pRootSignature =
        guest_output_paint_root_signatures_[GetGuestOutputPaintRootSignatureIndex(
                                                guest_output_paint_effect)]
            .Get();
    if (CanGuestOutputPaintEffectBeFinal(guest_output_paint_effect)) {
      guest_output_paint_pipeline_desc.RTVFormats[0] = kSwapChainFormat;
      if (FAILED(device->CreateGraphicsPipelineState(
              &guest_output_paint_pipeline_desc,
              IID_PPV_ARGS(&guest_output_paint_pipelines_[i])))) {
        REXUI_FAIL(false,
                   "D3D12Presenter: Failed to create the guest output painting "
                   "pipeline for effect {} writing to a swap chain buffer",
                   i);
      }
    }
    if (CanGuestOutputPaintEffectBeIntermediate(guest_output_paint_effect)) {
      guest_output_paint_pipeline_desc.RTVFormats[0] = kGuestOutputIntermediateFormat;
      if (FAILED(device->CreateGraphicsPipelineState(
              &guest_output_paint_pipeline_desc,
              IID_PPV_ARGS(&guest_output_paint_intermediate_pipelines_[i])))) {
        REXUI_FAIL(false,
                   "D3D12Presenter: Failed to create the guest output painting "
                   "pipeline for effect {} writing to an intermediate image",
                   i);
      }
    }
  }

  ID3D12CommandQueue* direct_queue = provider_.GetDirectQueue();

  if (!paint_context_.paint_submission_tracker.Initialize(device, direct_queue) ||
      !paint_context_.present_submission_tracker.Initialize(device, direct_queue)) {
    return false;
  }

  for (Microsoft::WRL::ComPtr<ID3D12CommandAllocator>& paint_command_allocator_ref :
       paint_context_.command_allocators) {
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                              IID_PPV_ARGS(&paint_command_allocator_ref)))) {
      REXUI_FAIL(false,
                 "D3D12Presenter: Failed to create a command allocator for drawing to "
                 "a swap chain");
    }
  }
  if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                       paint_context_.command_allocators[0].Get(), nullptr,
                                       IID_PPV_ARGS(&paint_context_.command_list)))) {
    REXUI_FAIL(false,
               "D3D12Presenter: Failed to create the command list for drawing to a "
               "swap chain");
  }
  // Command lists are created open, so close it before the first Reset.
  paint_context_.command_list->Close();

  D3D12_DESCRIPTOR_HEAP_DESC rtv_heap_desc;
  rtv_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  rtv_heap_desc.NumDescriptors = PaintContext::kRTVCount;
  rtv_heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
  rtv_heap_desc.NodeMask = 0;
  if (FAILED(
          device->CreateDescriptorHeap(&rtv_heap_desc, IID_PPV_ARGS(&paint_context_.rtv_heap)))) {
    REXUI_FAIL(false,
               "D3D12Presenter: Failed to create an RTV descriptor heap with {} "
               "descriptors",
               rtv_heap_desc.NumDescriptors);
  }

  D3D12_DESCRIPTOR_HEAP_DESC view_heap_desc;
  view_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  view_heap_desc.NumDescriptors = PaintContext::kViewCount;
  view_heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  view_heap_desc.NodeMask = 0;
  if (FAILED(
          device->CreateDescriptorHeap(&view_heap_desc, IID_PPV_ARGS(&paint_context_.view_heap)))) {
    REXUI_FAIL(false,
               "D3D12Presenter: Failed to create a shader visible CBV/SRV/UAV "
               "descriptor heap with {} descriptors",
               view_heap_desc.NumDescriptors);
  }

  if (!guest_output_resource_refresher_submission_tracker_.Initialize(device, direct_queue)) {
    return false;
  }

  if (!ui_submission_tracker_.Initialize(device, direct_queue)) {
    return false;
  }

  return InitializeCommonSurfaceIndependent();
}

}  // namespace rex::gpu::d3d12
