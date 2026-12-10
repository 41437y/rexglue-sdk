/**
 * @file        gpu/xenos/host/d3d12/d3d12_settings.h
 * @brief       Settings of the Direct3D 12 driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/setting.h>
#include <rex/types.h>

namespace rex::gpu::d3d12 {

/** The gpu.d3d12 settings. The D3D12 graphics driver owns one. */
class D3D12Settings : public SettingOwner {
 public:
  D3D12Settings() : SettingOwner("gpu.d3d12") {}

  REX_SETTING(i32, adapter, -1, "Adapter index, -1 picks the first hardware adapter, -2 picks WARP",
              Range{-2, 15}, kInitOnly);
  REX_SETTING(bool, debug_markers, false,
              "Insert debug markers into GPU command streams for tools like PIX and RenderDoc. "
              "Turns on when RenderDoc is detected");
  REX_SETTING(bool, temporal_jitter, false,
              "Shift scene draws by a sub-pixel amount that changes every guest frame (Halton 2,3), "
              "for temporal upscalers such as DLSS. Only draws with a depth test and a viewport at "
              "least temporal_jitter_min_width guest pixels wide are shifted");
  REX_SETTING(i32, temporal_jitter_min_width, 1100,
              "Narrowest guest viewport, in unscaled pixels, that counts as the main scene for "
              "temporal_jitter (shadow maps and reflections are smaller)",
              Range{1, 8192});
  REX_SETTING(f64, temporal_jitter_fixed_x, 0.0,
              "Diagnostic: shift the jittered draws by this many pixels to the right, every frame, "
              "instead of the jitter sequence", Range{-16.0, 16.0}, kNoSave);
  REX_SETTING(f64, temporal_jitter_fixed_y, 0.0,
              "Diagnostic: shift the jittered draws by this many pixels down, every frame, instead "
              "of the jitter sequence", Range{-16.0, 16.0}, kNoSave);
  REX_SETTING(bool, temporal_jitter_msaa_only, false,
              "Jitter only draws to multisampled render targets: for titles that render a depth "
              "pre-pass without MSAA, so that what is computed from that depth (shadows) does not "
              "change every frame");
  REX_SETTING(std::string, temporal_jitter_exclude_shaders, "",
              "Microcode hashes (16 hex digits, separated by commas) of vertex or pixel shaders "
              "whose draws are not jittered, such as full screen passes that read the jittered "
              "depth and must stay aligned with it");
  REX_SETTING(i32, renderdoc_capture_in_frames, 0,
              "With RenderDoc attached, capture one whole guest frame after this many guest frames. "
              "Each new value arms one capture, 0 does nothing",
              Range{0, 100000}, kNoSave);
  REX_SETTING(i32, trace_memory_in_frames, 0,
              "After this many guest frames, log every resolve, texture load and CPU upload of "
              "guest memory during two guest frames, to find where a texture comes from. Each new "
              "value arms one trace, 0 does nothing",
              Range{0, 100000}, kNoSave);
  REX_SETTING(std::string, dlss, "off",
              "NVIDIA DLSS on the image of the draw named by dlss_after_pixel_shader: off, dlaa "
              "(anti-aliasing at the render resolution), or upscale (from the render resolution to "
              "the size of the game image on screen, the HUD kept from the title; dlaa when the "
              "screen is not larger). Needs an NVIDIA RTX GPU and a build with DLSS. Turns on "
              "temporal_jitter");
  REX_SETTING(std::string, frame_generation, "off",
              "Frame generation: off, or fsr (AMD FSR frame generation, any recent GPU; needs "
              "amd_fidelityfx_loader_dx12.dll and amd_fidelityfx_framegeneration_dx12.dll next to "
              "the executable). Applies when the swap chain is created, at the next launch",
              kRequiresRestart);
  REX_SETTING(std::string, frame_generation_status, "",
              "Written by the driver, for menus: available, not_installed (the AMD DLLs are not "
              "next to the executable) or failed",
              kNoSave);
  REX_SETTING(i32, frame_generation_generated_percent, 0,
              "Written by the driver, for frame counters: share of the presents of the last "
              "second followed by a generated frame (0 to 100)",
              kNoSave);
  REX_SETTING(bool, frame_generation_debug, false,
              "Draw AMD's frame generation debug lines (tearing and pacing) on the image", kNoSave);
  REX_SETTING(std::string, frame_generation_camera_vertex_shader, "",
              "Vertex shader hash (16 hex digits) of a draw whose float constants hold the "
              "current view-projection matrix, for the camera that frame generation asks for; "
              "several entries separated by commas, each HASH, HASH:CURRENT or "
              "HASH:CURRENT:PREVIOUS with the first float constant of the current and of the "
              "previous frame's matrix (CURRENT defaults to frame_generation_camera_constant)");
  REX_SETTING(f64, dlss_motion_saturated, 0.0,
              "Title motion vectors at least this far from dlss_motion_bias (in texture units) "
              "are taken as cut at the most the texture holds: there, the camera motion computed "
              "from the depth and the two matrices of frame_generation_camera_vertex_shader is "
              "used when larger. 0 turns this off",
              Range{0.0, 1.0});
  REX_SETTING(i32, frame_generation_camera_constant, 0,
              "First of the 4 float constants (rows, row vectors) of that matrix in that vertex "
              "shader, 0 for none", Range{0, 252});
  REX_SETTING(f64, dlss_output_scale, 0.0,
              "With dlss = upscale: output size as a factor of the render resolution (1 to 3), or "
              "0 for the size of the game image on screen", Range{0.0, 3.0});
  REX_SETTING(f64, dlss_hud_threshold, 0.012,
              "With dlss = upscale: largest difference of a color channel (0 to 1) between the "
              "final image and the scene that DLSS received for a pixel to count as scene, not HUD",
              Range{0.0, 1.0});
  REX_SETTING(std::string, dlss_status, "",
              "Written by the driver, for menus: available, needs_driver (DLSS needs a newer "
              "NVIDIA driver), not_installed (nvngx_dlss.dll is not next to the executable), "
              "unavailable (not an NVIDIA RTX GPU) or not_built (the build has no DLSS)",
              kNoSave);
  REX_SETTING(std::string, dlss_after_pixel_shader, "",
              "Microcode hash (16 hex digits) of the pixel shader of the guest draw after which "
              "DLSS and frame generation run, on its first color render target, once per guest "
              "frame; several hashes separated by commas when the title has variants of that draw");
  REX_SETTING(i32, dlss_depth_fetch, -1,
              "Texture fetch constant of that draw that holds the scene depth", Range{-1, 31});
  REX_SETTING(std::string, dlss_depth_pixel_shader, "",
              "When the draw after which DLSS runs does not always read the depth: microcode hash "
              "of the pixel shader of an earlier draw of the frame that does; its depth is copied "
              "there and used instead");
  REX_SETTING(i32, dlss_depth_pixel_shader_fetch, 0,
              "Texture fetch constant of the depth in the draw of dlss_depth_pixel_shader",
              Range{0, 31});
  REX_SETTING(i32, dlss_motion_fetch, -1,
              "Texture fetch constant of that draw that holds the motion vectors", Range{-1, 31});
  REX_SETTING(bool, dlss_motion_swap_xy, false,
              "The motion vector texture holds the vertical motion in its first channel");
  REX_SETTING(f64, dlss_motion_bias, 0.0, "Value of a still pixel in the motion vector texture");
  REX_SETTING(f64, dlss_texture_lod_bias, 0.0,
              "With dlss = upscale: texture LOD bias of the scene draws added to the automatic one "
              "(log2 of render / output, -1 at 2x); negative is sharper, positive softer",
              Range{-2.0, 2.0});
  REX_SETTING(bool, dlss_motion_dead_zone, true,
              "8 bit motion vector textures centered on 0.5: take the two codes around it (127 and "
              "128) as no motion, as a still pixel lands on either by rounding");
  REX_SETTING(bool, dlss_motion_reject_extremes, true,
              "Take a motion vector texel with a channel at 0 or 1 (the clear value, where the "
              "title wrote no motion) as still rather than as the largest motion");
  REX_SETTING(f64, dlss_motion_scale_x, 1.0,
              "Horizontal pixels of motion toward the previous frame per unit of the texture above "
              "dlss_motion_bias, at the unscaled resolution");
  REX_SETTING(f64, dlss_motion_scale_y, 1.0,
              "Vertical pixels (down) of motion toward the previous frame per unit of the texture "
              "above dlss_motion_bias, at the unscaled resolution");
  REX_SETTING(bool, dlss_depth_inverted, false, "The depth is 1 near and 0 far");
  REX_SETTING(bool, dlss_jitter_negate, false, "Pass the opposite of the jitter to DLSS");
  REX_SETTING(f64, dlss_jitter_scale_x, 1.0,
              "Factor of the horizontal jitter passed to DLSS (after dlss_jitter_negate), to match "
              "its sign convention", Range{-4.0, 4.0});
  REX_SETTING(f64, dlss_jitter_scale_y, 1.0,
              "Factor of the vertical jitter passed to DLSS (after dlss_jitter_negate), to match "
              "its sign convention", Range{-4.0, 4.0});
  REX_SETTING(std::string, trace_shader_constants, "",
              "Shader microcode hashes (16 hex digits, separated by commas) whose float constants "
              "the memory trace logs, once per draw group");
  REX_SETTING(bool, bindless, true, "Use bindless resources where available", kRequiresRestart);
  REX_SETTING(bool, readback_memexport, false,
              "Read data written by memory export in shaders on the CPU");
  REX_SETTING(bool, readback_resolve, false, "Read render to texture results on the CPU");
  REX_SETTING(bool, submit_on_primary_buffer_end, true,
              "Submit command list when PM4 primary buffer ends");
  REX_SETTING(bool, dxbc_disasm, false, "Dump DXBC disassembly");
  REX_SETTING(bool, dxbc_disasm_dxilconv, false, "Dump DXIL conversion disassembly");
  REX_SETTING(i32, pipeline_creation_threads, -1,
              "Number of pipeline creation threads, -1 for auto", Range{-1, 32}, kRequiresRestart);
  REX_SETTING(bool, tessellation_wireframe, false, "Render tessellation as wireframe");
  REX_SETTING(bool, native_stencil_value_output, true, "Enable native stencil value output");
  REX_SETTING(bool, use_fuzzy_alpha_epsilon, false,
              "Use approximate compare for alpha test values to prevent flickering on NVIDIA "
              "graphics cards");
  REX_SETTING(bool, dxbc_switch, true, "Use switch statements in DXBC");
  REX_SETTING(bool, dxbc_source_map, false, "Generate source maps for DXBC");
  REX_SETTING(bool, draw_resolution_scaled_texture_offsets, true,
              "Scale texture offsets with draw resolution");
  REX_SETTING(bool, native_stencil_value_output_intel, false,
              "Native stencil value output for Intel");
  REX_SETTING(std::string, render_target_path, "",
              "Render target implementation path, empty chooses by the adapter",
              Allowed("", "rtv", "rov"), kInitOnly);
  REX_SETTING(bool, tiled_shared_memory, true, "Use tiled shared memory", kRequiresRestart);
  REX_SETTING(bool, allow_tearing, true, "Allow variable refresh rate and tearing");
  REX_SETTING(bool, debug, false, "Enable Direct3D 12 and DXGI debug layer", kInitOnly);
  REX_SETTING(bool, break_on_error, false, "Break on Direct3D 12 validation errors");
  REX_SETTING(bool, break_on_warning, false, "Break on Direct3D 12 validation warnings");
  REX_SETTING(i32, queue_priority, 1,
              "Graphics command queue priority, 0 for normal, 1 for high, 2 for realtime",
              Range{0, 2});
};

}  // namespace rex::gpu::d3d12
