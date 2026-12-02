#pragma once
#include "rg/RenderGraph.h"
#include <array>
#include <string>
#include <vector>

constexpr u32 kGpuHistoryCapacity = 200;

// Per-pass GPU time history, as a ring buffer per pass. Pass names/count are discovered
// from the first profiled frame and assumed stable (the graph's pass list doesn't change
// frame to frame - only the Present pass's source texture does).
struct GpuHistory {
  std::vector<std::string>                            passNames;
  std::vector<std::array<float, kGpuHistoryCapacity>>  passValues;
  std::array<float, kGpuHistoryCapacity>               cpuValues{}; // CPU time to record this frame's command buffer
  u32   writeIndex     = 0;
  u32   sampleCount    = 0;
  bool  paused         = false;
  bool  showCpuTime    = true;
  float yAxisMaxMs     = 12.0f;
  u32   visibleSamples = kGpuHistoryCapacity; // X-axis
};

void pushGpuHistorySample(GpuHistory& history, const std::vector<RGPassTiming>& timings, float cpuMs);

// Renders the stacked-bar GPU history graph plus its Y/X zoom sliders, right-hand legend,
// min/max/ave stats and the Paused checkbox into the current ImGui window.
void renderGpuHistoryGraph(GpuHistory& history);
