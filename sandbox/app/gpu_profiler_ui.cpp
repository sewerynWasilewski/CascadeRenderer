#include "gpu_profiler_ui.h"

#include <imgui.h>
#include <algorithm>
#include <cstdio>

namespace {
constexpr float kGraphHeight = 140.0f;
constexpr float kLegendWidth = 160.0f;
constexpr float kYAxisMinMs  = 1.0f;
constexpr float kYAxisMaxMs  = 100.0f;
constexpr u32   kXWindowMin  = 10;

constexpr ImU32 kPalette[] = {
  IM_COL32(220, 90, 90, 255), IM_COL32(90, 170, 220, 255), IM_COL32(120, 200, 120, 255),
  IM_COL32(230, 200, 90, 255), IM_COL32(170, 120, 220, 255), IM_COL32(90, 220, 200, 255),
  IM_COL32(220, 140, 90, 255), IM_COL32(150, 150, 150, 255),
};
} // namespace

void pushGpuHistorySample(GpuHistory& history, const std::vector<RGPassTiming>& timings, float cpuMs) {
  if (history.paused) return;

  if (history.passNames.empty() && !timings.empty()) {
    for (const RGPassTiming& t : timings) history.passNames.push_back(t.name);
    history.passValues.resize(history.passNames.size());
  }

  for (size_t p = 0; p < timings.size() && p < history.passValues.size(); p++)
    history.passValues[p][history.writeIndex] = timings[p].gpuTimeMs;
  history.cpuValues[history.writeIndex] = cpuMs;

  history.writeIndex  = (history.writeIndex + 1) % kGpuHistoryCapacity;
  history.sampleCount = std::min(history.sampleCount + 1, kGpuHistoryCapacity);
}

void renderGpuHistoryGraph(GpuHistory& history) {
  // ImGui::SliderFloat("Y scale", &history.yAxisMaxMs, kYAxisMinMs, kYAxisMaxMs, "%.2f ms");
  // history.yAxisMaxMs = std::clamp(history.yAxisMaxMs, kYAxisMinMs, kYAxisMaxMs);

  // int visibleSamples = static_cast<int>(history.visibleSamples);
  // ImGui::SliderInt("X window", &visibleSamples, static_cast<int>(kXWindowMin), static_cast<int>(kGpuHistoryCapacity));
  // history.visibleSamples = static_cast<u32>(std::clamp(visibleSamples, static_cast<int>(kXWindowMin), static_cast<int>(kGpuHistoryCapacity)));

  ImGui::Checkbox("Paused", &history.paused);
  ImGui::SameLine();
  ImGui::Checkbox("Show CPU time", &history.showCpuTime);

  const float totalWidth  = ImGui::GetContentRegionAvail().x;
  const float canvasWidth = std::max(totalWidth - kLegendWidth - ImGui::GetStyle().ItemSpacing.x, 40.0f);

  ImGui::BeginGroup();
  const ImVec2 canvasPos  = ImGui::GetCursorScreenPos();
  const ImVec2 canvasSize = ImVec2(canvasWidth, kGraphHeight);
  ImGui::InvisibleButton("##gpu_history_canvas", canvasSize);
  ImDrawList* drawList = ImGui::GetWindowDrawList();

  drawList->AddRectFilled(canvasPos, ImVec2(canvasPos.x + canvasSize.x, canvasPos.y + canvasSize.y), IM_COL32(20, 20, 20, 255));

  auto yForMs = [&](float ms) { return canvasPos.y + canvasSize.y * (1.0f - ms / history.yAxisMaxMs); };
  for (float ms : { history.yAxisMaxMs * 0.5f, history.yAxisMaxMs }) {
    const float y = yForMs(ms);
    drawList->AddLine(ImVec2(canvasPos.x, y), ImVec2(canvasPos.x + canvasSize.x, y), IM_COL32(130, 130, 70, 180));
    char label[32];
    std::snprintf(label, sizeof(label), "%.2fms", ms);
    drawList->AddText(ImVec2(canvasPos.x + 2.0f, y + 2.0f), IM_COL32(200, 200, 140, 220), label);
  }

  const u32 n = std::min(history.sampleCount, history.visibleSamples);
  float minTotal = -1.0f, maxTotal = 0.0f, sumTotal = 0.0f;
  const float barWidth = canvasSize.x / static_cast<float>(history.visibleSamples);
  if (n > 0 && !history.passValues.empty()) {
    for (u32 i = 0; i < n; i++) {
      const u32 slot = (history.writeIndex + kGpuHistoryCapacity - n + i) % kGpuHistoryCapacity;
      const float x0 = canvasPos.x + barWidth * static_cast<float>(history.visibleSamples - n + i);
      const float x1 = x0 + barWidth;
      float yCursor = canvasPos.y + canvasSize.y;
      float frameTotal = 0.0f;
      for (size_t p = 0; p < history.passValues.size(); p++) {
        const float v = history.passValues[p][slot];
        frameTotal += v;
        const float h = canvasSize.y * (v / history.yAxisMaxMs);
        const float yTop = yCursor - h;
        drawList->AddRectFilled(ImVec2(x0, yTop), ImVec2(x1, yCursor), kPalette[p % IM_ARRAYSIZE(kPalette)]);
        yCursor = yTop;
      }
      sumTotal += frameTotal;
      maxTotal = std::max(maxTotal, frameTotal);
      minTotal = (minTotal < 0.0f) ? frameTotal : std::min(minTotal, frameTotal);
    }
  }

  if (history.showCpuTime && n > 0) {
    ImVec2 prev;
    for (u32 i = 0; i < n; i++) {
      const u32 slot = (history.writeIndex + kGpuHistoryCapacity - n + i) % kGpuHistoryCapacity;
      const float cx = canvasPos.x + barWidth * (static_cast<float>(history.visibleSamples - n + i) + 0.5f);
      const ImVec2 point(cx, yForMs(history.cpuValues[slot]));
      if (i > 0) drawList->AddLine(prev, point, IM_COL32(240, 240, 240, 230), 1.5f);
      prev = point;
    }
  }
  ImGui::EndGroup();

  ImGui::SameLine();
  ImGui::BeginGroup();
  for (size_t p = 0; p < history.passNames.size(); p++) {
    const float lastValue = history.sampleCount > 0
      ? history.passValues[p][(history.writeIndex + kGpuHistoryCapacity - 1) % kGpuHistoryCapacity]
      : 0.0f;
    ImGui::ColorButton(("##legend" + std::to_string(p)).c_str(),
      ImGui::ColorConvertU32ToFloat4(kPalette[p % IM_ARRAYSIZE(kPalette)]),
      ImGuiColorEditFlags_NoTooltip, ImVec2(12.0f, 12.0f));
    ImGui::SameLine();
    ImGui::Text("%s: %.3f ms", history.passNames[p].c_str(), lastValue);
  }

  if (history.showCpuTime) {
    const float lastCpu = history.sampleCount > 0
      ? history.cpuValues[(history.writeIndex + kGpuHistoryCapacity - 1) % kGpuHistoryCapacity]
      : 0.0f;
    ImGui::ColorButton("##legend_cpu", ImGui::ColorConvertU32ToFloat4(IM_COL32(240, 240, 240, 230)),
      ImGuiColorEditFlags_NoTooltip, ImVec2(12.0f, 12.0f));
    ImGui::SameLine();
    ImGui::Text("CPU: %.3f ms", lastCpu);
  }
  ImGui::Dummy(ImVec2(0.0f, 4.0f));
  if (n > 0) {
    ImGui::Text("Max %.3fms", maxTotal);
    ImGui::Text("Min %.3fms", minTotal);
    ImGui::Text("Ave %.3fms", sumTotal / static_cast<float>(n));
  }
  ImGui::EndGroup();
}
