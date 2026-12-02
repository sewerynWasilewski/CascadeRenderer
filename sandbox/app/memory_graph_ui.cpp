#include "memory_graph_ui.h"

#include <imgui.h>
#include <algorithm>
#include <cstdio>
#include <set>
#include <vector>

namespace {
constexpr float kPoolLaneHeight = 160.0f;
constexpr float kExtLaneHeight  = 28.0f;
constexpr double kMiB = 1024.0 * 1024.0;

constexpr ImU32 kAliasedColor    = IM_COL32(231, 76, 60, 255);
constexpr ImU32 kNonAliasedColor = IM_COL32(136, 136, 136, 255);
constexpr ImU32 kExternalColor   = IM_COL32(74, 144, 217, 255);

const char* memTypeName(u32 memType) {
  switch (memType) {
    case 0:  return "GPU_ONLY";
    case 1:  return "CPU_TO_GPU";
    case 2:  return "GPU_TO_CPU";
    default: return "?";
  }
}
} // namespace

void renderMemoryGraph(const RenderGraph& rg) {
  const std::vector<RGResourceSnapshot> resources = rg.resourceSnapshot();
  if (resources.empty()) {
    ImGui::Text("No resources this frame.");
    return;
  }

  auto legendSwatch = [](const char* id, ImU32 color, const char* label) {
    ImGui::ColorButton(id, ImGui::ColorConvertU32ToFloat4(color), ImGuiColorEditFlags_NoTooltip, ImVec2(12.0f, 12.0f));
    ImGui::SameLine();
    ImGui::Text("%s", label);
    ImGui::SameLine();
  };
  legendSwatch("##legend_nonaliased", kNonAliasedColor, "transient");
  legendSwatch("##legend_aliased", kAliasedColor, "aliased");
  ImGui::ColorButton("##legend_external", ImGui::ColorConvertU32ToFloat4(kExternalColor), ImGuiColorEditFlags_NoTooltip, ImVec2(12.0f, 12.0f));
  ImGui::SameLine();
  ImGui::Text("external");

  // A transient resource is drawn red if its [offset, offset+size) range truly overlaps
  // another transient resource's - i.e. the two alias the same physical bytes at different,
  // non-overlapping points in the frame (see plan()'s free-list simulation and allocate()'s
  // own aliasing-barrier generation, which uses this same overlap test - not an exact
  // offset+size match, since a smaller resource can land anywhere inside a larger one's
  // freed range, not just at the identical range).
  std::set<const RGResourceSnapshot*> aliasedSet;
  for (size_t i = 0; i < resources.size(); i++) {
    if (resources[i].type != RG_RESOURCE_TRANSIENT) continue;
    for (size_t j = i + 1; j < resources.size(); j++) {
      if (resources[j].type != RG_RESOURCE_TRANSIENT) continue;
      if (resources[i].memory_type != resources[j].memory_type) continue;
      const u64 aStart = resources[i].offset, aEnd = aStart + resources[i].size;
      const u64 bStart = resources[j].offset, bEnd = bStart + resources[j].size;
      if (aStart < bEnd && bStart < aEnd) {
        aliasedSet.insert(&resources[i]);
        aliasedSet.insert(&resources[j]);
      }
    }
  }

  for (u32 memType = 0; memType <= MAX_RHI_MEMORY_TYPE_INDEX; memType++) {
    std::vector<const RGResourceSnapshot*> pool, ext;
    for (const RGResourceSnapshot& r : resources) {
      if (r.memory_type != memType) continue;
      if (r.type == RG_RESOURCE_TRANSIENT) pool.push_back(&r);
      else if (r.type == RG_RESOURCE_EXTERNAL) ext.push_back(&r);
    }
    if (pool.empty() && ext.empty()) continue;

    u32 maxPass = 0;
    for (auto* r : pool) maxPass = std::max(maxPass, r->last_pass);
    for (auto* r : ext)  maxPass = std::max(maxPass, r->last_pass);
    maxPass += 1;

    const u64 poolBytes = std::max<u64>(rg.memoryPoolSize(memType), 1);
    double extBytes = 0.0;
    for (auto* r : ext) extBytes += static_cast<double>(r->byte_size);

    ImGui::Text("%s  (%.2f / %.2f MiB)", memTypeName(memType),
      [&] { u64 used = 0; for (auto* r : pool) used = std::max(used, r->offset + r->size); return used; }() / kMiB,
      poolBytes / kMiB);
    ImGui::TextDisabled("Y: heap offset (MiB)   X: pass index");

    constexpr float kYAxisLabelWidth = 56.0f;
    constexpr float kXAxisLabelsHeight = 16.0f;

    const float extLaneHeight = ext.empty() ? 0.0f : kExtLaneHeight;
    const ImVec2 originPos  = ImGui::GetCursorScreenPos();
    const ImVec2 canvasPos  = ImVec2(originPos.x + kYAxisLabelWidth, originPos.y);
    const ImVec2 canvasSize = ImVec2(ImGui::GetContentRegionAvail().x - kYAxisLabelWidth, kPoolLaneHeight + extLaneHeight);
    ImGui::InvisibleButton(("##mem_canvas" + std::to_string(memType)).c_str(),
      ImVec2(canvasSize.x + kYAxisLabelWidth, canvasSize.y + kXAxisLabelsHeight));
    ImDrawList* dl = ImGui::GetWindowDrawList();

    dl->AddRectFilled(canvasPos, ImVec2(canvasPos.x + canvasSize.x, canvasPos.y + canvasSize.y), IM_COL32(20, 20, 20, 255));

    const float poolTop    = canvasPos.y + extLaneHeight;
    const float poolBottom = canvasPos.y + canvasSize.y;
    dl->AddLine(ImVec2(canvasPos.x, poolTop), ImVec2(canvasPos.x + canvasSize.x, poolTop), IM_COL32(85, 85, 85, 200));

    auto xForPass = [&](u32 pass) { return canvasPos.x + canvasSize.x * (static_cast<float>(pass) / static_cast<float>(maxPass)); };
    // 0 at the bottom, increasing upward - flipped from heap-address order.
    auto yForByte = [&](u64 b) { return poolBottom - (poolBottom - poolTop) * (static_cast<float>(b) / static_cast<float>(poolBytes)); };

    // Y-axis ticks: pool lane spans [0, poolBytes] bottom-to-top.
    char yLabel[32];
    std::snprintf(yLabel, sizeof(yLabel), "%.1f MiB", poolBytes / kMiB);
    dl->AddText(ImVec2(originPos.x, poolTop - 2.0f), IM_COL32(190, 190, 190, 255), yLabel);
    std::snprintf(yLabel, sizeof(yLabel), "%.1f MiB", 0.0);
    dl->AddText(ImVec2(originPos.x, poolBottom - 12.0f), IM_COL32(190, 190, 190, 255), yLabel);

    // X-axis ticks: one label per pass index, centered under its column.
    for (u32 p = 0; p < maxPass; p++) {
      char xLabel[8];
      std::snprintf(xLabel, sizeof(xLabel), "%u", p);
      const float cx = (xForPass(p) + xForPass(p + 1)) * 0.5f;
      dl->AddText(ImVec2(cx - 3.0f, canvasPos.y + canvasSize.y + 2.0f), IM_COL32(190, 190, 190, 255), xLabel);
    }

    for (auto* r : pool) {
      const float y0 = yForByte(r->offset);
      const float y1 = yForByte(r->offset + r->size);
      const ImVec2 rMin(xForPass(r->first_pass), std::min(y0, y1));
      const ImVec2 rMax(xForPass(r->last_pass + 1), std::max(y0, y1));
      const bool aliased = aliasedSet.count(r) > 0;
      dl->AddRectFilled(rMin, rMax, aliased ? kAliasedColor : kNonAliasedColor);
      dl->AddRect(rMin, rMax, IM_COL32(26, 26, 26, 255));
      if (ImGui::IsMouseHoveringRect(rMin, rMax)) {
        ImGui::BeginTooltip();
        ImGui::Text("%s%s", r->name, aliased ? "  (aliased)" : "");
        ImGui::Text("%.3f MiB, passes [%u, %u]", r->size / kMiB, r->first_pass, r->last_pass);
        ImGui::EndTooltip();
      }
    }

    float extCursor = poolTop;
    for (auto* r : ext) {
      const double share = extBytes > 0.0 ? static_cast<double>(r->byte_size) / extBytes : 1.0 / static_cast<double>(ext.size());
      const float height = static_cast<float>(share) * extLaneHeight;
      const ImVec2 rMin(xForPass(r->first_pass), extCursor - height);
      const ImVec2 rMax(xForPass(r->last_pass + 1), extCursor);
      dl->AddRectFilled(rMin, rMax, kExternalColor);
      dl->AddRect(rMin, rMax, IM_COL32(26, 26, 26, 255));
      if (ImGui::IsMouseHoveringRect(rMin, rMax)) {
        ImGui::BeginTooltip();
        ImGui::Text("%s (external)", r->name);
        ImGui::Text("%.3f MiB, passes [%u, %u]", r->byte_size / kMiB, r->first_pass, r->last_pass);
        ImGui::EndTooltip();
      }
      extCursor -= height;
    }

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
  }
}
