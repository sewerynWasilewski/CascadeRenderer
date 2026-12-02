#pragma once
#include "rg/RenderGraph.h"

// In-app equivalent of scripts/visualize_memory.py: one lane per RHIMemoryType pool,
// heap offset (Y) vs pass index (X), one bar per transient resource spanning
// [first_pass, last_pass] at [offset, offset+size]. Hover a bar for its details.
void renderMemoryGraph(const RenderGraph& rg);
