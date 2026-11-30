#!/usr/bin/env python3
# Usage: python scripts/visualize_memory.py build/graph.json [output.png]
# Requires: pip install matplotlib
#
# One chart per RHIMemoryType pool: heap offset (Y) vs pass index (X), one bar per
# transient resource spanning [first_pass, last_pass] at [offset, offset+size].
# Red = aliases memory with another resource (appears in a RHI_BARRIER_ALIASING
# barrier), gray = does not. External resources (imported, e.g. the swapchain
# backbuffer) aren't placed in the pool at all - offset is always 0 for them - so
# they get their own lane above the pool, in blue, sized from "byte_size" (what the
# backend actually allocated for them, same source as every other resource's size;
# NOT pool-packed, just drawn to the same MiB scale) instead of a fake flat bar.
import json
import sys

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
except ImportError:
    print("Missing dependency: pip install matplotlib")
    sys.exit(1)

MEMORY_TYPE_NAMES = {0: "GPU_ONLY", 1: "CPU_TO_GPU", 2: "GPU_TO_CPU"}
RG_RESOURCE_TRANSIENT = 0
RG_RESOURCE_EXTERNAL  = 1
ALIASED_COLOR     = "#e74c3c"
NON_ALIASED_COLOR = "#888888"
EXTERNAL_COLOR    = "#4a90d9"


def visualize(json_path: str, output_path: str) -> None:
    with open(json_path) as f:
        data = json.load(f)

    all_resources = [r for r in data["resources"] if r["first_pass"] is not None]
    transient = [r for r in all_resources if r.get("type", RG_RESOURCE_TRANSIENT) == RG_RESOURCE_TRANSIENT]
    external  = [r for r in all_resources if r.get("type", RG_RESOURCE_TRANSIENT) == RG_RESOURCE_EXTERNAL]

    range_counts = {}
    for r in transient:
        key = (r["memory_type"], r["offset"], r["size"])
        range_counts[key] = range_counts.get(key, 0) + 1
    aliased_ids = {r["id"] for r in transient
                   if range_counts[(r["memory_type"], r["offset"], r["size"])] > 1}

    memory_types = sorted({r["memory_type"] for r in all_resources})
    if not memory_types:
        print("No resources with a recorded lifetime to plot.")
        return

    fig, axes = plt.subplots(len(memory_types), 1, squeeze=False, figsize=(12, 5 * len(memory_types)))

    mib = 1024 * 1024
    for ax, mem_type in zip(axes[:, 0], memory_types):
        pool_resources = [r for r in transient if r["memory_type"] == mem_type]
        ext_resources  = [r for r in external  if r["memory_type"] == mem_type]

        max_pass = max([r["last_pass"] for r in pool_resources + ext_resources], default=0) + 1
        top_mib  = max((r["offset"] + r["size"] for r in pool_resources), default=0) / mib

        for r in pool_resources:
            color = ALIASED_COLOR if r["id"] in aliased_ids else NON_ALIASED_COLOR
            width = (r["last_pass"] - r["first_pass"]) + 1
            offset_mib, size_mib = r["offset"] / mib, r["size"] / mib
            ax.add_patch(Rectangle((r["first_pass"], offset_mib), width, size_mib,
                                    facecolor=color, edgecolor="#1a1a1a", linewidth=0.5))
            ax.text(r["first_pass"] + width / 2, offset_mib + size_mib / 2,
                    f"{r['name']}\n{size_mib:.2f} MiB", ha="center", va="center",
                    fontsize=7, color="white")

        cursor = 0.0
        for r in ext_resources:
            width = (r["last_pass"] - r["first_pass"]) + 1
            size_mib = r.get("byte_size", 0) / mib
            if size_mib <= 0:
                size_mib = max(top_mib * 0.05, 0.5)
            cursor -= size_mib
            ax.add_patch(Rectangle((r["first_pass"], cursor), width, size_mib,
                                    facecolor=EXTERNAL_COLOR, edgecolor="#1a1a1a", linewidth=0.5))
            ax.text(r["first_pass"] + width / 2, cursor + size_mib / 2,
                    f"{r['name']} (external)\n{size_mib:.2f} MiB", ha="center", va="center",
                    fontsize=7, color="white")
        lane_height = -cursor

        ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        ax.set_xlim(0, max_pass)
        ax.set_ylim(-lane_height * 1.1 if ext_resources else 0, top_mib * 1.02 if pool_resources else max(lane_height, 1.0))
        ax.invert_yaxis()
        ax.set_facecolor("#111111")
        ax.set_title(MEMORY_TYPE_NAMES.get(mem_type, f"type {mem_type}"), color="white")

        ax.set_xticks([i + 0.5 for i in range(max_pass)])
        ax.set_xticklabels([str(i) for i in range(max_pass)])
        ax.set_xlabel("Pass")
        ax.set_ylabel("Heap offset (MiB)")

    fig.patch.set_facecolor("#111111")
    for ax in axes[:, 0]:
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")

    fig.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    print(f"Saved -> {output_path}")


if __name__ == "__main__":
    json_path   = sys.argv[1] if len(sys.argv) > 1 else "graph.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "memory.png"
    visualize(json_path, output_path)
