#!/usr/bin/env python3
# Usage: python scripts/visualize.py build/graph.json [--format svg|png|pdf|dot]
# Requires: pip install graphviz  +  apt / brew install graphviz
import json
import sys
import argparse
import os

try:
    import graphviz
except ImportError:
    print("Missing dependency: pip install graphviz")
    sys.exit(1)

PASS_COLORS = {
    0: "#f5a623",  # raster
    1: "#7ed321",  # compute
    2: "#f0932b",  # async compute
    3: "#9b59b6",  # copy
}
CULLED_COLOR  = "#aaaaaa"
TEXTURE_COLOR = "#7fb3e8"
BUFFER_COLOR  = "#a9b8e0"
READ_COLOR    = "#2ecc71"   # resource -> pass
WRITE_COLOR   = "#e8622c"   # pass -> resource

def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def _html_label(title: str, subtitle: str, attrs: list) -> str:
    rows = [f'<TR><TD><B>{_esc(title)}</B></TD></TR>']
    if subtitle:
        rows.append(f'<TR><TD><FONT POINT-SIZE="10"><I>{_esc(subtitle)}</I></FONT></TD></TR>')
    for a in attrs:
        rows.append(f'<TR><TD><FONT POINT-SIZE="10">{_esc(a)}</FONT></TD></TR>')
    return "<<TABLE BORDER=\"0\" CELLBORDER=\"0\" CELLSPACING=\"1\">" + "".join(rows) + "</TABLE>>"

def _legend_label() -> str:
    sections = [
        ("Pass", [
            (PASS_COLORS[0], "Raster"),
            (PASS_COLORS[1], "Compute"),
            (PASS_COLORS[2], "Async compute"),
            (PASS_COLORS[3], "Copy"),
            (CULLED_COLOR,   "Culled"),
        ]),
        ("Resource", [
            (TEXTURE_COLOR, "Texture"),
            (BUFFER_COLOR,  "Buffer"),
        ]),
        ("Edge", [
            (READ_COLOR,  "Read (resource &#8594; pass)"),
            (WRITE_COLOR, "Write (pass &#8594; resource)"),
        ]),
    ]
    rows = ['<TR><TD COLSPAN="2"><B>Legend</B></TD></TR>']
    for i, (heading, swatches) in enumerate(sections):
        if i > 0:
            rows.append('<TR><TD COLSPAN="2"> </TD></TR>')  # gap between sections
        rows.append(f'<TR><TD COLSPAN="2" ALIGN="LEFT"><FONT POINT-SIZE="10"><B>{heading}</B></FONT></TD></TR>')
        for color, text in swatches:
            rows.append(
                f'<TR><TD BGCOLOR="{color}" WIDTH="20" HEIGHT="14"></TD>'
                f'<TD ALIGN="LEFT"><FONT POINT-SIZE="10">{text}</FONT></TD></TR>'
            )
    return ('<<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="4" CELLPADDING="2">'
            + "".join(rows) + "</TABLE>>")

def build(data: dict) -> graphviz.Digraph:
    g = graphviz.Digraph("rendergraph")
    g.attr(rankdir="TB", fontname="Helvetica", bgcolor="white")
    g.attr("node", fontname="Helvetica", fontsize="12", shape="box", style="rounded,filled")
    g.attr("edge", fontname="Helvetica", fontsize="10")

    # Unconnected node, shape="plain" so only the HTML table's own border shows (no duplicate
    # rounded box around it) - graphviz has no "pin to corner" option, but an edgeless node
    # like this one typically settles near the layout's edge on its own.
    g.node("legend", label=_legend_label(), shape="plain")

    for p in data["passes"]:
        color = CULLED_COLOR if p["culled"] else PASS_COLORS.get(p["queue"], "#f5a623")
        label = _html_label(p["name"], None, [f"Refs: {p['ref_count']}", f"Index: {p['global_index']}"])
        g.node(f"p{p['id']}", label=label, fillcolor=color, fontcolor="white")

    # "Refs" for a resource isn't tracked in C++ (only passes are, for dead-pass culling) -
    # derived here instead, as how many usages read it, straight from the raw declarations.
    read_counts = {}
    for u in data["usages"]:
        if not u["is_write"]:
            read_counts[u["resource_id"]] = read_counts.get(u["resource_id"], 0) + 1

    for r in data["resources"]:
        color    = TEXTURE_COLOR if r["kind"] == 0 else BUFFER_COLOR
        subtitle = "texture" if r["kind"] == 0 else "buffer"
        refs     = read_counts.get(r["id"], 0)
        label    = _html_label(r["name"], subtitle, [f"Index: {r['id']}", f"Refs: {refs}"])
        g.node(f"r{r['id']}", label=label, fillcolor=color)

    # Drawn from "usages" (every individual b.read()/b.write() declaration), not "edges" -
    # edges only cover write->read pairs matched *inside* this graph, so a pure read of an
    # externally-fed resource (e.g. an imported buffer a CPU upload writes outside the graph,
    # with no in-graph writer) never appears there even though a pass genuinely reads it.
    seen = set()
    for u in data["usages"]:
        key = ("w" if u["is_write"] else "r", u["pass_id"], u["resource_id"])
        if key in seen:
            continue
        seen.add(key)
        if u["is_write"]:
            g.edge(f"p{u['pass_id']}", f"r{u['resource_id']}", color=WRITE_COLOR)
        else:
            g.edge(f"r{u['resource_id']}", f"p{u['pass_id']}", color=READ_COLOR)

    return g

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input",   nargs="?", default="build/graph.json")
    parser.add_argument("--format", default="svg", choices=["svg", "png", "pdf", "dot"])
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    g      = build(data)
    output = os.path.splitext(args.input)[0]

    if args.format == "dot":
        path = output + ".dot"
        with open(path, "w") as f:
            f.write(g.source)
        print(f"Saved -> {path}")
    else:
        g.render(output, format=args.format, cleanup=True)
        print(f"Saved -> {output}.{args.format}")

if __name__ == "__main__":
    main()
