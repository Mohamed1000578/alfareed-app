#!/usr/bin/env python3
"""Map the attention blocks in an exported separation graph.

Prints, for every Softmax that looks like attention, the chain that produces its input and
the chain that consumes its output, with tensor shapes and node attributes. The map is what
a hand-built MultiHeadAttention rewrite has to match, so it is dumped once and read offline.
"""
import argparse
import collections

import onnx
from onnx import numpy_helper  # noqa: F401


def shapes_of(model):
    shp = {}
    g = model.graph
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        d = [x.dim_value if x.HasField("dim_value") else (x.dim_param or "?") for x in vi.type.tensor_type.shape.dim]
        shp[vi.name] = d
    for init in g.initializer:
        shp[init.name] = list(init.dims)
    return shp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="attention_map.txt")
    a = ap.parse_args()

    m = onnx.load(a.input)
    g = m.graph
    shp = shapes_of(m)
    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n
    consumers = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            consumers[i].append(n)

    def fmt(t):
        return "%s%s" % (t, shp.get(t, ""))

    def attrs(n):
        out = []
        for at in n.attribute:
            if at.type == onnx.AttributeProto.INT:
                out.append("%s=%d" % (at.name, at.i))
            elif at.type == onnx.AttributeProto.FLOAT:
                out.append("%s=%g" % (at.name, at.f))
            elif at.type == onnx.AttributeProto.STRING:
                out.append("%s=%s" % (at.name, at.s.decode()))
            elif at.type == onnx.AttributeProto.INTS:
                out.append("%s=%s" % (at.name, list(at.ints)))
        return (" [" + " ".join(out) + "]") if out else ""

    lines = []
    counts = collections.Counter(n.op_type for n in g.node)
    lines.append("NODES %d" % len(g.node))
    lines.append("OPCOUNTS " + " ".join("%s=%d" % kv for kv in sorted(counts.items())))
    lines.append("INPUT %s" % [(i.name, shp.get(i.name)) for i in g.input])
    lines.append("OUTPUT %s" % [(o.name, shp.get(o.name)) for o in g.output])

    def chain(name, depth, seen):
        out = []
        t = name
        for _ in range(depth):
            n = producer.get(t)
            if n is None:
                out.append("      <- %s (graph input or initializer)" % fmt(t))
                break
            key = id(n)
            out.append("      <- %s%s  in=%s  out=%s"
                       % (n.op_type, attrs(n), [fmt(i) for i in n.input], [fmt(o) for o in n.output]))
            if key in seen:
                out.append("      <- (cycle)")
                break
            seen.add(key)
            t = n.input[0] if n.input else ""
            if not t:
                break
        return out

    softmaxes = [n for n in g.node if n.op_type == "Softmax"]
    lines.append("SOFTMAX %d" % len(softmaxes))
    for k, sm in enumerate(softmaxes):
        lines.append("")
        lines.append("=== softmax %d  out=%s%s ===" % (k, fmt(sm.output[0]), attrs(sm)))
        lines.extend(chain(sm.input[0], 6, set()))
        # forward: what consumes the softmax output
        q = [(sm.output[0], 0)]
        seen = set()
        while q:
            t, d = q.pop(0)
            if d > 4 or t in seen:
                continue
            seen.add(t)
            for c in consumers.get(t, []):
                lines.append("      -> %s%s  in=%s  out=%s"
                             % (c.op_type, attrs(c), [fmt(i) for i in c.input], [fmt(o) for o in c.output]))
                for o in c.output:
                    q.append((o, d + 1))
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("wrote %s (%d lines)" % (a.out, len(lines)), flush=True)
    print("\n".join(lines[:6]), flush=True)


main()
