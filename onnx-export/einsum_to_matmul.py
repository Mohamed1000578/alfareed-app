#!/usr/bin/env python3
"""Rewrite the attention Einsums as MatMul + Transpose.

The BS-RoFormer graph expresses attention as
    b h i d, b h j d -> b h i j     (scores)
    b h i j, b h j d -> b h i d     (values)
which is exactly MatMul(B, Transpose(B)) and MatMul(A, B). Writing them that way is a
mathematically identical rewrite, and it is what onnxruntime's transformer optimizer
can recognise and fuse into the memory-saving Attention kernels.
"""
import argparse
import sys

import onnx
from onnx import helper


def rewrite(model_path, out_path):
    m = onnx.load(model_path, load_external_data=False)
    g = m.graph
    nodes = list(g.node)
    new_nodes = []
    changed = {"scores": 0, "values": 0, "other": 0}

    def add(n):
        new_nodes.append(n)

    for i, n in enumerate(nodes):
        if n.op_type != "Einsum":
            add(n)
            continue
        eq = ""
        for a in n.attribute:
            if a.name == "equation":
                eq = a.s.decode()
        if eq == "b h i d, b h j d -> b h i j":
            t = n.name + "_bt"
            add(helper.make_node("Transpose", [n.input[1]], [t], name=t, perm=[0, 1, 3, 2]))
            add(helper.make_node("MatMul", [n.input[0], t], [n.output[0]], name=n.name))
            changed["scores"] += 1
        elif eq == "b h i j, b h j d -> b h i d":
            add(helper.make_node("MatMul", [n.input[0], n.input[1]], [n.output[0]], name=n.name))
            changed["values"] += 1
        else:
            add(n)
            changed["other"] += 1

    del g.node[:]
    g.node.extend(new_nodes)
    onnx.checker.check_model(m, full_check=False)
    onnx.save(m, out_path)
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    changed = rewrite(a.input, a.output)
    print("EINSUM rewritten scores=%d values=%d untouched=%d"
          % (changed["scores"], changed["values"], changed["other"]), flush=True)
    print("wrote %s" % a.output, flush=True)
    if changed["scores"] + changed["values"] == 0:
        print("nothing to rewrite", flush=True)
        sys.exit(2)


main()
