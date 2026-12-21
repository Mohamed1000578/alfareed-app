"""Settle two questions about the htdemucs_6s export.

1. Are the different file hashes serialization metadata or different weights? Export twice
   from the same checkpoint with seeds frozen and the model in eval(), then compare every
   initializer tensor by tensor.
2. Where does the 3.3e-2 gap between onnxruntime and torch enter? Export a graph that also
   returns the intermediate stages and compare each stage against torch on the same input,
   so the first stage that diverges is named.
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htdemucs_6s.th"
OUT1 = "/tmp/htdemucs_det_a.onnx"
OUT2 = "/tmp/htdemucs_det_b.onnx"
OUTS = "/tmp/htdemucs_stages.onnx"

# Reuse the export script's own Core/load/reference_clip so this measures the same graph.
_src = open(os.path.join(os.path.dirname(__file__), "htdemucs_export.py")).read()
_ns = {}
exec(compile(_src.split("def main()")[0], "htdemucs_export_prefix", "exec"), _ns)
Core, load, reference_clip = _ns["Core"], _ns["load"], _ns["reference_clip"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze(seed=0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def no_dropout(m):
    n = 0
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
            mod.training = False
            n += 1
    return n


def initializers(path):
    import onnx
    from onnx import numpy_helper
    g = onnx.load(path).graph
    out = {}
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        out[init.name] = (str(arr.dtype), tuple(arr.shape),
                          hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest())
    return out, len(g.node), len(g.output)


def main():
    freeze(0)
    m, kw = load(CKPT)
    m.eval()
    nd = no_dropout(m)
    print("eval() done, dropout modules zeroed: %d" % nd, flush=True)
    print("training flags: model=%s enc0=%s" % (m.training, m.encoder[0].training), flush=True)

    core = Core(m).eval()
    seg = float(kw["segment"])
    sr = int(kw["samplerate"])
    training_length = int(round(seg * sr))
    mix = reference_clip(sr, 1.5)
    length = mix.shape[-1]
    if length < training_length:
        mix_p = torch.nn.functional.pad(mix, (0, training_length - length))
    else:
        mix_p = mix
    with torch.no_grad():
        z = m._spec(mix_p)
        mag = m._magnitude(z)

    # ---------------------------------------------------------------- determinism
    class Export(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c = c

        def forward(self, mix, mag):
            return self.c(mix, mag)

    e = Export(core).eval()
    hashes = []
    for path in (OUT1, OUT2):
        freeze(0)
        torch.onnx.export(
            e, (mix_p, mag), path,
            input_names=["mix", "mag"], output_names=["mask"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        h = sha256(path)
        hashes.append(h)
        print("EXPORT %s bytes=%d sha256=%s" % (path, os.path.getsize(path), h), flush=True)

    same_file = hashes[0] == hashes[1]
    print("DETERMINISM file_sha_equal=%s" % same_file, flush=True)

    i1, nodes1, outs1 = initializers(OUT1)
    i2, nodes2, outs2 = initializers(OUT2)
    names1, names2 = set(i1), set(i2)
    common = names1 & names2
    weight_diff = [n for n in sorted(common) if i1[n] != i2[n]]
    print("INITIALIZERS a=%d b=%d common=%d only_a=%d only_b=%d weight_diff=%d nodes %d/%d outputs %d/%d"
          % (len(i1), len(i2), len(common), len(names1 - names2), len(names2 - names1),
             len(weight_diff), nodes1, nodes2, outs1, outs2), flush=True)
    for n in weight_diff[:10]:
        print("  WEIGHT DIFF %s a=%s b=%s" % (n, i1[n], i2[n]), flush=True)
    if names1 - names2:
        print("  ONLY IN A sample", sorted(names1 - names2)[:5], flush=True)
    if names2 - names1:
        print("  ONLY IN B sample", sorted(names2 - names1)[:5], flush=True)

    # ---------------------------------------------------------------- stage comparison
    class Stages(torch.nn.Module):
        """Core.forward, returning the intermediate tensors as well as the mask."""

        def __init__(self, mm):
            super().__init__()
            self.m = mm

        def forward(self, mix, mag):
            m = self.m
            x = mag
            B, C, Fq, T = x.shape
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) / (1e-5 + std)
            stages = [x]

            xt = mix
            meant = xt.mean(dim=(1, 2), keepdim=True)
            stdt = xt.std(dim=(1, 2), keepdim=True)
            xt = (xt - meant) / (1e-5 + stdt)
            stages.append(xt)

            saved, saved_t, lengths, lengths_t = [], [], [], []
            for idx, encode in enumerate(m.encoder):
                lengths.append(x.shape[-1])
                inject = None
                if idx < len(m.tencoder):
                    lengths_t.append(xt.shape[-1])
                    tenc = m.tencoder[idx]
                    xt = tenc(xt)
                    if not tenc.empty:
                        saved_t.append(xt)
                    else:
                        inject = xt
                x = encode(x, inject)
                if idx == 0 and m.freq_emb is not None:
                    frs = torch.arange(x.shape[-2], device=x.device)
                    emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                    x = x + m.freq_emb_scale * emb
                saved.append(x)
                stages.append(x)

            if m.crosstransformer:
                if m.bottom_channels:
                    b, c, f, t = x.shape
                    x = torch.reshape(x, (b, c, f * t))
                    x = m.channel_upsampler(x)
                    x = torch.reshape(x, (b, c, f, t))
                    xt = m.channel_upsampler_t(xt)
                x, xt = m.crosstransformer(x, xt)
                if m.bottom_channels:
                    b, c, f, t = x.shape
                    x = torch.reshape(x, (b, c, f * t))
                    x = m.channel_downsampler(x)
                    x = torch.reshape(x, (b, c, f, t))
                    xt = m.channel_downsampler_t(xt)
                stages.append(x)

            for idx, decode in enumerate(m.decoder):
                skip = saved.pop(-1)
                x, pre = decode(x, skip, lengths.pop(-1))
                offset = m.depth - len(m.tdecoder)
                if idx >= offset:
                    tdec = m.tdecoder[idx - offset]
                    length_t = lengths_t.pop(-1)
                    if tdec.empty:
                        pre = pre[:, :, 0]
                        xt, _ = tdec(pre, None, length_t)
                    else:
                        skip = saved_t.pop(-1)
                        xt, _ = tdec(xt, skip, length_t)
                stages.append(x)

            S = len(m.sources)
            x = x.view(B, S, -1, Fq, T)
            x = x * std[:, None] + mean[:, None]
            stages.append(x)
            return tuple(stages)

    st = Stages(m).eval()
    with torch.no_grad():
        ref = st(mix_p, mag)
    print("STAGES torch count=%d" % len(ref), flush=True)
    names = []
    for i in range(len(ref)):
        names.append("input" if i == 0 else ("mask" if i == len(ref) - 1 else "stage%d" % i))

    st_export = st
    torch.onnx.export(
        st_export, (mix_p, mag), OUTS,
        input_names=["mix", "mag"], output_names=names,
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print("STAGE graph %s bytes=%d" % (OUTS, os.path.getsize(OUTS)), flush=True)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(OUTS, so, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"mix": mix_p.numpy(), "mag": mag.numpy()})
    print("STAGE graph outputs=%d" % len(outs), flush=True)

    first_diverged = None
    report = []
    for i, (t, o) in enumerate(zip(ref, outs)):
        a = t.detach().numpy().astype(np.float64)
        b = np.asarray(o, dtype=np.float64)
        if a.shape != b.shape:
            line = "%s shape torch=%s onnx=%s" % (names[i], a.shape, b.shape)
            md = float("nan")
        else:
            d = np.abs(a - b)
            md = float(d.max())
            rel = md / max(float(np.abs(a).max()), 1e-12)
            line = "%s shape=%s maxdiff=%.3e rel=%.3e rms_torch=%.3e" % (
                names[i], a.shape, md, rel, float(np.sqrt((a ** 2).mean())))
        print("STAGE %d %s" % (i, line), flush=True)
        report.append(line)
        if first_diverged is None and not (md != md) and md > 1e-4:
            first_diverged = names[i]
    print("FIRST DIVERGED STAGE: %s" % (first_diverged or "none above 1e-4"), flush=True)

    out = {
        "checkpoint": CKPT,
        "file_sha_a": hashes[0], "file_sha_b": hashes[1], "file_sha_equal": same_file,
        "initializers": {"a": len(i1), "b": len(i2), "common": len(common),
                         "only_a": len(names1 - names2), "only_b": len(names2 - names1),
                         "weight_diff": len(weight_diff), "weight_diff_names": weight_diff[:20]},
        "nodes": [nodes1, nodes2], "dropout_modules_zeroed": nd,
        "stages": report, "first_diverged": first_diverged,
        "inputs": {"mix": list(mix_p.shape), "mag": list(mag.shape)},
    }
    os.makedirs("ci-results-demucs", exist_ok=True)
    with open("ci-results-demucs/verify.txt", "w") as f:
        json.dump(out, f, indent=1)
    print("wrote ci-results-demucs/verify.txt", flush=True)


main()
