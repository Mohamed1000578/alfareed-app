"""One ONNX graph for htdemucs_6s: mix [1,2,352800] -> stems [1,6,2,352800].

The stock exporter cannot do this. onnx::STFT refuses a complex result and ONNX has no
inverse-STFT operator, so the analysis is exported through torch.stft(return_complex=False)
(which the exporter does support) and the synthesis is built here out of plain ops:
a radix-2 inverse FFT, the window, the overlap-add and the window-square envelope, all
matching torch.istft's steps. Everything else (both normalisations, the network, the
complex reconstruction, the sum of the frequency and time branches) is demucs' own code.

Usage:
  python onnx_full_graph.py selftest /tmp/htdemucs_6s.th
  python onnx_full_graph.py export   /tmp/htdemucs_6s.th /tmp/out.onnx
"""
import hashlib
import subprocess
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CKPT_SHA_EXPECTED = "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"
SEGMENT_SECONDS = 8.0
NFFT = 4096
HOP = 1024
WIN = torch.hann_window(NFFT, periodic=True)

from demucs.htdemucs import HTDemucs


def _bitrev_idx(n):
    bits = int(round(math.log2(n)))
    idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        r = 0
        for b in range(bits):
            r |= ((i >> b) & 1) << (bits - 1 - b)
        idx[i] = r
    return torch.from_numpy(idx)


def fft(re, im, inverse=False):
    """Iterative radix-2 FFT over the last axis, real and imaginary parts apart."""
    n = re.shape[-1]
    idx = _bitrev_idx(n)
    re = re.index_select(-1, idx).clone()
    im = im.index_select(-1, idx).clone()
    size = 2
    sign = 1.0 if inverse else -1.0
    while size <= n:
        half = size // 2
        k = torch.arange(half, dtype=torch.float64)
        ang = sign * 2 * np.pi * k / size
        w_re = torch.cos(ang).to(re.dtype)
        w_im = torch.sin(ang).to(re.dtype)
        lead = re.shape[:-1]
        re = re.reshape(*lead, n // size, 2, half)
        im = im.reshape(*lead, n // size, 2, half)
        a_re, b_re = re[..., 0, :], re[..., 1, :]
        a_im, b_im = im[..., 0, :], im[..., 1, :]
        t_re = b_re * w_re - b_im * w_im
        t_im = b_re * w_im + b_im * w_re
        re = torch.stack([a_re + t_re, a_re - t_re], dim=-2).reshape(*lead, n)
        im = torch.stack([a_im + t_im, a_im - t_im], dim=-2).reshape(*lead, n)
        size *= 2
    return re, im


def overlap_add(x, hop, n_fft):
    """x: [..., T, n_fft] -> [..., (T + n_fft//hop - 1) * hop]."""
    blocks = n_fft // hop
    lead = x.shape[:-2]
    t = x.shape[-2]
    x = x.reshape(*lead, t, blocks, hop)
    x = x.permute(*range(len(lead)), len(lead) + 1, len(lead), len(lead) + 2)
    total = t + blocks - 1
    acc = None
    for p in range(blocks):
        part = F.pad(x[..., p, :, :], (0, 0, p, blocks - 1 - p))
        acc = part if acc is None else acc + part
    return acc.reshape(*lead, total * hop)


def istft_real(spec, length, hop=HOP, n_fft=NFFT, win=WIN):
    """spec [..., F, T, 2] (F = n_fft//2 + 1) -> waveform [..., length], as torch.istft."""
    t = spec.shape[-2]
    re = spec[..., 0].transpose(-1, -2)
    im = spec[..., 1].transpose(-1, -2)
    re_full = torch.cat([re, re[..., 1:-1].flip(-1)], dim=-1)
    im_full = torch.cat([im, -im[..., 1:-1].flip(-1)], dim=-1)
    x_re, _ = fft(re_full, im_full, inverse=True)
    frames = x_re / n_fft * (n_fft ** 0.5) * win
    out = overlap_add(frames, hop, n_fft)
    env = overlap_add(win.pow(2).expand(t, n_fft).unsqueeze(0), hop, n_fft).squeeze(0)
    out = out / env.clamp(min=1e-11)
    pad = n_fft // 2
    out = out[..., pad:out.shape[-1] - pad]
    return out[..., :length]


def stft_real(x, hop=HOP, n_fft=NFFT, win=WIN):
    """torch.stft(center=True, normalized=True) out of plain ops: [B,C,L] -> [B,C,F,T,2].

    onnxruntime on Android runs onnx::STFT with its own implementation, which is exactly the
    kind of difference that cannot be caught on the desktop, so the analysis is built here
    from framing, a radix-2 FFT and a window, the same ops the synthesis already uses.
    """
    b, c, length = x.shape
    half = n_fft // 2
    xp = F.pad(x, (half, half), mode="reflect")
    lead = b * c
    n_blocks = xp.shape[-1] // hop
    blocks = xp.reshape(lead, n_blocks, hop)
    n_frames = n_blocks - (n_fft // hop - 1)
    parts = [blocks[:, i:i + n_frames, :] for i in range(n_fft // hop)]
    frames = torch.stack(parts, dim=2).reshape(lead, n_frames, n_fft)
    frames = frames * win
    re, im = fft(frames, torch.zeros_like(frames))
    re = re[..., :half + 1] / (n_fft ** 0.5)
    im = im[..., :half + 1] / (n_fft ** 0.5)
    out = torch.stack([re, im], dim=-1)                  # [lead, T, F, 2]
    out = out.reshape(b, c, n_frames, half + 1, 2).permute(0, 1, 3, 2, 4)
    return out


class Full(torch.nn.Module):
    """HTDemucs.forward with real tensors throughout: waveform in, waveforms out."""

    def __init__(self, m, length, stop=None, per_stem=False):
        super().__init__()
        self.m = m
        self.length = length
        self.stop = stop
        self.per_stem = per_stem

    def forward(self, mix):
        m = self.m
        b, c, length = mix.shape
        le = int(math.ceil(length / HOP))
        pad = HOP // 2 * 3

        x = F.pad(mix, (pad, pad + le * HOP - length), mode="reflect")
        z = stft_real(x)
        z = z[..., :-1, :, :]
        z = z[..., 2:2 + le, :]
        mag = z.permute(0, 1, 4, 2, 3).reshape(b, c * 2, z.shape[-3], le)

        x = mag
        if self.stop == "analysis":
            return x
        nfq = x.shape[-2]
        nt = x.shape[-1]
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)

        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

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

        if self.stop == "encoder":
            return x

        if m.crosstransformer:
            if m.bottom_channels:
                bb, cc, ff, tt = x.shape
                x = torch.reshape(x, (bb, cc, ff * tt))
                x = m.channel_upsampler(x)
                x = torch.reshape(x, (bb, cc, ff, tt))
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                bb, cc, ff, tt = x.shape
                x = torch.reshape(x, (bb, cc, ff * tt))
                x = m.channel_downsampler(x)
                x = torch.reshape(x, (bb, cc, ff, tt))
                xt = m.channel_downsampler_t(xt)

        if self.stop == "cross":
            return x

        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            if isinstance(self.stop, tuple) and self.stop[0] == "dec" and idx + 1 == self.stop[1]:
                return x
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

        s = len(m.sources)
        x = x.view(b, s, -1, nfq, nt)
        x = x * std[:, None] + mean[:, None]
        if self.stop == "net":
            xt_out = xt.view(b, s, -1, length)
            xt_out = xt_out * stdt[:, None] + meant[:, None]
            return x, xt_out

        wave = synth_stems(x, length, per_stem=self.per_stem)

        xt = xt.view(b, s, -1, length)
        xt = xt * stdt[:, None] + meant[:, None]
        return wave + xt


def synth_stems(x, length, per_stem=False):
    """Masked spectrogram [b, s, 4, nfq, nt] -> waveforms [b, s, 2, length].

    per_stem runs the synthesis once per stem instead of once for all six, which
    lets the runtime reuse the same buffers six times over; the arithmetic is the
    same either way.
    """
    b, s = x.shape[0], x.shape[1]
    c = 2
    pad = HOP // 2 * 3
    nfq = x.shape[-2]
    nt = x.shape[-1]
    le2 = HOP * int(math.ceil(length / HOP)) + 2 * pad
    if per_stem:
        outs = []
        for i in range(s):
            zi = x[:, i].reshape(b, c, 2, nfq, nt).permute(0, 1, 3, 4, 2)
            zi = F.pad(zi, (0, 0, 0, 0, 0, 1))
            zi = F.pad(zi, (0, 0, 2, 2, 0, 0))
            sh = zi.shape
            zi = zi.reshape(sh[0] * sh[1], sh[2], sh[3], 2)
            outs.append(istft_real(zi, le2).reshape(b, c, le2))
        wave = torch.stack(outs, dim=1)
    else:
        zs = x.view(b, s, c, 2, nfq, nt).permute(0, 1, 2, 4, 5, 3)
        zs = F.pad(zs, (0, 0, 0, 0, 0, 1))
        zs = F.pad(zs, (0, 0, 2, 2, 0, 0))
        sh = zs.shape
        zs = zs.reshape(sh[0] * sh[1] * sh[2], sh[3], sh[4], 2)
        wave = istft_real(zs, le2).reshape(b, s, c, le2)
    return wave[..., pad:pad + length]


class Synth(torch.nn.Module):
    """Only the synthesis half: the masked spectrogram in, the six waveforms out.

    Measured on its own so the iSTFT's own high-water mark is a number instead of
    a subtraction between two runs.
    """

    def __init__(self, length, per_stem=False):
        super().__init__()
        self.length = length
        self.per_stem = per_stem

    def forward(self, x, time=None):
        wave = synth_stems(x, self.length, per_stem=self.per_stem)
        return wave if time is None else wave + time


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = HTDemucs(**ck["kwargs"])
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m.eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    m.segment = SEGMENT_SECONDS
    m.use_train_segment = True
    return m


def reference_clip(sr, seconds=1.5):
    n = int(sr * seconds)
    t = np.arange(n) / sr
    rng = np.random.default_rng(0)
    left = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 660 * t)
    right = 0.3 * np.sin(2 * np.pi * 221 * t) + 0.1 * np.sin(2 * np.pi * 663 * t)
    noise = rng.standard_normal((2, n)).astype(np.float32) * 0.01
    x = np.stack([left, right]).astype(np.float32) + noise
    x /= np.abs(x).max() + 1e-9
    return torch.from_numpy(x * 0.8)[None]


def selftest(ckpt):
    """The two transforms against demucs' own _spec/_ispec, without exporting."""
    torch.manual_seed(0)
    m = load(ckpt)
    mix = reference_clip(int(m.samplerate), 1.5)
    length = mix.shape[-1]
    with torch.no_grad():
        z_ref = m._spec(mix)
        mag_ref = m._magnitude(z_ref)
        zs = torch.randn(2, 3, 4, 2048, 20, 2, dtype=torch.float32)
        zc = torch.view_as_complex(zs.contiguous())
        w_ref = m._ispec(zc, 20480)
        # _ispec pads one frequency bin and two frames before the inverse transform; do the
        # same to the tensor handed to the hand-built path so the two see identical input.
        zs_pad = F.pad(zs, (0, 0, 0, 0, 0, 1))
        zs_pad = F.pad(zs_pad, (0, 0, 2, 2, 0, 0))

    b, c = 1, 2
    le = int(math.ceil(length / HOP))
    pad = HOP // 2 * 3
    x = F.pad(mix, (pad, pad + le * HOP - length), mode="reflect")
    z = stft_real(x)
    z = z[..., :-1, :, :]
    z = z[..., 2:2 + le, :]
    mag = z.permute(0, 1, 4, 2, 3).reshape(b, c * 2, z.shape[-3], le)
    d_mag = float((mag - mag_ref).abs().max())
    print("SELFTEST magnitude maxdiff %.3e  shape %s vs %s"
          % (d_mag, tuple(mag.shape), tuple(mag_ref.shape)))

    le_self = HOP * int(math.ceil(20480 / HOP)) + 2 * pad
    wave = istft_real(zs_pad, le_self)[..., pad:pad + 20480]
    d_wave = float((wave - w_ref).abs().max())
    print("SELFTEST istft maxdiff %.3e  shape %s vs %s  rms %.4f"
          % (d_wave, tuple(wave.shape), tuple(w_ref.shape), float(w_ref.pow(2).mean().sqrt())))
    return {"magnitude_maxdiff": d_mag, "istft_maxdiff": d_wave}


def export(ckpt, out):
    torch.manual_seed(0)
    np.random.seed(0)
    ck_sha = sha256(ckpt)
    print("CKPT %s bytes=%d sha256=%s matches_windows=%s"
          % (ckpt, os.path.getsize(ckpt), ck_sha, ck_sha == CKPT_SHA_EXPECTED), flush=True)
    m = load(ckpt)
    sr = int(m.samplerate)
    length = int(round(SEGMENT_SECONDS * sr))
    print("SEGMENT %.1f s = %d samples, sources %s" % (SEGMENT_SECONDS, length, m.sources), flush=True)

    mix = reference_clip(sr, 1.5)
    mix = F.pad(mix, (0, length - mix.shape[-1]))
    with torch.no_grad():
        y_ref = m(mix)
    print("TORCH out %s" % (tuple(y_ref.shape),), flush=True)

    full = Full(m, length).eval()
    with torch.no_grad():
        y_mine = full(mix)
    d = float((y_mine - y_ref).abs().max())
    print("TORCH-vs-wrapper maxdiff %.3e" % d, flush=True)

    torch.onnx.export(full, (mix,), out, input_names=["mix"], output_names=["stems"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    size = os.path.getsize(out)
    sha = sha256(out)
    print("EXPORT %s bytes=%d sha256=%s" % (out, size, sha), flush=True)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    print("ORT %s" % ort.__version__, flush=True)
    sess = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
    yo = sess.run(None, {"mix": mix.numpy()})[0]
    a = y_ref.numpy().astype(np.float64)
    b = yo.astype(np.float64)
    dd = np.abs(a - b)
    rms = float(np.sqrt((a ** 2).mean()))
    rmsd = float(np.sqrt((dd ** 2).mean()))
    snr = float(20.0 * np.log10(rms / max(rmsd, 1e-20)))
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    print("VERIFY shape=%s maxdiff=%.3e snr=%.2f dB corr=%.12f"
          % (tuple(b.shape), float(dd.max()), snr, corr), flush=True)
    per_source = []
    for i, name in enumerate(m.sources):
        ai, bi = a[0, i], b[0, i]
        di = np.abs(ai - bi)
        s = 20.0 * np.log10(float(np.sqrt((ai ** 2).mean()))
                            / max(float(np.sqrt((di ** 2).mean())), 1e-20))
        per_source.append({"source": name, "maxdiff": float(di.max()), "snr_db": float(s)})
        print("  %-8s maxdiff=%.3e snr=%.2f dB" % (name, float(di.max()), s), flush=True)

    import onnx
    from collections import Counter
    ops = Counter(n.op_type for n in onnx.load(out, load_external_data=False).graph.node)
    print("OPS " + " ".join("%s=%d" % kv for kv in sorted(ops.items())), flush=True)
    report = {
        "ort_version": ort.__version__, "ops": dict(ops),
        "checkpoint_bytes": os.path.getsize(ckpt), "checkpoint_sha256": ck_sha,
        "checkpoint_matches_windows": ck_sha == CKPT_SHA_EXPECTED,
        "segment_seconds": SEGMENT_SECONDS, "segment_samples": length, "samplerate": sr,
        "sources": list(m.sources), "onnx_bytes": size, "onnx_sha256": sha,
        "input": {"name": "mix", "shape": list(mix.shape), "dtype": "float32"},
        "output": {"name": "stems", "shape": list(b.shape), "dtype": "float32"},
        "wrapper_vs_torch_maxdiff": d,
        "verify": {"maxdiff": float(dd.max()), "snr_db": snr, "corr": corr, "per_source": per_source},
        "client_note": ("waveform in, waveform out. The two normalisations, the STFT, the network, "
                        "the complex reconstruction, the iSTFT and the sum of the frequency and time "
                        "branches are inside the graph; the client feeds a 352,800-sample stereo "
                        "float32 mix and reads six stems."),
    }
    os.makedirs("ci-results-demucs", exist_ok=True)
    json.dump(report, open("ci-results-demucs/full_export.txt", "w"), indent=1)
    print("wrote ci-results-demucs/full_export.txt", flush=True)


PROBE_RUNNER = r"""
import json, resource, sys
import numpy as np, onnxruntime as ort
paths = sys.argv[1:-1]
n = int(sys.argv[-1])
def peak_kb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
base = peak_kb()
import os
so = ort.SessionOptions()
so.intra_op_num_threads = int(os.environ.get("PROBE_THREADS", "2"))
so.enable_cpu_mem_arena = os.environ.get("PROBE_ARENA", "0") == "1"
so.enable_mem_pattern = os.environ.get("PROBE_MEM", "1") == "1"
so.graph_optimization_level = ort.GraphOptimizationLevel(int(os.environ.get("PROBE_OPT", "99")))
sessions = []
for path in paths:
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in sess.get_inputs()[0].shape]
    if len(shape) == 3:
        shape = [1, 2, n]
    sessions.append((sess, shape))
after_session = peak_kb()
for sess, shape in sessions:
    sess.run(None, {sess.get_inputs()[0].name: np.zeros(shape, dtype=np.float32)})
after_run = peak_kb()
print(json.dumps({"paths": paths, "base_kb": base, "after_session_kb": after_session,
                  "after_run_kb": after_run}))
"""


def memprobe(ckpt, full_path, length=None):
    """Export the parts of the graph so each can be measured in its own process.

    ru_maxrss is a high-water mark that a fork inherits, so the measuring has to be
    started from a small process: the workflow runs /tmp/probe_run.py once per part
    from bash rather than from this one.
    """
    m = load(ckpt)
    sr = int(m.samplerate)
    n = length or int(round(SEGMENT_SECONDS * sr))
    mix = F.pad(reference_clip(sr, 1.5), (0, n - int(round(1.5 * sr))))
    paths = {}
    jobs = [("net", "/tmp/probe_net.onnx"), ("encoder", "/tmp/probe_enc.onnx")]
    if length is None:
        paths["full"] = full_path
    else:
        jobs.insert(0, (None, "/tmp/probe_full.onnx"))
    for stop, path in jobs:
        mod = Full(m, n, stop=stop).eval()
        torch.onnx.export(mod, (mix,), path, input_names=["mix"], output_names=["out"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        print("PROBEEXPORT %s bytes=%d" % (stop or "full", os.path.getsize(path)), flush=True)
        paths[stop or "full"] = path
    le = int(math.ceil(n / HOP))
    nfq = NFFT // 2
    synth = Synth(n).eval()
    dummy = torch.zeros(1, len(m.sources), 4, nfq, le)
    torch.onnx.export(synth, (dummy,), "/tmp/probe_synth.onnx", input_names=["spec"],
                      output_names=["out"], opset_version=17, do_constant_folding=True,
                      dynamo=False)
    print("PROBEEXPORT synth bytes=%d shape=%s" % (os.path.getsize("/tmp/probe_synth.onnx"),
                                                   tuple(dummy.shape)), flush=True)
    paths["synth"] = "/tmp/probe_synth.onnx"
    synth1 = Synth(n, per_stem=True).eval()
    torch.onnx.export(synth1, (dummy,), "/tmp/probe_synth1.onnx", input_names=["spec"],
                      output_names=["out"], opset_version=17, do_constant_folding=True,
                      dynamo=False)
    print("PROBEEXPORT synth1 bytes=%d" % os.path.getsize("/tmp/probe_synth1.onnx"), flush=True)
    paths["synth1"] = "/tmp/probe_synth1.onnx"
    if os.environ.get("PROBE_CURVE") == "1":
        for name, stop in (("analysis", "analysis"), ("cross", "cross"),
                           ("dec1", ("dec", 1)), ("dec2", ("dec", 2)), ("dec3", ("dec", 3))):
            path = "/tmp/probe_%s.onnx" % name
            torch.onnx.export(Full(m, n, stop=stop).eval(), (mix,), path, input_names=["mix"],
                              output_names=["out"], opset_version=17,
                              do_constant_folding=True, dynamo=False)
            print("PROBEEXPORT %s bytes=%d" % (name, os.path.getsize(path)), flush=True)
            paths[name] = path
    open("/tmp/probe_run.py", "w").write(PROBE_RUNNER)
    print("PROBELEN %d" % n, flush=True)
    for name, path in paths.items():
        print("PROBEPATH %s %s" % (name, path), flush=True)
    return paths


def split(ckpt, net_path="/tmp/htdemucs_6s_net.onnx", synth_path="/tmp/htdemucs_6s_synth.onnx"):
    """Two graphs instead of one: network -> masks, then synthesis -> six waveforms.

    Same arithmetic, same numbers; the point is that the two sessions do not share a
    peak, so the runtime's high-water mark is the larger half instead of the sum.
    """
    m = load(ckpt)
    sr = int(m.samplerate)
    n = int(round(SEGMENT_SECONDS * sr))
    mix = F.pad(reference_clip(sr, 1.5), (0, n - int(round(1.5 * sr))))
    with torch.no_grad():
        y_ref = m(mix)

    net = Full(m, n, stop="net").eval()
    with torch.no_grad():
        spec, time = net(mix)
    torch.onnx.export(net, (mix,), net_path, input_names=["mix"],
                      output_names=["spec", "time"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    synth = Synth(n).eval()
    torch.onnx.export(synth, (spec, time), synth_path, input_names=["spec", "time"],
                      output_names=["stems"],
                      opset_version=17, do_constant_folding=True, dynamo=False)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s_net = ort.InferenceSession(net_path, so, providers=["CPUExecutionProvider"])
    s_syn = ort.InferenceSession(synth_path, so, providers=["CPUExecutionProvider"])
    spec_o, time_o = s_net.run(None, {"mix": mix.numpy()})
    stems_o = s_syn.run(None, {"spec": spec_o, "time": time_o})[0]

    a = y_ref.numpy().astype(np.float64)
    b = stems_o.astype(np.float64)
    dd = np.abs(a - b)
    rms = float(np.sqrt((a ** 2).mean()))
    rmsd = float(np.sqrt((dd ** 2).mean()))
    snr = float(20.0 * np.log10(rms / max(rmsd, 1e-20)))
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    print("SPLIT snr=%.3f dB maxdiff=%.3e corr=%.12f" % (snr, float(dd.max()), corr), flush=True)
    per_source = []
    for i, name in enumerate(m.sources):
        ai, bi = a[0, i], b[0, i]
        di = np.abs(ai - bi)
        si = 20.0 * np.log10(float(np.sqrt((ai ** 2).mean()))
                             / max(float(np.sqrt((di ** 2).mean())), 1e-20))
        per_source.append({"source": name, "snr_db": float(si), "maxdiff": float(di.max())})
        print("  %-8s snr=%.2f dB maxdiff=%.3e" % (name, si, float(di.max())), flush=True)

    io = {
        "net": {"file": net_path, "bytes": os.path.getsize(net_path), "sha256": sha256(net_path),
                "inputs": [{"name": i.name, "shape": list(i.shape), "dtype": "float32"}
                           for i in s_net.get_inputs()],
                "outputs": [{"name": o.name, "shape": list(o.shape), "dtype": "float32"}
                            for o in s_net.get_outputs()]},
        "synth": {"file": synth_path, "bytes": os.path.getsize(synth_path),
                  "sha256": sha256(synth_path),
                  "inputs": [{"name": i.name, "shape": list(i.shape), "dtype": "float32"}
                             for i in s_syn.get_inputs()],
                  "outputs": [{"name": o.name, "shape": list(o.shape), "dtype": "float32"}
                              for o in s_syn.get_outputs()]},
    }
    for k, v in io.items():
        print("SPLITIO %s bytes=%d sha256=%s in=%s out=%s"
              % (k, v["bytes"], v["sha256"], v["inputs"], v["outputs"]), flush=True)
    report = {"ort_version": ort.__version__, "segment_samples": n, "sources": list(m.sources),
              "verify": {"snr_db": snr, "maxdiff": float(dd.max()), "corr": corr,
                         "per_source": per_source},
              "graphs": io,
              "client_note": ("run net on a 352,800-sample stereo mix, then synth on the "
                              "returned spec; release the spec after the second call")}
    os.makedirs("ci-results-demucs", exist_ok=True)
    json.dump(report, open("ci-results-demucs/split.txt", "w"), indent=1)
    print("wrote ci-results-demucs/split.txt", flush=True)
    return report


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    ck = sys.argv[2] if len(sys.argv) > 2 else "/tmp/htdemucs_6s.th"
    if mode == "selftest":
        selftest(ck)
    elif mode == "split":
        split(ck)
    elif mode == "memprobe":
        memprobe(ck, sys.argv[3] if len(sys.argv) > 3 else "/tmp/htdemucs_6s_full.onnx",
                 length=int(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        export(ck, sys.argv[3] if len(sys.argv) > 3 else "/tmp/htdemucs_6s_full.onnx")
