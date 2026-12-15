// gw.model.import() of the parts of a latent diffusion model as PyTorch's exporters write them,
// against ONNX Runtime: a small denoiser of three inputs (an image, a time per sample, a text's
// states) made of what Stable Diffusion's U-Net is: GroupNorm (a Reshape, InstanceNormalization
// and a Reshape back from the TorchScript exporter), SiLU, the time as sines and cosines through
// two Linear layers added to the channels, attention over the image's pixels and over the text
// (scaled_dot_product_attention), GEGLU with erf, a nearest resize and a skip concatenated; and a
// text encoder as CLIP's: token and position embeddings, a causal mask built from the sequence's
// shape and expanded to the batch, a pooled output picked by argmax (a Range over the batch, which
// is not read, so the import takes `outputs`). Skipped where no Python has torch, onnx and
// onnxruntime (a plain skip, as onnx-import.test.js).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { neededNodes } from "../../src/core/runtime/step.js";
import { INTERNALS } from "../../src/model/model.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["torch", "onnx", "onnxruntime", "numpy"], "pytorch");
const skip = problem === null ? false : "no Python with torch, onnx and onnxruntime: pip install onnx onnxruntime onnxscript into .venvs/pytorch/ (tests/bench/README.md)";

const SCRIPT = `import json, math, sys, warnings
import numpy as np, onnxruntime, torch, torch.nn as nn, torch.nn.functional as F
warnings.filterwarnings("ignore")
folder = sys.argv[1]
torch.manual_seed(0)

class Attention(nn.Module):
    def __init__(self, width, context, heads=2):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False); self.k = nn.Linear(context, width, bias=False)
        self.v = nn.Linear(context, width, bias=False); self.out = nn.Linear(width, width)
    def forward(self, x, context=None):
        context = x if context is None else context
        split = lambda t: t.reshape(t.shape[0], -1, self.heads, t.shape[-1] // self.heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(context)), split(self.v(context)))
        return self.out(y.transpose(1, 2).reshape(x.shape[0], -1, x.shape[-1]))

class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.norm1 = nn.GroupNorm(4, i, eps=1e-5); self.conv1 = nn.Conv2d(i, o, 3, 1, 1); self.time = nn.Linear(32, o)
        self.norm2 = nn.GroupNorm(4, o, eps=1e-5); self.conv2 = nn.Conv2d(o, o, 3, 1, 1); self.skip = nn.Conv2d(i, o, 1)
    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x))) + self.time(t)[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Conv2d(4, 16, 3, 1, 1); self.t1 = nn.Linear(16, 32); self.t2 = nn.Linear(32, 32)
        self.down = Block(16, 16); self.pool = nn.Conv2d(16, 16, 3, 2, 1); self.mid = Block(16, 16)
        self.norm = nn.GroupNorm(4, 16, eps=1e-6); self.proj_in = nn.Conv2d(16, 16, 1)
        self.ln1 = nn.LayerNorm(16); self.own = Attention(16, 16); self.ln2 = nn.LayerNorm(16); self.cross = Attention(16, 12)
        self.ln3 = nn.LayerNorm(16); self.geglu = nn.Linear(16, 64); self.ff = nn.Linear(32, 16); self.proj_out = nn.Conv2d(16, 16, 1)
        self.upconv = nn.Conv2d(16, 16, 3, 1, 1); self.up = Block(32, 16)
        self.out_norm = nn.GroupNorm(4, 16); self.out = nn.Conv2d(16, 4, 3, 1, 1)
    def forward(self, sample, timestep, states):
        freqs = torch.exp(-math.log(10000) * torch.arange(8, dtype=torch.float32) / 8)
        angles = timestep[:, None].float() * freqs[None]
        t = self.t2(F.silu(self.t1(torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1))))
        x = self.inp(sample)
        skip = self.down(x, t)
        h = self.mid(self.pool(skip), t)
        b, c, height, width = h.shape
        y = self.proj_in(self.norm(h)).permute(0, 2, 3, 1).reshape(b, height * width, c)
        y = y + self.own(self.ln1(y))
        y = y + self.cross(self.ln2(y), states)
        a, gate = self.geglu(self.ln3(y)).chunk(2, dim=-1)
        y = y + self.ff(a * F.gelu(gate))
        h = h + self.proj_out(y.reshape(b, height, width, c).permute(0, 3, 1, 2))
        h = self.upconv(F.interpolate(h, scale_factor=2.0, mode="nearest"))
        return self.out(F.silu(self.out_norm(self.up(torch.cat([h, skip], dim=1), t))))

class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(40, 12); self.positions = nn.Embedding(6, 12); self.register_buffer("ids", torch.arange(6)[None])
        self.norm = nn.LayerNorm(12); self.q = nn.Linear(12, 12); self.k = nn.Linear(12, 12); self.v = nn.Linear(12, 12); self.final = nn.LayerNorm(12)
    def forward(self, ids):
        b, s = ids.shape
        x = self.tokens(ids) + self.positions(self.ids[:, :s])
        mask = torch.full((s, s), torch.finfo(torch.float32).min).triu(1)[None, None].expand(b, 1, s, s)
        y = self.norm(x)
        scores = (self.q(y) * 12 ** -0.5).view(b, s, 1, 12).transpose(1, 2) @ self.k(y).view(b, s, 1, 12).transpose(1, 2).transpose(2, 3) + mask
        x = x + (scores.softmax(-1) @ self.v(y).view(b, s, 1, 12).transpose(1, 2)).transpose(1, 2).reshape(b, s, 12)
        last = self.final(x)
        return last, last[torch.arange(b), ids.to(torch.int).argmax(dim=-1)]

rng = np.random.default_rng(1)
feeds = {"sample": rng.standard_normal((3, 4, 8, 8)).astype(np.float32), "timestep": np.array([981.0, 500.0, 1.0], dtype=np.float32), "states": rng.standard_normal((3, 6, 12)).astype(np.float32)}
for name, value in feeds.items():
    value.tofile(f"{folder}/{name}.bin")
ids = rng.integers(0, 40, (3, 6)).astype(np.int64)
ids.astype(np.int32).tofile(f"{folder}/ids.bin")
results = {}
denoiser = Denoiser().eval()
example = tuple(torch.from_numpy(value[:2]) for value in feeds.values())
batch = torch.export.Dim("batch")
for dynamo in (False, True):
    path = f"{folder}/denoiser-{'dynamo' if dynamo else 'script'}.onnx"
    if dynamo:
        torch.onnx.export(denoiser, example, path, dynamo=True, input_names=list(feeds), dynamic_shapes={"sample": {0: batch}, "timestep": {0: batch}, "states": {0: batch}})
    else:
        torch.onnx.export(denoiser, example, path, dynamo=False, opset_version=17, input_names=list(feeds), output_names=["noise"], dynamic_axes={name: {0: "batch"} for name in feeds})
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    results[path.split("/")[-1]] = session.run(None, feeds)[0].ravel().tolist()
torch.onnx.export(Text().eval(), (torch.from_numpy(ids[:2]),), f"{folder}/text.onnx", dynamo=False, opset_version=17, input_names=["ids"], output_names=["states", "pooled"], dynamic_axes={"ids": {0: "batch", 1: "sequence"}})
session = onnxruntime.InferenceSession(f"{folder}/text.onnx", providers=["CPUExecutionProvider"])
results["text.onnx"] = session.run(["states"], {"ids": ids})[0].ravel().tolist()
print(json.dumps(results))
`;

const close = (actual, expected, what, tolerance = 1e-4) => {
    assert.equal(actual.length, expected.length, `${what}: the number of values`);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) <= tolerance * Math.max(1, Math.abs(expected[index])), `${what}: ${value} for ${expected[index]} at ${index}`));
};

const opsOf = (model) => [...neededNodes(model[INTERNALS]().built.predict.fetches, [])].map((node) => node.op);
const count = (ops, op) => ops.filter((each) => each === op).length;

test("a denoiser and a text encoder of PyTorch's exporters, as a latent diffusion model's, predict as ONNX Runtime does", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-onnx-diffusion-"));
    try {
        const ran = spawnSync(PYTHON, ["-c", SCRIPT, folder], { "encoding": "utf-8", "env": { ...process.env, "PYTHONIOENCODING": "utf-8" }, "maxBuffer": 64 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const expected = JSON.parse(ran.stdout.trim().split("\n").at(-1));
        const file = (name) => readFileSync(join(folder, name));
        const floats = (name, shape) => new gw.data.Tensor(new Float32Array(Uint8Array.from(file(`${name}.bin`)).buffer), shape);
        const inputs = [floats("sample", [3, 4, 8, 8]), floats("timestep", [3]), floats("states", [3, 6, 12])];
        for (const name of ["denoiser-script.onnx", "denoiser-dynamo.onnx"]) {
            const model = await gw.model.import(file(name), { "files": file });
            const [noise] = await model.predict(inputs);
            close([...await noise.data()], expected[name], name);
            noise.dispose();
            // Eight GroupNorms and three LayerNorms, each one normalize whichever way the exporter
            // wrote it, and none of them a transpose: those left are the image's in and out and
            // the resize's axes. Both attentions are our op (their MatMul, Softmax and MatMul are
            // not there), which takes the heads as they are projected: none of their transposes,
            // but two for each key of the newer exporter, which turns it with its heads merged.
            const ops = opsOf(model);
            assert.equal(count(ops, "normalize"), 8 + 3, `${name}: ${ops.join(" ")}`);
            assert.equal(count(ops, "attention"), 2, `${name}: ${ops.join(" ")}`);
            assert.equal(count(ops, "softmax"), 0, `${name}: ${ops.join(" ")}`);
            assert.equal(count(ops, "transpose"), name === "denoiser-script.onnx" ? 5 : 11, `${name}: the transposes`);
            await model.dispose();
        }
        // The text encoder: its pooled output is not read; its states are, on a batch of 3.
        await assert.rejects(gw.model.import(file("text.onnx"), { "shapes": { "ids": [null, 6] } }), /Importing ONNX: node/);
        const text = await gw.model.import(file("text.onnx"), { "shapes": { "ids": [null, 6] }, "outputs": ["states"] });
        const ids = new gw.data.Tensor(new Int32Array(Uint8Array.from(file("ids.bin")).buffer), [3, 6], { "dtype": "int32" });
        const states = await text.predict(ids);
        close([...await states.data()], expected["text.onnx"], "text.onnx");
        [...inputs, ids, states].forEach((tensor) => tensor.dispose());
        await text.dispose();
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
