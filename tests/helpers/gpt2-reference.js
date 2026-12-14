// GPT-2 small in plain PyTorch, from the tensors of its model.safetensors: the forward pass
// written out (no transformers package), run on rows of tokens, for the comparison of
// tests/reference/gpt2.test.js. For each row it gives the scores of the next token (after the
// row's last), and the tokens that follow when the best one is taken every time.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const SCRIPT = `import json, sys
import torch
from safetensors.torch import load_file
F = torch.nn.functional
w = load_file(sys.argv[1])
case = json.load(open(sys.argv[2]))
norm = lambda x, name: F.layer_norm(x, (768,), w[name + ".weight"], w[name + ".bias"], 1e-5)
# GPT-2's Conv1D: a matrix [inputs, outputs] and a bias.
linear = lambda x, name: x @ w[name + ".weight"] + w[name + ".bias"]
heads = lambda part: part.view(-1, 12, 64).transpose(0, 1)
def scores(tokens):
    steps = len(tokens)
    x = w["wte.weight"][tokens] + w["wpe.weight"][:steps]
    hidden = torch.triu(torch.ones(steps, steps, dtype=torch.bool), 1)
    for block in range(12):
        at = "h." + str(block) + "."
        query, key, value = linear(norm(x, at + "ln_1"), at + "attn.c_attn").split(768, dim=1)
        weights = (heads(query) @ heads(key).transpose(1, 2) / 8).masked_fill(hidden, float("-inf")).softmax(-1)
        x = x + linear((weights @ heads(value)).transpose(0, 1).reshape(steps, 768), at + "attn.c_proj")
        x = x + linear(F.gelu(linear(norm(x, at + "ln_2"), at + "mlp.c_fc"), approximate="tanh"), at + "mlp.c_proj")
    return norm(x[-1], "ln_f") @ w["wte.weight"].T
written = []
with torch.no_grad(), open(sys.argv[3], "wb") as out:
    for row in case["rows"]:
        tokens = list(row)
        out.write(scores(tokens).numpy().astype("<f4").tobytes())
        for _ in range(case["length"]):
            tokens.append(int(scores(tokens).argmax()))
        written.append(tokens[len(row):])
print(json.dumps({"version": torch.__version__, "written": written}))
`;

/**
 * What PyTorch computes from the weights at `path` for `rows` (arrays of tokens):
 * { version, scores, written }: `scores[i]` a Float32Array of the 50,257 scores after row i,
 * `written[i]` the `length` tokens that follow it, the best one each time.
 */
export function gpt2Reference(python, path, rows, length) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-gpt2-"));
    try {
        writeFileSync(join(folder, "case.json"), JSON.stringify({ rows, length }));
        const ran = spawnSync(python, ["-I", "-c", SCRIPT, path, join(folder, "case.json"), join(folder, "scores.bin")], { "encoding": "utf-8" });
        assert.equal(ran.status, 0, ran.stderr);
        const bytes = readFileSync(join(folder, "scores.bin"));
        const all = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
        const count = all.length / rows.length;
        return { ...JSON.parse(ran.stdout), "scores": rows.map((_, index) => all.slice(index * count, (index + 1) * count)) };
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}
