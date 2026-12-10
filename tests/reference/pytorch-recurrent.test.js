// SimpleRNN, LSTM, GRU and Bidirectional against PyTorch's own nn.RNN, nn.LSTM and nn.GRU, given
// the same weights: an implementation of their equations that is not ours. Keras's gate order is
// PyTorch's for an LSTM (input, forget, candidate, output); a GRU's update and reset gates swap,
// and GRU's resetAfter is what PyTorch computes. Padding at the end of a sequence is PyTorch's
// packed sequences: a Bidirectional layer gives zeros there, and each direction's state comes
// from the real steps. Skipped where no Python has torch (a failure under GRADWEAVER_STRICT, as
// on CI: strict.js).

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";
import { Given, numbers } from "../helpers/recurrent-reference.js";
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch"], "pytorch");
const skip = problem ?? false;
requireOnStrict("a Python with PyTorch is here", problem);

const SCRIPT = `import json, sys
import torch
case = json.load(open(sys.argv[1]))
kind, units, features = case["kind"], case["units"], case["features"]
module = {"rnn": torch.nn.RNN, "lstm": torch.nn.LSTM, "gru": torch.nn.GRU}[kind](features, units, batch_first=True, bidirectional=len(case["weights"]) == 2, dtype=torch.float64)
gates = {"rnn": 1, "lstm": 4, "gru": 3}[kind]
def ordered(values):
    # Keras's gates in PyTorch's order: a GRU's update and reset gates swap.
    if kind != "gru":
        return values
    update, reset, candidate = values.split(units, dim=0)
    return torch.cat([reset, update, candidate], dim=0)
with torch.no_grad():
    for suffix, weights in zip(["", "_reverse"], case["weights"]):
        tensor = lambda name: torch.tensor(weights[name], dtype=torch.float64)
        getattr(module, "weight_ih_l0" + suffix).copy_(ordered(tensor("kernel").reshape(features, gates * units).T))
        getattr(module, "weight_hh_l0" + suffix).copy_(ordered(tensor("recurrent").reshape(units, gates * units).T))
        getattr(module, "bias_ih_l0" + suffix).copy_(ordered(tensor("inputBias")))
        getattr(module, "bias_hh_l0" + suffix).copy_(ordered(tensor("recurrentBias")))
x = torch.tensor(case["x"], dtype=torch.float64).reshape(case["shape"])
if case["lengths"]:
    packed = torch.nn.utils.rnn.pack_padded_sequence(x, torch.tensor(case["lengths"]), batch_first=True, enforce_sorted=False)
    output, state = module(packed)
    output, _ = torch.nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=case["shape"][1])
else:
    output, state = module(x)
hidden = state[0] if kind == "lstm" else state
print(json.dumps({"output": output.flatten().tolist(), "hidden": [each.flatten().tolist() for each in hidden]}))
`;

function inPyTorch(testCase) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-recurrent-"));
    try {
        writeFileSync(join(folder, "case.json"), JSON.stringify(testCase));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "case.json")], { "encoding": "utf8", "timeout": 120000 });
        if (run.status !== 0) {
            throw new Error(`PyTorch failed:\n${run.stderr}`);
        }
        return JSON.parse(run.stdout);
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

const KINDS = { "rnn": ["SimpleRNN", 1], "lstm": ["LSTM", 4], "gru": ["GRU", 3] };

// A layer of `kind` with weights from `seed`, and those weights as PyTorch takes them: an input
// and a recurrent bias (zeros for the layers that have one bias).
function layerOf(kind, units, features, seed, options) {
    const [className, gates] = KINDS[kind];
    const width = gates * units;
    const weights = { "kernel": numbers(features * width, seed), "recurrent": numbers(units * width, seed + 1) };
    const bias = numbers(kind === "gru" ? 2 * width : width, seed + 2);
    weights.inputBias = bias.slice(0, width);
    weights.recurrentBias = kind === "gru" ? bias.slice(width) : new Array(width).fill(0);
    const layer = new gw.layers[className]({
        units, ...options, ...(kind === "lstm" ? { "unitForgetBias": false } : {}),
        "kernelInitializer": new Given(weights.kernel), "recurrentInitializer": new Given(weights.recurrent), "biasInitializer": new Given(bias)
    });
    return { layer, weights };
}

// Compares a layer (Bidirectional with `bidirectional`) with PyTorch's on sequences of `lengths`
// (padding after them; null for none): the outputs of every step and the last states.
async function agrees(kind, { bidirectional = false, lengths = null } = {}) {
    const [batch, steps, features, units] = [3, 6, 4, 5];
    const x = numbers(batch * steps * features, 70, 1);
    const options = { "returnSequences": true, "returnState": true, "mask": lengths !== null };
    const forward = layerOf(kind, units, features, 71, options);
    const backward = bidirectional ? layerOf(kind, units, features, 81, { ...options, "goBackwards": true }) : null;
    const layer = bidirectional ? new gw.layers.Bidirectional({ "layer": forward.layer, "backwardLayer": backward.layer }) : forward.layer;
    const sequence = new gw.layers.Input({ "shape": [steps, features] });
    const allowed = new gw.layers.Input({ "shape": [steps] });
    layer.connect(...(lengths === null ? [sequence] : [sequence, allowed]));
    // The output, then each direction's output state.
    const outputs = [0, 1, ...(bidirectional ? [kind === "lstm" ? 3 : 2] : [])].map((index) => layer.output(index));
    const inputs = lengths === null ? [sequence] : [sequence, allowed];
    const model = await gw.model.create({ inputs, outputs, "losses": outputs.map(() => new gw.losses.MeanSquaredError()), "optimizer": new gw.optimizers.Adam() });
    const mask = lengths === null ? null : lengths.flatMap((length) => Array.from({ "length": steps }, (_, step) => (step < length ? 1 : 0)));
    const tensors = [new gw.data.Tensor(x, [batch, steps, features]), ...(mask === null ? [] : [new gw.data.Tensor(mask, [batch, steps])])];
    const predicted = await model.predict(tensors);
    const ours = [];
    for (const output of predicted) {
        ours.push(Array.from(await output.data()));
        output.dispose();
    }
    tensors.forEach((tensor) => tensor.dispose());
    await model.dispose();

    const theirs = inPyTorch({ kind, units, features, x, "shape": [batch, steps, features], lengths, "weights": [forward.weights, ...(backward ? [backward.weights] : [])] });
    // A layer alone gives the output before a masked step again, where PyTorch gives zeros: only
    // the real steps compare. Bidirectional gives zeros, as PyTorch does.
    const real = (index) => mask === null || bidirectional || mask[Math.floor(index / units)] === 1;
    assertClose(ours[0].filter((_, index) => real(index)), theirs.output.filter((_, index) => real(index)), 1e-5);
    theirs.hidden.forEach((state, direction) => assertClose(ours[1 + direction], state, 1e-5));
}

for (const kind of Object.keys(KINDS)) {
    test(`${KINDS[kind][0]} computes what PyTorch's nn.${kind.toUpperCase()} does, with and without padding`, { skip }, async () => {
        await agrees(kind);
        await agrees(kind, { "lengths": [6, 3, 1] });
    });
    test(`Bidirectional ${KINDS[kind][0]} computes what PyTorch's bidirectional nn.${kind.toUpperCase()} does, with and without padding`, { skip }, async () => {
        await agrees(kind, { "bidirectional": true });
        await agrees(kind, { "bidirectional": true, "lengths": [2, 6, 4] });
    });
}
