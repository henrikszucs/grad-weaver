// Attention, AdditiveAttention and GroupQueryAttention against Keras's own layers, given the same
// weights: what they are defined as. One Python run computes every case, since TensorFlow takes a
// while to load. Skipped where no Python has Keras and TensorFlow, as on CI, which does not
// install them. Keras gives zeros at a step whose every position is masked, where these layers,
// as MultiHeadAttention, weigh all positions alike: no case masks every position of a step.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";
import { assertClose } from "../helpers/helpers.js";
import { layerOn } from "../helpers/layer-models.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");

const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import keras
results = []
for case in json.load(open(sys.argv[1])):
    sequences = [np.array(each["values"], dtype="float32").reshape(each["shape"]) for each in case["inputs"]]
    mask = None if case["mask"] is None else np.array(case["mask"]["values"]).reshape(case["mask"]["shape"]) != 0
    options = case["options"]
    if case["kind"] == "gqa":
        layer = keras.layers.GroupQueryAttention(head_dim=options["headDim"], num_query_heads=options["queryHeads"], num_key_value_heads=options["keyValueHeads"])
        query = sequences[0]
        value = sequences[1] if len(sequences) > 1 else query
        key = sequences[2] if len(sequences) > 2 else None
        steps, positions = query.shape[1], value.shape[1]
        attention_mask = None if mask is None else np.broadcast_to(mask[:, None, :] if mask.ndim == 2 else mask, (query.shape[0], steps, positions))
        call = lambda: layer(query, value, key=key, attention_mask=attention_mask, use_causal_mask=options["causal"])
        call()
        for part in ("query", "key", "value", "output"):
            dense = getattr(layer, "_" + part + "_dense")
            dense.kernel.assign(np.array(case["weights"][part]["kernel"], dtype="float32").reshape(dense.kernel.shape))
            dense.bias.assign(np.array(case["weights"][part]["bias"], dtype="float32").reshape(dense.bias.shape))
    else:
        if case["kind"] == "attention":
            layer = keras.layers.Attention(use_scale=options["useScale"], score_mode=options["scoreMode"])
        else:
            layer = keras.layers.AdditiveAttention(use_scale=options["useScale"])
        inputs = sequences if len(sequences) > 1 else [sequences[0], sequences[0]]
        call = lambda: layer(inputs, mask=None if mask is None else [None, mask], use_causal_mask=options["causal"])
        call()
        for name, values in case["weights"].items():
            variable = getattr(layer, name)
            variable.assign(np.array(values, dtype="float32").reshape(variable.shape))
    results.append(np.asarray(call()).flatten().tolist())
print(json.dumps(results))
`;

function inKeras(cases) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-"));
    try {
        writeFileSync(join(folder, "cases.json"), JSON.stringify(cases));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "cases.json")], { "encoding": "utf8", "timeout": 300000, "maxBuffer": 1 << 26 });
        if (run.status !== 0) {
            throw new Error(`Keras failed:\n${run.stderr}`);
        }
        return JSON.parse(run.stdout.trim().split("\n").at(-1));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

const random = new Random(11, "keras-attention");
const normals = (count) => Array.from({ "length": count }, () => random.normal());
const BATCH = 2;
// Sequences of `count` inputs: a query [4, 3]; a value (and key) [5, 3]; a value [5, 2] and key [5, 3].
const SEQUENCES = [[[4, 3]], [[4, 3], [5, 3]], [[4, 3], [5, 2], [5, 3]]];
// A mask per position (the first always allowed, so that a causal step sees one at least), and
// one per step and position, each step allowed its first position.
const PER_POSITION = { "shape": [5], "values": [1, 0, 1, 1, 0, 1, 1, 0, 0, 1] };
const PER_STEP = { "shape": [4, 5], "values": Array.from({ "length": 40 }, (_, index) => (index % 5 === 0 || (index * 7) % 3 !== 0 ? 1 : 0)) };

/**
 * A case: ours, run in the interpreter, and what Keras is given. `layer` is ours; `weights(model)`
 * sets its variables and gives them as Keras names them.
 */
function caseOf(kind, layer, options, count, mask, weights) {
    const sequences = SEQUENCES[count - 1];
    const shapes = mask ? [...sequences, mask.shape] : sequences;
    const model = layerOn(layer, shapes);
    const kerasWeights = weights(model);
    const inputs = sequences.map((shape) => ({ "shape": [BATCH, ...shape], "values": normals(BATCH * shape[0] * shape[1]) }));
    const ours = model.run([...inputs.map((each) => each.values), ...(mask ? [mask.values] : [])], BATCH).values;
    model.release();
    const kerasMask = mask && { "shape": [BATCH, ...mask.shape], "values": mask.values };
    return { ours, "keras": { kind, options, inputs, "mask": kerasMask, "weights": kerasWeights } };
}

function cases() {
    const all = [];
    for (const scoreMode of ["dot", "concat"]) {
        for (const useScale of [false, true]) {
            for (const count of [1, 2, 3]) {
                // Self-attention has 4 positions, which PER_POSITION does not fit.
                for (const mask of count === 1 ? [null] : [null, PER_POSITION]) {
                    for (const causal of [false, true]) {
                        const options = { scoreMode, useScale, causal };
                        all.push(caseOf("attention", new Attention({ scoreMode, useScale, causal, "mask": mask !== null }), options, count, mask, (model) => {
                            const given = {};
                            if (useScale) {
                                model.setWeight("scale", [0.6]);
                                given.scale = [0.6];
                            }
                            if (scoreMode === "concat") {
                                model.setWeight("concatScoreWeight", [1.4]);
                                given.concat_score_weight = [1.4];
                            }
                            return given;
                        }));
                    }
                }
            }
        }
    }
    for (const useScale of [true, false]) {
        for (const count of [2, 3]) {
            for (const [mask, causal] of [[null, false], [PER_POSITION, true]]) {
                all.push(caseOf("additive", new AdditiveAttention({ useScale, causal, "mask": mask !== null }), { useScale, causal }, count, mask, (model) => (useScale ? { "scale": model.weight("scale") } : {})));
            }
        }
    }
    const biased = { "biasInitializer": new gw.initializers.RandomUniform({ "min": -0.5, "max": 0.5 }) };
    for (const [queryHeads, keyValueHeads] of [[4, 2], [4, 1], [2, 2]]) {
        for (const [count, mask, causal] of [[1, null, true], [2, PER_POSITION, false], [3, PER_STEP, true], [3, null, false]]) {
            const options = { "headDim": 2, queryHeads, keyValueHeads, causal };
            all.push(caseOf("gqa", new GroupQueryAttention({ ...options, ...biased, "mask": mask !== null }), options, count, mask,
                (model) => Object.fromEntries(["query", "key", "value", "output"].map((part) => [part, { "kernel": model.weight(`${part}/kernel`), "bias": model.weight(`${part}/bias`) }]))));
        }
    }
    return all;
}

const { AdditiveAttention, Attention, GroupQueryAttention } = gw.layers;

test("Attention, AdditiveAttention and GroupQueryAttention compute what Keras's own do, given the same weights", { "skip": problem ?? false }, () => {
    const all = cases();
    const theirs = inKeras(all.map((each) => each.keras));
    all.forEach(({ ours }, index) => assertClose(ours, theirs[index], 1e-4));
});
