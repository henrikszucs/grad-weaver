// The test of a model of the zoo, which each test file of tests/zoo/ defines with modelTest(): the
// PyTorch side run once (pytorch.js), then on each backend here (backends.js) the port in each
// precision compared with it (runs.js, compare.js), and where the model also comes in through
// PyTorch's ONNX export, the imported model too (onnx.js); each comparison's worst rows as the
// test's diagnostics. Skipped where a dataset or weights file is not downloaded (a plain skip),
// or where no Python has torch, torchvision, transformers and safetensors (a failure under
// GRADWEAVER_STRICT).

import { test } from "node:test";
import { isDownloaded } from "../../../datasets/index.mjs";
import gw from "../../../src/index.js";
import { requireOnStrict } from "../../helpers/strict.js";
import { requireAgreement, summaryOf, withKnown } from "./agreement.js";
import { precisionsOf, precisionsOn, zooBackends } from "./backends.js";
import { compareWithPyTorch, pytorchChanges, skippedRows } from "./compare.js";
import { FINE_TUNING, onnxRows } from "./onnx.js";
import { PYTORCH, runPyTorch } from "./pytorch.js";
import { runOn } from "./runs.js";

/**
 * Defines the test `title` of a model: `needs`, the datasets and weights it reads (names of
 * datasets/sources.mjs); `spec`, the PyTorch side's (python/zoo.py); `data()`, the batches, {
 * predict: { x }, step: { x, y }, run: { x, y } } of { values, shape } (an async function: it reads
 * the datasets), and for a language model generate: { x }, a prompt [1, steps] (or a list of the
 * model's inputs, the prompt at `spec.generate.input`, the others held), whose tokens written it
 * compares (`spec.generate.length` of them); `make(options, { dtype })`, the port as a model
 * (runs.js), with `generation` for a language model; `loss()`, its loss;
 * `onnx`, whether the model also comes in through PyTorch's ONNX export; `known`, the cases
 * recorded in the zoo's plan, [{ backend (all where not given), precision, what, factor, reason }]
 * (withKnown() of agreement.js), whose rows are reported each time; and `float64` false for a
 * model of integer inputs (token ids), which compile.precision "float64" does not make calculate
 * in float64 (the plan's open question 7): it is compared in float32 and bfloat16; `float16`, true
 * for a model compared in float16 too, on the GPUs, where it trains with loss scaling beside
 * PyTorch's autocast and GradScaler, the steps each skipped counted (skippedRows() of compare.js);
 * `conv1d`, the Dense layers whose modules are GPT-2's Conv1D (true: all), as importWeights()
 * takes it.
 */
export async function modelTest(title, { needs, spec, data, make, loss, onnx = false, known = [], float64 = true, float16 = false, conv1d = false }) {
    const missing = [];
    for (const name of needs) {
        if (!(await isDownloaded(name))) {
            missing.push(name);
        }
    }
    const skip = missing.length > 0 ? `not downloaded: ${missing.join(", ")} (npm run dependency -- ${missing.join(" ")})` : PYTORCH.problem ?? false;
    if (missing.length === 0) {
        requireOnStrict("a Python with PyTorch, torchvision, transformers and safetensors is here", PYTORCH.problem);
    }
    const label = title.split(" (")[0];
    test(title, { skip }, async (context) => {
        const batches = await data();
        // The arrays for the PyTorch side, by name, and the spec naming them: a part's inputs
        // "<part>-x" (or "<part>-x0", "<part>-x1", ... of several), its targets "<part>-y" (or
        // "<part>-y0", ... of a model of several losses).
        const arrays = {};
        const named = {};
        for (const part of ["predict", "step", "run", "generate"].filter((each) => batches[each])) {
            const inputs = [batches[part].x].flat();
            const names = inputs.map((_, index) => (Array.isArray(batches[part].x) ? `${part}-x${index}` : `${part}-x`));
            inputs.forEach((array, index) => { arrays[names[index]] = array; });
            named[part] = { ...spec[part], "x": Array.isArray(batches[part].x) ? names : names[0] };
            if (batches[part].y) {
                const several = Array.isArray(batches[part].y);
                const targets = [batches[part].y].flat().map((array, index) => [several ? `${part}-y${index}` : `${part}-y`, array]);
                targets.forEach(([name, array]) => { arrays[name] = array; });
                named[part].y = several ? targets.map(([name]) => name) : targets[0][0];
            }
        }
        const backends = await zooBackends();
        const precisions = precisionsOf(backends, { float16 }).filter((each) => float64 || each !== "float64");
        const pytorch = runPyTorch({ ...spec, ...named, precisions, "onnx": onnx && FINE_TUNING }, arrays);
        const changes = await pytorchChanges(pytorch);
        // A language model's scores along a text, and a beam search's along its finished candidates,
        // are along the reference's (python/zoo.py).
        const ourSpec = spec.generate ? { ...spec, "generate": { ...spec.generate, "text": pytorch.results.text, "candidates": pytorch.results.candidates } } : spec;
        for (const { backend, options, "skip": absent } of backends) {
            await context.test(`on "${backend}"`, { "skip": absent }, async (each) => {
                const resource = await gw.backend.addResource({ backend, options });
                try {
                    for (const precision of precisionsOn(backend, { float16 }).filter((each) => float64 || each !== "float64")) {
                        const ours = await runOn(resource, { make, "initial": pytorch.initial, "data": batches, "spec": ourSpec, precision, conv1d });
                        const cases = known.filter((entry) => entry.precision === precision && (entry.backend ?? backend) === backend);
                        const rows = withKnown([...compareWithPyTorch(ours, pytorch, changes, precision, { conv1d }), ...skippedRows(ours, pytorch, precision)], cases);
                        summaryOf(rows).forEach((line) => each.diagnostic(`${precision}: ${line}`));
                        rows.filter((row) => row.known).forEach((row) => each.diagnostic(`${precision}, known (${row.known}): ${row.what}: ${row.ours.toExponential(2)}, PyTorch's ${row.pytorch.toExponential(2)}`));
                        requireAgreement(rows, `${label} in ${precision} on "${backend}"`);
                    }
                    if (onnx) {
                        const rows = await onnxRows(resource, pytorch, batches, loss);
                        summaryOf(rows).forEach((line) => each.diagnostic(`ONNX: ${line}`));
                        requireAgreement(rows, `${label} through ONNX on "${backend}"`);
                    }
                } finally {
                    await gw.backend.removeResource(resource);
                }
            });
        }
    });
}
