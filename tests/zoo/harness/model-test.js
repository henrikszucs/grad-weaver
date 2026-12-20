// The test of a model of the zoo, which each test file of tests/zoo/ defines with modelTest(): the
// PyTorch side run once (pytorch.js), then on each backend here (backends.js) the port in each
// precision compared with it (runs.js, compare.js), and where the model also comes in through
// PyTorch's ONNX export, the imported model too (onnx.js); each comparison's worst rows as the
// test's diagnostics. Skipped where a dataset or weights file is not downloaded (a plain skip),
// or where no Python has torch, torchvision and safetensors (a failure under GRADWEAVER_STRICT).

import { test } from "node:test";
import { isDownloaded } from "../../../datasets/index.mjs";
import gw from "../../../src/index.js";
import { requireOnStrict } from "../../helpers/strict.js";
import { requireAgreement, summaryOf, withKnown } from "./agreement.js";
import { precisionsOf, precisionsOn, zooBackends } from "./backends.js";
import { compareWithPyTorch, pytorchChanges } from "./compare.js";
import { onnxRows } from "./onnx.js";
import { PYTORCH, runPyTorch } from "./pytorch.js";
import { runOn } from "./runs.js";

/**
 * Defines the test `title` of a model: `needs`, the datasets and weights it reads (names of
 * datasets/sources.mjs); `spec`, the PyTorch side's (python/zoo.py); `data()`, the batches, {
 * predict: { x }, step: { x, y }, run: { x, y } } of { values, shape } (an async function: it reads
 * the datasets); `make(options, { dtype })`, the port as a model (runs.js); `loss()`, its loss;
 * `onnx`, whether the model also comes in through PyTorch's ONNX export; and `known`, the cases
 * recorded in the zoo's plan, [{ backend (all where not given), precision, what, factor, reason }]
 * (withKnown() of agreement.js), whose rows are reported each time.
 */
export async function modelTest(title, { needs, spec, data, make, loss, onnx = false, known = [] }) {
    const missing = [];
    for (const name of needs) {
        if (!(await isDownloaded(name))) {
            missing.push(name);
        }
    }
    const skip = missing.length > 0 ? `not downloaded: ${missing.join(", ")} (npm run dependency -- ${missing.join(" ")})` : PYTORCH.problem ?? false;
    if (missing.length === 0) {
        requireOnStrict("a Python with PyTorch, torchvision and safetensors is here", PYTORCH.problem);
    }
    const label = title.split(" (")[0];
    test(title, { skip }, async (context) => {
        const batches = await data();
        const arrays = { "predict-x": batches.predict.x, "step-x": batches.step.x, "step-y": batches.step.y, "run-x": batches.run.x, "run-y": batches.run.y };
        const backends = await zooBackends();
        const pytorch = runPyTorch({ ...spec, "precisions": precisionsOf(backends), onnx }, arrays);
        const changes = await pytorchChanges(pytorch);
        for (const { backend, options, "skip": absent } of backends) {
            await context.test(`on "${backend}"`, { "skip": absent }, async (each) => {
                const resource = await gw.backend.addResource({ backend, options });
                try {
                    for (const precision of precisionsOn(backend)) {
                        const ours = await runOn(resource, { make, "initial": pytorch.initial, "data": batches, spec, precision });
                        const cases = known.filter((entry) => entry.precision === precision && (entry.backend ?? backend) === backend);
                        const rows = withKnown(compareWithPyTorch(ours, pytorch, changes, precision), cases);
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
