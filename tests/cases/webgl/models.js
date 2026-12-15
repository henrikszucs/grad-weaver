// WebGL cases: what models do since the backends were built, each on "webgl2" and "webgl" (and on
// "webgl" holding values in bytes) as on the CPU (step 3 of docs/plans/done/2026-12-15-webgl-review.md):
// phases with `every`, metrics and sample weights; the running averages of weights; a
// BatchNormalization on two paths; rotary positions with a tied output layer; precision plans of
// scaled and narrow weights; a checkpoint resumed; weights imported in PyTorch's layout. The checks
// are the helpers' (tests/helpers/), which the WebGPU cases share.

import gw from "../../../src/index.js";
import { caseList, check } from "../webgpu/checks.js";
import { appliedPlanAgrees, checkpointResumes, pytorchImportAgrees, scaledTrainingAgrees } from "../../helpers/file-models.js";
import { rotaryTrainingAgrees } from "../../helpers/generation-models.js";
import { averagesAgree, phasesAgree, sharedNormAgrees } from "../../helpers/phased-models.js";

export const { cases, add } = caseList();

// Runs `use(cpu, gpu)` with a resource of the CPU and one of the configuration's backend and
// options, removed afterwards.
async function onBoth({ backend, options }, use) {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ backend, options });
    try {
        return await use(cpu, gpu);
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
}

add("a generator and a critic in phases (the generator on every second batch, samples weighed, with metrics) train as on the CPU", (devices) => onBoth(devices, phasesAgree));

add("the running averages of a model's weights are kept on the GPU as on the CPU, and predict() and evaluate() read them", (devices) => onBoth(devices, averagesAgree));

add("a BatchNormalization on two paths trains on the GPU as on the CPU, its averages updated once per path", (devices) => onBoth(devices, sharedNormAgrees));

add("a model with rotary positions and an output layer tied to its embedding trains on the GPU as on the CPU", (devices) => onBoth(devices, rotaryTrainingAgrees));

add("int8 and int4 scaled weights train on the GPU as on the CPU, their rounding there, and their file loads on the CPU", (devices) => onBoth(devices, async (cpu, gpu) => {
    const plan = await scaledTrainingAgrees(cpu, gpu);
    const host = plan.nodes.filter((node) => (node.layer === "hidden" || node.layer === "output") && !node.kernel.startsWith(`${devices.backend}.`));
    check(host.length === 0, `on the host: ${host.map((node) => `${node.op} ${node.kernel}`).join(", ")}`);
}));

add("a precision plan of narrow weights and layer outputs predicts on the GPU as on the CPU", (devices) => onBoth(devices, appliedPlanAgrees));

add("a model trained on the GPU resumes exactly from a checkpoint, its file and its int8 export predicting on the CPU as there", (devices) => onBoth(devices, checkpointResumes));

add("weights in PyTorch's layout load into a model on the GPU as on the CPU, which then predicts and trains as there", (devices) => onBoth(devices, pytorchImportAgrees));
