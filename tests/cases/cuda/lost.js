// CUDA cases: a kernel that fails on the GPU, one that writes outside its memory
// (CUDA_ERROR_ILLEGAL_ADDRESS), which CUDA keeps in every context of the process for the rest of
// it. The step and its pending reads reject with a ResourceLostError that names CUDA's error; a
// model of replicas on the CPU and the GPU goes on on the CPU, the primary, with its weights; every
// other "cuda" resource is lost with it, one added again is refused with the reason, and "auto"
// passes over the backend; the CPU's resources go on. The second case runs after the first, in the
// process the first lost CUDA in: tests/cuda/cuda-lost.test.js, a process of its own (step 5 of the
// hardening plan). Like the other GPU cases, nothing of Node is used here.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { agree, caseList, check, rejects, same } from "../webgpu/checks.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

export const { cases, add } = caseList();

// A kernel that writes 7 at the address it is given: 0, outside any memory.
const FAULT = [
    ".version 7.0",
    ".target sm_52",
    ".address_size 64",
    "",
    ".visible .entry fault(.param .u64 address)",
    "{",
    "    .reg .b64 %at;",
    "    .reg .b32 %value;",
    "    ld.param.u64 %at, [address];",
    "    mov.u32 %value, 7;",
    "    st.global.u32 [%at], %value;",
    "    ret;",
    "}",
    ""
].join("\n");

const byFault = (error) => error instanceof gw.errors.ResourceLostError && /CUDA_ERROR_ILLEGAL_ADDRESS/.test(error.message);

// The resources of the first case, which the second finds lost.
const made = {};

// A model of two Dense layers on `resources`; on two, replicas that divide each batch equally, the
// first resource the primary.
function modelOn(resources) {
    const input = new gw.layers.Input({ "shape": [8] });
    const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
    return gw.model.create({
        "inputs": [input], "outputs": [output], resources, "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
        ...(resources.length > 1 ? { "distribution": { "mode": "replicas", "shares": "equal" } } : {})
    });
}

const valuesOf = async (output) => {
    const values = Array.from(await output.data());
    output.dispose();
    return values;
};

add("a kernel that writes outside its memory loses the device: the step and its pending reads reject with a ResourceLostError that names CUDA's error, and a model of replicas on the CPU and the GPU goes on on the CPU with its weights", async () => {
    made.cpu = await gw.backend.addResource({ "backend": "js" });
    made.gpu = await gw.backend.addResource({ "backend": "cuda" });
    made.other = await gw.backend.addResource({ "backend": "cuda" });
    const samples = waveSamples(32);
    const epoch = (model) => model.fit(arrayDataset(samples, { "batch": 8 }), { "epochs": 1 });
    const alone = await modelOn([made.gpu]);
    const replicas = await modelOn([made.cpu, made.gpu]);
    const reference = await modelOn([made.cpu]);
    const probe = new gw.data.Tensor(samples.slice(0, 4).flatMap(({ x }) => x), [4, 8]);
    try {
        for (const model of [alone, replicas, reference]) {
            await epoch(model);
        }
        // A read queued, the kernel, then a prediction, whose step's submit meets the fault.
        const { device } = getResource(made.gpu);
        const buffer = device.allocate(16);
        const pending = device.read(buffer, "float32", 4);
        device.launch(FAULT, "fault", [1, 1, 1], [1, 1, 1], [0n]);
        await rejects(alone.predict(probe), byFault, "the step");
        await rejects(pending, byFault, "the read queued before it");
        check(!device.alive && /CUDA_ERROR_ILLEGAL_ADDRESS/.test(device.reason), `the device is lost: ${device.reason}`);
        await rejects(epoch(alone), byFault, "a step on it after");
        device.free(buffer);
        // The replicas go on without it, as the model on the CPU alone: the primary held the weights.
        const [log] = await epoch(replicas);
        const [expected] = await epoch(reference);
        agree(log.losses.train, expected.losses.train, "float64", 1e-4, "the loss of the epoch after the fault");
        agree(await valuesOf(await replicas.predict(probe)), await valuesOf(await reference.predict(probe)), "float32", 1e-4, "a prediction after it");
        same(replicas.distribution().resources.map(({ resource }) => resource), [made.cpu], "the resources the replicas go on with");
    } finally {
        probe.dispose();
        for (const model of [alone, replicas, reference]) {
            await model.dispose();
        }
    }
});

add("every other \"cuda\" resource of the process is lost with it, one added again is refused with the reason, \"auto\" passes over the backend, and the CPU's resources go on", async () => {
    check(made.gpu !== undefined, "the first case lost CUDA in this process");
    const { device } = getResource(made.other);
    check(!device.alive && /CUDA_ERROR_ILLEGAL_ADDRESS/.test(device.reason) && device.reason.includes(`"${made.gpu}"`), `the other resource is lost with it: ${device.reason}`);
    const host = new gw.data.Tensor([1, 2, 3], [3]);
    await rejects(host.to(made.other), (error) => error instanceof gw.errors.ResourceLostError, "a tensor sent to the other");
    host.dispose();
    await rejects(gw.backend.addResource({ "backend": "cuda" }), (error) => byFault(error) && /rest of the process/.test(error.message), "a resource added again");
    const chosen = await gw.backend.addResource({ "backend": "auto" });
    try {
        const { backend } = gw.backend.listResources().find(({ id }) => id === chosen);
        check(backend !== "cuda", `"auto" took ${backend}`);
        // A model trains on the CPU, and on the backend "auto" took.
        for (const resource of [made.cpu, chosen]) {
            const model = await modelOn([resource]);
            const [log] = await model.fit(arrayDataset(waveSamples(16), { "batch": 8 }), { "epochs": 1 });
            check(Number.isFinite(log.losses.train[0]), `a model trains on ${resource}`);
            await model.dispose();
        }
    } finally {
        // The lost resources are removed as any other, and gw.memory() no longer counts them.
        for (const resource of [made.gpu, made.other, chosen, made.cpu]) {
            await gw.backend.removeResource(resource);
        }
    }
    check([made.gpu, made.other].every((resource) => !(resource in gw.memory().bytes)), `gw.memory() counts no bytes of the lost resources: ${JSON.stringify(gw.memory().bytes)}`);
});
