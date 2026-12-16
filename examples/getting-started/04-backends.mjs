// Mock-up: every part works today, but the dataset holds no samples, so the file does not run as
// it is. The last part needs two GPUs, and Node 26.9 or later for the "vulkan" backend; "cuda"
// needs Node 26.9 or later too, an NVIDIA GPU and NVIDIA's driver of CUDA 13 (R580 or later).
//
// Use the fastest backend that is available, train on two GPUs, look at what the compiler
// chose, stop training early, handle device errors, and keep values on the GPU.

import gw from "gradweaver";

// --- Pick a backend -------------------------------------------------------------------------

// "auto" takes the fastest backend this machine has: a native GPU backend where it was measured
// faster (on NVIDIA's GPUs in Node, "cuda" on Windows and "vulkan" elsewhere), then WebGPU, then
// WebGL, then the CPU ("wasm", or "js" where WebAssembly cannot run).
const resource = await gw.backend.addResource({ "backend": "auto" });
console.log(gw.backend.listResources());   // shows which backend was picked

// To decide yourself, ask first:
if (!await gw.backend.isAvailable("webgpu")) {
    console.warn("No WebGPU here; training will be slower.");
}
// Or name a backend: "cuda" reaches an NVIDIA GPU through its driver alone (no CUDA toolkit).
if (await gw.backend.isAvailable("cuda")) {
    const nvidia = await gw.backend.addResource({ "id": "nvidia", "backend": "cuda" });
    console.log(await gw.backend.listDevices("cuda"));   // [{ index, name, vendor, uuid, ... }]
    await gw.backend.removeResource(nvidia);
}

// --- The model does not change with the backend ---------------------------------------------

const input = new gw.layers.Input({ "shape": [784] });
const hidden = new gw.layers.Dense({ "units": 128, "activation": "relu" }).connect(input);
const output = new gw.layers.Dense({ "units": 10 }).connect(hidden);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam(),
    "resources": [resource]
});

// What did the compiler choose for this device, and how much memory will it need?
const plan = model.plan();
console.table(plan.nodes);
console.log(`planned peak memory: ${plan.peakMemory} bytes`);

// Is there anything to know? On a GPU, a dtype it cannot calculate in natively (fp8) runs in a
// wider one: the results are the dtype's, the speed is not. float64 runs on the host. Each
// diagnostic has a level, a stable code, and the dtype, ops and layers it is about.
for (const diagnostic of model.diagnostics()) {
    if (diagnostic.level === "warning") {
        console.warn(`${diagnostic.code}: ${diagnostic.message}`);
    }
}

const dataset = new gw.data.Dataset(async (item) => ({
    "x": new gw.data.Tensor(item.x, [784]),
    "y": new gw.data.Tensor(item.y, [10])
}), { "batch": 64 });

// --- Stop early, and handle device errors ---------------------------------------------------

const stop = new AbortController();
document.querySelector("#stop")?.addEventListener("click", () => stop.abort());

try {
    const history = await model.fit(dataset, { "epochs": 100, "signal": stop.signal });
    console.log(`finished ${history.length} epochs`);
} catch (error) {
    if (error instanceof gw.errors.OutOfMemoryError) {
        console.error(`${error.resource} could not allocate ${error.bytes} bytes; try a smaller batch`);
    } else if (error instanceof gw.errors.ResourceLostError) {
        console.error(`lost ${error.resource}; reload the last checkpoint`);
    } else {
        throw error;
    }
}

// --- Keep values on the GPU ----------------------------------------------------------------

// A tensor is made on the host; to() copies it onto a resource. predict() on inputs there gives
// its outputs there too, without a trip through the host, and data() reads them back.
const probe = new gw.data.Tensor(new Float32Array(784), [1, 784]);
const onDevice = await probe.to(resource);
const scores = await model.predict(onDevice);
console.log(scores.resource, await scores.data());   // the resource's id, then the values
[probe, onDevice, scores].forEach((tensor) => tensor.dispose());

// --- Check for leaks, then clean up ---------------------------------------------------------

console.log(gw.memory());   // { tensors: 0, bytes: { host: ..., [resource]: ... } }

await model.dispose();
await gw.backend.removeResource(resource);

// --- Two GPUs in one machine (Node): each batch is divided between them ---------------------

// listDevices("vulkan") names them, discrete GPUs first; "device" takes an index or a name.
await gw.backend.addResource({ "id": "gpu0", "backend": "vulkan", "device": 0 });
await gw.backend.addResource({ "id": "gpu1", "backend": "vulkan", "device": 1 });

const parallel = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam(),
    "resources": ["gpu0", "gpu1"]   // the first one applies the weight updates
});
await parallel.fit(dataset, { "epochs": 10 });
await parallel.dispose();
