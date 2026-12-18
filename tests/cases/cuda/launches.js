// CUDA cases: the launches a "cuda" device holds until its stream is used for anything else, and
// sends as a graph where the same launches were sent before (src/backend/cuda/device/launches.js).
// Launches sent again read what their buffers hold then; launches that differ in their push
// constants alone are not taken for each other; memory given back while launches are held is
// given back after they ran; launches held when work fails within its turn are dropped. Run in
// Node by tests/cuda/cuda-launches.test.js; like the other GPU cases, nothing of Node is used here.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { inTurn } from "../../../src/core/runtime/turns.js";
import { caseList, rejects, same } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const CUDA = { "backend": "cuda", "options": {} };

// A kernel that adds its first buffer's first four values to its second's.
const ADD = [
    "@group(0) @binding(0) var<storage, read> input0: array<f32>;",
    "@group(0) @binding(1) var<storage, read_write> output0: array<f32>;",
    "@compute @workgroup_size(64)",
    "fn main(@builtin(global_invocation_id) id: vec3u) {",
    "    if (id.x < 4u) { output0[id.x] = output0[id.x] + input0[id.x]; }",
    "}"
].join("\n");

// The push constants of a kernel that binds `buffers`: their addresses.
const addresses = (...buffers) => new Uint8Array(BigUint64Array.from(buffers, (buffer) => buffer.address).buffer);

// Five launches of ADD from `from` into `to`, which starts at 0: `to` ends as five times `values`.
async function fiveTimes(device, pipeline, from, to, values) {
    device.write(from, Float32Array.from(values), "float32");
    device.write(to, new Float32Array(4), "float32");
    for (let k = 0; k < 5; k++) {
        device.dispatch(pipeline, addresses(from, to), [1, 1, 1]);
    }
    const read = device.read(to, "float32", 4);
    await device.submit();
    return Array.from(await read);
}

add("the same launches sent again, from a graph, read what their buffers hold then", async () => {
    await onResource(CUDA, async (resource) => {
        const { device } = getResource(resource);
        const pipeline = device.pipeline(compileWgsl(ADD, device.target).words);
        const [from, to] = [device.allocate(16), device.allocate(16)];
        for (const [run, values] of [[1, 2, 3, 4], [-1, 0.5, 8, 100], [7, 7, 7, 7], [0, 1, 0, 1]].entries()) {
            same(await fiveTimes(device, pipeline, from, to, values), values.map((value) => 5 * value), `run ${run + 1}`);
        }
        [from, to].forEach((buffer) => device.free(buffer));
    });
});

add("launches that differ in their push constants alone are not taken for each other", async () => {
    await onResource(CUDA, async (resource) => {
        const { device } = getResource(resource);
        const pipeline = device.pipeline(compileWgsl(ADD, device.target).words);
        const [from, to, other] = [device.allocate(16), device.allocate(16), device.allocate(16)];
        await fiveTimes(device, pipeline, from, to, [1, 1, 1, 1]);
        same(await fiveTimes(device, pipeline, from, to, [2, 2, 2, 2]), [10, 10, 10, 10], "into the first buffer, from a graph");
        same(await fiveTimes(device, pipeline, from, other, [3, 3, 3, 3]), [15, 15, 15, 15], "into another");
        const first = device.read(to, "float32", 4);
        await device.submit();
        same(Array.from(await first), [10, 10, 10, 10], "the first buffer as it was");
        [from, to, other].forEach((buffer) => device.free(buffer));
    });
});

add("memory given back while launches are held is given back after they ran", async () => {
    await onResource(CUDA, async (resource) => {
        const { device } = getResource(resource);
        const pipeline = device.pipeline(compileWgsl(ADD, device.target).words);
        // Larger than a block: a block of its own, freed (cuMemFree) as the buffer is.
        const large = device.allocate(80 * 2 ** 20);
        const to = device.allocate(16);
        device.write(large, Float32Array.of(1, 2, 3, 4), "float32");
        device.write(to, new Float32Array(4), "float32");
        for (let k = 0; k < 5; k++) {
            device.dispatch(pipeline, addresses(large, to), [1, 1, 1]);
        }
        device.free(large);
        const read = device.read(to, "float32", 4);
        await device.submit();
        same(Array.from(await read), [5, 10, 15, 20], "the launches ran before their memory went");
        device.free(to);
        const moved = await new gw.data.Tensor([1, 2], [2]).to(resource);
        same(Array.from(await moved.data()), [1, 2], "the device works after");
        moved.dispose();
    });
});

// abandon() rejected the reads of work that failed within its turn (core/runtime/turns.js) but
// left its launches held, and the next turn's first copy sent them: into buffers the failed step
// may have given back since. They are dropped now; copies and writes are on the stream already.
add("launches held when work fails within its turn are not sent with the next turn's", async () => {
    await onResource(CUDA, async (resource) => {
        const { device } = getResource(resource);
        const pipeline = device.pipeline(compileWgsl(ADD, device.target).words);
        const [from, to] = [device.allocate(16), device.allocate(16)];
        device.write(from, Float32Array.of(1, 2, 3, 4), "float32");
        device.write(to, new Float32Array(4), "float32");
        await device.submit();
        const reason = new Error("the work failed");
        await rejects(inTurn(device, async () => {
            device.dispatch(pipeline, addresses(from, to), [1, 1, 1]);
            throw reason;
        }), (error) => error === reason, "the failed turn");
        const values = await inTurn(device, async () => {
            const read = device.read(to, "float32", 4);
            await device.submit();
            return read;
        });
        same(Array.from(values), [0, 0, 0, 0], "the failed turn's launch was not sent");
        same(await fiveTimes(device, pipeline, from, to, [1, 2, 3, 4]), [5, 10, 15, 20], "launches after it run");
        [from, to].forEach((buffer) => device.free(buffer));
    });
});
