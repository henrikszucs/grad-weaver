// Vulkan cases: the device of the "vulkan" backend (src/backend/vulkan/device/). Its buffers are
// ranges of shared blocks of device memory, counted in gw.memory() as asked for; allocations
// past the resource's limit or the GPU's are OutOfMemoryErrors; a freed buffer is refused, and a
// removed resource's device throws ResourceLostError, its pending reads too; work given up is
// dropped; work seen before is executed from command buffers recorded once; the GPUs are listed
// and chosen as on the other GPU backends, and "auto" takes the backend on NVIDIA's; and the
// probe's shader, written with the SPIR-V builder, calculates as the backend needs. Run in Node by
// tests/vulkan/vulkan-device.test.js; like the other GPU cases, nothing of Node is used here.

import gw from "../../../src/index.js";
import cuda from "../../../src/backend/cuda/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { probeInputs, shortfallsOf, COUNT } from "../../../src/backend/gpu/probe.js";
import { openDriver } from "../../../src/backend/vulkan/driver/index.js";
import { probeShader } from "../../../src/backend/vulkan/probe.js";
import { caseList, check, rejects, same, throws } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const VULKAN = { "backend": "vulkan", "options": {} };

// A prediction that leaves its outputs on the device returns before the GPU has run it; the block
// of its large output (one of its own), freed at once, was destroyed while the work that writes it
// was still to run, and Vulkan lost the device (found by tests/bench/large/large-profile.mjs, GPT-2's
// 823 MB of scores, 2026-12-16).
add("a large result freed before the work that writes it has run keeps the device: its own block goes once that work has run", async () => {
    await onResource(VULKAN, async (resource) => {
        const input = new gw.layers.Input({ "shape": [256] });
        const output = new gw.layers.Dense({ "units": 65536, "useBias": false, "kernelInitializer": new gw.initializers.Ones() }).connect(input);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "resources": [resource] });
        const host = new gw.data.Tensor(new Float32Array(256 * 256).fill(0.5), [256, 256]);
        const x = await host.to(resource);
        try {
            // Each result is 64 MB, more than half a block of 64 MiB: a block of its own.
            for (let run = 0; run < 8; run++) {
                (await model.predict(x)).dispose();
            }
            const scores = await model.predict(host);
            const values = await scores.data();
            scores.dispose();
            check(values.length === 256 * 65536 && values.every((value) => value === 128), "the predictions after it are right");
            check(getResource(resource).device.alive, "the device is not lost");
        } finally {
            x.dispose();
            host.dispose();
            await model.dispose();
        }
    });
});

// A step's work is sent every 64 dispatches while the rest is recorded (commands.js): a chain of
// 150 layers, each reading the one before, is the CPU's across the submits between them, and so is
// its training step.
add("a step of more dispatches than are recorded before a submit, each reading the one before, gives the CPU's results", async () => {
    const build = async (resource) => {
        const input = new gw.layers.Input({ "shape": [16] });
        let x = input;
        for (let layer = 0; layer < 150; layer++) {
            x = new gw.layers.Dense({ "units": 16, "activation": "tanh", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": layer }) }).connect(x);
        }
        return gw.model.create({ "inputs": [input], "outputs": [x], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01 }), "resources": [resource] });
    };
    const samples = Array.from({ "length": 8 }, (_, index) => ({ "x": Array.from({ "length": 16 }, (__, at) => Math.sin(index * 16 + at)), "y": new Array(16).fill(0.1) }));
    const run = async (resource) => {
        const model = await build(resource);
        try {
            const data = new gw.data.Dataset(async (index) => ({ "x": new gw.data.Tensor(samples[index].x, [16]), "y": new gw.data.Tensor(samples[index].y, [16]) }), { "batch": 8 });
            data.add(...samples.map((_, index) => index));
            await model.fit(data, { "epochs": 2 });
            data.dispose();
            const output = await model.predict(new gw.data.Tensor(samples.flatMap(({ x }) => x), [8, 16]));
            const values = await output.data();
            output.dispose();
            return values;
        } finally {
            await model.dispose();
        }
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const expected = await run(cpu);
    await gw.backend.removeResource(cpu);
    await onResource(VULKAN, async (resource) => {
        const actual = await run(resource);
        check(actual.length === expected.length && actual.every((value, index) => Math.abs(value - expected[index]) <= 1e-4 * Math.max(1, Math.abs(expected[index]))), "the predictions after training are the CPU's");
    });
});

// A run of dispatches seen before is executed from a command buffer recorded once (replays.js, step 4
// of docs/plans/done/2026-12-22-vulkan-time-between-kernels.md), counted through the process's Vulkan,
// wrapped as lost.js wraps it.
add("a prediction made again is executed from command buffers recorded once, records no dispatch from the third on, and gives the same values each time", async () => {
    const driver = await openDriver();
    const real = driver.vk;
    const counts = { "vkCmdDispatch": 0, "vkCmdExecuteCommands": 0 };
    const counted = (name) => (...args) => {
        counts[name] += 1;
        return real[name](...args);
    };
    driver.vk = new Proxy(real, { "get": (functions, name) => (name in counts ? counted(name) : functions[name]) });
    try {
        await onResource(VULKAN, async (resource) => {
            const input = new gw.layers.Input({ "shape": [16] });
            let x = input;
            for (let layer = 0; layer < 4; layer++) {
                x = new gw.layers.Dense({ "units": 16, "activation": "tanh", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": layer }) }).connect(x);
            }
            const model = await gw.model.create({ "inputs": [input], "outputs": [x], "resources": [resource] });
            const samples = new gw.data.Tensor(Array.from({ "length": 64 }, (_, at) => Math.sin(at)), [4, 16]);
            try {
                const predictions = [];
                for (let time = 0; time < 4; time++) {
                    const before = { ...counts };
                    const output = await model.predict(samples);
                    predictions.push({ "values": Array.from(await output.data()), "dispatches": counts.vkCmdDispatch - before.vkCmdDispatch, "executed": counts.vkCmdExecuteCommands - before.vkCmdExecuteCommands });
                    output.dispose();
                }
                const [first, , ...again] = predictions;
                check(first.dispatches > 1 && first.executed === 0, `the first prediction is recorded as it is: ${first.dispatches} dispatches, ${first.executed} command buffers executed`);
                again.forEach(({ dispatches, executed }) => check(dispatches === 0 && executed > 0, `a prediction made a third time or later records no dispatch and executes a command buffer: ${dispatches} dispatches, ${executed} executed`));
                predictions.forEach(({ values }) => same(values, first.values, "a prediction's values"));
            } finally {
                samples.dispose();
                await model.dispose();
            }
        });
    } finally {
        driver.vk = real;
    }
});

add("buffers are ranges of shared blocks: small ones share one, a large one has its own, a freed one is given out again, and gw.memory() counts what was asked for", async () => {
    await onResource(VULKAN, async (resource) => {
        const { device } = getResource(resource);
        const before = gw.memory().bytes[resource] ?? 0;
        const small = Array.from({ "length": 100 }, () => device.allocate(1000));
        check(small.every((buffer) => buffer.block === small[0].block), "small buffers share a block");
        check(small.every((buffer) => buffer.offset % 256 === 0), "each starts at a multiple of 256 bytes");
        const sorted = [...small].sort((a, b) => a.offset - b.offset);
        check(sorted.every((buffer, index) => index === 0 || sorted[index - 1].offset + sorted[index - 1].size <= buffer.offset), "no two overlap");
        check(small.every((buffer) => buffer.address === buffer.block.address + BigInt(buffer.offset)), "a buffer's address is its block's and its offset");
        same(gw.memory().bytes[resource], before + 100 * 1000, "gw.memory() counts the bytes asked for");
        const large = device.allocate(40 * 2 ** 20);
        check(large.block !== small[0].block && large.offset === 0, "a large buffer has a block of its own");
        const freed = small[50];
        device.free(freed);
        const again = device.allocate(1000);
        check(again.block === freed.block && again.offset === freed.offset, "a freed range is given out again");
        // Values in ranges of two blocks, written, copied across and read back.
        device.write(small[3], Float32Array.of(1, 2, 3), "float32");
        device.write(large, Float32Array.of(-4, -5), "float32");
        device.copy(small[3], large, 8, 4, 4);
        const reads = [device.read(small[3], "float32", 3), device.read(large, "float32", 3)];
        await device.submit();
        same(Array.from(await reads[0]), [1, 2, 3], "the small buffer");
        same(Array.from(await reads[1]), [-4, 2, 3], "the large one, with a range of the small one copied in");
        [...small.filter((buffer) => buffer !== freed), again, large].forEach((buffer) => device.free(buffer));
        same(gw.memory().bytes[resource] ?? 0, before, "all of it given back");
    });
});

add("an allocation past the resource's memory, or larger than the GPU holds, is an OutOfMemoryError", async () => {
    const resource = await gw.backend.addResource({ "backend": "vulkan", "memory": 1e6 });
    try {
        const { device } = getResource(resource);
        const tensor = new gw.data.Tensor(new Float32Array(500000), [500000]);
        await rejects(tensor.to(resource), (error) => error instanceof gw.errors.OutOfMemoryError && /of the 1000000 bytes it may use/.test(error.message), "past the limit");
        tensor.dispose();
        throws(() => device.allocate(2 ** 52), (error) => error instanceof gw.errors.OutOfMemoryError && /holds no buffer that large/.test(error.message), "past the GPU's largest buffer");
        const small = new gw.data.Tensor([1, 2], [2]);
        const moved = await small.to(resource);
        same(Array.from(await moved.data()), [1, 2], "what fits still moves");
        [small, moved].forEach((each) => each.dispose());
    } finally {
        await gw.backend.removeResource(resource);
    }
});

add("a freed buffer is refused, a removed resource's device throws ResourceLostError, its pending reads too, and work given up is dropped", async () => {
    const resource = await gw.backend.addResource(VULKAN);
    const { device } = getResource(resource);
    const freed = device.allocate(16);
    device.free(freed);
    throws(() => device.write(freed, Float32Array.of(1), "float32"), (error) => /used after it was freed/.test(error.message), "a write into a freed buffer");
    // Work recorded and given up: its read rejects with the reason, and later work runs.
    const buffer = device.allocate(16);
    device.write(buffer, Float32Array.of(1, 2, 3, 4), "float32");
    const dropped = device.read(buffer, "float32", 4);
    device.abandon(new Error("given up"));
    await rejects(dropped, (error) => error.message === "given up", "a read of work given up");
    device.write(buffer, Float32Array.of(5, 6, 7, 8), "float32");
    const read = device.read(buffer, "float32", 4);
    await device.submit();
    same(Array.from(await read), [5, 6, 7, 8], "work after it");
    const pending = device.read(buffer, "float32", 4);
    await gw.backend.removeResource(resource);
    await rejects(pending, (error) => error instanceof gw.errors.ResourceLostError && /was removed/.test(error.message), "a read pending when the resource is removed");
    check(!device.alive, "the device is no longer alive");
    throws(() => device.allocate(4), (error) => error instanceof gw.errors.ResourceLostError, "an allocation on a removed resource");
    await rejects(device.submit(), (error) => error instanceof gw.errors.ResourceLostError, "a submit on a removed resource");
    device.free(buffer);
});

add("listDevices() names each GPU Vulkan has, the device option chooses one by index or name, and \"auto\" takes the backend on NVIDIA's GPUs only", async () => {
    const listed = await gw.backend.listDevices("vulkan");
    check(listed.length > 0 && listed.every((each, index) => each.index === index && typeof each.name === "string" && each.name !== ""), `the GPUs: ${JSON.stringify(listed)}`);
    for (const chosen of [0, listed[0].name, listed[0].name.toUpperCase()]) {
        const resource = await gw.backend.addResource({ "backend": "vulkan", "device": chosen });
        same(gw.backend.listResources().find((each) => each.id === resource).device, listed[0].name, `device ${JSON.stringify(chosen)}`);
        await gw.backend.removeResource(resource);
    }
    await rejects(gw.backend.addResource({ "backend": "vulkan", "device": listed.length }), (error) => error instanceof RangeError && /has no GPU/.test(error.message), "an index out of the list");
    await rejects(gw.backend.addResource({ "backend": "vulkan", "device": "no such gpu" }), (error) => error instanceof RangeError && /has no GPU named/.test(error.message), "a name no GPU has");
    await rejects(gw.backend.addResource({ "backend": "vulkan", "options": { "features": ["shader-f16"] } }), (error) => error instanceof TypeError && /float64, float16, int16, int8/.test(error.message), "a feature the backend does not know");
    // Of the GPUs, "auto" opens the first listed: on NVIDIA's, where it was measured faster than
    // "webgpu", it takes this backend, but where it takes "cuda" first (on Windows); on the
    // others', another.
    const auto = await gw.backend.addResource({ "backend": "auto" });
    const taken = gw.backend.listResources().find((each) => each.id === auto).backend;
    const expected = await cuda.isAvailable({ "auto": true }) ? "cuda" : (listed[0].vendor === "nvidia" ? "vulkan" : null);
    check(expected === null ? !["cuda", "vulkan"].includes(taken) : taken === expected, `"auto" took "${taken}" on ${listed[0].name}`);
    await gw.backend.removeResource(auto);
});

add("the probe's shader, written with the SPIR-V builder, calculates on the GPU as the backend needs, through buffer addresses in push constants", async () => {
    await onResource(VULKAN, async (resource) => {
        const { device } = getResource(resource);
        for (const preserve of [true, false]) {
            const inputs = probeInputs(true);
            const buffers = [0, 1, 2].map(() => device.allocate(device.byteLength("float32", COUNT)));
            device.write(buffers[0], inputs.a, "float32");
            device.write(buffers[1], inputs.b, "float32");
            device.write(buffers[2], new Float32Array(COUNT).fill(-1), "float32");
            const constants = new BigUint64Array(buffers.map((buffer) => buffer.address));
            device.dispatch(device.pipeline(probeShader(preserve && device.target.signedZeroInfNanPreserve[32])), new Uint8Array(constants.buffer), [COUNT / 64, 1, 1]);
            const read = device.read(buffers[2], "float32", COUNT);
            await device.submit();
            const results = await read;
            buffers.forEach((buffer) => device.free(buffer));
            const shortfalls = shortfallsOf(results, true);
            // Without SignedZeroInfNanPreserve a driver may drop NaN, the infinities and -0, but
            // the arithmetic and the elements must still be right.
            const kept = preserve ? shortfalls : shortfalls.filter((line) => !/NaN, the infinities and -0/.test(line));
            same(kept, [], `what the GPU got wrong${preserve ? "" : ", without asking to keep NaN"}`);
        }
        check(device.pipeline(probeShader(false)) === device.pipeline(probeShader(false)), "a pipeline is made once for its SPIR-V");
    });
});
