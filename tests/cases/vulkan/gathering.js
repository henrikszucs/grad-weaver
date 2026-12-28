// Vulkan cases: the work of submits that wait for nothing (a device's submit(false): the eager ops'
// and Computations' steps, which read nothing back), gathered and sent in one vkQueueSubmit
// (src/backend/vulkan/device/gathering.js): at the 16th such submit, in the next task, or with a
// submit that waits, in the order it was recorded; abandon() gives up only what was recorded after
// it; and a chain of eager ops sends few submits and gives the CPU's results. The cases wrap the
// process's Vulkan (the driver's functions, which the devices read at each call) to count its
// submits. Run in Node by tests/vulkan/vulkan-gathering.test.js; like the other GPU cases, nothing
// of Node is used here.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { nextTask } from "../../../src/backend/gpu/tasks.js";
import { openDriver } from "../../../src/backend/vulkan/driver/index.js";
import { GATHERED_MOST } from "../../../src/backend/vulkan/device/gathering.js";
import { agree, caseList, check, same } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const VULKAN = { "backend": "vulkan", "options": {} };

// Runs `work(device, submits, resource)` on a "vulkan" resource of its own, the process's
// vkQueueSubmit counted: `submits()` is how many were made since the last `submits(0)`.
async function counted(work) {
    const driver = await openDriver();
    const real = driver.vk;
    let count = 0;
    driver.vk = new Proxy(real, {
        get(functions, name) {
            return name === "vkQueueSubmit" ? (...args) => ((count += 1), functions.vkQueueSubmit(...args)) : functions[name];
        }
    });
    try {
        await onResource(VULKAN, async (resource) => {
            const { device } = getResource(resource);
            await work(device, (reset) => (reset === 0 ? (count = 0) : count), resource);
        });
    } finally {
        driver.vk = real;
    }
}

// `length` buffers of four float32 values, the first holding 1, 2, 3, 4.
async function chainOf(device, length) {
    const buffers = Array.from({ length }, () => device.allocate(16));
    device.write(buffers[0], new Float32Array([1, 2, 3, 4]), "float32");
    await device.submit();
    return buffers;
}

add("work that no submit waits for is gathered: sent in one vkQueueSubmit at the 16th such submit, in the next task, or with a submit that waits, in its order", async () => {
    await counted(async (device, submits) => {
        const buffers = await chainOf(device, 2 * GATHERED_MOST + 2);
        // Copies along the chain, each reading the one before it, each its own submit.
        const along = (from, to) => {
            for (let k = from; k < to; k++) {
                device.copy(buffers[k], buffers[k + 1], 16);
                device.submit(false);
            }
        };
        try {
            submits(0);
            along(0, GATHERED_MOST - 1);
            check(submits() === 0, `${GATHERED_MOST - 1} submits that wait for nothing sent nothing (${submits()})`);
            along(GATHERED_MOST - 1, GATHERED_MOST);
            check(submits() === 1, `the ${GATHERED_MOST}th sent them all, in one (${submits()})`);
            along(GATHERED_MOST, GATHERED_MOST + 4);
            await nextTask();
            check(submits() === 2, `those after it were sent in the next task (${submits()})`);
            // A read of the chain's end, after copies still gathered: its submit sends them with it.
            along(GATHERED_MOST + 4, 2 * GATHERED_MOST + 1);
            const read = device.read(buffers[2 * GATHERED_MOST + 1], "float32", 4);
            await device.submit();
            check(submits() === 3, `a submit that waits sent the work gathered before it with its own, in one (${submits()})`);
            same(Array.from(await read), [1, 2, 3, 4], "the values at the chain's end, copied in order");
        } finally {
            buffers.forEach((buffer) => device.free(buffer));
        }
    });
});

add("abandon() gives up the work recorded since the last submit, and the work gathered before it is sent", async () => {
    await counted(async (device, submits) => {
        const [source, gathered, abandoned] = await chainOf(device, 3);
        try {
            device.write(abandoned, new Float32Array([9, 9, 9, 9]), "float32");
            await device.submit();
            submits(0);
            device.copy(source, gathered, 16);
            device.submit(false);
            device.copy(source, abandoned, 16);
            device.abandon();
            await nextTask();
            check(submits() === 1, `the gathered work was sent (${submits()})`);
            const reads = [device.read(gathered, "float32", 4), device.read(abandoned, "float32", 4)];
            await device.submit();
            same(Array.from(await reads[0]), [1, 2, 3, 4], "the gathered copy ran");
            same(Array.from(await reads[1]), [9, 9, 9, 9], "the copy given up did not");
        } finally {
            [source, gathered, abandoned].forEach((buffer) => device.free(buffer));
        }
    });
});

add("a chain of eager ops on a \"vulkan\" resource sends a few submits for its 40 steps, and gives the CPU's results", async () => {
    await counted(async (device, submits, resource) => {
        const host = new gw.data.Tensor(Float32Array.from({ "length": 1000 }, (_, k) => k / 7), [1000]);
        const chain = async (start) => {
            let x = start;
            for (let k = 0; k < 20; k++) {
                const scaled = await gw.ops.eager.mul(x, 0.5);
                if (x !== start) {
                    x.dispose();
                }
                x = await gw.ops.eager.add(scaled, 1);
                scaled.dispose();
            }
            return x;
        };
        const there = await host.to(resource);
        try {
            // The steps compiled first: a new step's first run waits for its kernels.
            (await chain(there)).dispose();
            await nextTask();
            submits(0);
            const result = await chain(there);
            const sent = submits();
            const expected = await chain(host);
            agree(Array.from(await result.data()), Array.from(await expected.data()), "float32", 0, "the chain's results");
            check(sent <= 6, `40 steps sent ${sent} submits`);
            result.dispose();
            expected.dispose();
        } finally {
            there.dispose();
            host.dispose();
            gw.ops.eager.clear();
        }
    });
});
