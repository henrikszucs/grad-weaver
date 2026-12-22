// Vulkan cases: a device that Vulkan reports lost (VK_ERROR_DEVICE_LOST), at a submit and at a
// wait (the value of its timeline semaphore; its work taken but never run, as on a GPU that has
// stopped, so that no word of the GPU's tells its end: device/waits.js). A real one resets the
// GPU (Windows' TDR), and with it the display and every application's work, so the cases wrap the
// process's Vulkan (the driver's functions, which the devices read at each call): the device made
// while it watches is told it is lost, the others are not. The step and its pending reads reject
// with a ResourceLostError that names VK_ERROR_DEVICE_LOST; another "vulkan" resource and the
// CPU's go on; a model of replicas on the CPU and the lost GPU goes on on the CPU, the primary,
// with its weights; and the resource added again works. Run by tests/vulkan/vulkan-lost.test.js, a
// process of its own (step 5 of the hardening plan). Like the other GPU cases, nothing of Node is
// used here.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { openDriver } from "../../../src/backend/vulkan/driver/index.js";
import { VK_ERROR_DEVICE_LOST, VK_SUCCESS } from "../../../src/backend/vulkan/driver/results.js";
import { agree, caseList, check, rejects, same } from "../webgpu/checks.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

export const { cases, add } = caseList();

const byLoss = (error) => error instanceof gw.errors.ResourceLostError && /VK_ERROR_DEVICE_LOST/.test(error.message);

/**
 * Wraps the process's Vulkan until `restore()`: the device opened while `watching` is true has its
 * handle and queue caught, and `failing` ("submit" or "wait") makes that one's submits, or the reads
 * of its semaphore's value, answer VK_ERROR_DEVICE_LOST; at a wait, its submits are taken (VK_SUCCESS)
 * and never run. Every other call is Vulkan's own.
 */
async function wrappedVulkan() {
    const driver = await openDriver();
    const real = driver.vk;
    const wrap = { "watching": false, "target": null, "failing": null };
    driver.vk = new Proxy(real, {
        get(functions, name) {
            if (name === "vkGetDeviceQueue") {
                return (device, family, index, handle) => {
                    const result = functions.vkGetDeviceQueue(device, family, index, handle);
                    if (wrap.watching) {
                        wrap.target = { device, "queue": handle[0] };
                        wrap.watching = false;
                    }
                    return result;
                };
            }
            if (name === "vkQueueSubmit") {
                return (queue, ...rest) => {
                    if (wrap.failing === null || queue !== wrap.target?.queue) {
                        return functions.vkQueueSubmit(queue, ...rest);
                    }
                    return wrap.failing === "submit" ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
                };
            }
            if (name === "vkGetSemaphoreCounterValue") {
                return (device, ...rest) => (wrap.failing === "wait" && device === wrap.target?.device ? VK_ERROR_DEVICE_LOST : functions.vkGetSemaphoreCounterValue(device, ...rest));
            }
            return functions[name];
        }
    });
    return { wrap, "restore": () => (driver.vk = real) };
}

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

// The case of a device lost `where` ("submit" or "wait").
const lostAt = (where) => async () => {
    const { wrap, restore } = await wrappedVulkan();
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const other = await gw.backend.addResource({ "backend": "vulkan" });
    wrap.watching = true;
    let gpu = await gw.backend.addResource({ "backend": "vulkan" });
    check(wrap.target !== null, "the lost device's queue was caught");
    const samples = waveSamples(32);
    const epoch = (model) => model.fit(arrayDataset(samples, { "batch": 8 }), { "epochs": 1 });
    const models = [await modelOn([gpu]), await modelOn([cpu, gpu]), await modelOn([cpu]), await modelOn([other])];
    const [alone, replicas, reference, beside] = models;
    const probe = new gw.data.Tensor(samples.slice(0, 4).flatMap(({ x }) => x), [4, 8]);
    try {
        for (const model of models) {
            await epoch(model);
        }
        // A read queued, then a prediction, whose step's submit, or wait for its results, finds the
        // device lost.
        const { device } = getResource(gpu);
        const buffer = device.allocate(16);
        const pending = device.read(buffer, "float32", 4);
        wrap.failing = where;
        await rejects(alone.predict(probe), byLoss, "the step");
        await rejects(pending, byLoss, "the read queued before it");
        // The device stays lost by itself; Vulkan's own answers from here on, since the driver may
        // give the device added again the lost one's handles.
        wrap.failing = null;
        check(!device.alive && /VK_ERROR_DEVICE_LOST/.test(device.reason), `the device is lost: ${device.reason}`);
        await rejects(epoch(alone), byLoss, "a step on it after");
        device.free(buffer);
        // The replicas go on without it, as the model on the CPU alone: the primary held the weights.
        const [log] = await epoch(replicas);
        const [expected] = await epoch(reference);
        agree(log.losses.train, expected.losses.train, "float64", 1e-4, "the loss of the epoch after the loss");
        agree(await valuesOf(await replicas.predict(probe)), await valuesOf(await reference.predict(probe)), "float32", 1e-4, "a prediction after it");
        same(replicas.distribution().resources.map(({ resource }) => resource), [cpu], "the resources the replicas go on with");
        // Another device of the GPU goes on.
        const [besides] = await epoch(beside);
        check(Number.isFinite(besides.losses.train[0]) && getResource(other).device.alive, "another \"vulkan\" resource trains on");
        // The lost one, removed and added again, works.
        await alone.dispose();
        await gw.backend.removeResource(gpu);
        gpu = await gw.backend.addResource({ "backend": "vulkan" });
        const again = await modelOn([gpu]);
        const [log2] = await epoch(again);
        check(Number.isFinite(log2.losses.train[0]), "a model trains on the resource added again");
        await again.dispose();
    } finally {
        restore();
        probe.dispose();
        for (const model of models) {
            await model.dispose();
        }
        for (const resource of [gpu, other, cpu]) {
            await gw.backend.removeResource(resource);
        }
    }
};

add("a device that Vulkan reports lost at a submit: the step and its pending reads reject with a ResourceLostError that names it, the other resources and a model of replicas go on, and the resource added again works", lostAt("submit"));
add("a device that Vulkan reports lost at a wait for its work: the same", lostAt("wait"));
