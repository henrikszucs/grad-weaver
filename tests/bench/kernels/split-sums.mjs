// Split sums in one pass against two, one kernel at a time (docs/plans/done/2026-12-17-rest-of-the-gap.md,
// Part 1): the statistics of ResNet-50's batch normalizations at batch 16 (the variance and the mean
// over the batch, height and width of x of bfloat16, each channel's in float32; reduceWidened's
// kernels), their passes dispatched back to back 200 times, by the clock (the dispatches' time and
// the time between them, which one pass saves), the least of three rounds: in one pass, the last
// workgroup adding up (src/backend/webgpu/shaders/last-workgroup.js; "cuda"'s target takes it for
// the variance alone, but here for both), and as a target without the fence of the device's scope
// has them (two passes, the variance three). After an 8 s warm-up past NVIDIA's Vulkan driver's
// stall.
//
//   node tests/bench/kernels/split-sums.mjs                       both kinds on "vulkan" and "cuda"
//   node tests/bench/kernels/split-sums.mjs --backends cuda --kinds variance --runs 3
//
// It runs the sources (src/), in Node 26.9 or later.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { variancePasses } from "../../../src/backend/webgpu/shaders/normalize.js";
import { reduceSplitPasses } from "../../../src/backend/webgpu/shaders/reduce-split.js";

// x of each of ResNet-50's batch normalizations, batch 16, channels last.
const SHAPES = [[16, 112, 112, 64], [16, 56, 56, 64], [16, 56, 56, 256], [16, 28, 28, 128], [16, 28, 28, 512], [16, 14, 14, 256], [16, 14, 14, 1024], [16, 7, 7, 512], [16, 7, 7, 2048]];
const DISPATCHES = 200;

function parse(argv) {
    const options = { "backends": ["vulkan", "cuda"], "kinds": ["variance", "mean"], "runs": 3 };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--backends" || arg === "--kinds") {
            options[arg.slice(2)] = argv[++index].split(",");
        } else if (arg === "--runs") {
            options.runs = Number(argv[++index]);
        } else {
            throw new Error(`Unknown option ${arg}. See the comment at the top of this file.`);
        }
    }
    return options;
}

// The µs of a kernel's passes, dispatched DISPATCHES times, the least of `runs` rounds; and its passes.
async function timeOf(device, target, kind, shape, runs) {
    const node = { "op": kind === "variance" ? "variance" : "reduceMean", "attrs": { "axes": [0, 1, 2] }, "inputs": [{ shape, "dtype": "bfloat16" }], "output": { "shape": [shape[3]], "dtype": "float32" } };
    const { passes, scratch, constants = [] } = kind === "variance" ? variancePasses(node, target) : reduceSplitPasses(node, target);
    const pipelines = passes.filter((pass) => pass.count > 0).map((pass) => [device.pipeline(compileWgsl(pass.source, target).words), pass.workgroups]);
    const input = device.allocate(shape.reduce((a, b) => a * b, 1) * 2);
    const output = device.allocate(shape[3] * 4);
    const own = scratch > 0 ? [device.allocate(scratch)] : [];
    // The counters of one pass, zeros, bound before the scratch memory, as the plan binds them.
    const counters = constants.map((constant) => {
        const buffer = device.allocate(constant.values.byteLength);
        device.write(buffer, constant.values, "uint32");
        return buffer;
    });
    const addresses = new Uint8Array(BigUint64Array.from([input, ...counters, ...own, output], (buffer) => buffer.address).buffer);
    const run = async (count) => {
        for (let k = 0; k < count; k++) {
            for (const [pipeline, workgroups] of pipelines) {
                device.dispatch(pipeline, addresses, workgroups);
            }
        }
        const read = device.read(output, "float32", 1);
        await device.submit();
        await read;
    };
    await run(20);
    let least = Infinity;
    for (let round = 0; round < runs; round++) {
        const start = performance.now();
        await run(DISPATCHES);
        least = Math.min(least, (performance.now() - start) / DISPATCHES);
    }
    [input, output, ...own, ...counters].forEach((buffer) => device.free(buffer));
    return [least * 1000, pipelines.length];
}

const options = parse(process.argv.slice(2));
for (const backend of options.backends) {
    let resource;
    try {
        resource = await gw.backend.addResource({ backend });
    } catch (error) {
        console.log(`"${backend}": passed over (${error.message.split("\n")[0]})`);
        continue;
    }
    const { device } = getResource(resource);
    if (!device.target.deviceFence) {
        console.log(`"${backend}": passed over (its target has no fence of the device's scope)`);
        await gw.backend.removeResource(resource);
        continue;
    }
    for (const start = performance.now(); performance.now() - start < 8000;) {
        await timeOf(device, device.target, "variance", SHAPES[1], 1);
    }
    for (const kind of options.kinds) {
        const sums = [0, 0];
        for (const shape of SHAPES) {
            const [two, twoPasses] = await timeOf(device, { ...device.target, "deviceFence": false }, kind, shape, options.runs);
            const [one, onePasses] = await timeOf(device, { ...device.target, "onePassSaves": 1 }, kind, shape, options.runs);
            sums[0] += two;
            sums[1] += one;
            console.log(`"${backend}" ${kind} of ${shape.join(" x ")}: ${twoPasses} passes ${two.toFixed(1)} us, ${onePasses} ${one.toFixed(1)} us`);
        }
        console.log(`"${backend}" ${kind}, every shape: ${sums[0].toFixed(1)} us in two passes (or three), ${sums[1].toFixed(1)} in one`);
    }
    await gw.backend.removeResource(resource);
}
process.exit(0);
