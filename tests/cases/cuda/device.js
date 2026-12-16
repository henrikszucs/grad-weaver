// CUDA cases: the device of the "cuda" backend (src/backend/cuda/device/). Its buffers are ranges
// of shared blocks of device memory, counted in gw.memory() as asked for; allocations past the
// resource's limit or the GPU's are OutOfMemoryErrors; a freed buffer is refused, and a removed
// resource's device throws ResourceLostError, its pending reads too; reads given up reject; the
// GPUs are listed and chosen as on the other GPU backends, and "auto" takes the backend first on Windows
// while it is built; the probe's kernel, PTX written by hand, calculates as the backend needs;
// PTX the driver refuses fails with its JIT's log; and the "ptx" option caps the ISA. Run in Node
// by tests/cuda/cuda-device.test.js; like the other GPU cases, nothing of Node is used here.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { COUNT, probeInputs, shortfallsOf } from "../../../src/backend/gpu/probe.js";
import { PROBE_PTX } from "../../../src/backend/cuda/probe.js";
import { caseList, check, rejects, same, throws } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const CUDA = { "backend": "cuda", "options": {} };

add("buffers are ranges of shared blocks: small ones share one, a large one has its own, a freed one is given out again, and gw.memory() counts what was asked for", async () => {
    await onResource(CUDA, async (resource) => {
        const { device } = getResource(resource);
        const before = gw.memory().bytes[resource] ?? 0;
        const small = Array.from({ "length": 100 }, () => device.allocate(1000));
        check(small.every((buffer) => buffer.block === small[0].block), "small buffers share a block");
        check(small.every((buffer) => buffer.offset % 256 === 0 && buffer.address % 256n === 0n), "each starts at a multiple of 256 bytes");
        check(small.every((buffer) => buffer.address === buffer.block.address + BigInt(buffer.offset)), "a buffer's address is its block's and its offset");
        same(gw.memory().bytes[resource], before + 100 * 1000, "gw.memory() counts the bytes asked for");
        const large = device.allocate(40 * 2 ** 20);
        check(large.block !== small[0].block && large.offset === 0, "a large buffer has a block of its own");
        const freed = small[50];
        device.free(freed);
        const again = device.allocate(1000);
        check(again.block === freed.block && again.offset === freed.offset, "a freed range is given out again");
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
    const resource = await gw.backend.addResource({ "backend": "cuda", "memory": 1e6 });
    try {
        const { device } = getResource(resource);
        const tensor = new gw.data.Tensor(new Float32Array(500000), [500000]);
        await rejects(tensor.to(resource), (error) => error instanceof gw.errors.OutOfMemoryError && /of the 1000000 bytes it may use/.test(error.message), "past the limit");
        tensor.dispose();
        throws(() => device.allocate(2 ** 52), (error) => error instanceof gw.errors.OutOfMemoryError && /holds no buffer that large/.test(error.message), "past the GPU's memory");
        const moved = await new gw.data.Tensor([1, 2], [2]).to(resource);
        same(Array.from(await moved.data()), [1, 2], "what fits still moves");
        moved.dispose();
    } finally {
        await gw.backend.removeResource(resource);
    }
});

add("a freed buffer is refused, a removed resource's device throws ResourceLostError, its pending reads too, and reads given up reject", async () => {
    const resource = await gw.backend.addResource(CUDA);
    const { device } = getResource(resource);
    const freed = device.allocate(16);
    device.free(freed);
    throws(() => device.write(freed, Float32Array.of(1), "float32"), (error) => /used after it was freed/.test(error.message), "a write into a freed buffer");
    // A read given up rejects with the reason; the work queued runs, and later work after it.
    const buffer = device.allocate(16);
    device.write(buffer, Float32Array.of(1, 2, 3, 4), "float32");
    const dropped = device.read(buffer, "float32", 4);
    device.abandon(new Error("given up"));
    await rejects(dropped, (error) => error.message === "given up", "a read given up");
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

add("listDevices() names each GPU with its UUID, the device option chooses one by index or name, and \"auto\" takes the backend on Windows", async () => {
    const listed = await gw.backend.listDevices("cuda");
    check(listed.length > 0 && listed.every((each, index) => each.index === index && each.vendor === "nvidia" && /^GPU-[0-9a-f]{8}-/.test(each.uuid)), `the GPUs: ${JSON.stringify(listed)}`);
    for (const chosen of [0, listed[0].name, listed[0].name.toUpperCase()]) {
        const resource = await gw.backend.addResource({ "backend": "cuda", "device": chosen });
        same(gw.backend.listResources().find((each) => each.id === resource).device, listed[0].name, `device ${JSON.stringify(chosen)}`);
        await gw.backend.removeResource(resource);
    }
    await rejects(gw.backend.addResource({ "backend": "cuda", "device": listed.length }), (error) => error instanceof RangeError && /has no GPU/.test(error.message), "an index out of the list");
    await rejects(gw.backend.addResource({ "backend": "cuda", "device": "no such gpu" }), (error) => error instanceof RangeError && /has no GPU named/.test(error.message), "a name no GPU has");
    // "auto" opens the first GPU: on Windows, where the backend was measured, with this backend.
    const auto = await gw.backend.addResource({ "backend": "auto" });
    const taken = gw.backend.listResources().find((each) => each.id === auto).backend;
    check((taken === "cuda") === (globalThis.process?.platform === "win32"), `"auto" took "${taken}" on ${globalThis.process?.platform}`);
    await gw.backend.removeResource(auto);
});

add("the probe's kernel, PTX written by hand, calculates on the GPU as the backend needs; refused PTX fails with the JIT's log", async () => {
    await onResource(CUDA, async (resource) => {
        const { device } = getResource(resource);
        const inputs = probeInputs(true);
        const buffers = [0, 1, 2].map(() => device.allocate(device.byteLength("float32", COUNT)));
        device.write(buffers[0], inputs.a, "float32");
        device.write(buffers[1], inputs.b, "float32");
        device.launch(PROBE_PTX, "probe", [COUNT / 256, 1, 1], [256, 1, 1], buffers.map((buffer) => buffer.address));
        const read = device.read(buffers[2], "float32", COUNT);
        await device.submit();
        same(shortfallsOf(await read, true), [], "what the probe finds wrong");
        buffers.forEach((buffer) => device.free(buffer));
        const nowhere = [COUNT / 256, 1, 1];
        throws(() => device.launch(PROBE_PTX.replace("mul.rn.f32", "mul.rn.f33"), "probe", nowhere, [256, 1, 1], []), (error) => error.name === "CudaError" && /CUDA_ERROR_INVALID_PTX/.test(error.message) && /f33|syntax/i.test(error.message), "PTX with an error");
        throws(() => device.launch(PROBE_PTX, "nothing", nowhere, [256, 1, 1], []), (error) => /CUDA_ERROR_NOT_FOUND/.test(error.message), "a kernel the module lacks");
    });
});

add("the \"ptx\" option caps the PTX ISA of the device's kernels at an older driver's, and refuses one newer than this driver's", async () => {
    await onResource({ "backend": "cuda", "options": { "ptx": "8.0" } }, async (resource) => {
        same(getResource(resource).device.target.isa, "8.0", "the ISA of a CUDA 12.0 driver");
    });
    await rejects(gw.backend.addResource({ "backend": "cuda", "options": { "ptx": "99.0" } }), (error) => error instanceof TypeError && /at most/.test(error.message), "an ISA newer than the driver's");
    await rejects(gw.backend.addResource({ "backend": "cuda", "options": { "ptx": "9" } }), (error) => error instanceof TypeError, "not an ISA");
});
