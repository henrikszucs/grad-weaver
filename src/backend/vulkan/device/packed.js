// Packed variables of the "vulkan" and "cuda" backends (step 10 of the hardening plan): the GPU
// backends' (../../gpu/packed.js), its unpack kernel compiled by "vulkan"'s compiler of WGSL (and
// written as PTX by "cuda"'s device) and dispatched with the addresses of its two buffers as push
// constants, as their kernels are. int8 has 8 bits of its own on them where the device has the
// feature, so only int4 and uint4 are packed there; on a "vulkan" device opened without it int8 too.

import { shaderFor } from "../../webgpu/wgsl/index.js";
import { PackedVariables } from "../../gpu/packed.js";
import { compileWgsl } from "../wgsl/index.js";

/** The packed variables of a "vulkan" or "cuda" device (its `packed`). */
export function packedVariables(device) {
    return new PackedVariables(device, {
        "make": (source) => device.pipeline(compileWgsl(source, device.target).words),
        "run": (handle, [source, target], grid) => {
            const addresses = BigUint64Array.of(source.address, target.address);
            device.dispatch(handle, new Uint8Array(addresses.buffer), grid, { "reads": [source.range], "writes": [target.range] });
        },
        // As the kernels that read what it unpacks hold the dtype (their Shader, kernels/shader.js).
        "storage": (dtype) => shaderFor(device.target).layout(dtype).storage
    });
}
