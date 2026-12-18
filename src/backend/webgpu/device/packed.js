// Packed variables of the "webgpu" backend (step 10 of the distribution plan): the GPU backends'
// (../../gpu/packed.js), its unpack kernel a pipeline of its WGSL and a dispatch with a bind group.
// int8 and int4 take 32 bits here (dtypes.js), so both are packed.

import { PackedVariables } from "../../gpu/packed.js";
import { layoutOf } from "../dtypes.js";

/** The packed variables of a "webgpu" device (its `packed`). */
export function packedVariables(device) {
    return new PackedVariables(device, {
        "make": (source) => device.pipeline(source),
        "run": (handle, buffers, grid) => device.dispatch(handle, device.bindGroup(handle, buffers), grid),
        "storage": (dtype) => layoutOf(dtype, device.target).storage,
        "compiled": () => device.compiled()
    });
}
