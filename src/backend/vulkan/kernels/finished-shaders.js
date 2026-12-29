// Convolutions and products of float32 finished by the element-wise work after them (core/
// compiler/epilogues.js), on "vulkan" and "cuda": the WGSL kernels that "webgpu" finishes, which
// take the work as a finish (../../webgpu/kernels/finished.js: which convolutions and products,
// and with which kernel at a batch size; ../../webgpu/shaders/finish.js: the work), made with this
// backend's member lines (elementwise.js), compiled and dispatched as its own kernels are. The
// products and convolutions of 16-bit floats on the matrix units are finished-products.js's.

import { finishedPass, finishingShader } from "../../webgpu/kernels/finished.js";
import { memberLines } from "./elementwise.js";
import { dispatcherOf, pipelineOf } from "./helpers.js";

/** True if a finished unit's product runs on the WGSL kernels (this file's), not on the matrix units. */
export const onShaders = (unit, values) => values[unit.product.output].dtype === "float32";

/** The generator's finishes() of a unit of this file's on `backend`: finishingShader() gives a kernel. */
export function finishesOnShaders(unit, values, shapes, device, backend) {
    return finishingShader(unit, values, shapes, device, backend) !== null;
}

/**
 * The generator's kernel of a finished convolution or product at shapes that finishesOnShaders() takes, on
 * `backend`'s `device`: it binds the convolution's inputs, the group's other inputs, then its
 * outputs (the unit's inputs, then its outputs).
 */
export function emitFinishedOnShaders(unit, values, shapes, device, backend) {
    const shader = finishingShader(unit, values, shapes, device, backend);
    const pass = finishedPass(shader, unit, values, shapes, device.target, memberLines);
    const dispatch = pass.count === 0 ? null : dispatcherOf(device, pipelineOf(device, pass.source, pass.occupancy ?? null), pass.workgroups);
    return {
        "run": (inputs, outputs) => {
            if (dispatch !== null) {
                dispatch(inputs, outputs);
            }
        },
        "source": pass.source,
        "constants": []
    };
}
