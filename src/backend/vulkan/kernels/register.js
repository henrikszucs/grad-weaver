// The kernels of the "vulkan" backend's WGSL, registered for a backend that runs them: "vulkan"
// itself (index.js), and "cuda", which runs their SPIR-V written as PTX (../../cuda/kernels.js):
// the generator of fused element-wise groups, a kernel of each element-wise op (a group of one),
// and the kernels of the other ops that the "webgpu" backend registers
// (../../webgpu/kernels/list.js), whose shaders are built with the device's Shader (through its
// target); and matmul and matmulTransposed of 16-bit floats on the matrix units, where the device
// has them (matrix-product.js). A helper file: it registers nothing as it loads. The ops must exist before kernels can
// be registered for them.

import "../../../ops/definitions/index.js";
import { groupOfOne } from "../../gpu/elementwise.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { shaderKernels } from "../../webgpu/kernels/list.js";
import { computeDTypeOf } from "../dtypes.js";
import { canEmit, elementwiseOps, elementwiseShader } from "./elementwise.js";
import { emitElementwise, passesKernel, shaderKernel } from "./helpers.js";
import { matricesTake, matrixProductShader } from "./matrix-product.js";

/** Registers the kernels for `backend`, whose devices take SPIR-V (pipeline()) and dispatch it. */
export function registerShaderKernels(backend) {
    registerGenerator(backend, {
        // SPIR-V is compiled by the driver: nothing in the runtime stands in the way.
        "canGenerate": () => true,
        canEmit,
        "emit": emitElementwise,
        "computeDType": computeDTypeOf
    });
    // Every element-wise op the emitter knows also has a kernel of its own: a group of one. (One that
    // had none would run on the host: placement needs a kernel that runs it alone.)
    for (const op of elementwiseOps()) {
        registerKernel({
            "name": `${backend}.${op}.generated`,
            ...shaderKernel(op, (node, target) => {
                const { group, values, shapes } = groupOfOne(op, node);
                return elementwiseShader(group, values, shapes, target);
            }, { backend })
        });
    }
    // The kernels of the other ops, as "webgpu" registers them: float32 alone for the composite ops
    // whose kernels calculate in f32 (softmax, attention, ...), lowered in the other dtypes.
    const kernels = shaderKernels({
        backend,
        "passesKernel": (op, build, options) => passesKernel(op, build, { ...options, backend }),
        "shaderKernel": (op, shader, options) => shaderKernel(op, shader, { ...options, backend })
    });
    kernels.forEach((kernel) => registerKernel(kernel));
    // Before every other product where they take it: 72 TFLOPS against the tiled kernel's 9.
    for (const op of ["matmul", "matmulTransposed"]) {
        for (const [dtype, feature] of [["bfloat16", "bfloat16Matrix"], ["float16", "cooperativeMatrix"]]) {
            registerKernel({
                "name": `${backend}.${op}.${dtype}Matrices`,
                ...shaderKernel(op, matrixProductShader, { "dtypes": [dtype], "cost": () => 0.1, backend }),
                "requires": [feature],
                "supports": matricesTake
            });
        }
    }
}
