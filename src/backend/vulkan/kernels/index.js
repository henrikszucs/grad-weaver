// The kernels of the "vulkan" backend, registered when this module loads: the generator of fused
// element-wise groups, a kernel of each element-wise op (a group of one), and the kernels of the
// other ops that the "webgpu" backend registers (../../webgpu/kernels/list.js), whose shaders are
// built with this backend's Shader (shader.js, through the target: device/target.js). All are
// WGSL, compiled to SPIR-V by the backend's compiler (../wgsl/). The ops must exist before kernels
// can be registered for them.

import "../../../ops/definitions/index.js";
import { groupOfOne } from "../../gpu/elementwise.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { computeDTypeOf } from "../dtypes.js";
import { canEmit, elementwiseOps, elementwiseShader } from "./elementwise.js";
import { shaderKernels } from "../../webgpu/kernels/list.js";
import { emitElementwise, passesKernel, shaderKernel } from "./helpers.js";

registerGenerator("vulkan", {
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
        "name": `vulkan.${op}.generated`,
        ...shaderKernel(op, (node, target) => {
            const { group, values, shapes } = groupOfOne(op, node);
            return elementwiseShader(group, values, shapes, target);
        })
    });
}

// The kernels of the other ops, as "webgpu" registers them: float32 alone for the composite ops
// whose kernels calculate in f32 (softmax, attention, ...), lowered in the other dtypes.
for (const kernel of shaderKernels({ "backend": "vulkan", passesKernel, shaderKernel })) {
    registerKernel(kernel);
}
