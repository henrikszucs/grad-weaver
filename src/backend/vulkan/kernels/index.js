// The kernels of the "vulkan" backend, registered when this module loads: the generator of fused
// element-wise groups, and a kernel of each element-wise op (a group of one). Their shaders are
// WGSL (elementwise.js, shader.js, math64.js), compiled to SPIR-V by the backend's compiler
// (../wgsl/). The ops must exist before kernels can be registered for them.

import "../../../ops/definitions/index.js";
import { groupOfOne } from "../../gpu/elementwise.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { computeDTypeOf } from "../dtypes.js";
import { canEmit, elementwiseOps, elementwiseShader } from "./elementwise.js";
import { emitElementwise, shaderKernel } from "./helpers.js";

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
