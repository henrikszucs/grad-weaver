// The kernels of the "webgpu" backend, registered when this module loads: the generator of fused
// element-wise groups, then a kernel for each op that the backend runs (list.js). Their shaders
// are built in shaders/ and wgsl/; the kinds of kernel are in helpers.js. The ops must exist
// before kernels can be registered for them, hence the import of their definitions.

import "../../../ops/definitions/index.js";
import { canView, groupOfOne } from "../../gpu/elementwise.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { computeDTypeOf } from "../dtypes.js";
import { canEmit, elementwiseOps, elementwiseShader } from "../wgsl/index.js";
import { emitElementwise, passesKernel, shaderKernel } from "./helpers.js";
import { shaderKernels } from "./list.js";

registerGenerator("webgpu", {
    // WGSL is compiled by the device, so no content security policy stands in the way.
    "canGenerate": () => true,
    canEmit,
    "emit": emitElementwise,
    // Its plain groups read slices where they are used (core/compiler/views.js).
    canView,
    "computeDType": computeDTypeOf
});

// Every element-wise op the emitter knows also has a kernel of its own: a group of one. (One
// that had none would run on the host: placement needs a kernel that runs it alone.)
for (const op of elementwiseOps()) {
    registerKernel({
        "name": `webgpu.${op}.generated`,
        ...shaderKernel(op, (node, target) => {
            const { group, values, shapes } = groupOfOne(op, node);
            return elementwiseShader(group, values, shapes, target);
        })
    });
}

// The kernels of the other ops (list.js), which the "vulkan" backend registers too.
for (const kernel of shaderKernels({ "backend": "webgpu", passesKernel, shaderKernel })) {
    registerKernel(kernel);
}
