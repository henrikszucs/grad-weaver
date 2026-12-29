// The kernels of the "webgpu" backend, registered when this module loads: the generator of fused
// element-wise groups (which also finishes convolutions with the work after them: finished.js),
// then a kernel for each op that the backend runs (list.js). Their shaders are built in shaders/
// and wgsl/; the kinds of kernel are in helpers.js. The ops must exist before kernels can be
// registered for them, hence the import of their definitions.

import "../../../ops/definitions/index.js";
import { canView, groupOfOne } from "../../gpu/elementwise.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { computeDTypeOf } from "../dtypes.js";
import { canEmit, elementwiseOps, elementwiseShader } from "../wgsl/index.js";
import { canFinishOnShaders, emitFinished, finishes } from "./finished.js";
import { emitElementwise, passesKernel, shaderKernel } from "./helpers.js";
import { shaderKernels } from "./list.js";
import { canJoinStatistics, emitStatistics, joinsStatistics } from "./statistics.js";

registerGenerator("webgpu", {
    // WGSL is compiled by the device, so no content security policy stands in the way.
    "canGenerate": () => true,
    canEmit,
    "emit": (group, values, shapes, device) => {
        if (group.statistics) {
            return { ...emitStatistics(group, values, shapes, device), "name": "webgpu.statistics.moments" };
        }
        if (group.product) {
            return { ...emitFinished(group, values, shapes, device), "name": `webgpu.${group.product.op}.finished` };
        }
        return emitElementwise(group, values, shapes, device);
    },
    // A convolution or product whose result one group alone reads does that group's work as it stores it
    // (core/compiler/epilogues.js, finished.js); a value's mean and variance are one kernel
    // (core/compiler/statistics.js), and its plain groups read slices where they are used
    // (core/compiler/views.js). Not "vulkan"'s sums that work out the group before them
    // (core/compiler/prologues.js): in two passes, without a fence of the device's scope, they
    // made the transformers' training 1 to 4% slower (docs/plans/done/2026-12-22-webgpu-speed.md,
    // step 5).
    "canFinish": canFinishOnShaders,
    finishes,
    canJoinStatistics,
    joinsStatistics,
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
