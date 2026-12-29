// The kernels of the "vulkan" backend's WGSL, registered for a backend that runs them: "vulkan"
// itself (index.js), and "cuda", which runs their SPIR-V written as PTX (../../cuda/kernels.js):
// the generator of fused element-wise groups, a kernel of each element-wise op (a group of one),
// and the kernels of the other ops that the "webgpu" backend registers
// (../../webgpu/kernels/list.js), whose shaders are built with the device's Shader (through its
// target), float32 attention and its gradient by tiles among them; and matmul, matmulTransposed,
// the convolutions and attention of 16-bit floats on the matrix units, where the device has them
// (matrix-product.js, conv-matrices.js, attention-matrices.js),
// whose products the generator finishes with the element-wise work after them where it can
// (finished-products.js), as it does the convolutions of float32 on the WGSL kernels
// (finished-convolutions.js), and works out the element-wise work before a split sum or mean
// (reduction-prologues.js). A helper file: it registers nothing as it loads. The ops must exist
// before kernels can be registered for them.

import "../../../ops/definitions/index.js";
import { canView, groupOfOne } from "../../gpu/elementwise.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { canFinishConvolution } from "../../webgpu/kernels/finished.js";
import { shaderKernels } from "../../webgpu/kernels/list.js";
import { computeDTypeOf } from "../dtypes.js";
import { canEmit, elementwiseOps, elementwiseShader } from "./elementwise.js";
import { emitElementwise, passesKernel, shaderKernel } from "./helpers.js";
import { attentionGradMatricesPasses } from "./attention-grad-matrices.js";
import { attentionMatricesPasses } from "./attention-matrices.js";
import { convMatricesPasses, convMatricesTake } from "./conv-matrices.js";
import { emitFinishedConvolution, finishesConvolution, onShaders } from "./finished-convolutions.js";
import { canFinish, emitFinished, finishes } from "./finished-products.js";
import { canStart, emitStarted, starts } from "./reduction-prologues.js";
import { canJoinStatistics, emitStatistics, joinsStatistics } from "./statistics.js";
import { matricesTake, matrixProductPasses } from "./matrix-product.js";

/** Registers the kernels for `backend`, whose devices take SPIR-V (pipeline()) and dispatch it. */
export function registerShaderKernels(backend) {
    registerGenerator(backend, {
        // SPIR-V is compiled by the driver: nothing in the runtime stands in the way.
        "canGenerate": () => true,
        canEmit,
        "emit": (group, values, shapes, device) => {
            if (group.product) {
                const kernel = onShaders(group, values) ? emitFinishedConvolution(group, values, shapes, device, backend) : emitFinished(group, values, shapes, device);
                return { ...kernel, "name": `${backend}.${group.product.op}.finished` };
            }
            if (group.reduction) {
                return { ...emitStarted(group, values, shapes, device), "name": `${backend}.${group.reduction.op}.ofFused` };
            }
            if (group.statistics) {
                return { ...emitStatistics(group, values, shapes, device), "name": `${backend}.statistics.moments` };
            }
            return emitElementwise(group, values, shapes, device);
        },
        "canFinish": (product, unit, program, device) => canFinish(product, unit, program, device) || canFinishConvolution(product, unit, program, device),
        "finishes": (unit, values, shapes, device) => (onShaders(unit, values) ? finishesConvolution(unit, values, shapes, device, backend) : finishes(unit, values, shapes, device)),
        canStart,
        starts,
        canJoinStatistics,
        joinsStatistics,
        canView,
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
    const matrices = [["bfloat16", "bfloat16Matrix", "int16"], ["float16", "cooperativeMatrix", "float16"]];
    const products = [["matmul", matrixProductPasses, matricesTake], ["matmulTransposed", matrixProductPasses, matricesTake], ["conv2d", convMatricesPasses, convMatricesTake], ["conv2dTranspose", convMatricesPasses, convMatricesTake], ["conv2dKernelGradient", convMatricesPasses, convMatricesTake]];
    for (const [op, passes, takes] of products) {
        for (const [dtype, feature] of matrices) {
            registerKernel({
                "name": `${backend}.${op}.${dtype}Matrices`,
                ...passesKernel(op, passes, { "dtypes": [dtype], "cost": () => 0.1, backend }),
                "requires": [feature],
                "supports": takes
            });
        }
    }
    // attention and its gradient where they can be one op (attention's oneOp()): general kernels, so
    // that the ops are kept whole; their sequences held in 16 bits (the feature of their storage).
    for (const [dtype, feature, storage] of matrices) {
        for (const [op, passes] of [["attention", attentionMatricesPasses], ["attentionGrad", attentionGradMatricesPasses]]) {
            registerKernel({
                "name": `${backend}.${op}.${dtype}Matrices`,
                ...passesKernel(op, passes, { "dtypes": [dtype], "cost": () => 0.1, backend }),
                "requires": [feature, storage]
            });
        }
    }
}
