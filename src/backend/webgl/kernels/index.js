// The kernels of the "webgl2" and "webgl" backends, registered when this module loads, the same for
// both (their shaders are written for either dialect) but for the dtypes each holds (dtypes.js):
// the generator of fused element-wise groups, then a kernel for each op that the backends run.
// Composite ops without a kernel here are lowered to their decompositions; ops with values a
// device does not hold run on the host. The ops must exist before kernels can be registered for
// them, hence the import of their definitions.

import "../../../ops/definitions/index.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { computeDTypeOf } from "../dtypes.js";
import { canEmit, elementwiseOps, elementwiseShaders } from "../glsl/index.js";
import { broadcastShader, concatShader, conv2dKernelGradientShader, conv2dShader, conv2dTransposeShader, gatherShader, matmulShader, randomUniformShader, reduceShader, scatterAddShader, sliceShader, transposeShader } from "../shaders/index.js";
import { emitElementwise, shaderKernel, VERSIONS } from "./helpers.js";

// The backends whose kernels these are.
export const WEBGL_BACKENDS = Object.keys(VERSIONS);

// Each op with a shader of its own, and the shader.
const SHADERS = {
    "matmul": matmulShader,
    "reduceSum": reduceShader,
    "reduceMean": reduceShader,
    "reduceMax": reduceShader,
    "transpose": transposeShader,
    "broadcastTo": broadcastShader,
    "slice": sliceShader,
    "concat": concatShader,
    "conv2d": conv2dShader,
    "conv2dTranspose": conv2dTransposeShader,
    "conv2dKernelGradient": conv2dKernelGradientShader,
    "gather": gatherShader,
    "scatterAdd": scatterAddShader
};

for (const [backend, version] of Object.entries(VERSIONS)) {
    registerGenerator(backend, {
        // GLSL is compiled by the browser, so no content security policy stands in the way.
        "canGenerate": () => true,
        "canEmit": (instruction, program) => canEmit(instruction, program, version),
        "emit": emitElementwise,
        "computeDType": (dtype) => computeDTypeOf(dtype, version)
    });
    // Every element-wise op the emitter knows also has a kernel of its own: a group of one. (One
    // that had none would run on the host: placement needs a kernel that runs it alone.)
    for (const op of elementwiseOps()) {
        registerKernel({
            "name": `${backend}.${op}.generated`,
            ...shaderKernel(backend, op, (node, target) => {
                // The node as a program of one instruction, so that the emitter can read it.
                const values = [...node.inputs, node.output];
                const group = { "members": [{ op, "inputs": node.inputs.map((_, index) => index), "output": node.inputs.length, "attrs": node.attrs }], "inputs": node.inputs.map((_, index) => index), "outputs": [node.inputs.length] };
                return elementwiseShaders(group, values, values.map((value) => value.shape), target).shaders[0].source;
            })
        });
    }
    for (const [op, shader] of Object.entries(SHADERS)) {
        registerKernel({ "name": `${backend}.${op}.direct`, ...shaderKernel(backend, op, shader) });
    }
}

// Philox needs 32-bit integers, and its step is a uint32, which "webgl" holds on the host.
registerKernel({ "name": "webgl2.randomUniform.philox", ...shaderKernel("webgl2", "randomUniform", randomUniformShader) });
