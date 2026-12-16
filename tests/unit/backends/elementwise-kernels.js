// The element-wise emitter's kernel of every op in every dtype a device of every optional feature
// calculates, compiled to SPIR-V by the "vulkan" backend's compiler: what the unit tests of the
// compiler (vulkan-wgsl.test.js) and of its writer of PTX (cuda-ptx.test.js) check.

import "../../../src/index.js";
import { groupOfOne } from "../../../src/backend/gpu/elementwise.js";
import { canEmit, elementwiseOps, elementwiseShader } from "../../../src/backend/vulkan/kernels/elementwise.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";

// The node an op makes of an input of `dtype` (and float32 where it takes two), as a kernel's
// node has it; null where the op does not take the dtype.
function nodeOf(op, dtype) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const x = ops.input("x", [2, 3], dtype);
    const calls = {
        "select": () => ops.select(ops.input("c", [2, 3], "bool"), x, x),
        "cast": () => ops.cast(x, "int16"),
        "quantize": () => ops.quantize(x, ops.input("scale", [1], "float32"), "int8")
    };
    try {
        if (calls[op]) {
            calls[op]();
        } else if (["logicalAnd", "logicalOr"].includes(op)) {
            ops[op](x, x);
        } else {
            ops[op](...(ops[op].length >= 2 ? [x, ops.input("y", [2, 3], "float32")] : [x]));
        }
    } catch {
        return null;
    }
    const node = graph.nodes.at(-1);
    const value = ({ shape, dtype: each }) => ({ shape, "dtype": each });
    return { "inputs": node.inputs.map(value), "output": value(node.outputs[0]), "attrs": node.attrs };
}

// The element-wise emitter's kernel of every op in every dtype the device calculates, compiled:
// { "op of dtype": words }, for a device's `TARGET`.
export function elementwiseKernels(TARGET) {
    const dtypes = ["float32", "float64", "float16", "bfloat16", "fp8_e4m3", "int8", "uint8", "int16", "uint16", "int32", "uint32", "bool", "int4", "uint3"];
    const kernels = {};
    for (const op of elementwiseOps()) {
        for (const dtype of dtypes) {
            const node = nodeOf(op, dtype);
            if (node === null) {
                continue;
            }
            const { group, values, shapes } = groupOfOne(op, node);
            if (canEmit(group.members[0], { values })) {
                kernels[`${op} of ${dtype}`] = compileWgsl(elementwiseShader(group, values, shapes, TARGET).source, TARGET).words;
            }
        }
    }
    return kernels;
}
