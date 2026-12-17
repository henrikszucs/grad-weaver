// Reductions of element-wise work (core/compiler/prologues.js): a reduceSum or reduceMean of
// float32 that reads a copy of the fused group computing its input, which the split reduction's
// kernel (../../webgpu/shaders/reduce-split.js) works out as it loads each element, from the
// group's inputs at that element's place (the element-wise emitter's members: elementwise.js):
// the input is never written out and read back. Where the reduction is not split at a batch size
// (splitPays()), the plan runs the group and the reduction apart. The split's partial sums go to a
// buffer that the plan keeps as the kernel's constant (written once, with zeros), since generated
// kernels have no scratch memory of their own; so do the counters of a split sum in one pass
// (../../webgpu/shaders/last-workgroup.js).

import { getDType } from "../../../core/dtype/index.js";
import { sameShape, sizeOf } from "../../../core/graph/shape.js";
import { reduceSplitPasses, splitPays } from "../../webgpu/shaders/reduce-split.js";
import { broadcastSteps, offsetExpression } from "../../webgpu/wgsl/indexing.js";
import { memberLines } from "./elementwise.js";
import { dispatcherOf, pipelineOf } from "./helpers.js";

const REDUCTIONS = new Set(["reduceSum", "reduceMean"]);

/**
 * The generator's canStart(reduction, unit, program, device): whether `device` can run a
 * reduction of the value that the fused group `unit` computes, working the group out as it loads:
 * a sum or mean of float32, its group reading no variable of integers (which a plan may hold
 * packed), within the device's bindings (the group's inputs, the counters, the partial sums and
 * the result).
 */
export function canStart(reduction, unit, { values }, device) {
    const [input] = reduction.inputs;
    return REDUCTIONS.has(reduction.op) && values[reduction.output].dtype === "float32" && values[input].dtype === "float32"
        && unit.inputs.every((index) => values[index].kind !== "variable" || getDType(values[index].dtype).kind === "float")
        && unit.inputs.length + 3 <= device.maxBindings;
}

// The node of a unit's reduction, for its kernel: concrete shapes.
function reductionNode({ op, attrs, inputs, output }, values, shapes) {
    const record = (index) => ({ "shape": shapes[index], "dtype": values[index].dtype });
    return { op, attrs, "inputs": inputs.map(record), "output": record(output) };
}

/**
 * The generator's starts(unit, values, shapes, device): whether the reduction of a unit of
 * canStart() is split at these shapes, which its kernel takes; else the plan runs it apart.
 */
export function starts(unit, values, shapes) {
    const node = reductionNode(unit.reduction, values, shapes);
    return sizeOf(node.inputs[0].shape) > 0 && splitPays(node);
}

// The prologue of reduceSplitPasses() for a unit: its inputs' bindings, and value0(i), element i
// of the reduction's input worked out from them.
function prologueOf(unit, values, shapes) {
    const [input] = unit.reduction.inputs;
    const shape = shapes[input];
    return (shader) => {
        const operands = new Map();
        const loads = unit.inputs.map((index, k) => {
            const own = shapes[index];
            const at = sameShape(own, shape) ? "i" : sizeOf(own) === 1 ? "0u" : offsetExpression("i", shape, broadcastSteps(own, shape));
            operands.set(index, { "name": `r${k}`, "dtype": values[index].dtype });
            return `    let r${k} = ${shader.load(`input${k}[${at}]`, values[index].dtype)};`;
        });
        const members = memberLines(shader, unit.members, values, operands);
        return {
            "declarations": unit.inputs.map((index, k) => `@group(0) @binding(${k}) var<storage, read> input${k}: array<${shader.layout(values[index].dtype).storage}>;`),
            "helpers": [`fn value0(i: u32) -> ${shader.computeOf(values[input].dtype)} {`, ...loads, ...members, `    return ${operands.get(input).name};`, "}"]
        };
    };
}

/**
 * The generator's kernel of a reduction of a group's work, at shapes that starts() takes: the
 * split reduction's two passes, which bind the unit's inputs, the partial sums, then the result.
 */
export function emitStarted(unit, values, shapes, device) {
    const node = reductionNode(unit.reduction, values, shapes);
    const { passes, scratch, constants } = reduceSplitPasses(node, device.target, prologueOf(unit, values, shapes));
    const dispatches = passes.filter((pass) => pass.count > 0).map((pass) => dispatcherOf(device, pipelineOf(device, pass.source), pass.workgroups));
    // The kernel's constants, which it writes: the counters of a sum in one pass, then the partial
    // sums, as the passes bind them after the group's inputs.
    const own = [...constants, ...(scratch > 0 ? [{ "values": new Float32Array(scratch / 4), "dtype": "float32" }] : [])];
    return {
        "run": (inputs, outputs, kept) => {
            for (const dispatch of dispatches) {
                dispatch(inputs, [...kept.map((constant) => constant.data), outputs[0]], kept.length);
            }
        },
        "source": passes.map((pass) => pass.source).join("\n"),
        "constants": own
    };
}
