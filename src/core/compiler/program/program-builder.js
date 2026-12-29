// The program while buildProgram() builds it: its values and instructions, and which instruction
// computes each value. Equal work is merged as it is added: a graph input or a variable is one
// value however often the graph uses it, small constants with equal contents are one value, and
// two instructions with the same op, version, attributes and inputs are one instruction (but work
// that autodiff emitted again for a gradient, which is one only with work like it).

import { getOp } from "../../../ops/registry.js";
import { batchFactor, isBatch } from "../../graph/batch.js";
import { sameShape } from "../../graph/shape.js";

export const formatNumber = (value) => (Object.is(value, -0) ? "-0" : String(value));

// An attribute's value as text that is equal for equal values only: numbers exactly (-0, NaN and
// the infinities apart), the batch dimension and its multiples as symbols of their own, typed
// arrays with their element type, and strings quoted, so that no separator in them can make two
// attributes look alike.
function attributeText(value) {
    if (typeof value === "number") {
        return formatNumber(value);
    }
    if (isBatch(value)) {
        return `B${batchFactor(value)}`;
    }
    if (Array.isArray(value)) {
        return `[${value.map(attributeText).join(",")}]`;
    }
    if (ArrayBuffer.isView(value)) {
        return `${value.constructor.name}[${Array.from(value, attributeText).join(",")}]`;
    }
    return JSON.stringify(value) ?? String(value);
}

// A string that is equal for equal attributes, and only for them (compiler/hoist.js names kept
// values by it too).
export function attributeKey(attrs) {
    return Object.keys(attrs).sort().map((name) => `${name}=${attributeText(attrs[name])}`).join(";");
}

export class ProgramBuilder {
    // The program's values and instructions, as index.js describes them.
    values = [];
    instructions = [];
    // Key of an instruction or leaf -> the value index that already holds its result.
    #known = new Map();
    // Value index -> the instruction that computes it.
    #producer = new Map();

    isConstant(index) {
        return this.values[index].kind === "constant";
    }

    // True if a value is a constant of one element that is `number` (-0 is not 0 here).
    isScalar(index, number) {
        return this.isConstant(index) && this.values[index].data.length === 1 && Object.is(this.values[index].data[0], number);
    }

    // True if a value has the shape and dtype of a result ({ shape, dtype }), so that it can
    // stand for the result.
    sameAs(output, index) {
        return sameShape(output.shape, this.values[index].shape) && output.dtype === this.values[index].dtype;
    }

    // The instruction that computes a value, or undefined if no instruction does (a leaf).
    producerOf(index) {
        return this.#producer.get(index);
    }

    // A leaf of kind "input" (a graph input) or "variable": one value, however often the graph
    // uses it. Every read of a variable in a step sees the same value, so they are all one value.
    // `more` of a variable: whether it is trained and its master dtype, by which a device may hold
    // it packed (backend/gpu/packed.js).
    addLeaf(kind, name, shape, dtype, more = {}) {
        const key = `${kind}:${name}`;
        if (!this.#known.has(key)) {
            this.#known.set(key, this.#addValue({ kind, name, shape, dtype, ...more }));
        }
        return this.#known.get(key);
    }

    addConstant(data, shape, dtype) {
        // Small constants with equal contents are merged.
        const key = data.length <= 16 ? `constant:${dtype}:[${shape.join(",")}]:${Array.from(data, formatNumber).join(",")}` : null;
        if (key !== null && this.#known.has(key)) {
            return this.#known.get(key);
        }
        const index = this.#addValue({ "kind": "constant", "shape": shape, dtype, data });
        if (key !== null) {
            this.#known.set(key, index);
        }
        return index;
    }

    // Adds an instruction for the work { op, attrs, inputs } (of op version `version`) whose
    // result is `output` ({ shape, dtype }), unless equal work is there already. Returns the
    // index of the value that holds the result. Work `recomputed` (an element-wise op worked out
    // again for its gradient: autodiff.js) is equal only to other such work.
    addInstruction({ op, attrs, inputs }, version, output, scope, recomputed = false) {
        const key = `${recomputed ? "again:" : ""}${op}@${version}(${inputs.join(",")}){${attributeKey(attrs)}}`;
        if (this.#known.has(key)) {
            return this.#known.get(key);
        }
        const index = this.#addValue({ "kind": "computed", "shape": output.shape, "dtype": output.dtype });
        const instruction = {
            op,
            version,
            attrs,
            inputs,
            "output": index,
            "passthrough": getOp(op, version).passthrough,
            "elementwise": getOp(op, version).elementwise,
            recomputed,
            "scopes": scope === null ? [] : [scope]
        };
        this.instructions.push(instruction);
        this.#producer.set(index, instruction);
        this.#known.set(key, index);
        return index;
    }

    #addValue(value) {
        return this.values.push(value) - 1;
    }
}
