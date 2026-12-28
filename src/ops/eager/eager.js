// An eager op (gw.ops.eager.<op>): an op of the op builder called on tensors, run as a step of that
// one op (step.js), kept in a cache that every op and resource shares. A call's tensors, where the
// builder takes symbolic tensors, and its numbers, where the op takes them as inputs, are fed:
// numbers as scalars of the dtype the builder would give their constants. Its other arguments
// (an axis, a shape, a dtype) are the op's attributes, part of the step's signature.

import { defaultResource } from "../../backend/registry.js";
import { scalarDType } from "../../core/graph/builder.js";
import { Tensor } from "../../core/tensor/index.js";
import { getOp, hasOp, hasSeveral, listSeverals } from "../registry.js";
import { StepCache } from "./cache.js";
import { onGpu, placeOf, signatureKey } from "./signature.js";
import { makeStep, runStep } from "./step.js";

/** The most steps the eager ops keep, and the most bytes those steps may hold between runs. */
export const STEP_LIMIT = 256;
export const BYTE_LIMIT = 64 * 2 ** 20;

/** The steps of the eager ops, shared by every op and resource. */
export const steps = new StepCache(STEP_LIMIT, BYTE_LIMIT);

// What stands in a call's arguments for one that is fed: its position among the fed ones.
class Fed {
    constructor(position) {
        this.position = position;
    }

    toJSON() {
        return { "fed": this.position };
    }
}

// The definition that says which arguments of the builder's method `name` are an op's inputs: the
// op's, or its first part's for an op of several outputs; null for a method of the builder alone
// (split), whose numbers are all attributes.
function definitionOf(name) {
    if (hasOp(name)) {
        return getOp(name);
    }
    return hasSeveral(name) ? getOp(new Map(listSeverals()).get(name)[0]) : null;
}

/**
 * A call's arguments taken apart: { fed, template, reference }: what is fed (its tensors, in the
 * order given, also those in an array, as concat's; and its numbers where the op takes inputs and
 * turns numbers into constants), the arguments with each of those replaced by a Fed, and the first
 * of the op's input tensors that is not "bool", whose dtype a number takes where it holds it
 * (scalarDType()), or null.
 */
function separate(name, args) {
    const definition = definitionOf(name);
    const inputs = definition === null ? 0 : (definition.variadic ? 1 : definition.inputs.length);
    const scalars = definition?.scalars ?? false;
    const fed = [];
    let reference = null;
    const take = (value, input) => {
        if (input && reference === null && value instanceof Tensor && value.dtype !== "bool") {
            reference = value;
        }
        fed.push(value);
        return new Fed(fed.length - 1);
    };
    const part = (value, input) => ((value instanceof Tensor || (input && scalars && typeof value === "number")) ? take(value, input) : value);
    const template = args.map((argument, position) => {
        const input = position < inputs;
        return Array.isArray(argument) ? argument.map((item) => part(item, input)) : part(argument, input);
    });
    return { fed, template, reference };
}

// The arguments of a call for the builder: `template` with each Fed replaced by its input.
function fill(template, inputs) {
    const value = (item) => (item instanceof Fed ? inputs[item.position] : item);
    return template.map((argument) => (Array.isArray(argument) ? argument.map(value) : value(argument)));
}

// What JSON cannot tell apart, told apart: numbers it writes as null or as 0, undefined, typed
// arrays (by their kind), symbols.
function written(key, value) {
    if (value === undefined) {
        return "\u0000undefined";
    }
    if (typeof value === "number" && (!Number.isFinite(value) || Object.is(value, -0))) {
        return `\u0000${Object.is(value, -0) ? "-0" : String(value)}`;
    }
    if (ArrayBuffer.isView(value)) {
        return { "typed": Object.prototype.toString.call(value), "values": Array.from(value, (item) => written("", item)) };
    }
    return typeof value === "symbol" || typeof value === "bigint" ? `\u0000${String(value)}` : value;
}

/**
 * Calls the builder's method `name` on `args` as an eager op: resolves to its result, a tensor, or
 * an array of them for a method that gives several; on the GPU resource that holds its tensors, or
 * on the host. Its step is kept for the next call of the same signature.
 */
export async function callEager(name, args) {
    const { fed, template, reference } = separate(name, args);
    const what = `gw.ops.eager.${name}()`;
    const { "resource": placed, onDevice } = placeOf(fed, undefined, onGpu, what);
    const resource = placed ?? await defaultResource();
    const dtypes = fed.map((value) => (typeof value === "number" ? scalarDType(value, reference) : null));
    const numberDType = (position) => dtypes[position];
    const key = signatureKey(resource, `${name}${JSON.stringify(template, written)}`, fed, onDevice, numberDType);
    let step = steps.get(key);
    const fresh = step === undefined;
    if (fresh) {
        step = makeStep((ops, inputs) => ops[name](...fill(template, inputs)), fed, { resource, onDevice, numberDType, what });
        steps.set(key, step);
    }
    const results = await runStep(step, fed);
    if (fresh) {
        steps.measure(key, step);
    }
    return results;
}
