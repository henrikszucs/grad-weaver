// Ops of the user's own with several outputs (ops.define() with more than one name in `outputs`):
// an op per output, "<name>:<output>", each of the whole op's inputs and attributes, which the op
// builder's method of the op calls for all of them. A kernel has one result and a decomposition
// one value, so each part computes the op and gives its output: a composite op's decomposition is
// emitted for each, and the program merges the equal work again; a primitive op's reference kernel
// computes every output, once for each part that runs. The gradient rule is called for each output
// that a gradient reaches, the others' gradients null, with every output (emitted again, which the
// program merges too): what reaches the inputs adds up over the outputs, as a gradient does.

import { defineReferenceKernel } from "./reference/index.js";
import { defineOp, defineSeveral } from "./registry.js";

/** The parts' names of an op of several outputs. */
export const partsOf = (name, outputs) => outputs.map((output) => `${name}:${output}`);

/**
 * Defines `fields` (ops.define()'s, checked) with several `outputs`, and its `reference` kernel
 * where it has one: (inputs, attrs, outputs) -> an array, one typed array per output. Returns the
 * parts' names, for their reference kernels to be registered.
 */
export function defineOfSeveral(fields, reference) {
    const { name, outputs, shape, dtype, grad = null, decompose = null, args = [] } = fields;
    const parts = partsOf(name, outputs);
    // Every output of the op on `inputs`, emitted with the builder.
    const all = (ops, inputs, attrs) => parts.map((part) => ops[part](...inputs, ...args.map((attribute) => attrs[attribute])));
    parts.forEach((part, index) => {
        const rules = {
            "shape": (shapes, attrs) => shape(shapes, attrs)[index],
            "dtype": (dtypes, attrs) => dtype(dtypes, attrs)[index]
        };
        defineOp({
            ...fields,
            "name": part,
            "outputs": [outputs[index]],
            ...rules,
            "grad": grad === null ? null : (ops, inputs, [output], [gradient], attrs) => {
                const gradients = parts.map((_, at) => (at === index ? gradient : null));
                return grad(ops, inputs, all(ops, inputs, attrs).map((value, at) => (at === index ? output : value)), gradients, attrs);
            },
            "decompose": decompose === null ? null : (ops, inputs, attrs) => decompose(ops, inputs, attrs)[index]
        });
        if (reference !== null) {
            defineReferenceKernel(part, (inputs, attrs, output) => {
                const shapes = shape(inputs.map((input) => input.shape), attrs);
                const dtypes = dtype(inputs.map((input) => input.dtype), attrs);
                const made = outputs.map((_, at) => (at === index ? output : { "shape": shapes[at], "dtype": dtypes[at] }));
                const results = reference(inputs, attrs, made);
                if (!Array.isArray(results) || results.length !== outputs.length) {
                    throw new TypeError(`The kernel of op "${name}" must return an array of ${outputs.length} results, one per output.`);
                }
                return results[index];
            });
        }
    });
    defineSeveral(name, parts);
    return parts;
}
