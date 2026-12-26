// int32 on "webgl" (GLSL ES 1.00, which has no integers) as indices: the GPU holds an int32 value
// as the float32 number nearest to it, exact below 2^24 in magnitude. Rounding is monotonic, so a
// larger value is held as a float32 of at least 2^24 in magnitude and of its sign: still larger
// (or smaller) than every value below 2^24, and equal to none. The device stores no int32 value
// (canStore(): a variable, a tensor or a kept result must hold every int32 value as it is), but
// an instruction takes int32 values on the GPU where its result is exact from them as held, so
// that Embedding, the sparse losses and argMax stay on the GPU (step 9 of
// docs/plans/done/2026-12-08-solid-backends.md):
// - gather, indexSelect and takeAlong, and scatterAdd, indexAdd, indexMax and addAlong, their indices,
//   where the axis they index has at most 2^24 elements: an index out of range stays out of
//   range, and names none;
// - greater and equal, where the other operand is known to be below 2^24 in magnitude;
// - a cast to bool: a value is held as 0 only if it is 0;
// - every op, int32 values known to be below 2^24 in magnitude, which it holds exactly;
// - argMax and argSort, their results, indices along an axis of at most 2^24 elements: the ops
//   that give int32 values on the GPU (supports() in dtypes.js), which the host reads back exactly.
// Known below 2^24: a constant whose values all are, argMax's and argSort's results, and what
// shares the memory of one (reshape).

const LIMIT = 2 ** 24;

// Per program, the values known to be int32 below 2^24 in magnitude.
const known = new WeakMap();

// A length of an axis that is at most LIMIT (a symbolic one, the batch, is not known to be).
const short = (length) => typeof length === "number" && length <= LIMIT;

// The length of the axis an instruction's `axis` attribute names in a shape.
const axisOf = (shape, axis) => shape[axis < 0 ? axis + shape.length : axis];

function givesIndices(instruction, values) {
    return (instruction.op === "argMax" || instruction.op === "argSort") && short(axisOf(values[instruction.inputs[0]].shape, instruction.attrs.axis));
}

/** The values of a program known to be int32 below 2^24 in magnitude, a Set of their indices. */
function smallIndices(program) {
    let small = known.get(program);
    if (small === undefined) {
        const { values, instructions } = program;
        small = new Set();
        values.forEach((value, index) => {
            if (value.kind === "constant" && value.dtype === "int32" && value.data.every((each) => Math.abs(each) < LIMIT)) {
                small.add(index);
            }
        });
        for (const instruction of instructions) {
            if (givesIndices(instruction, values) || (instruction.passthrough && small.has(instruction.inputs[0]) && values[instruction.output].dtype === "int32")) {
                small.add(instruction.output);
            }
        }
        known.set(program, small);
    }
    return small;
}

// True if operand `position` of an instruction, int32, may be held inexactly for it.
function takesHeld(instruction, position, values, small) {
    const { op, inputs, attrs } = instruction;
    switch (op) {
        case "gather":
            return position === 1 && short(values[inputs[0]].shape[0]);
        case "indexSelect":
            return position === 1 && short(axisOf(values[inputs[0]].shape, attrs.axis));
        case "scatterAdd":
            return position === 0 && short(attrs.rows);
        case "indexAdd":
        case "indexMax":
            return position === 1 && short(attrs.size);
        case "takeAlong":
            return position === 1 && short(axisOf(values[inputs[0]].shape, attrs.axis));
        case "addAlong":
            return position === 1 && short(attrs.size);
        case "greater":
        case "equal":
            return small.has(inputs[1 - position]);
        case "cast":
            return values[instruction.output].dtype === "bool";
        default:
            return false;
    }
}

/**
 * True if the GPU holds every value of an instruction for it: of a dtype it stores
 * (`stores(dtype)`), or int32, as above.
 * - instruction: { op, inputs, output, attrs, passthrough }; program: { values, instructions }
 */
export function holdsIndicesFor(instruction, program, stores) {
    const { values } = program;
    const small = smallIndices(program);
    const { output, inputs } = instruction;
    const unstored = (index) => !stores(values[index].dtype);
    if (![output, ...inputs].filter(unstored).every((index) => values[index].dtype === "int32")) {
        return false;
    }
    if (unstored(output) && !givesIndices(instruction, values)) {
        return false;
    }
    return inputs.every((index, position) => !unstored(index) || small.has(index) || takesHeld(instruction, position, values, small));
}
