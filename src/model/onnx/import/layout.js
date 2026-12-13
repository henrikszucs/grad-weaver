// The layout pass of an ONNX import: a value of the graph may stand for the file's value transposed
// ({ kind: "tensor", tensor, perm }: the file's value is transpose(tensor, perm), its axis a the
// tensor's axis perm[a]), as a convolution's result does, channels last where the file has it
// channels first. The ops that do not care (the element-wise ones) compute on the tensor as it is
// and give the same perm; those of an axis (concatenations, softmax, reductions, normalizations,
// the pools) take it moved by perm; the others get the file's layout, a transpose made where it is
// asked for (a reshape where it only moves dimensions of size 1). So the transposes around one
// convolution meet those around the next and cancel.

/** The ops that compute element by element: any layout of their operands, the result's the same. */
export const LAYOUT_FREE = new Set([
    "Add", "Sub", "Mul", "Div", "Pow", "Mod", "Max", "Min", "Sum", "Mean", "Neg", "Abs", "Sqrt", "Reciprocal",
    "Exp", "Log", "Sin", "Cos", "Tanh", "Erf", "Floor", "Ceil", "Round", "Sign", "Relu", "Sigmoid", "Softplus",
    "Softsign", "Mish", "Elu", "Selu", "LeakyRelu", "PRelu", "HardSigmoid", "HardSwish", "Gelu", "Equal",
    "Greater", "Less", "GreaterOrEqual", "LessOrEqual", "Not", "And", "Or", "Xor", "IsNaN", "IsInf", "Where",
    "Cast", "Clip", "Identity", "Dropout"
]);

const range = (count) => Array.from({ "length": count }, (_, index) => index);

/** The permutations of an image of `rank` axes channels first (the file's) from channels last (ours), and back. */
export const toFirst = (rank) => [0, rank - 1, ...range(rank - 2).map((axis) => axis + 1)];
export const toLast = (rank) => [0, ...range(rank - 2).map((axis) => axis + 2), 1];

/** The permutation that undoes `perm`. */
export const inverse = (perm) => range(perm.length).map((axis) => perm.indexOf(axis));

const same = (a, b) => a.length === b.length && a.every((axis, index) => axis === b[index]);

/** The shape of a record as the file has it. */
export function fileShape(record) {
    if (record.kind === "tensor") {
        return record.perm ? record.perm.map((axis) => record.tensor.shape[axis]) : record.tensor.shape;
    }
    return record.kind === "weight" ? record.permutation.map((axis) => record.dims[axis]) : record.shape;
}

/**
 * x transposed by `perm` through `pass` (which folds transposes that meet), or reshaped where the
 * dimensions it moves are all of size 1 (their order then does not matter).
 */
export function moved(pass, x, perm) {
    const kept = perm.filter((axis) => x.shape[axis] !== 1);
    if (kept.every((axis, index) => index === 0 || axis > kept[index - 1]) && x.node.op !== "transpose") {
        return same(perm, range(perm.length)) ? x : pass.ops.reshape(x, perm.map((axis) => x.shape[axis]));
    }
    return pass.transpose(x, perm);
}

/**
 * The inputs of an element-wise node in the layout of its permuted ones, where they share one:
 * { inputs, perm }, each operand of the file's layout moved to it (a lower rank first made full,
 * as broadcasting aligns it); null where none is permuted, or they differ.
 */
export function throughLayout(pass, inputs) {
    const permuted = inputs.filter((record) => record?.kind === "tensor" && record.perm);
    if (permuted.length === 0) {
        return null;
    }
    const { perm } = permuted[0];
    if (!permuted.every((record) => same(record.perm, perm))) {
        return null;
    }
    const rank = perm.length;
    const back = inverse(perm);
    const moves = inputs.map((record) => {
        if (record === null || record === undefined) {
            return record;
        }
        if (record.kind === "tensor" && record.perm) {
            return { "kind": "tensor", "tensor": record.tensor };
        }
        const shape = fileShape(record);
        if (shape.length > rank) {
            return undefined;
        }
        if (shape.every((size) => size === 1) && record.kind === "constant") {
            return record;
        }
        const full = [...new Array(rank - shape.length).fill(1), ...shape];
        const tensor = pass.tensor(record);
        return { "kind": "tensor", "tensor": moved(pass, full.length === shape.length ? tensor : pass.ops.reshape(tensor, full), back) };
    });
    return moves.includes(undefined) ? null : { "inputs": moves, perm };
}

/** The perm left when the file's axes `removed` of a permuted value are reduced away. */
export function dropAxes(perm, removed) {
    const gone = removed.map((axis) => perm[axis]);
    const renumbered = (axis) => axis - gone.filter((each) => each < axis).length;
    return range(perm.length).filter((axis) => !removed.includes(axis)).map((axis) => renumbered(perm[axis]));
}

/**
 * The image inputs of a file: those a convolution, a pool or a batch normalization reads through
 * element-wise ops alone. `{ channels: "last" }` makes them channels last.
 */
export function imageInputs(nodes, inputNames) {
    const producers = new Map(nodes.flatMap((node) => node.outputs.map((name) => [name, node])));
    const images = new Set();
    const spatial = new Set(["Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "BatchNormalization"]);
    for (const node of nodes.filter((each) => spatial.has(each.op))) {
        let name = node.inputs[0];
        for (let steps = 0; steps < nodes.length && !inputNames.has(name); steps++) {
            const producer = producers.get(name);
            if (producer === undefined || !(LAYOUT_FREE.has(producer.op) || spatial.has(producer.op))) {
                break;
            }
            name = producer.inputs[0];
        }
        if (inputNames.has(name)) {
            images.add(name);
        }
    }
    return images;
}
