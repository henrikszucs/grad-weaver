// The conformance cases of the ops of a recurrent layer's whole sequence (lstm, gru) and of their
// gradients: forwards and backwards, a mask per step and one bool, one step and one unit, other
// activations, products in a 16-bit dtype, and edge values. The recurrent kernels' numbers are
// small, so that the states do not all saturate. Free of Node.

const x = (shape, extra = {}) => ({ shape, "dtype": "x", ...extra });
const kernel = (shape) => x(shape, { "range": [-1, 1] });
const all = (value = 1) => ({ "shape": [], "dtype": "bool", "values": [value] });
// A mask of 3 samples of 4 steps: the first's second step masked, the second's first two, the
// third's last.
const MASK = { "shape": [3, 4], "dtype": "bool", "values": [1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0] };

// The op's result, made from its inputs as the layer makes it, for its gradient's case.
const lstmResult = (attrs) => (ops, [projected, recurrent, mask, gradient]) => [
    projected, recurrent, mask, ops.lstm(projected, recurrent, mask, attrs.reverse ?? false, attrs.activation, attrs.recurrentActivation), gradient
];
const gruResult = (attrs) => (ops, [projected, recurrent, bias, mask, gradient]) => [
    projected, recurrent, bias, mask, ops.gru(projected, recurrent, bias, mask, attrs.reverse ?? false, attrs.activation, attrs.recurrentActivation), gradient
];

// The cases of `cell`'s op, of `units` 2: `gates` parts of the gates, and a GRU's recurrent bias.
function sequenceCases(cell, gates) {
    const bias = (width) => (cell === "gru" ? [x([width])] : []);
    const width = 2 * gates;
    return [
        { "name": "unmasked", "inputs": [x([2, 3, width]), kernel([2, width]), ...bias(width), all()] },
        { "name": "masked, backwards", "inputs": [x([3, 4, width]), kernel([2, width]), ...bias(width), MASK], "attrs": { "reverse": true } },
        { "name": "one step of one unit", "inputs": [x([2, 1, gates]), kernel([1, gates]), ...bias(gates), all()] },
        { "name": "a mask of one false", "inputs": [x([2, 3, width]), kernel([2, width]), ...bias(width), all(0)] },
        {
            "name": "other activations, masked", "inputs": [x([3, 4, width]), kernel([2, width]), ...bias(width), MASK],
            "attrs": { "activation": "softsign", "recurrentActivation": "hardSigmoid" }
        },
        // As a precision plan has them, of values of float32 (and bfloat16, its own): float64 left
        // out, since the gradient check's differences cannot follow products rounded to 16 bits
        // (as a cast's, which it exempts).
        {
            "name": "products in bfloat16", "inputs": [x([2, 3, width]), kernel([2, width]), ...bias(width), all()],
            "attrs": { "productDType": "bfloat16" }, "dtypes": ["float32", "bfloat16"]
        },
        { "name": "edges", "inputs": [x([1, 9, gates], { "values": "edges" }), kernel([1, gates]), ...bias(gates), all()] }
    ];
}

// The cases of `cell`'s gradient: the op's inputs, then the gradient of its result.
function gradientCases(cell, gates, states) {
    const bias = (width) => (cell === "gru" ? [x([width])] : []);
    const result = cell === "lstm" ? lstmResult : gruResult;
    const width = 2 * gates;
    const masked = { "activation": "softsign", "recurrentActivation": "hardSigmoid" };
    return [
        { "name": "unmasked", "inputs": [x([2, 3, width]), kernel([2, width]), ...bias(width), all(), x([2, 3, 2 * states])], "prepare": result({}) },
        {
            "name": "masked, backwards", "inputs": [x([3, 4, width]), kernel([2, width]), ...bias(width), MASK, x([3, 4, 2 * states])],
            "prepare": result({ "reverse": true }), "attrs": { "reverse": true }
        },
        { "name": "one step of one unit", "inputs": [x([2, 1, gates]), kernel([1, gates]), ...bias(gates), all(), x([2, 1, states])], "prepare": result({}) },
        { "name": "other activations, masked", "inputs": [x([3, 4, width]), kernel([2, width]), ...bias(width), MASK, x([3, 4, 2 * states])], "prepare": result(masked), "attrs": masked }
    ];
}

export const SEQUENCE_CASES = [
    ["lstm", sequenceCases("lstm", 4)],
    ["gru", sequenceCases("gru", 3)],
    ["lstmGrad", gradientCases("lstm", 4, 2)],
    ["gruGrad", gradientCases("gru", 3, 1)]
];
