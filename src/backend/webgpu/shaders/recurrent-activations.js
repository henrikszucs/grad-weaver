// The activations of the recurrent kernels (recurrent.js, recurrent-grad.js) in WGSL: every one that
// the ops of a whole sequence take (SEQUENCE_ACTIVATIONS of ops/definitions/composite/
// recurrent-cells.js). `value(shader, x)` is the activation at x as its op calculates it, a
// composite's (ops/definitions/composite/activations.js) by the parts of its decomposition through
// the element-wise emitter's helpers (wgsl/elementwise.js), so that it gives what the decomposition
// gives on the GPU. `gradient(g)` is the gradient g through it as autodiff makes it of its op's rule,
// a composite's of its decomposition's parts, term by term, so that NaN, infinities and signed zeros
// come out as theirs: lines of WGSL, the last its expression, of `v`, the value the activation gave
// where its rule reads that (`sum: false`: an op of its own, whose rule reads its result), else of
// its x, the gate's sum, which the gradient's first pass then keeps in the gate's place
// (recurrent-gates.js) and from which the walk back calculates the value.

import { literal } from "../../gpu/math.js";

// SELU's constants, as ops/definitions/composite/activations.js has them.
const SELU_ALPHA = 1.6732632423543772848170429916717;
const SELU_SCALE = 1.0507009873554804934193349852946;

// The values of the composites' parts, of x (an identifier).
const softplus = (shader, x) => `${shader.max(x, "0.0", "f32")} + ${shader.math("log1pF32", shader.math("expF32", `-abs(${x})`))}`;
// elu takes its exponential of 0 where x is above 0, and gelu its cube of x within [-32, 32], as
// their decompositions do, whose gradients stay finite where exp(x) or the cube overflows.
const elu = (shader, x, alpha) => `select(${shader.math("expm1F32", `select(${x}, 0.0, ${x} > 0.0)`)} * ${literal(alpha)}, ${x}, ${x} > 0.0)`;
const bounded = (shader, x) => shader.min(shader.max(x, "-32.0", "f32"), "32.0", "f32");
const hardSigmoid = (shader, x) => shader.math("divF32", shader.min(shader.max(`${x} + 3.0`, "0.0", "f32"), "6.0", "f32"), "6.0");

// The gradient `g` through a part to x, by the rules of its ops: elu's selects and expm1, softplus's
// maximum, log1p, exp, neg and abs, hardSigmoid's add, maximum, minimum and div (a tie of maximum's
// or minimum's two halves g, as their rule halves it).
const eluGradient = (shader, alpha, g) => [
    "let c = v > 0.0;",
    `select(0.0, ${g}, c) + select((select(${g}, 0.0, c) * ${literal(alpha)}) * (${shader.math("expm1F32", "select(v, 0.0, c)")} + 1.0), 0.0, c)`
];
const softplusGradient = (shader, g) => [
    `let small = ${shader.math("expF32", "-abs(v)")};`,
    `let size = -(${shader.math("divF32", g, "small + 1.0")} * small);`,
    `select(select(${g} * 0.5, 0.0, 0.0 > v), ${g}, v > 0.0) + select(select(0.0, -size, 0.0 > v), size, v > 0.0)`
];
const hardSigmoidGradient = (shader, g) => [
    "let shifted = v + 3.0;",
    `let low = ${shader.max("shifted", "0.0", "f32")};`,
    `let part = ${shader.math("divF32", g, "6.0")};`,
    "let high = select(select(part * 0.5, 0.0, low > 6.0), part, 6.0 > low);",
    "select(select(high * 0.5, 0.0, 0.0 > shifted), high, shifted > 0.0)"
];

// A product x f(x)'s gradient: g f(x), and the gradient g x through f by `through` (lines, the last
// its expression), as mul's rule gives them.
const productGradient = (factor, through) => [...through.slice(0, -1), `${factor} + (${through.at(-1)})`];

export const ACTIVATIONS = {
    "linear": { "sum": false, "value": (shader, x) => x, "gradient": (shader, g) => [g] },
    "relu": { "sum": false, "value": (shader, x) => shader.relu(x, "f32"), "gradient": (shader, g) => [`select(0.0, ${g}, v > 0.0)`] },
    "sigmoid": { "sum": false, "value": (shader, x) => shader.sigmoid(x), "gradient": (shader, g) => [`${g} * (v * (1.0 - v))`] },
    "tanh": { "sum": false, "value": (shader, x) => shader.tanh(x), "gradient": (shader, g) => [`${g} * ((1.0 - v) * (1.0 + v))`] },
    "exp": { "sum": false, "value": (shader, x) => shader.math("expF32", x), "gradient": (shader, g) => [`${g} * v`] },
    "elu": { "sum": true, "value": (shader, x) => elu(shader, x, 1), "gradient": (shader, g) => eluGradient(shader, 1, g) },
    "selu": {
        "sum": true,
        "value": (shader, x) => `${elu(shader, x, SELU_ALPHA)} * ${literal(SELU_SCALE)}`,
        "gradient": (shader, g) => [`let scaled = ${g} * ${literal(SELU_SCALE)};`, ...eluGradient(shader, SELU_ALPHA, "scaled")]
    },
    "softplus": { "sum": true, "value": softplus, "gradient": softplusGradient },
    "softsign": {
        "sum": true,
        "value": (shader, x) => shader.math("divF32", x, `abs(${x}) + 1.0`),
        "gradient": (shader, g) => [
            "let below = abs(v) + 1.0;",
            `let size = -${shader.math("divF32", `${g} * ${shader.math("divF32", "v", "below")}`, "below")};`,
            `${shader.math("divF32", g, "below")} + select(select(0.0, -size, 0.0 > v), size, v > 0.0)`
        ]
    },
    "hardSigmoid": { "sum": true, "value": hardSigmoid, "gradient": hardSigmoidGradient },
    "hardSilu": {
        "sum": true,
        "value": (shader, x) => `${x} * ${hardSigmoid(shader, x)}`,
        "gradient": (shader, g) => productGradient(`${g} * ${hardSigmoid(shader, "v")}`, hardSigmoidGradient(shader, `${g} * v`))
    },
    // GELU's tanh approximation: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).
    "gelu": {
        "sum": true,
        "value": (shader, x) => {
            const b = bounded(shader, x);
            return `(${x} * 0.5) * (${shader.tanh(`(${x} + ((${b} * ${b}) * ${b}) * ${literal(0.044715)}) * ${literal(Math.sqrt(2 / Math.PI))}`)} + 1.0)`;
        },
        "gradient": (shader, g) => [
            `let low = ${shader.max("v", "-32.0", "f32")};`,
            `let b = ${shader.min("low", "32.0", "f32")};`,
            "let square = b * b;",
            `let t = ${shader.tanh(`(v + (square * b) * ${literal(0.044715)}) * ${literal(Math.sqrt(2 / Math.PI))}`)};`,
            `let inner = ((${g} * (v * 0.5)) * ((1.0 - t) * (1.0 + t))) * ${literal(Math.sqrt(2 / Math.PI))};`,
            `let cube = inner * ${literal(0.044715)};`,
            "let twice = cube * b;",
            "let within = cube * square + twice * b + twice * b;",
            "let high = select(select(within * 0.5, 0.0, low > 32.0), within, 32.0 > low);",
            `(${g} * (t + 1.0)) * 0.5 + inner + select(select(high * 0.5, 0.0, -32.0 > v), high, v > -32.0)`
        ]
    },
    // The exact GELU: 0.5 x (1 + erf(x / sqrt(2))).
    "geluExact": {
        "sum": true,
        "value": (shader, x) => `(${x} * 0.5) * (${shader.math("erfF32", `${x} * ${literal(Math.SQRT1_2)}`)} + 1.0)`,
        "gradient": (shader, g) => [
            `let z = v * ${literal(Math.SQRT1_2)};`,
            `let inner = ((${g} * (v * 0.5)) * (${shader.math("expF32", "-(z * z)")} * ${literal(2 / Math.sqrt(Math.PI))})) * ${literal(Math.SQRT1_2)};`,
            `(${g} * (${shader.math("erfF32", "z")} + 1.0)) * 0.5 + inner`
        ]
    },
    "silu": {
        "sum": true,
        "value": (shader, x) => `${x} * ${shader.sigmoid(x)}`,
        "gradient": (shader, g) => [`let s = ${shader.sigmoid("v")};`, `${g} * s + (${g} * v) * (s * (1.0 - s))`]
    },
    "mish": {
        "sum": true,
        "value": (shader, x) => `${x} * ${shader.tanh(softplus(shader, x))}`,
        "gradient": (shader, g) => [
            `let t = ${shader.tanh(softplus(shader, "v"))};`,
            `let through = (${g} * v) * ((1.0 - t) * (1.0 + t));`,
            ...productGradient(`${g} * t`, softplusGradient(shader, "through"))
        ]
    }
};

// A gate's value in the walk back from what the first pass kept of it, v: v itself, or of its sum,
// its activation's (`kind` of the node's `sizes` of recurrent-parts.js: "activation" or
// "recurrentActivation").
export const valueOf = ({ sums, act, gateAct }, kind, v) => (sums[kind] ? (kind === "activation" ? act : gateAct)(v) : v);

/**
 * The WGSL functions of a node's activations, which the kernels call: activationOf(x) and
 * gateActivationOf(x), and where `gradients`, activationGradientOf(v, g) and
 * gateActivationGradientOf(v, g), v as `sum` of the activation says.
 */
export function activationLines(shader, { activation, recurrentActivation }, gradients) {
    return [["activation", activation], ["gateActivation", recurrentActivation]].flatMap(([name, of]) => {
        const lines = gradients ? ACTIVATIONS[of].gradient(shader, "g") : [];
        return [
            `fn ${name}Of(x: f32) -> f32 {`,
            `    return ${ACTIVATIONS[of].value(shader, "x")};`,
            "}",
            ...(gradients ? [`fn ${name}GradientOf(v: f32, g: f32) -> f32 {`, ...lines.slice(0, -1).map((line) => `    ${line}`), `    return ${lines.at(-1)};`, "}"] : []),
            ""
        ];
    });
}
