// The WebAssembly text of the normalization kernels (variance, normalize, normalizeGrad): one module
// per op and variant, with two functions, "block<L>" for blocks of L groups, one group to each lane
// of a SIMD value (lanes-text.js), and "block1" for one group at a time. Each group's sums are
// added in doubles from +0, its elements in order, as the "js" kernels add them
// (backend/js/kernels/normalize.js); the arithmetic between them is the dtype's own (f32 for
// float32), which for one +, -, *, / or square root of float32 values is exactly Math.fround of
// the double result, as the "js" kernels compute it. So the results are theirs, bit for bit.
//
// x is a matrix of groups by elements: element j of group g at x + g * xA + j * xB (bytes), and so
// is every other operand, broadcast to it, with strides of its own (0 where it does not vary). A
// function computes the groups [first, last) (whole blocks), each of `size` elements, in stages:
// passes over the elements, and work on each group between them (its sums into values). Where the
// groups are rows ("rows": layer normalization, a row of x for each), each block goes through
// every stage in turn, its state in locals. Where they are columns ("columns": batch
// normalization, a channel each), each stage goes through x row by row, the blocks of a row one
// after the other, so that a pass reads x once: their state is in scratch memory, at $state.

import { lanesOf, lanesOfDType, stateBytes } from "./lanes-text.js";

export { lanesOfDType };

// The operands of each op, in the order the functions take them. The result is "out".
export const OPERANDS = {
    "variance": ["x", "out"],
    "normalize": ["x", "scale", "offset", "out"],
    "normalizeGrad": ["x", "scale", "gradient", "mean", "variance", "out"]
};

// Each group's state: its sums and the values made of them.
export const STATE = {
    "variance": { "sums": ["s"], "values": ["average"] },
    "normalize": { "sums": ["s"], "values": ["average", "deviation"] },
    "normalizeGrad": { "sums": ["sH", "sHY"], "values": ["average", "reciprocal", "meanH", "meanHY"] }
};

// The bytes of a group's state, for the scratch memory of the "columns" variant.
export const groupStateBytes = (op, dtype) => stateBytes(dtype, STATE[op]);

// Values of the lane type that the stages compute on the way ($small: epsilon in the dtype).
const TEMPORARIES = ["d", "h", "y", "w", "v", "small"];

const get = (name) => `(local.get $${name})`;

// The stages of the mean of each group (its value "average") and the sum of the squares of the
// distances from it (in "s"): the work that variance and normalize begin with.
function spread(t) {
    return [
        { "group": t.zero("s"), "operands": [] },
        { "pass": "sum", "operands": ["x"], "body": t.accumulate("s", t.load("x")) },
        { "group": [t.setValue("average", t.average("s")), ...t.zero("s")], "operands": [] },
        { "pass": "squares", "operands": ["x"], "body": [
            `(local.set $d ${t.op("sub", t.load("x"), t.value("average"))})`,
            ...t.accumulate("s", t.op("mul", get("d"), get("d")))
        ] }
    ];
}

// Each op's stages: { group, operands } (instructions for each block, with the operands' pointers
// at its groups' element 0) or { pass, operands, body } (instructions for each element).
const STAGES = {
    "variance": (t) => [...spread(t), { "group": t.store("out", t.average("s")), "operands": ["out"] }],
    // (x - mean) / sqrt(variance + epsilon) * scale + offset.
    "normalize": (t) => [
        ...spread(t),
        { "group": [t.setValue("deviation", t.op("sqrt", t.op("add", t.average("s"), get("small"))))], "operands": [] },
        { "pass": "result", "operands": ["x", "scale", "offset", "out"], "body": t.store("out", t.op("add",
            t.op("mul", t.op("div", t.op("sub", t.load("x"), t.value("average")), t.value("deviation")), t.load("scale")), t.load("offset"))) }
    ],
    // (h - mean(h) - y * mean(h * y)) / sqrt(variance + epsilon), with h = gradient * scale and y
    // the normalized x; the mean and variance of x are given, one per group.
    "normalizeGrad": (t) => {
        const hy = [
            `(local.set $h ${t.op("mul", t.load("gradient"), t.load("scale"))})`,
            `(local.set $y ${t.op("mul", t.op("sub", t.load("x"), t.value("average")), t.value("reciprocal"))})`
        ];
        return [
            { "group": [
                t.setValue("average", t.load("mean")),
                t.setValue("reciprocal", t.op("div", t.one(), t.op("sqrt", t.op("add", t.load("variance"), get("small"))))),
                ...t.zero("sH"),
                ...t.zero("sHY")
            ], "operands": ["mean", "variance"] },
            { "pass": "sums", "operands": ["x", "scale", "gradient"], "body": [...hy, ...t.accumulate("sH", get("h")), ...t.accumulate("sHY", t.op("mul", get("h"), get("y")))] },
            { "group": [t.setValue("meanH", t.average("sH")), t.setValue("meanHY", t.average("sHY"))], "operands": [] },
            { "pass": "result", "operands": ["x", "scale", "gradient", "out"], "body": [
                ...hy,
                ...t.store("out", t.op("mul", t.value("reciprocal"), t.op("sub", t.op("sub", get("h"), t.value("meanH")), t.op("mul", get("y"), t.value("meanHY")))))
            ] }
        ];
    }
};

// A loop that runs `body` while $<counter> counts down to 0 from `count`.
function countDown(label, counter, count, body) {
    return [
        `(local.set $${counter} ${count})`,
        `(block $${label}Done (loop $${label}`,
        `  (br_if $${label}Done (i32.eqz ${get(counter)}))`,
        ...body.map((line) => `  ${line}`),
        `  (local.set $${counter} (i32.sub ${get(counter)} (i32.const 1)))`,
        `  (br $${label})))`
    ];
}

// A loop over the blocks of groups [first, last), $g the block's first group.
function overBlocks(label, lanes, body) {
    return [
        `(local.set $g ${get("first")})`,
        `(block $${label}Done (loop $${label}`,
        `  (br_if $${label}Done (i32.ge_u ${get("g")} ${get("last")}))`,
        ...body.map((line) => `  ${line}`),
        `  (local.set $g (i32.add ${get("g")} (i32.const ${lanes})))`,
        `  (br $${label})))`
    ];
}

// "rows": each block through every stage, the pointers of a pass moving from element to element.
function rowsLoop(stages, lanes) {
    const reset = (name) => `(local.set $p${name} (i32.add ${get(name)} (i32.mul ${get("g")} ${get(`${name}A`)})))`;
    const advance = (name) => `(local.set $p${name} (i32.add ${get(`p${name}`)} ${get(`${name}B`)}))`;
    return overBlocks("groups", lanes, stages.flatMap((stage) => (stage.group
        ? [...stage.operands.map(reset), ...stage.group]
        : [...stage.operands.map(reset), ...countDown(stage.pass, "j", get("size"), [...stage.body, ...stage.operands.map(advance)])])));
}

// "columns": each stage through every block, a pass row by row ($r<name>: the row's address), each
// block's state at $q, `bytes` for each group.
function columnsLoop(stages, lanes, bytes) {
    const blocks = (label, body, operands, from) => [
        ...operands.map((name) => `(local.set $p${name} (i32.add ${from(name)} (i32.mul ${get("first")} ${get(`${name}A`)})))`),
        `(local.set $q (i32.add ${get("state")} (i32.mul ${get("first")} (i32.const ${bytes}))))`,
        ...overBlocks(label, lanes, [
            ...body,
            ...operands.map((name) => `(local.set $p${name} (i32.add ${get(`p${name}`)} ${get(`${name}S`)}))`),
            `(local.set $q (i32.add ${get("q")} (i32.const ${bytes * lanes})))`
        ])
    ];
    return stages.flatMap((stage, index) => {
        if (stage.group) {
            return blocks(`group${index}`, stage.group, stage.operands, get);
        }
        return [
            ...stage.operands.map((name) => `(local.set $r${name} ${get(name)})`),
            ...countDown(`${stage.pass}Rows`, "j", get("size"), [
                ...blocks(stage.pass, stage.body, stage.operands, (name) => get(`r${name}`)),
                ...stage.operands.map((name) => `(local.set $r${name} (i32.add ${get(`r${name}`)} ${get(`${name}B`)}))`)
            ])
        ];
    });
}

// The function "block<lanes>" of an op: (first, last, size, epsilon, state, then each operand's
// address and its strides A and B in bytes).
function blockFunction({ op, dtype, modes, layout }, lanes) {
    const columns = layout === "columns";
    const state = { ...STATE[op], "memory": columns };
    const t = lanesOf(dtype, lanes, modes, state);
    const operands = OPERANDS[op];
    const params = ["(param $first i32) (param $last i32) (param $size i32) (param $epsilon f64) (param $state i32)",
        ...operands.map((name) => `(param $${name} i32) (param $${name}A i32) (param $${name}B i32)`)];
    const locals = [
        "(local $g i32) (local $j i32) (local $q i32)",
        ...operands.map((name) => `(local $p${name} i32) (local $r${name} i32) (local $${name}S i32)`),
        ...t.offsetLocals(operands),
        `(local $n ${t.sumType})`,
        ...t.stateLocals(),
        ...TEMPORARIES.map((name) => `(local $${name} ${t.type})`)
    ];
    const stages = STAGES[op](t);
    const body = columns ? columnsLoop(stages, lanes, groupStateBytes(op, dtype)) : rowsLoop(stages, lanes);
    return `(func (export "block${lanes}") ${params.join(" ")}
    ${locals.join(" ")}
    ${t.offsets(operands).join("\n    ")}
    ${operands.map((name) => `(local.set $${name}S (i32.mul ${get(`${name}A`)} (i32.const ${lanes})))`).join("\n    ")}
    (local.set $n ${t.count()})
    (local.set $small ${t.epsilon()})
    ${body.join("\n    ")}
  )`;
}

/**
 * The text of a normalization module:
 * - op:     "variance", "normalize" or "normalizeGrad"
 * - dtype:  "float32" or "float64", of every operand and the result
 * - modes:  operand name -> "same", "next" or "strided" (see lanes-text.js)
 * - layout: "rows" or "columns", what the groups are
 * - shared: true if the device's memory is shared with worker threads
 */
export function normalizeModuleText(variant) {
    return `(module
  (import "env" "memory" (memory 1 65536${variant.shared ? " shared" : ""}))
  ${blockFunction(variant, lanesOfDType(variant.dtype))}
  ${blockFunction(variant, 1)})`;
}
