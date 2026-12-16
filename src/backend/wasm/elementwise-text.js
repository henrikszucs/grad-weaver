// The WebAssembly text of a fused group of element-wise instructions (core/compiler/fusion.js) for
// the "wasm" generator (emit.js): one function, run(addresses..., start, end), that computes the
// elements [start, end) four at a time in f32x4 lanes, from a multiple of 4, and the others one
// at a time with the same code. It takes groups whose values are all float32 or bool, and whose
// ops are in OPS; its inputs may broadcast (elementwise-operands.js). For any other group it
// gives null, and the "js" generator's JavaScript runs the group.
//
// Each op gives bit for bit what the "js" emitter's expression gives (js/expressions.js): float32
// arithmetic in WebAssembly is rounded once, as Math.fround() of the exact double result is, and
// so are sqrt, floor, ceil and nearest (round's halves to even); max and min, NaN and the zeros
// as Math.max() and Math.min(); a bool is a lane's mask (all ones, or 0). What WebAssembly lacks,
// exp and the other functions of Math, and erf, is the engine's own function (FUNCTIONS, which
// the modules import), called for each lane on the float32 number as a double, and rounded to
// float32 as Math.fround() rounds it.

import { sizeOf } from "../../core/graph/shape.js";
import { erf } from "../../ops/reference/functions.js";
import { loadText, operandOf, singleText, storeText } from "./elementwise-operands.js";
import { moduleText, ZERO } from "./kernels/text.js";

// The functions a module may import, as "Math" "<name>" (erf as "F" "erf"), with their arities.
const FUNCTIONS = { "exp": 1, "log": 1, "tanh": 1, "sin": 1, "cos": 1, "log1p": 1, "expm1": 1, "pow": 2 };
export const IMPORTS = {
    "Math": Object.fromEntries(Object.keys(FUNCTIONS).map((name) => [name, Math[name]])),
    "F": { erf }
};

const ONE = "(v128.const f32x4 1 1 1 1)";

/**
 * A function of Math (or erf) on each of `lanes` lanes: `args` are the locals of its operands,
 * whose lanes are float32 numbers. Where `lanes` is 1, every lane holds the first one's result.
 */
function eachLane(name, args, lanes) {
    const lane = (k) => `(f32.demote_f64 (call $${name} ${args.map((arg) => `(f64.promote_f32 (f32x4.extract_lane ${k} ${arg}))`).join(" ")}))`;
    let text = `(f32x4.splat ${lane(0)})`;
    for (let k = 1; k < lanes; k++) {
        text = `(f32x4.replace_lane ${k} ${text} ${lane(k)})`;
    }
    return text;
}

// A float32 operand as a mask: true where it is not 0 (NaN included), as JavaScript's !== 0.
const truth = (operand, dtype) => (dtype === "bool" ? operand : `(f32x4.ne ${operand} ${ZERO})`);

/**
 * The ops: for each, what it takes (`takes(dtypes, result)`: its operands' dtypes and its
 * result's), the text of its result from its operands' locals (`code(operands, lanes, dtypes,
 * temps, result)`), the locals of its own it needs (`temps`, named after its result) and what
 * sets them first (`before(operands, lanes, temps)`, lines), and the Math functions it calls on
 * each lane (`calls`).
 */
const FLOAT = (dtypes, result) => result === "float32" && dtypes.every((dtype) => dtype === "float32");
const TEST = (dtypes, result) => result === "bool" && dtypes.every((dtype) => dtype === "float32");
const LOGICAL = (dtypes, result) => result === "bool" && dtypes.every((dtype) => dtype === "bool" || dtype === "float32");
const simd = (name) => ({ "takes": FLOAT, "code": (operands) => `(f32x4.${name} ${operands.join(" ")})` });
const call = (name) => ({ "takes": FLOAT, "code": (operands, lanes) => eachLane(name, operands, lanes), "calls": [name] });

export const OPS = {
    "add": simd("add"),
    "sub": simd("sub"),
    "mul": simd("mul"),
    "div": simd("div"),
    "maximum": simd("max"),
    "minimum": simd("min"),
    "neg": simd("neg"),
    "abs": simd("abs"),
    "sqrt": simd("sqrt"),
    "floor": simd("floor"),
    "ceil": simd("ceil"),
    "round": simd("nearest"),
    "relu": { "takes": FLOAT, "code": ([a]) => `(v128.bitselect ${ZERO} ${a} (f32x4.lt ${a} ${ZERO}))` },
    "sign": {
        "takes": FLOAT,
        "code": ([a]) => `(v128.bitselect ${ONE} (v128.bitselect (v128.const f32x4 -1 -1 -1 -1) ${a} (f32x4.lt ${a} ${ZERO})) (f32x4.gt ${a} ${ZERO}))`
    },
    ...Object.fromEntries(Object.keys(FUNCTIONS).map((name) => [name, call(name)])),
    "erf": call("erf"),
    // As the "js" emitter's sigmoid: s = exp(-|a|) and t = s + 1, each rounded, then 1 / t where
    // a > 0, and s / t elsewhere.
    "sigmoid": {
        "takes": FLOAT,
        "temps": ["s", "t"],
        "calls": ["exp"],
        "before": ([a], lanes, [s, t]) => [
            `(local.set ${s} (f32x4.neg (f32x4.abs ${a})))`,
            `(local.set ${s} ${eachLane("exp", [`(local.get ${s})`], lanes)})`,
            `(local.set ${t} (f32x4.add (local.get ${s}) ${ONE}))`
        ],
        "code": ([a], lanes, dtypes, [s, t]) => `(v128.bitselect (f32x4.div ${ONE} (local.get ${t})) (f32x4.div (local.get ${s}) (local.get ${t})) (f32x4.gt ${a} ${ZERO}))`
    },
    // As the "js" emitter's: (x - mean) / sqrt(spread) * scale + offset, each step rounded.
    "normalizeWith": {
        "takes": FLOAT,
        "code": ([x, scale, offset, mean, spread]) => `(f32x4.add (f32x4.mul (f32x4.div (f32x4.sub ${x} ${mean}) (f32x4.sqrt ${spread})) ${scale}) ${offset})`
    },
    "greater": { "takes": TEST, "code": ([a, b]) => `(f32x4.gt ${a} ${b})` },
    "equal": { "takes": TEST, "code": ([a, b]) => `(f32x4.eq ${a} ${b})` },
    "isNaN": { "takes": TEST, "code": ([a]) => `(f32x4.ne ${a} ${a})` },
    "isFinite": { "takes": TEST, "code": ([a]) => `(f32x4.lt (f32x4.abs ${a}) (v128.const f32x4 inf inf inf inf))` },
    "logicalAnd": { "takes": LOGICAL, "code": ([a, b], lanes, [x, y]) => `(v128.and ${truth(a, x)} ${truth(b, y)})` },
    "logicalOr": { "takes": LOGICAL, "code": ([a, b], lanes, [x, y]) => `(v128.or ${truth(a, x)} ${truth(b, y)})` },
    "logicalNot": { "takes": LOGICAL, "code": ([a], lanes, [x]) => `(v128.not ${truth(a, x)})` },
    // Between two float32 values or two bools, by a bool.
    "select": {
        "takes": ([condition, a, b], result) => condition === "bool" && a === result && b === result,
        "code": ([condition, a, b]) => `(v128.bitselect ${a} ${b} ${condition})`
    },
    // float32 or bool to either: a bool as 1 or 0, a number as true where it is not 0.
    "cast": {
        "takes": ([a], result) => (a === "float32" || a === "bool") && (result === "float32" || result === "bool"),
        "code": ([a], lanes, [from], temps, to) => (from === to ? a : (to === "bool" ? truth(a, from) : `(v128.and ${a} ${ONE})`))
    }
};

/**
 * The text of a group's module, or null if it takes something this generator does not. With it,
 * `calls`: the calls of Math functions an element makes, which the generator counts as work.
 * - group: the fused unit; values: the program's values; shapes: value index -> concrete shape
 * - shared: true if the device's memory is shared (its threads compute too)
 */
export function elementwiseText(group, values, shapes, shared) {
    const resultShape = shapes[group.members[0].output];
    const dtypeOf = (index) => values[index].dtype;
    const inputs = group.inputs.map((index) => operandOf(shapes[index], dtypeOf(index), resultShape));
    const fits = inputs.every(({ dtype }) => dtype === "float32" || dtype === "bool")
        && group.members.every((member) => {
            const op = OPS[member.op];
            return op !== undefined && op.takes(member.inputs.map(dtypeOf), dtypeOf(member.output));
        });
    if (!fits) {
        return null;
    }
    // The local of each value: an input's $x<k>, a member's result $v<m>.
    const local = new Map([...group.inputs.map((index, k) => [index, `$x${k}`]), ...group.members.map((member, m) => [member.output, `$v${m}`])]);
    // The Math functions it calls, and how many calls an element makes.
    const functions = new Set();
    let calls = 0;
    const body = (lanes) => {
        const lines = inputs.flatMap((input, k) => (input.kind === "single" ? [] : [`(local.set $x${k} ${loadText(k, input, lanes)})`]));
        group.members.forEach((member, m) => {
            const op = OPS[member.op];
            const temps = (op.temps ?? []).map((name) => `$v${m}${name}`);
            const operands = member.inputs.map((index) => `(local.get ${local.get(index)})`);
            lines.push(...(op.before?.(operands, lanes, temps) ?? []), `(local.set $v${m} ${op.code(operands, lanes, member.inputs.map(dtypeOf), temps, dtypeOf(member.output))})`);
        });
        group.outputs.forEach((index, k) => lines.push(storeText(group.inputs.length + k, dtypeOf(index), lanes, `(local.get ${local.get(index)})`)));
        return lines.join("\n            ");
    };
    for (const member of group.members) {
        for (const name of OPS[member.op].calls ?? []) {
            calls += 1;
            functions.add(name);
        }
    }
    const params = [...group.inputs.map((_, k) => `(param $a${k} i32)`), ...group.outputs.map((_, k) => `(param $a${group.inputs.length + k} i32)`)];
    const locals = [
        ...group.inputs.map((_, k) => `(local $x${k} v128)`),
        ...group.members.flatMap((member, m) => [`(local $v${m} v128)`, ...(OPS[member.op].temps ?? []).map((name) => `(local $v${m}${name} v128)`)])
    ];
    const singles = inputs.flatMap((input, k) => (input.kind === "single" ? [`(local.set $x${k} ${singleText(k, input)})`] : []));
    const imports = [...functions].map((name) => {
        const arity = FUNCTIONS[name] ?? 1;
        return `(import "${name === "erf" ? "F" : "Math"}" "${name}" (func $${name} (param${" f64".repeat(arity)}) (result f64)))`;
    });
    const run = `(func (export "run") ${params.join(" ")} (param $start i32) (param $end i32) (local $n i32) ${locals.join(" ")}
    ${singles.join("\n    ")}
    (local.set $n (local.get $start))
    (block $done (loop $next
        (br_if $done (i32.ge_u (local.get $n) (local.get $end)))
        (if (i32.and (i32.eqz (i32.and (local.get $n) (i32.const 3))) (i32.le_u (i32.add (local.get $n) (i32.const 4)) (local.get $end)))
          (then
            ${body(4)}
            (local.set $n (i32.add (local.get $n) (i32.const 4))))
          (else
            ${body(1)}
            (local.set $n (i32.add (local.get $n) (i32.const 1)))))
        (br $next))))`;
    return { "text": moduleText([run], shared, imports), calls, "count": sizeOf(resultShape) };
}
