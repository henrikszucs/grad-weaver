// What the WebAssembly text of the "wasm" modules is written with: the kernels' (block-text.js,
// product-text.js, conv-text.js, kernel-gradient-text.js, lanes-text.js, normalize-text.js,
// reduce-text.js) and the generated code's (../elementwise-text.js). A part is an instruction, or
// a list of lines that the caller joins; whitespace does not change the module's bytes.

export const range = (n) => Array.from({ "length": n }, (_, index) => index);

// The value of the local $<name>.
export const get = (name) => `(local.get $${name})`;

// A SIMD value of zeros: +0 in every lane of any shape.
export const ZERO = "(v128.const i32x4 0 0 0 0)";

/**
 * The text of a module: its function imports (lines), then the device's memory (`shared` where its
 * threads share it), then its functions.
 */
export function moduleText(functions, shared, imports = []) {
    const memory = `(import "env" "memory" (memory 1 65536${shared ? " shared" : ""}))`;
    return `(module\n  ${[...imports, memory, ...functions].join("\n  ")})`;
}

/**
 * A loop labelled $<label>: `body` (lines) for each value of $<counter> from `start` while it is
 * below `end` (i32 values, unsigned), adding `step` (a number) after each.
 */
export function countUp(label, counter, start, end, step, body) {
    return [
        `(local.set $${counter} ${start})`,
        `(block $${label}Done (loop $${label}`,
        `  (br_if $${label}Done (i32.ge_u ${get(counter)} ${end}))`,
        ...body.map((line) => `  ${line}`),
        `  (local.set $${counter} (i32.add ${get(counter)} (i32.const ${step})))`,
        `  (br $${label})))`
    ];
}

// A loop labelled $<label>: `body` (lines) while $<counter> counts down from `count` to 0.
export function countDown(label, counter, count, body) {
    return [
        `(local.set $${counter} ${count})`,
        `(block $${label}Done (loop $${label}`,
        `  (br_if $${label}Done (i32.eqz ${get(counter)}))`,
        ...body.map((line) => `  ${line}`),
        `  (local.set $${counter} (i32.sub ${get(counter)} (i32.const 1)))`,
        `  (br $${label})))`
    ];
}

// Four float32 lanes as two f64x2 values, [lanes 0 and 1, lanes 2 and 3]: `value` is read twice.
export const promoteHalves = (value) => [
    `(f64x2.promote_low_f32x4 ${value})`,
    `(f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 ${value} ${value}))`
];

// Two f64x2 values, each rounded to float32, as four float32 lanes: low's, then high's.
export const demoteHalves = (low, high) => `(i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (f32x4.demote_f64x2_zero ${low}) (f32x4.demote_f64x2_zero ${high}))`;

/**
 * A value of float32 lanes (`f32`; else float64 ones) of a SIMD value (`vector`; else one plain
 * value) as the doubles a sum of it adds: a term for each part of the sum, two for four float32
 * lanes (promoteHalves(), which reads `value` twice), one otherwise.
 */
export function toDoubles(value, f32, vector) {
    if (!f32) {
        return [value];
    }
    return vector ? promoteHalves(value) : [`(f64.promote_f32 ${value})`];
}

// The parts of a sum (see toDoubles()) as a value of the lanes, each rounded to float32 where `f32`.
export function fromDoubles(parts, f32, vector) {
    if (!f32) {
        return parts[0];
    }
    return vector ? demoteHalves(parts[0], parts[1]) : `(f32.demote_f64 ${parts[0]})`;
}
