// The probe that a GPU device must pass when its resource is added (step 4 of
// docs/plans/done/2026-12-08-solid-backends.md): one shader, run through the device's own buffers or
// textures, draws or dispatches and reads, calculates what the backend relies on, and the host
// checks it. A device that calculates below it (WebKit's WebGL 1 reports float32 and calculates
// like half floats) is refused with a DeviceRefusedError that says what it got wrong, rather than
// trained on with wrong results. Each backend writes the shader in its language (webgl/probe.js,
// webgpu/probe.js); the checks, their inputs, the run through the device and the verdict are here.

import { Random } from "../../core/random.js";
import { DeviceRefusedError } from "../../errors.js";

// The elements of each check; the probe has a check per segment of its elements, each of which
// calculates `r` from its inputs `a` and `b` (and its index `i`) as its check's `op` says.
export const SEGMENT = 1024;

// The checks, in order of their segments. `specials`: on a backend that promises NaN, the
// infinities and -0 (not "webgl", which sees no bits), the segment takes them as inputs, and
// the result must be the host's bit for bit; on another, numbers as its op's first check takes,
// and it is that check (`plain`). `exact`: the result must be the host's, bit for bit; else
// within RELATIVE of it. `op` "index" is a + i.
export const CHECKS = [
    { "name": "float32 multiplication", "op": "mul" },
    { "name": "float32 addition", "op": "add" },
    { "name": "float32 division", "op": "div" },
    { "name": "whole numbers up to 2^24", "op": "sub", "exact": true },
    { "name": "NaN, the infinities and -0 through addition", "op": "add", "specials": true, "plain": "float32 addition" },
    { "name": "NaN, the infinities and -0 through multiplication", "op": "mul", "specials": true, "plain": "float32 multiplication" },
    { "name": "elements past 2048, each read and written where it is", "op": "index", "exact": true },
    { "name": "elements past 2048, each read and written where it is", "op": "index", "exact": true }
];

// The elements the probe calculates.
export const COUNT = CHECKS.length * SEGMENT;

// How far a calculated result may be from the host's, relative to it: 16 units in the last place
// of float32, where half floats are off by 2^-11.
const RELATIVE = 2 ** -20;

const LARGE = 3e38;
// [a, b] pairs whose sums and products are NaN, infinities or signed zeros.
const SPECIALS = {
    "add": [[Infinity, 1], [-Infinity, 1], [Infinity, -Infinity], [NaN, 1], [1, NaN], [LARGE, LARGE], [-LARGE, -LARGE], [-0, -0], [-0, 0], [5, -5]],
    "mul": [[Infinity, 0], [0, -1], [-0, 5], [1e30, 1e30], [NaN, 0], [Infinity, -2], [-Infinity, -Infinity], [-0, -0]]
};

const OPS = {
    "mul": (a, b) => a * b,
    "add": (a, b) => a + b,
    "div": (a, b) => a / b,
    "sub": (a, b) => a - b,
    "index": (a, b, i) => a + i
};
const SIGNS = { "mul": "×", "add": "+", "div": "/", "sub": "-" };

// A float32 in [1, 2) with all 23 bits of its fraction from the generator.
const fraction = (random) => 1 + random.below(2 ** 23) / 2 ** 23;

// The inputs of each segment, as the check of `op` (or, `specials`, its special pairs) takes them.
function fill(a, b, check, segment, specials, random) {
    for (let k = 0; k < SEGMENT; k++) {
        const i = segment * SEGMENT + k;
        if (check.specials && specials) {
            [a[i], b[i]] = SPECIALS[check.op][k % SPECIALS[check.op].length];
        } else if (check.op === "sub") {
            [a[i], b[i]] = [2 ** 23 + random.below(2 ** 23), random.below(2 ** 22)];
        } else if (check.op === "index") {
            [a[i], b[i]] = [2 ** 24 - 1 - 2 * i, 0];
        } else if (check.op === "add") {
            [a[i], b[i]] = [fraction(random), fraction(random) * 2 ** -12];
        } else {
            [a[i], b[i]] = [fraction(random), fraction(random)];
        }
    }
}

// The probe's inputs, float32 values: { a, b }, on a backend that promises specials or not.
export function probeInputs(specials) {
    const random = new Random(1, "probe");
    const a = new Float32Array(COUNT);
    const b = new Float32Array(COUNT);
    CHECKS.forEach((check, segment) => fill(a, b, check, segment, specials, random));
    return { a, b };
}

const same = (x, y) => Object.is(x, y) || (Number.isNaN(x) && Number.isNaN(y));
const shown = (value) => (Object.is(value, -0) ? "-0" : String(value));

// What a device got wrong of a check (named `name`): its first mismatch, and for a calculation
// the precision it showed; or null.
function shortfallOf(name, check, segment, { a, b }, results, exact) {
    let first = null;
    let worst = 0;
    for (let k = 0; k < SEGMENT; k++) {
        const i = segment * SEGMENT + k;
        const expected = Math.fround(OPS[check.op](a[i], b[i], i));
        const result = results[i];
        const error = Math.abs(result - expected) / Math.abs(expected);
        const wrong = exact ? !same(result, expected) : !(error <= RELATIVE);
        if (wrong) {
            first ??= { i, result, expected };
            worst = Math.max(worst, Number.isFinite(error) ? error : 1);
        }
    }
    if (first === null) {
        return null;
    }
    const { i, result, expected } = first;
    const given = check.op === "index" ? `element ${i}` : `${shown(a[i])} ${SIGNS[check.op]} ${shown(b[i])}`;
    const precision = exact ? "" : ` (about ${Math.max(0, Math.floor(-Math.log2(worst)))} bits of precision, where 24 are needed)`;
    return `${name}: ${given} gave ${shown(result)}, not ${shown(expected)}${precision}`;
}

/**
 * What the probe's results (`results`, COUNT values read back from the device) show the device
 * gets wrong, a line per check that fails (its first mismatch, once for checks of one name):
 * empty where it calculates as the backend needs. `specials`: whether
 * the backend promises NaN, the infinities and -0.
 */
export function shortfallsOf(results, specials) {
    const inputs = probeInputs(specials);
    return CHECKS.map((check, segment) => {
        if (check.specials) {
            return specials ? shortfallOf(check.name, check, segment, inputs, results, true) : shortfallOf(check.plain, check, segment, inputs, results, false);
        }
        return shortfallOf(check.name, check, segment, inputs, results, check.exact ?? false);
    }).filter((shortfall, index, all) => shortfall !== null && !all.slice(0, index).some((other) => other?.split(":")[0] === shortfall.split(":")[0]));
}

// A key of the device -> its probe's results: a device of the resource's own on a GPU that has
// passed or failed the probe is not probed again (the same renderer or adapter, and the same
// texels). The application's own devices are probed each time.
const measured = new Map();
// Tests: a function that changes the results before they are checked (a device that lies).
let altered = null;

// Makes `alter(backend, results)` change every probe's results before they are checked, or stops
// it (null): what the tests make a device that calculates at half precision with (not public).
export function alterProbes(alter) {
    altered = alter;
}

/**
 * Runs the probe on a device of `backend` and gives what it got wrong (shortfallsOf()). `run(inputs)`
 * runs the shader on the device and resolves to its results; `key` is the device's (see
 * `measured`), or null for the application's own.
 */
export async function probeDevice(backend, key, specials, run) {
    let results = key === null ? undefined : measured.get(key);
    if (results === undefined) {
        results = await run(probeInputs(specials));
        if (key !== null) {
            measured.set(key, results);
        }
    }
    return shortfallsOf(altered === null ? results : altered(backend, Float32Array.from(results)), specials);
}

// Runs the probe's shader on a device: its results, COUNT float32 values, from `inputs` (a and b).
// `compute(device, buffers)` compiles the shader and queues its one dispatch or draw, from the
// inputs (buffers[0] and buffers[1]) into buffers[2].
async function runProbe(device, { a, b }, compute) {
    const bytes = device.byteLength("float32", COUNT);
    const buffers = [device.allocate(bytes), device.allocate(bytes), device.allocate(bytes)];
    try {
        device.write(buffers[0], a, "float32");
        device.write(buffers[1], b, "float32");
        await compute(device, buffers);
        const read = device.read(buffers[2], "float32", COUNT);
        await device.submit();
        return await read;
    } finally {
        buffers.forEach((buffer) => device.free(buffer));
    }
}

/**
 * Probes a new device of `backend` for `resource` (probeDevice(), with its `key` and `specials`),
 * through its own buffers or textures: `compute(device, buffers)` (runProbe()) runs the shader in
 * the backend's language. Destroys the device and throws a DeviceRefusedError where it calculates
 * below what the backend needs; destroys it and rethrows where the probe fails.
 */
export async function probeOrRefuse(device, { backend, resource, key, specials }, compute) {
    let shortfalls;
    try {
        shortfalls = await probeDevice(backend, key, specials, (inputs) => runProbe(device, inputs, compute));
    } catch (error) {
        device.destroy();
        throw error;
    }
    if (shortfalls.length > 0) {
        device.destroy();
        throw new DeviceRefusedError(resource, backend, device.name, shortfalls);
    }
}
