// The conformance sweep on a GPU (step 3 of docs/plans/done/2026-12-08-solid-backends.md): every op of
// the registry in its cases (cases.js), compiled for a GPU's device and compared with the
// interpreter as agreement.js says. An op that a backend runs on the host or as its parts is run
// so, and checked all the same; small work runs on the device too, where placement would keep it
// on the host, since a case is small. Each case is called as an eager op too (eager.js), on
// tensors on the device, lent as a resource for the sweep of an op. The WebGPU cases
// (cases/webgpu/conformance.js) and the WebGL ones (cases/webgl/conformance.js) are made here.
// Free of Node.

import "../../../src/index.js";
import { resources, tellRemoval } from "../../../src/backend/resources.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { listOps } from "../../../src/ops/registry.js";
import { firstDisagreement, flushed, flushedWide, PROMISES, SUMS } from "./agreement.js";
import { buildCase, dtypePairs } from "./build.js";
import { casesOf } from "./cases.js";
import { EAGER_EXEMPT, eagerCall } from "./eager.js";
import { failureReport, sweepOp } from "./sweep.js";
import { DTYPES } from "./values.js";

// The dtypes that a case of two swept dtypes (`pairs`) pairs every other with, both ways, on a
// GPU: the full product, 420 pairs a case, would take minutes an op.
const PARTNERS = ["float32", "int32", "float16", "uint8", "bool"];

// The [x, y] dtypes of a case on a GPU: every dtype alone, and with `pairs` each with PARTNERS.
function pairsOf(spec) {
    const swept = spec.dtypes ?? DTYPES;
    const pairs = dtypePairs({ ...spec, "pairs": false }, DTYPES);
    if (spec.pairs) {
        for (const x of swept) {
            for (const y of PARTNERS.filter((partner) => partner !== x && swept.includes(partner))) {
                pairs.push([x, y], [y, x]);
            }
        }
    }
    const seen = new Set();
    return pairs.filter((pair) => !seen.has(pair.join()) && seen.add(pair.join()));
}

// How many builds an op checks at a time on a GPU, so that their reads overlap: Firefox answers a
// read every 100 ms, which one at a time made its sweep take hours.
const CONCURRENCY = 8;

// A value as a mismatch names it, -0 as -0.
const shown = (value) => (Object.is(value, -0) ? "-0" : String(value));

// How each case is compiled: as a model's steps are, with the least the compiler does, and as an
// eager op.
const VARIANTS = [{ "label": "" }, { "label": ", unfused", "fusion": false, "rewrites": false }, { "label": ", eagerly", "eager": true }];

// The feeds of a build with `change` made to the values of its float inputs, or null where that
// changes none (unless `always`).
function changedFeeds(feeds, change, always = false) {
    let changed = false;
    const entries = Object.entries(feeds).map(([name, [values, shape, dtype]]) => {
        if (getDType(dtype).kind !== "float") {
            return [name, [values, shape, dtype]];
        }
        const made = change(values);
        changed ||= made.some((value, index) => !Object.is(value, values[index]));
        return [name, [made, shape, dtype]];
    });
    return changed || always ? Object.fromEntries(entries) : null;
}

// The largest finite value that a build is fed.
function largestInput(feeds) {
    return Math.max(0, ...Object.values(feeds).flatMap(([values]) => values.filter(Number.isFinite).map(Math.abs)));
}

// The interpreter's results of a build for `feeds` (as build.js gives them), as plain arrays.
function interpret({ graph, step }, feeds) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, { dtype })]));
    const results = run(graph, { "feeds": tensors, "fetches": step.fetches });
    const values = results.map((tensor) => Array.from(tensor[VALUES]));
    [...results, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
    return values;
}

// Runs a build on the device: { results, onDevice }, its results as { dtype, values }, and
// whether any of its work ran there.
async function runOnDevice(device, backend, { graph, step, feeds }, variant) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, { dtype })]));
    const variables = new DeviceVariableStore(graph, device);
    const executable = new Executable(graph, step, { backend, device, "smallOnHost": false, ...variant });
    try {
        const onDevice = executable.plan(2).nodes.some((node) => node.kernel.startsWith(`${backend}.`));
        const actual = await executable.run({ "feeds": tensors, variables });
        const results = actual.map((tensor) => ({ "dtype": tensor.dtype, "values": Array.from(tensor[VALUES]) }));
        actual.forEach((tensor) => tensor.dispose());
        return { results, onDevice };
    } finally {
        executable.dispose();
        variables.dispose();
        Object.values(tensors).forEach((tensor) => tensor.dispose());
    }
}

// Runs a build as an eager op on the resource `lent` (lend()): its results as { dtype, values }, or
// null where it cannot run so: an op that no eager op is, a case that cannot be called eagerly
// (eagerCall()), or inputs of a dtype that the device does not hold, which cannot be moved there.
async function runEagerly(op, built, device, lent) {
    const call = Object.hasOwn(EAGER_EXEMPT, op.name) ? null : eagerCall(op, built);
    if (call === null || Object.values(built.feeds).some(([, , dtype]) => !device.canStore(dtype))) {
        return null;
    }
    const { expected, actual } = await call.run((tensor) => tensor.to(lent));
    const results = await Promise.all(actual.map(async (tensor) => ({ "dtype": tensor.dtype, "values": Array.from(await tensor.data()) })));
    [...expected, ...actual].forEach((tensor) => tensor.dispose());
    return results;
}

// Runs `work(id)` with the sweep's device lent as a resource of that id, for the eager ops' tensors;
// the resource is taken back afterwards, the eager ops' steps on it let go of first, but the
// device is left as it is.
async function lend(device, backend, work) {
    const id = `conformance-eager-${backend}`;
    resources.set(id, { id, backend, device });
    try {
        return await work(id);
    } finally {
        tellRemoval(id);
        resources.delete(id);
    }
}

// Finite stand-ins for NaN and the infinities, and 0 for -0, for a backend that promises none of
// them.
const finite = (values) => values.map((value) => (Number.isNaN(value) || Object.is(value, -0) ? 0 : (value === Infinity ? 2 : (value === -Infinity ? -2 : value))));

// The dtypes whose values a GPU rounds to float32 where an op calculates in floats.
const WIDE_INTEGERS = new Set(["int32", "uint32"]);

/**
 * The reference of an element-wise op whose swept inputs are 32-bit integers and whose result is
 * a float, on those inputs rounded to float32: a GPU rounds such an operand before it calculates
 * (the host after), which a discontinuous function (pow's sign, mod) shows. Null for any other.
 */
function roundedOperands(op, built) {
    const { spec, x, y } = built;
    const result = built.step.fetches[0].dtype;
    if (!op.elementwise || getDType(result).kind !== "float" || ![x, y].some((dtype) => WIDE_INTEGERS.has(dtype))) {
        return null;
    }
    const widen = (dtype) => (WIDE_INTEGERS.has(dtype) ? "float32" : dtype);
    const rounded = buildCase(op.name, spec, widen(x), widen(y));
    if (rounded === null) {
        return null;
    }
    const feeds = Object.fromEntries(Object.entries(built.feeds).map(([name, [values, shape, dtype]]) => [name, WIDE_INTEGERS.has(dtype) ? [Array.from(Float32Array.from(values)), shape, "float32"] : [values, shape, dtype]]));
    return interpret(rounded, feeds);
}

// Compares a build on the device with the interpreter in each variant: the messages of what
// disagreed. Notes in `placed` whether its work ran on the device.
async function check(device, backend, op, given, placed, lent) {
    const name = op.name;
    const promise = PROMISES[backend];
    const built = promise.specials ? given : { ...given, "feeds": changedFeeds(given.feeds, finite, true) };
    const expected = interpret(built, built.feeds);
    const flushedFeeds = changedFeeds(built.feeds, flushed);
    const alike = flushedFeeds === null ? null : interpret(built, flushedFeeds);
    // Where the device does not promise to keep float64's subnormal numbers (agreement.js).
    const wideFeeds = device.target?.denormPreserve?.[64] === false ? changedFeeds(built.feeds, flushedWide) : null;
    const wide = wideFeeds === null ? null : interpret(built, wideFeeds);
    const rounded = roundedOperands(op, built);
    const sum = SUMS.has(name);
    const magnitudes = sum ? interpret(built, changedFeeds(built.feeds, (values) => values.map((value) => (Number.isFinite(value) ? Math.abs(value) : 0)), true)) : null;
    const largest = sum ? largestInput(built.feeds) : 0;
    const failures = [];
    for (const { label, eager, ...variant } of VARIANTS) {
        try {
            let results;
            if (eager) {
                results = await runEagerly(op, built, device, lent);
                if (results === null) {
                    continue;
                }
            } else {
                const ran = await runOnDevice(device, backend, built, variant);
                placed.push(ran.onDevice);
                results = ran.results;
            }
            results.forEach(({ dtype, values }, fetch) => {
                const references = [alike, wide, rounded].filter((each) => each !== null).map((each) => each[fetch]);
                const at = firstDisagreement(name, dtype, values, expected[fetch], { references, "magnitudes": magnitudes?.[fetch] ?? null, largest, promise, "values": built.x });
                if (at >= 0) {
                    const others = references.map((reference) => ` or ${shown(reference[at])}`).join("");
                    throw new Error(`fetch ${fetch} (${dtype})[${at}]: ${shown(values[at])}, not ${shown(expected[fetch][at])}${others}`);
                }
            });
        } catch (error) {
            failures.push(`${built.label}${label}: ${String(error?.message ?? error).split("\n")[0]}`);
        }
    }
    return failures;
}

/**
 * The cases of the sweep, one per op: { name, run(devices) }, where `target(devices)` gives the
 * { device, backend } to run on. A case resolves to { placed: [builds whose work ran on the
 * device, builds] }.
 */
export function conformanceCases(target) {
    return listOps().filter((op) => (casesOf(op) ?? []).length > 0).map((op) => ({
        "name": `conformance: ${op.name}, for the dtypes it takes`,
        "run": async (devices) => {
            const { device, backend } = target(devices);
            const placed = [];
            const { failures, counts } = await lend(device, backend, (lent) => sweepOp(op, (built) => check(device, backend, op, built, placed, lent), { pairsOf, "concurrency": CONCURRENCY }));
            const refused = counts.filter(([, ran]) => ran === 0).map(([name]) => name);
            if (refused.length > 0) {
                throw new Error(`the cases ${refused.join(", ")} of ${op.name} ran for no dtype`);
            }
            if (failures.length > 0) {
                throw new Error(failureReport(failures));
            }
            return { "placed": [placed.filter(Boolean).length, placed.length] };
        }
    }));
}
