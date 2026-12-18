// Vulkan cases, step 3 of the hardening plan: the kernels at shapes nobody chose. What the groups of
// the sweep share (shapes-products.js, shapes-others.js): shapes drawn from a seed; a case's step
// run on the device in its dtype and in the interpreter in float32 of the same rounded values,
// within a rounding of the dtype of the largest result; and the variants of the kernels its plan
// chose, so that a group fails where its shapes stop reaching one, as the conditions that choose
// them change. On "cuda" too, whose kernels are "vulkan"'s.

import { getResource } from "../../../src/backend/resources.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { check, gpuBackend, newGraph } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

// A result within this much of the largest: the rounding of the dtype (float32's: its sums' order
// and the GPU's exp and log, 2^-16).
export const ROUNDING = { "float32": 2 ** -16, "float16": 2 ** -10, "bfloat16": 2 ** -7 };

/** Draws from a seed: pick(list), size(low, high) (whole, even on a log scale), coin(). */
export function drawer(seed, name) {
    const random = new Random(seed, name);
    return {
        "pick": (list) => list[random.below(list.length)],
        "size": (low, high) => Math.round(Math.exp(Math.log(low) + random.uniform() * (Math.log(high) - Math.log(low)))),
        "coin": () => random.below(2) === 0,
        "normal": () => random.normal()
    };
}

/** Runs `test(device)` on a resource of the backend the runner names, with every feature. */
export const onDevice = (test) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => test(getResource(resource).device));

// The graph of a case: `inputs` (name -> shape, BATCH first where it has a batch) made float32
// inputs, then rounded to `dtype` (and, in float32, widened back), and its fetches.
function graphOf(inputs, build, dtype, wide) {
    const { graph, ops } = newGraph();
    const made = {};
    for (const [name, shape] of Object.entries(inputs)) {
        const value = ops.input(name, shape);
        const rounded = dtype === "float32" ? value : ops.cast(value, dtype);
        made[name] = wide && dtype !== "float32" ? ops.cast(rounded, "float32") : rounded;
    }
    return { graph, "fetches": build(ops, made, wide ? "float32" : dtype) };
}

// The largest difference between two lists of values (NaN agreeing with NaN).
function worstOf(got, want) {
    let worst = 0;
    for (let e = 0; e < want.length; e++) {
        worst = Number.isNaN(want[e]) && Number.isNaN(got[e]) ? worst : Math.max(worst, Math.abs(got[e] - want[e]));
    }
    return worst;
}

/**
 * A case: its step built twice, `build(ops, inputs, dtype)` of inputs of `dtype` (dtype the one
 * its values have: the case's, or float32), run on `device` in `dtype` twice (the second reusing
 * the plan) and in the interpreter in float32 of the same values, at `batch`. Each fetch within
 * `tolerance` of its largest result, or of the largest of the inputs named by `alsoLargest`; or,
 * where a step's ops round each value they make (a decomposition in 16 bits), within that of the
 * interpreter's own results in `dtype`. Returns the kernels its plan chose, without the backend's
 * name.
 */
export async function sweepCase(device, { dtype, batch, inputs, build, tolerance = ROUNDING[dtype], alsoLargest = [], label, random }) {
    const feeds = {};
    for (const [name, shape] of Object.entries(inputs)) {
        const concrete = shape.map((size) => (size === BATCH ? batch : size));
        feeds[name] = new Tensor(Array.from({ "length": concrete.reduce((a, b) => a * b, 1) }, () => random.normal()), concrete);
    }
    const wide = graphOf(inputs, build, dtype, true);
    const narrow = graphOf(inputs, build, dtype, false);
    const expected = run(wide.graph, { feeds, "fetches": wide.fetches });
    let rounded = null;
    const executable = new Executable(narrow.graph, { "fetches": narrow.fetches }, { "backend": gpuBackend.name, device });
    try {
        const kernels = executable.plan(batch).nodes.map((node) => node.kernel.replace(`${gpuBackend.name}.`, ""));
        for (let round = 0; round < 2; round++) {
            const actual = await executable.run({ feeds });
            actual.forEach((tensor, k) => {
                const [got, want] = [tensor[VALUES], expected[k][VALUES]];
                check(got.length === want.length, `${label}: fetch ${k} has ${got.length} values, not ${want.length}`);
                const others = alsoLargest.flatMap((name) => Array.from(feeds[name][VALUES]));
                const allowed = tolerance * Math.max([...want, ...others].reduce((most, value) => Math.max(most, Math.abs(value)), 0), 1e-30);
                const worst = worstOf(got, want);
                if (worst <= allowed) {
                    return;
                }
                rounded ??= run(narrow.graph, { feeds, "fetches": narrow.fetches });
                const fromRounded = worstOf(got, rounded[k][VALUES]);
                check(fromRounded <= allowed, `${label}, run ${round + 1}, fetch ${k}: ${worst} from float32's and ${fromRounded} from the interpreter's in ${dtype}, more than ${allowed} (${kernels.join(", ")})`);
            });
            actual.forEach((tensor) => tensor.dispose());
        }
        return kernels;
    } finally {
        executable.dispose();
        [...expected, ...(rounded ?? [])].forEach((tensor) => tensor.dispose());
        Object.values(feeds).forEach((tensor) => tensor.dispose());
    }
}

/** The variants a group reached, and require(expected): fails naming those it never reached. */
export class Reached {
    #label;
    #names = new Set();

    constructor(label) {
        this.#label = label;
    }

    add(...names) {
        names.forEach((name) => this.#names.add(name));
    }

    require(expected) {
        const missing = expected.filter((name) => !this.#names.has(name));
        check(missing.length === 0, `${this.#label}: the shapes never reached ${missing.join(", ")}; reached ${[...this.#names].sort().join(", ")}`);
    }
}
