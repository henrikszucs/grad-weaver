// Where and how a model's steps are compiled: the "resources" and "compile" options of
// gw.model.create() and import(), and compileSteps(), which compiles one Executable per kind of
// step for the runner (runner.js).

import { defaultResource, getResource } from "../backend/registry.js";
import { requireOptions } from "../core/options.js";
import { Executable } from "../core/runtime/executable/index.js";
import { CompileError } from "../errors.js";
import { precisionOf } from "../precision/uniform.js";

// The compile options (src/types/model.d.ts).
const COMPILE_OPTIONS = ["kernels", "fusion", "rewrites", "hoisting", "fallback", "precision", "accumulate"];

// The compile options of create() and import(), checked: one that is not one (a misspelt one) is
// refused, and `precision` is given as a dtype's name.
export function checkCompile(given) {
    const compile = { ...requireOptions(given ?? {}, COMPILE_OPTIONS, "\"compile\"") };
    if (compile.precision !== undefined) {
        compile.precision = precisionOf(compile.precision);
    }
    if (typeof (compile.kernels ?? {}) !== "object") {
        throw new TypeError("\"compile.kernels\" must be an object.");
    }
    for (const name of ["fusion", "rewrites", "hoisting"]) {
        if (compile[name] !== undefined && typeof compile[name] !== "boolean") {
            throw new TypeError(`"compile.${name}" must be true or false.`);
        }
    }
    if (compile.accumulate !== undefined && compile.accumulate !== "float64" && compile.accumulate !== "float32") {
        throw new TypeError("\"compile.accumulate\" must be \"float64\" or \"float32\".");
    }
    const { fallback = "error" } = compile;
    if (fallback !== "error" && !(typeof fallback === "string" && fallback.startsWith("resource:"))) {
        throw new TypeError("\"compile.fallback\" must be \"error\" or \"resource:<id>\", with the id of a resource.");
    }
    return compile;
}

// The compile options a model keeps: all but `precision`, which its graph has taken in already
// (precision/uniform.js), so that gw.precision.apply() does not narrow again what a plan widened.
export function keptCompile({ precision, ...kept }) {
    return kept;
}

/**
 * The resource that work runs on when the model's backend has no kernel for an op (see "When a
 * backend lacks a kernel" in docs/plans/2026-11-27-core-architecture.md), for a model on
 * `resource`: { resource, backend, device } (the Executable option), or null for "error", the
 * default, which makes such a model fail to compile with the ops named. Only a device with memory
 * of its own (a GPU) hands work over: a CPU backend has a kernel for every op, as "js" does. The
 * resource named is one of this instance's, not "remote"; in a model on several resources it may
 * be one of them, which then runs without a fallback.
 */
function fallbackOf(fallback = "error", resource) {
    const id = fallbackResource(fallback);
    if (id === null) {
        return null;
    }
    const target = getResource(id);
    // The fallback itself, in a model on several resources, runs without one.
    if (id === resource || getResource(resource).device.hostMemory !== false) {
        return null;
    }
    return { "resource": id, "backend": target.backend, "device": target.device };
}

// The id of the resource that compile.fallback names (checked: one of this instance's, not
// "remote"), or null for "error".
export function fallbackResource(fallback = "error") {
    if (fallback === "error") {
        return null;
    }
    const id = fallback.slice("resource:".length);
    if (getResource(id).backend === "remote") {
        throw new TypeError(`"compile.fallback": resource "${id}" is another instance's ("remote"); a fallback runs on a resource of this one.`);
    }
    return id;
}

// The resources of create() and import(): checked, or a "js" resource if none are given.
export async function resourcesOf(given, what) {
    const resources = given === undefined ? [await defaultResource()] : given;
    if (!Array.isArray(resources) || resources.length === 0) {
        throw new TypeError(`${what}: "resources" must be a non-empty array of resource ids.`);
    }
    resources.forEach((id) => getResource(id));
    if (new Set(resources).size !== resources.length) {
        throw new TypeError(`${what}: "resources" names a resource twice.`);
    }
    return [...resources];
}

/**
 * Compiles the steps of a model (`built`, what model/build makes) with the checked compile
 * options: those of `names` that the model has, of train (only with an optimizer; of a model with
 * phases "train:0", "train:1", ..., one per phase), gradients
 * update and divisors (its split training step, on several resources), apply (with gradient
 * accumulation), evaluate, predict and metrics, with master weights evaluateMaster and
 * predictMaster, and with generation decode, prefill and held. `target` is where they run:
 * { resource (its id), backend, device }. Returns step name -> Executable.
 */
export function compileSteps(built, { resource, backend, device }, compile, names) {
    const options = executableOptions(compile, { resource, backend, device, "fallback": fallbackOf(compile.fallback, resource) });
    return compileExecutables(built.graph, stepsOf(built, names), options);
}

/**
 * The options of an Executable from the compile options of a model (kernels, fusion, rewrites,
 * hoisting, with their defaults) and where it runs: { resource, backend, device, fallback } (the
 * resource that takes the ops the backend has no kernel for, { resource, backend, device }, or null).
 */
export function executableOptions(compile, { resource, backend, device, fallback }) {
    return { backend, device, "kernels": compile.kernels ?? {}, "fusion": compile.fusion ?? true, "rewrites": compile.rewrites ?? true, "hoisting": compile.hoisting ?? true, fallback, resource };
}

/**
 * The steps of `names` that a model has (see compileSteps()): name -> { fetches, assigns }.
 */
export function stepsOf(built, names) {
    // A part of a model (a section, distribution/sections/) names its steps itself.
    if (built.steps) {
        return Object.fromEntries(Object.entries(built.steps).filter(([name]) => names.includes(name)));
    }
    // A model without an optimizer (loaded from a file that holds none) has no training step.
    const all = { "evaluate": built.evaluate, "predict": built.predict, "metrics": { "fetches": built.metricResults } };
    if (built.train) {
        all.train = built.train;
    }
    // A model with phases (build/phases.js): its training steps per phase, "train:0", "train:1",
    // ...; on several resources "gradients:0", "update:0", ...; with accumulation "apply:0", ...
    (built.phases ?? []).forEach((phase, index) => {
        Object.assign(all, { [`train:${index}`]: phase.train, [`apply:${index}`]: phase.apply, [`gradients:${index}`]: phase.split?.gradients, [`update:${index}`]: phase.split?.update, [`reset:${index}`]: phase.split?.reset });
    });
    // The phases' samples have the same weights: one step gives what their means are divided by.
    all.divisors = built.phases?.[0].split?.divisors;
    if (built.apply) {
        all.apply = built.apply;
    }
    if (built.split) {
        all.gradients = built.split.gradients;
        all.update = built.split.update;
        // In sections whose batches are cut into parts: the sums of gradients started again.
        if (built.split.reset) {
            all.reset = built.split.reset;
        }
        if (built.split.divisors) {
            all.divisors = built.split.divisors;
        }
    }
    if (built.decode) {
        all.decode = built.decode;
    }
    if (built.prefill) {
        all.prefill = built.prefill;
    }
    if (built.held) {
        all.held = built.held;
    }
    if (built.master) {
        // With master weights: the same evaluation and prediction with the masters themselves.
        all.evaluateMaster = built.master.evaluate;
        all.predictMaster = built.master.predict;
    }
    // A model without losses has no evaluation steps (finish.js).
    return Object.fromEntries(Object.entries(all).filter(([name, step]) => step && names.includes(name.split(":")[0])));
}

/**
 * Compiles steps (name -> { fetches, assigns }) of a graph with Executable `options`: every one, so
 * that a CompileError lists the problems of all of them. Returns step name -> Executable.
 */
export function compileExecutables(graph, steps, options) {
    const compiled = {};
    const errors = new Map();
    for (const [name, step] of Object.entries(steps)) {
        try {
            compiled[name] = new Executable(graph, step, options);
        } catch (error) {
            if (!(error instanceof CompileError)) {
                Object.values(compiled).forEach((executable) => executable.dispose());
                throw error;
            }
            error.diagnostics.forEach((diagnostic) => errors.set(diagnostic.message, diagnostic));
        }
    }
    if (errors.size > 0) {
        Object.values(compiled).forEach((executable) => executable.dispose());
        throw new CompileError([...errors.values()]);
    }
    return compiled;
}
