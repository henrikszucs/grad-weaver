// An executable: one step of a graph, compiled for one device.
// See "Compilation pipeline" in docs/plans/core-architecture.md.
//
// Compiling has two parts, as in the plan:
// - Planning, when the executable is created: the step's nodes become a simplified program
//   (compiler/program.js), and its element-wise instructions are fused (compiler/fusion.js).
//   The batch dimension is still symbolic here.
// - Preparation, at the first run with each batch size: shapes become concrete, a kernel is
//   chosen or generated for every unit, and memory is planned. The result is kept, so later
//   runs with the same batch size do no setup and allocate nothing. Only the plans of the
//   batch sizes used most recently are kept; the memory of the others is given back.
//
// The step is fixed when the executable is created: its fetches, and the "assign" nodes that
// take effect (none unless they are listed; the interpreter's default is all of the graph's).
//
// Devices come in two kinds:
// - Devices whose memory is host memory ("js"). Kernels run when they are called, and run()
//   returns its results at once. They are the interpreter's results, value for value (see the
//   note on NaN in compiler/program.js).
// - Devices with memory of their own (a GPU). Each instruction runs on the device or on the
//   host (compiler/placement.js). Kernels on the device only queue work, so run() returns a
//   Promise. The step is cut into *phases*: a phase runs its host work, writes the values the
//   device needs, queues its device work and sends it. The step waits for the device only at
//   the end of a phase, where host work of the next phase needs a value that the device
//   computed, and at its end, for its results. Results match the interpreter within the
//   device's precision, not bit for bit.

import { computeDType, getGenerator, kernelUsable, listKernels, selectKernel } from "../../backend/kernels.js";
import { CompileError } from "../../errors.js";
import { getReferenceKernel } from "../../ops/reference/index.js";
import { getOp } from "../../ops/registry.js";
import { compileError } from "../compiler/diagnostics.js";
import { fuse } from "../compiler/fusion.js";
import { DEVICE, HOST, place } from "../compiler/placement.js";
import { buildProgram } from "../compiler/program.js";
import { rewriteProgram } from "../compiler/rewrite.js";
import "../../ops/rewrites.js";
import { getDType } from "../dtype.js";
import { BATCH } from "../graph/batch.js";
import { SymbolicTensor } from "../graph/graph.js";
import { resolveShape, sizeOf } from "../graph/shape.js";
import { Tensor } from "../tensor.js";
import { assignNodes, batchSize, feedValue } from "./interpreter.js";

// Batch-size key for steps without a batch dimension.
const NO_BATCH = "none";

// Prepared plans kept per executable: the last batch of an epoch is often smaller than the
// others, and training alternates with validation, so a few sizes are in use at a time.
const PLAN_LIMIT = 4;

// What host work runs on when the device has memory of its own: the "js" kernels, which
// require no device features.
const HOST_BACKEND = "js";
const HOST_DEVICE = Object.freeze({ "features": new Set() });

// Device -> the last step started on it. Steps on a device with memory of its own take turns:
// a step that waits for the device between two phases must not let another step change the
// variables it is reading. (On "js", a step runs from start to end without waiting.)
const turns = new WeakMap();

export class Executable {
    #graph;
    #backend;
    #device;
    #overrides;
    // The "js" resource that runs what the device's backend has no kernel for, or null.
    #fallback;
    #generator;
    #program;
    // True if any shape of the step depends on the batch size.
    #hasBatch;
    // Batch size -> prepared plan, least recently used first.
    #prepared = new Map();
    #disposed = false;
    // On a device with memory of its own: instruction -> HOST or DEVICE, and the kernels and the
    // generator of host work. On a host-memory device, all work is host work on that device.
    #where = null;
    #hostBackend;
    #hostDevice;
    #hostGenerator;
    // The resource id, for diagnostics; and the raw notes of the step (see compiler/diagnostics.js).
    #resource;
    #notes;

    /**
     * @param graph   the graph
     * @param step    { fetches, assigns }: the values wanted and the "assign" nodes that take effect
     * @param options
     * - backend:  name of the backend whose kernels are used
     * - device:   the backend's device (see "Backend interface" in the plan)
     * - kernels:  op -> kernel name, to force a choice. A forced op is kept out of fusion. On a
     *             device with memory of its own, forcing a "js" kernel runs the op on the host.
     * - fusion:   false turns element-wise fusion off (for debugging and comparison)
     * - rewrites: false turns the rewrite rules off (for debugging and comparison)
     * - fallback: on a device with memory of its own, the id of the "js" resource that runs the
     *             ops the backend has no kernel for, on the host; null (the default) makes such
     *             an op a compile error. Work that placement puts on the host on purpose (dtypes
     *             the device cannot hold or calculate exactly, small work) needs none.
     * - resource: the resource id, for diagnostics
     * Throws a CompileError, which lists every problem, if the step cannot run on the device.
     */
    constructor(graph, { fetches = [], assigns = [] } = {}, { backend, device, kernels = {}, fusion = true, rewrites = true, fallback = null, resource = null } = {}) {
        for (const fetch of fetches) {
            if (!(fetch instanceof SymbolicTensor) || fetch.graph !== graph) {
                throw new TypeError("A fetch must be a value of the graph that is run.");
            }
        }
        this.#graph = graph;
        this.#backend = backend;
        this.#device = device;
        this.#overrides = kernels;
        this.#fallback = fallback;
        this.#resource = resource;
        // Fusion needs a backend that can generate kernels, in a runtime that allows it.
        const generatorOf = (name) => {
            const generator = getGenerator(name);
            return fusion && generator?.canGenerate() ? generator : null;
        };
        this.#generator = generatorOf(backend);
        const hostMemory = device.hostMemory !== false;
        this.#hostBackend = hostMemory ? backend : HOST_BACKEND;
        this.#hostDevice = hostMemory ? device : HOST_DEVICE;
        this.#hostGenerator = hostMemory ? this.#generator : generatorOf(HOST_BACKEND);
        let program = buildProgram(graph, { fetches, "assigns": assignNodes(graph, assigns) }, { "lower": (description) => !this.#keepsComposite(description) });
        // Patterns that the backend runs as one op (ops/rewrites.js), not where a kernel is forced.
        if (rewrites) {
            program = rewriteProgram(program, { "canRun": (description) => this.#keepsComposite(description), "keep": (op) => Object.hasOwn(kernels, op) });
        }
        const forced = (instruction) => Object.hasOwn(kernels, instruction.op);
        if (!hostMemory) {
            const where = this.#placeOnDevice(program);
            this.#where = where;
            const canFuse = (instruction) => {
                const generator = where.get(instruction) === DEVICE ? this.#generator : this.#hostGenerator;
                return generator !== null && generator.canEmit(instruction, program) && !forced(instruction);
            };
            this.#program = fuse(program, canFuse, {
                "keyOf": (instruction) => where.get(instruction),
                "limitOf": (key) => (key === DEVICE ? device.maxBindings : Infinity)
            });
        } else {
            const canFuse = (instruction) => this.#generator.canEmit(instruction, program) && !forced(instruction);
            this.#program = this.#generator ? fuse(program, canFuse) : program;
        }
        this.#hasBatch = this.#program.values.some((value) => value.shape.includes(BATCH));
        this.#checkCoverage();
        this.#notes = this.#findNotes();
    }

    /**
     * What the compiler noted about the step, for diagnostics (see compiler/diagnostics.js), one
     * record per instruction: { code, dtype, computeDType, storageDType, onHost, op, scope }.
     */
    get notes() {
        return this.#notes.map((note) => ({ ...note }));
    }

    /**
     * True if a composite op is kept as it is rather than lowered to its decomposition: where its
     * work can run, there is a kernel of its own for it, or generated code for an element-wise
     * one. A kernel of a composite op works in one dtype, so every input must have the result's,
     * unless the op says which inputs its kernels take (`kernelInputs`: quantizedMatmul's codes).
     * On a device with memory of its own the host must be able to run it too, because placement
     * may put it there. An op with a kernel forced by name is kept.
     * - description: { op, attrs, inputs: [{ shape, dtype }], output: { shape, dtype } }
     */
    #keepsComposite(description) {
        const { op, inputs, output } = description;
        if (Object.hasOwn(this.#overrides, op)) {
            return true;
        }
        const { kernelInputs } = getOp(op);
        const takes = kernelInputs ? kernelInputs(inputs.map((input) => input.dtype), output.dtype) : inputs.every((input) => input.dtype === output.dtype);
        if (!takes) {
            return false;
        }
        const sides = [[this.#backend, this.#device, this.#generator]];
        if (this.#device.hostMemory === false) {
            sides.push([HOST_BACKEND, HOST_DEVICE, this.#hostGenerator]);
        }
        // The op as a program of one instruction, for an emitter to look at.
        const values = [...inputs, output];
        const instruction = { op, "attrs": description.attrs, "inputs": inputs.map((_, index) => index), "output": inputs.length };
        return sides.every(([backend, device, generator]) => {
            const kernel = listKernels(backend, op).some((each) => kernelUsable(each, output.dtype, device) && (each.supports === null || each.supports(description, device)));
            return kernel || (getOp(op).elementwise && generator !== null && generator.canEmit(instruction, { values }));
        });
    }

    // True if the device can run an instruction: it holds every value, and has a general kernel.
    #canRunOnDevice(instruction, values) {
        const device = this.#device;
        return [instruction.output, ...instruction.inputs].every((index) => device.canStore(values[index].dtype))
            && listKernels(this.#backend, instruction.op)
                .some((kernel) => kernel.supports === null && kernelUsable(kernel, values[instruction.output].dtype, device));
    }

    // Where each instruction runs on a device with memory of its own (see compiler/placement.js).
    #placeOnDevice(program) {
        const backend = this.#backend;
        const device = this.#device;
        const canRun = (instruction) => this.#canRunOnDevice(instruction, program.values);
        const forced = (instruction) => {
            const name = this.#overrides[instruction.op];
            if (name === undefined) {
                return undefined;
            }
            if (listKernels(backend, instruction.op).some((kernel) => kernel.name === name)) {
                return DEVICE;
            }
            return listKernels(HOST_BACKEND, instruction.op).some((kernel) => kernel.name === name) ? HOST : undefined;
        };
        const location = place(program, { canRun, "canStore": (dtype) => device.canStore(dtype), forced });
        return new Map(program.instructions.map((instruction, position) => [instruction, location[position]]));
    }

    #locationOf(unit) {
        return this.#where === null ? HOST : this.#where.get(unit.fused ? unit.members[0] : unit);
    }

    #sideOf(location) {
        return location === DEVICE
            ? { "backend": this.#backend, "device": this.#device }
            : { "backend": this.#hostBackend, "device": this.#hostDevice };
    }

    /**
     * The coverage check of the plan: every unit must have a kernel on this backend, whatever
     * the batch size turns out to be. Only *general* kernels count (those that accept every
     * shape), so this can be decided now, and a step that passes cannot fail to find a kernel
     * later.
     *
     * A forced kernel is checked here as far as that is possible without shapes: it must
     * exist for the op, and handle the dtype of every node it is forced on with the features
     * of this device. If it has shape limits (`supports`), those are checked when a batch size
     * is prepared, where the shapes are known.
     */
    #checkCoverage() {
        const { values, instructions } = this.#program;
        const backend = this.#backend;
        const device = this.#device;
        const errors = [];
        const error = (code, message, details) => errors.push(compileError(code, message, { "resource": this.#resource, ...details }));
        // On a device with memory of its own, a unit on the device must also have every value
        // in a dtype the device can hold.
        const storable = (unit) => this.#locationOf(unit) !== DEVICE
            || [unit.output, ...unit.inputs].every((index) => device.canStore(values[index].dtype));
        for (const [op, name] of Object.entries(this.#overrides)) {
            const kernels = [...listKernels(backend, op), ...(this.#where === null ? [] : listKernels(HOST_BACKEND, op))];
            if (kernels.length === 0 && getOp(op).passthrough) {
                error("kernel-not-applicable", `Op "${op}" has no kernels to choose from: its result shares the memory of its input.`, { "ops": [op] });
                continue;
            }
            const forced = kernels.find((kernel) => kernel.name === name);
            if (!forced) {
                error("kernel-not-found", `Kernel "${name}" cannot run op "${op}" on backend "${backend}". Kernels that can: ${kernels.map((kernel) => kernel.name).join(", ") || "none"}.`, { "ops": [op] });
                continue;
            }
            const refused = new Set();
            for (const unit of instructions) {
                if (!unit.fused && unit.op === op) {
                    const side = this.#sideOf(this.#locationOf(unit));
                    if (!kernelUsable(forced, values[unit.output].dtype, side.device) || !storable(unit)) {
                        refused.add(values[unit.output].dtype);
                    }
                }
            }
            for (const dtype of refused) {
                error("kernel-not-usable", `Kernel "${name}" cannot run op "${op}" with dtype ${dtype} on this device.`, { "ops": [op], dtype });
            }
        }
        // backend -> "op (dtype)" -> op
        const missing = new Map();
        for (const unit of instructions) {
            if (unit.fused || unit.passthrough) {
                continue;
            }
            const dtype = values[unit.output].dtype;
            const side = this.#sideOf(this.#locationOf(unit));
            if (!listKernels(side.backend, unit.op).some((kernel) => kernel.supports === null && kernelUsable(kernel, dtype, side.device))) {
                missing.set(side.backend, (missing.get(side.backend) ?? new Map()).set(`${unit.op} (${dtype})`, unit.op));
            }
        }
        for (const [name, ops] of missing) {
            error("kernel-missing", `Backend "${name}" has no general kernel for: ${[...ops.keys()].join(", ")}.`, { "ops": [...new Set(ops.values())] });
        }
        // Ops that the device's backend has no kernel for at all run on the host only with a
        // fallback. (Placement puts work on the host on purpose too: dtypes the device cannot
        // hold or calculate exactly, small work, and `dim`; that is not a missing kernel.)
        if (this.#where !== null && this.#fallback === null) {
            const lacking = new Set();
            for (const unit of instructions) {
                if (this.#locationOf(unit) !== HOST) {
                    continue;
                }
                for (const member of unit.fused ? unit.members : [unit]) {
                    const { op } = member;
                    if (!getOp(op).passthrough && op !== "dim" && !Object.hasOwn(this.#overrides, op) && listKernels(backend, op).length === 0) {
                        lacking.add(op);
                    }
                }
            }
            if (lacking.size > 0) {
                error("kernel-missing", `Backend "${backend}" has no kernel for: ${[...lacking].join(", ")}. To run ${lacking.size === 1 ? "it" : "them"} on the CPU instead, set compile.fallback to "resource:<id>" with the id of a "js" resource.`, { "ops": [...lacking] });
            }
        }
        if (errors.length > 0) {
            throw new CompileError(errors);
        }
    }

    // Notes for diagnostics: dtypes calculated in a wider one, and work that runs on the host
    // because the device cannot hold its dtypes or has no kernel for it. Small work that
    // placement keeps on the host on purpose, and ops forced to a kernel, are not noted.
    #findNotes() {
        const { values, instructions } = this.#program;
        const notes = [];
        for (const unit of instructions) {
            if (unit.passthrough || (!unit.fused && unit.op === "dim")) {
                continue;
            }
            const location = this.#locationOf(unit);
            const side = this.#sideOf(location);
            const generator = location === DEVICE ? this.#generator : this.#hostGenerator;
            const onHost = this.#where !== null && location === HOST;
            for (const member of unit.fused ? unit.members : [unit]) {
                const dtype = values[member.output].dtype;
                const note = { "op": member.op, "scope": member.scopes[0] ?? null };
                const calculated = unit.fused ? (generator.computeDType?.(dtype) ?? dtype) : this.#computeDTypeOf(side, member.op, dtype);
                if (calculated !== dtype) {
                    const storageDType = onHost ? undefined : this.#device.storageDType?.(dtype);
                    notes.push({ ...note, "code": "dtype-widened", dtype, "computeDType": calculated, storageDType, onHost });
                }
                if (onHost && !Object.hasOwn(this.#overrides, member.op)) {
                    const held = [...new Set([member.output, ...member.inputs].map((index) => values[index].dtype))];
                    const unheld = held.filter((each) => !this.#device.canStore(each));
                    unheld.forEach((each) => notes.push({ ...note, "code": "dtype-on-host", "dtype": each }));
                    if (unheld.length === 0 && !this.#canRunOnDevice(member, values)) {
                        notes.push({ ...note, "code": "op-on-host", dtype });
                    }
                }
            }
        }
        return notes;
    }

    // The dtype that a side's general kernels calculate an op in, for a result of `dtype`.
    #computeDTypeOf(side, op, dtype) {
        const [kernel] = listKernels(side.backend, op)
            .filter((candidate) => candidate.supports === null && kernelUsable(candidate, dtype, side.device))
            .sort((a, b) => (a.name < b.name ? -1 : 1));
        return kernel ? computeDType(kernel, dtype) : dtype;
    }

    /**
     * Runs the step. See the interpreter's run() for the arguments and the result. On a
     * device with memory of its own, returns a Promise of the results, and `variables` must be
     * a DeviceVariableStore (or a store made from one with withOwn()).
     */
    run({ feeds = {}, variables = null } = {}) {
        if (this.#where !== null) {
            return this.#runInTurn(feeds, variables);
        }
        this.#requireLive();
        const graph = this.#graph;
        this.#requireInputs(feeds);
        const { values } = this.#program;

        // Values that come from outside the step. Checked before anything is prepared, so that
        // a missing or misshapen input is reported as such.
        const outside = new Map();
        values.forEach((value, index) => {
            if (value.kind === "input") {
                outside.set(index, feedValue({ "attrs": value }, feeds[value.name]).data);
            } else if (value.kind === "variable") {
                requireVariables(variables, value.name);
                outside.set(index, variables.get(value.name).data);
            }
        });
        if (this.#program.assigns.length > 0) {
            requireVariables(variables, this.#program.assigns[0].variable);
        }
        const plan = this.#prepare(batchSize(graph, feeds));
        for (const index of plan.external) {
            plan.data[index].data = outside.get(index);
        }

        let results;
        let updates;
        try {
            for (const step of plan.steps) {
                step();
            }
            // Results are copied out: the buffers they are in are used again by the next run.
            results = this.#program.fetches.map((index) => {
                const { data, shape, dtype } = plan.data[index];
                return new Tensor(data.slice(), [...shape], { dtype });
            });
            // Every new value is taken before any variable changes: an assigned value may be
            // another variable's current data.
            updates = this.#program.assigns.map(({ variable, value }) => [variable, plan.data[value].data.slice()]);
        } finally {
            // The plan does not hold on to what was fed.
            for (const record of plan.data) {
                if (!record.owned) {
                    record.data = record.constant;
                }
            }
        }
        for (const [variable, data] of updates) {
            variables.set(variable, data);
        }
        return results;
    }

    /**
     * What was chosen for each unit of the step, and the device memory the step needs, for a
     * batch size (default 1). Asking does not keep any memory allocated.
     */
    plan(batch = 1) {
        this.#requireLive();
        const key = this.#keyOf(batch);
        const prepared = this.#prepared.get(key) ?? this.#build(this.#hasBatch ? batch : undefined);
        const result = { "nodes": prepared.description.map((node) => ({ ...node })), "peakMemory": prepared.bytes };
        if (!this.#prepared.has(key)) {
            this.#free(prepared);
        }
        return result;
    }

    // Frees the device memory of every prepared plan. The executable cannot run afterwards.
    dispose() {
        for (const plan of this.#prepared.values()) {
            this.#free(plan);
        }
        this.#prepared.clear();
        this.#disposed = true;
    }

    #requireLive() {
        if (this.#disposed) {
            throw new Error("This executable has been disposed.");
        }
    }

    #requireInputs(feeds) {
        for (const name of Object.keys(feeds)) {
            if (!this.#graph.inputs.has(name)) {
                throw new Error(`The graph has no input named "${name}".`);
            }
        }
    }

    #free(plan) {
        plan.buffers.forEach((buffer) => this.#device.free(buffer));
    }

    #keyOf(batch) {
        return this.#hasBatch ? (batch ?? NO_BATCH) : NO_BATCH;
    }

    #prepare(batch) {
        const key = this.#keyOf(batch);
        let plan = this.#prepared.get(key);
        if (plan) {
            this.#prepared.delete(key);   // moved to the end: most recently used
        } else {
            plan = this.#build(this.#hasBatch ? batch : undefined);
            while (this.#prepared.size >= PLAN_LIMIT) {
                const oldest = this.#prepared.keys().next().value;
                this.#free(this.#prepared.get(oldest));
                this.#prepared.delete(oldest);
            }
        }
        this.#prepared.set(key, plan);
        return plan;
    }

    #build(batch) {
        const buffers = [];
        try {
            return this.#where === null ? this.#buildWith(batch, buffers) : this.#buildOnDevice(batch, buffers);
        } catch (error) {
            // Nothing that was allocated for a plan that could not be finished stays behind.
            buffers.forEach((buffer) => this.#device.free(buffer));
            throw error;
        }
    }

    #buildWith(batch, buffers) {
        const { values, instructions, fetches, assigns } = this.#program;
        const device = this.#device;

        // One record per value: { data, shape, dtype, constant, owned }. `data` of external
        // and passthrough values is set while the step runs; `owned` marks a buffer of the plan.
        const data = values.map((value) => {
            const constant = value.kind === "constant" ? value.data : null;
            return { "data": constant, "shape": null, "dtype": value.dtype, constant, "owned": false };
        });
        const shapeOf = (index) => {
            data[index].shape ??= resolveShape(values[index].shape, batch);
            return data[index].shape;
        };
        const used = new Set([...fetches, ...assigns.map((assign) => assign.value)]);
        instructions.forEach((unit) => unit.inputs.forEach((input) => used.add(input)));
        used.forEach(shapeOf);
        const external = [...used].filter((index) => values[index].kind === "input" || values[index].kind === "variable");

        // --- Memory plan ----------------------------------------------------------------------
        // A value's buffer can be used again once the last unit that reads it has run. A
        // passthrough result shares the memory of its input, so they are freed together.
        const outputsOf = (unit) => (unit.fused ? unit.outputs : [unit.output]);
        const root = new Map();
        const rootOf = (index) => root.get(index) ?? index;
        const lastUse = new Map();
        const keep = (index, position) => lastUse.set(rootOf(index), Math.max(lastUse.get(rootOf(index)) ?? -1, position));
        instructions.forEach((unit, position) => {
            if (unit.passthrough) {
                root.set(unit.output, rootOf(unit.inputs[0]));
            }
            unit.inputs.forEach((input) => keep(input, position));
            outputsOf(unit).forEach((output) => keep(output, position));
        });
        [...fetches, ...assigns.map((assign) => assign.value)].forEach((index) => keep(index, Infinity));

        let bytes = 0;
        // Free buffers by array type and length.
        const free = new Map();
        const acquire = (index) => {
            const { array } = getDType(values[index].dtype);
            const length = sizeOf(shapeOf(index));
            const pool = free.get(`${array.name}:${length}`);
            data[index].owned = true;
            if (pool?.length > 0) {
                return pool.pop();
            }
            const buffer = device.allocate(length * array.BYTES_PER_ELEMENT);
            buffers.push(buffer);
            bytes += buffer.byteLength;
            return new array(buffer);
        };
        const release = (index) => {
            const array = data[index].data;
            const key = `${array.constructor.name}:${array.length}`;
            if (!free.has(key)) {
                free.set(key, []);
            }
            free.get(key).push(array);
        };
        const owned = new Set();

        // --- Kernels --------------------------------------------------------------------------
        const steps = [];
        const description = [];
        instructions.forEach((unit, position) => {
            const layer = unit.scopes.join(", ");
            if (unit.passthrough) {
                // Same elements in the same order: the result is the input's memory.
                const [source] = unit.inputs;
                const target = unit.output;
                shapeOf(target);
                steps.push(() => {
                    data[target].data = data[source].data;
                });
                description.push(describe(unit, layer, "(shares memory)", values[target].dtype));
            } else if (unit.fused) {
                unit.outputs.forEach((output) => {
                    data[output].data = acquire(output);
                    owned.add(output);
                });
                unit.members.forEach((member) => shapeOf(member.output));
                const kernel = this.#generator.emit(unit, values, data.map((record) => record.shape));
                const inputs = unit.inputs.map((input) => data[input]);
                const outputs = unit.outputs.map((output) => data[output].data);
                const arrays = new Array(inputs.length);
                steps.push(() => {
                    for (let i = 0; i < inputs.length; i++) {
                        arrays[i] = inputs[i].data;
                    }
                    kernel.run(arrays, outputs);
                });
                const dtype = values[unit.members.at(-1).output].dtype;
                description.push(describe(unit, layer, `${this.#backend}.generated`, dtype, this.#generator.computeDType?.(dtype) ?? dtype));
            } else {
                const target = unit.output;
                data[target].data = acquire(target);
                owned.add(target);
                const node = {
                    "op": unit.op,
                    "attrs": unit.attrs,
                    "inputs": unit.inputs.map((input) => ({ "shape": data[input].shape, "dtype": data[input].dtype })),
                    "output": { "shape": data[target].shape, "dtype": data[target].dtype }
                };
                const kernel = selectKernel(node, this.#backend, device, this.#overrides);
                const { run } = kernel.create(node, device);
                steps.push(hostStep(run, unit.inputs.map((input) => data[input]), data[target]));
                description.push(describe(unit, layer, kernel.name, data[target].dtype, computeDType(kernel, data[target].dtype)));
            }
            // Outputs are taken before inputs are given back, so a unit never writes into a
            // buffer it is still reading.
            for (const index of owned) {
                if (lastUse.get(index) === position) {
                    release(index);
                    owned.delete(index);
                }
            }
        });

        return { data, steps, external, buffers, bytes, description };
    }

    // --- Devices with memory of their own --------------------------------------------------------

    // Steps on one device run one after the other (see `turns`). That also keeps two runs of
    // this executable from using its buffers at the same time.
    async #runInTurn(feeds, variables) {
        const previous = turns.get(this.#device) ?? Promise.resolve();
        let done;
        const turn = new Promise((resolve) => {
            done = resolve;
        });
        turns.set(this.#device, turn);
        try {
            await previous;
            return await this.#runOnDevice(feeds, variables);
        } finally {
            done();
        }
    }

    async #runOnDevice(feeds, variables) {
        this.#requireLive();
        const graph = this.#graph;
        this.#requireInputs(feeds);
        const { values, fetches } = this.#program;
        const device = this.#device;

        const fed = new Map();
        values.forEach((value, index) => {
            if (value.kind === "input") {
                fed.set(index, feedValue({ "attrs": value }, feeds[value.name]).data);
            } else if (value.kind === "variable") {
                requireDeviceVariables(variables, value.name);
            }
        });
        if (this.#program.assigns.length > 0) {
            requireDeviceVariables(variables, this.#program.assigns[0].variable);
        }
        const plan = this.#prepare(batchSize(graph, feeds));
        const { host, phases } = plan;
        const onDevice = plan.device;
        try {
            for (const [index, data] of fed) {
                host[index].data = data;
            }
            for (const index of plan.variablesOnDevice) {
                onDevice[index].data = variables.deviceData(values[index].name);
            }
            for (const index of plan.variablesOnHost) {
                host[index].data = await variables.hostData(values[index].name);
            }
            for (let position = 0; position < phases.length; position++) {
                const phase = phases[position];
                phase.host.forEach((step) => step());
                for (const index of phase.uploads) {
                    device.write(onDevice[index].data, host[index].data, values[index].dtype);
                }
                phase.device.forEach((step) => step());
                if (position === plan.assignPhase) {
                    // Assignments come after the last device work, which is the last that reads
                    // the old values. A value that is itself a variable's buffer is copied aside
                    // first, so that swaps work.
                    for (const { index, staging } of plan.deviceAssigns) {
                        if (staging) {
                            device.copy(onDevice[index].data, staging, device.byteLength(values[index].dtype, sizeOf(host[index].shape)));
                        }
                    }
                    for (const { variable, index, staging } of plan.deviceAssigns) {
                        variables.setDevice(variable, staging ?? onDevice[index].data);
                    }
                }
                if (phase.sends) {
                    const reads = phase.downloads.map((index) => device.read(onDevice[index].data, values[index].dtype, sizeOf(host[index].shape)));
                    await device.submit();
                    const arrays = await Promise.all(reads);
                    phase.downloads.forEach((index, read) => {
                        host[index].data = arrays[read];
                    });
                }
            }
            const results = fetches.map((index) => {
                const { data, shape, dtype } = host[index];
                return new Tensor(data.slice(), [...shape], { dtype });
            });
            for (const { variable, index } of plan.hostAssigns) {
                variables.setHost(variable, host[index].data.slice());
            }
            return results;
        } finally {
            // The plan does not hold on to what was fed, read back or taken from variables.
            for (const record of host) {
                if (!record.owned) {
                    record.data = record.constant;
                }
            }
            for (const record of onDevice) {
                if (!record.owned) {
                    record.data = null;
                }
            }
        }
    }

    #buildOnDevice(batch, buffers) {
        const { values, instructions, fetches, assigns } = this.#program;
        const device = this.#device;
        const outputsOf = (unit) => (unit.fused ? unit.outputs : [unit.output]);

        // One record per value on each side: { data, shape, dtype, constant, owned }. On the
        // host, `data` is a typed array; on the device, a buffer. `owned` marks memory of the plan.
        const host = values.map((value) => {
            const constant = value.kind === "constant" ? value.data : null;
            return { "data": constant, "shape": null, "dtype": value.dtype, constant, "owned": false };
        });
        const onDevice = values.map((value) => ({ "data": null, "shape": null, "dtype": value.dtype, "owned": false }));
        const shapeOf = (index) => {
            if (host[index].shape === null) {
                host[index].shape = resolveShape(values[index].shape, batch);
                onDevice[index].shape = host[index].shape;
            }
            return host[index].shape;
        };
        fetches.forEach(shapeOf);
        assigns.forEach((assign) => shapeOf(assign.value));

        // Where each value comes from: "constant", "input", "variable", HOST or DEVICE.
        const origin = values.map((value) => (value.kind === "computed" ? null : value.kind));

        // `dim` follows from shapes, which are known now: its result becomes a constant.
        const description = [];
        const units = [];
        for (const unit of instructions) {
            unit.inputs.forEach(shapeOf);
            outputsOf(unit).forEach(shapeOf);
            if (unit.fused) {
                unit.members.forEach((member) => shapeOf(member.output));
            }
            if (!unit.fused && unit.op === "dim") {
                const value = getReferenceKernel("dim")([{ "shape": shapeOf(unit.inputs[0]) }], unit.attrs);
                host[unit.output].data = value;
                host[unit.output].constant = value;
                origin[unit.output] = "constant";
                description.push(describe(unit, unit.scopes.join(", "), "(from shapes)", values[unit.output].dtype));
            } else {
                units.push(unit);
            }
        }
        units.forEach((unit) => outputsOf(unit).forEach((output) => {
            origin[output] = this.#locationOf(unit);
        }));

        // --- Phases ---------------------------------------------------------------------------
        // A unit runs in the first phase in which its inputs are ready on its side. A value
        // computed on the device reaches the host one phase later; one computed on the host
        // reaches the device in the same phase, because host work runs first.
        const ready = new Array(values.length).fill(0);
        const phaseOf = new Map();
        for (const unit of units) {
            const side = this.#locationOf(unit);
            let phase = 0;
            for (const input of unit.inputs) {
                if (origin[input] === HOST || origin[input] === DEVICE) {
                    phase = Math.max(phase, ready[input] + (origin[input] === DEVICE && side === HOST ? 1 : 0));
                }
            }
            phaseOf.set(unit, phase);
            outputsOf(unit).forEach((output) => {
                ready[output] = phase;
            });
        }
        const phases = Array.from({ "length": Math.max(1, ...[...phaseOf.values()].map((phase) => phase + 1)) },
            () => ({ "host": [], "uploads": [], "device": [], "downloads": [], "sends": false }));
        // Within a phase, host work runs first; otherwise the program's order is kept.
        const order = units
            .map((unit, position) => ({ unit, position, "phase": phaseOf.get(unit), "side": this.#locationOf(unit) === HOST ? 0 : 1 }))
            .sort((a, b) => a.phase - b.phase || a.side - b.side || a.position - b.position)
            .map(({ unit }) => unit);
        const endOf = [];
        order.forEach((unit, position) => {
            endOf[phaseOf.get(unit)] = position;
        });

        // --- Transfers ------------------------------------------------------------------------
        const needHost = new Set(fetches);
        const needDevice = new Set();
        for (const unit of units) {
            unit.inputs.forEach((input) => (this.#locationOf(unit) === HOST ? needHost : needDevice).add(input));
        }
        // An assignment takes its value from the side that computed it.
        const deviceAssigns = [];
        const hostAssigns = [];
        for (const { variable, value } of assigns) {
            const fromDevice = origin[value] === DEVICE || (origin[value] === "variable" && device.canStore(values[value].dtype));
            (fromDevice ? deviceAssigns : hostAssigns).push({ variable, "index": value, "staging": null });
            (fromDevice ? needDevice : needHost).add(value);
        }

        let bytes = 0;
        // Memory that only this value uses, for the whole step.
        const dedicated = (index) => {
            const size = device.byteLength(values[index].dtype, sizeOf(shapeOf(index)));
            const buffer = device.allocate(size);
            buffers.push(buffer);
            bytes += size;
            return buffer;
        };
        const variablesOnHost = [];
        const variablesOnDevice = [];
        values.forEach((value, index) => {
            const from = origin[index];
            if (from === "variable") {
                if (needHost.has(index)) {
                    variablesOnHost.push(index);
                }
                if (needDevice.has(index)) {
                    variablesOnDevice.push(index);
                }
            } else if ((from === "input" || from === HOST || from === "constant") && needDevice.has(index)) {
                // Its own buffer: a write lands before all the work of its phase, so a buffer that
                // earlier work of that phase still used would be overwritten too soon.
                onDevice[index].data = dedicated(index);
                onDevice[index].owned = true;
                if (from === "constant") {
                    device.write(onDevice[index].data, host[index].data, value.dtype);
                } else {
                    phases[from === "input" ? 0 : ready[index]].uploads.push(index);
                }
            } else if (from === DEVICE && needHost.has(index)) {
                phases[ready[index]].downloads.push(index);
            }
        });

        // --- Memory plan ----------------------------------------------------------------------
        // As on host-memory devices, but over the order in which units run, and per side. A
        // value that is read back or uploaded at the end of its phase is kept until then.
        const root = new Map();
        const rootOf = (index) => root.get(index) ?? index;
        const lastUse = new Map();
        const keep = (index, position) => lastUse.set(rootOf(index), Math.max(lastUse.get(rootOf(index)) ?? -1, position));
        order.forEach((unit, position) => {
            if (unit.passthrough) {
                root.set(unit.output, rootOf(unit.inputs[0]));
            }
            unit.inputs.forEach((input) => keep(input, position));
            outputsOf(unit).forEach((output) => keep(output, position));
        });
        phases.forEach((phase, number) => [...phase.uploads, ...phase.downloads].forEach((index) => keep(index, endOf[number] ?? -1)));
        [...fetches, ...assigns.map((assign) => assign.value)].forEach((index) => keep(index, Infinity));
        for (const assign of deviceAssigns) {
            if (values[rootOf(assign.index)].kind === "variable") {
                assign.staging = dedicated(assign.index);
            }
        }

        const freeOnDevice = new Map();
        const freeOnHost = new Map();
        const ownedOnDevice = new Set();
        const ownedOnHost = new Set();
        const acquire = (index, side) => {
            const length = sizeOf(shapeOf(index));
            if (side === DEVICE) {
                const size = device.byteLength(values[index].dtype, length);
                onDevice[index].owned = true;
                ownedOnDevice.add(index);
                return freeOnDevice.get(size)?.pop() ?? dedicated(index);
            }
            const { array } = getDType(values[index].dtype);
            host[index].owned = true;
            ownedOnHost.add(index);
            return freeOnHost.get(`${array.name}:${length}`)?.pop() ?? new array(length);
        };
        const release = (position) => {
            for (const index of ownedOnDevice) {
                if (lastUse.get(index) === position) {
                    const size = device.byteLength(values[index].dtype, sizeOf(host[index].shape));
                    freeOnDevice.set(size, [...(freeOnDevice.get(size) ?? []), onDevice[index].data]);
                    ownedOnDevice.delete(index);
                }
            }
            for (const index of ownedOnHost) {
                if (lastUse.get(index) === position) {
                    const array = host[index].data;
                    const key = `${array.constructor.name}:${array.length}`;
                    freeOnHost.set(key, [...(freeOnHost.get(key) ?? []), array]);
                    ownedOnHost.delete(index);
                }
            }
        };

        // --- Kernels --------------------------------------------------------------------------
        order.forEach((unit, position) => {
            const location = this.#locationOf(unit);
            const { backend, "device": target } = this.#sideOf(location);
            const phase = phases[phaseOf.get(unit)];
            const steps = location === HOST ? phase.host : phase.device;
            const records = location === HOST ? host : onDevice;
            const layer = unit.scopes.join(", ");
            if (unit.passthrough) {
                const [source] = unit.inputs;
                const output = unit.output;
                steps.push(() => {
                    records[output].data = records[source].data;
                });
                description.push(describe(unit, layer, "(shares memory)", values[output].dtype));
            } else if (unit.fused) {
                unit.outputs.forEach((output) => {
                    records[output].data = acquire(output, location);
                });
                const generator = location === HOST ? this.#hostGenerator : this.#generator;
                const kernel = generator.emit(unit, values, host.map((record) => record.shape), device);
                const inputs = unit.inputs.map((input) => records[input]);
                const outputs = unit.outputs.map((output) => records[output].data);
                const arrays = new Array(inputs.length);
                steps.push(() => {
                    for (let i = 0; i < inputs.length; i++) {
                        arrays[i] = inputs[i].data;
                    }
                    kernel.run(arrays, outputs);
                });
                const dtype = values[unit.members.at(-1).output].dtype;
                description.push(describe(unit, layer, `${backend}.generated`, dtype, generator.computeDType?.(dtype) ?? dtype));
            } else {
                const output = unit.output;
                records[output].data = acquire(output, location);
                const node = {
                    "op": unit.op,
                    "attrs": unit.attrs,
                    "inputs": unit.inputs.map((input) => ({ "shape": shapeOf(input), "dtype": values[input].dtype })),
                    "output": { "shape": shapeOf(output), "dtype": values[output].dtype }
                };
                const kernel = selectKernel(node, backend, target, this.#overrides);
                const { run, scratch = 0 } = kernel.create(node, target);
                const inputs = unit.inputs.map((input) => records[input]);
                if (location === HOST) {
                    steps.push(hostStep(run, inputs, records[output]));
                } else {
                    // Memory a device kernel asks for, of its own (partial sums, say): kept with
                    // the plan, which counts it, and handed to every run.
                    let own = null;
                    if (scratch > 0) {
                        own = device.allocate(scratch);
                        buffers.push(own);
                        bytes += Math.ceil(scratch / 4) * 4;
                    }
                    steps.push(() => run(inputs, records[output], own));
                }
                description.push(describe(unit, layer, kernel.name, node.output.dtype, computeDType(kernel, node.output.dtype)));
            }
            release(position);
        });

        // Assignments on the device go with the last phase that has device work, so that host
        // work at the end of the step does not need another round trip.
        const withDeviceWork = phases.map((phase, number) => (phase.device.length > 0 ? number : -1)).filter((number) => number >= 0);
        const assignPhase = withDeviceWork.at(-1) ?? phases.length - 1;
        phases.forEach((phase, number) => {
            phase.sends = phase.device.length > 0 || phase.downloads.length > 0 || (number === assignPhase && deviceAssigns.length > 0);
        });
        return { host, "device": onDevice, phases, assignPhase, variablesOnHost, variablesOnDevice, deviceAssigns, hostAssigns, buffers, bytes, description };
    }
}

// A unit's line in plan().
function describe(unit, layer, kernel, dtype, computeDType = dtype) {
    const op = unit.fused ? `fused(${unit.members.map((member) => member.op).join(", ")})` : unit.op;
    return { op, layer, kernel, dtype, computeDType, "layout": "canonical" };
}

// The step of a kernel that runs on the host: it calculates with ordinary numbers, and a result
// of a narrow dtype is rounded afterwards.
function hostStep(run, inputs, output) {
    const { packed } = getDType(output.dtype);
    return () => {
        const result = run(inputs, output);
        if (result !== output.data) {
            output.data.set(result);
        }
        if (packed) {
            output.data.set(packed.quantize(output.data));
        }
    };
}

function requireVariables(variables, name) {
    if (!variables) {
        throw new Error(`The graph uses variable "${name}", but no variable store was given.`);
    }
}

function requireDeviceVariables(variables, name) {
    requireVariables(variables, name);
    if (typeof variables.deviceData !== "function") {
        throw new TypeError("A step on a device with memory of its own needs a DeviceVariableStore for its variables.");
    }
}
