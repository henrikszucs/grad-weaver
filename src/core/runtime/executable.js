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
// run() gives the results of the interpreter's run(), value for value (see the note on NaN in
// compiler/program.js). The step is fixed when the executable is created: its fetches, and
// the "assign" nodes that take effect (none unless they are listed; the interpreter's default
// is all of the graph's).

import { computeDType, getGenerator, kernelUsable, listKernels, selectKernel } from "../../backend/kernels.js";
import { getOp } from "../../ops/registry.js";
import { fuse } from "../compiler/fusion.js";
import { buildProgram } from "../compiler/program.js";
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

export class Executable {
    #graph;
    #backend;
    #device;
    #overrides;
    #generator;
    #program;
    // True if any shape of the step depends on the batch size.
    #hasBatch;
    // Batch size -> prepared plan, least recently used first.
    #prepared = new Map();
    #disposed = false;

    /**
     * @param graph   the graph
     * @param step    { fetches, assigns }: the values wanted and the "assign" nodes that take effect
     * @param options
     * - backend: name of the backend whose kernels are used
     * - device:  the backend's device (see "Backend interface" in the plan)
     * - kernels: op -> kernel name, to force a choice. A forced op is kept out of fusion.
     * - fusion:  false turns element-wise fusion off (for debugging and comparison)
     */
    constructor(graph, { fetches = [], assigns = [] } = {}, { backend, device, kernels = {}, fusion = true } = {}) {
        for (const fetch of fetches) {
            if (!(fetch instanceof SymbolicTensor) || fetch.graph !== graph) {
                throw new TypeError("A fetch must be a value of the graph that is run.");
            }
        }
        this.#graph = graph;
        this.#backend = backend;
        this.#device = device;
        this.#overrides = kernels;
        const program = buildProgram(graph, { fetches, "assigns": assignNodes(graph, assigns) });
        // Fusion needs a backend that can generate kernels, in a runtime that allows it.
        const generator = getGenerator(backend);
        this.#generator = fusion && generator?.canGenerate() ? generator : null;
        const canFuse = (instruction) => this.#generator.canEmit(instruction, program) && !Object.hasOwn(kernels, instruction.op);
        this.#program = this.#generator ? fuse(program, canFuse) : program;
        this.#hasBatch = this.#program.values.some((value) => value.shape.includes(BATCH));
        this.#checkCoverage();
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
        for (const [op, name] of Object.entries(this.#overrides)) {
            const kernels = listKernels(backend, op);
            if (kernels.length === 0 && getOp(op).passthrough) {
                throw new Error(`Op "${op}" has no kernels to choose from: its result shares the memory of its input.`);
            }
            const forced = kernels.find((kernel) => kernel.name === name);
            if (!forced) {
                throw new Error(`Kernel "${name}" cannot run op "${op}" on backend "${backend}". Kernels that can: ${kernels.map((kernel) => kernel.name).join(", ") || "none"}.`);
            }
            for (const unit of instructions) {
                if (!unit.fused && unit.op === op && !kernelUsable(forced, values[unit.output].dtype, device)) {
                    throw new Error(`Kernel "${name}" cannot run op "${op}" with dtype ${values[unit.output].dtype} on this device.`);
                }
            }
        }
        const missing = new Set();
        for (const unit of instructions) {
            if (unit.fused || unit.passthrough) {
                continue;
            }
            const dtype = values[unit.output].dtype;
            if (!listKernels(backend, unit.op).some((kernel) => kernel.supports === null && kernelUsable(kernel, dtype, device))) {
                missing.add(`${unit.op} (${dtype})`);
            }
        }
        if (missing.size > 0) {
            throw new Error(`Backend "${backend}" has no general kernel for: ${[...missing].join(", ")}.`);
        }
    }

    // Runs the step. See the interpreter's run() for the arguments and the result.
    run({ feeds = {}, variables = null } = {}) {
        this.#requireLive();
        const graph = this.#graph;
        for (const name of Object.keys(feeds)) {
            if (!graph.inputs.has(name)) {
                throw new Error(`The graph has no input named "${name}".`);
            }
        }
        const { values } = this.#program;

        // Values that come from outside the step. Checked before anything is prepared, so that
        // a missing or misshapen input is reported as such.
        const outside = new Map();
        values.forEach((value, index) => {
            if (value.kind === "input") {
                outside.set(index, feedValue({ "attrs": value }, feeds[value.name]).data);
            } else if (value.kind === "variable") {
                if (!variables) {
                    throw new Error(`The graph uses variable "${value.name}", but no variable store was given.`);
                }
                outside.set(index, variables.get(value.name).data);
            }
        });
        if (this.#program.assigns.length > 0 && !variables) {
            throw new Error(`The graph uses variable "${this.#program.assigns[0].variable}", but no variable store was given.`);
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
            return this.#buildWith(batch, buffers);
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
                description.push({ "op": unit.op, layer, "kernel": "(shares memory)", "dtype": values[target].dtype, "computeDType": values[target].dtype, "layout": "canonical" });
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
                description.push({ "op": `fused(${unit.members.map((member) => member.op).join(", ")})`, layer, "kernel": `${this.#backend}.generated`, dtype, "computeDType": dtype, "layout": "canonical" });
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
                const inputs = unit.inputs.map((input) => data[input]);
                const output = data[target];
                const { packed } = getDType(output.dtype);
                steps.push(() => {
                    const result = run(inputs, output);
                    if (result !== output.data) {
                        output.data.set(result);
                    }
                    if (packed) {
                        // Kernels calculate with ordinary numbers; a narrow dtype is rounded here.
                        output.data.set(packed.quantize(output.data));
                    }
                });
                description.push({ "op": unit.op, layer, "kernel": kernel.name, "dtype": output.dtype, "computeDType": computeDType(kernel, output.dtype), "layout": "canonical" });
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
}
