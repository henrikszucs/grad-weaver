// Placement: where each instruction of a step runs on a device that has memory of its own
// (a GPU). Every instruction runs either on the device or on the host, the CPU, with the "js"
// kernels. The executable moves values between the two where an instruction needs a value
// from the other side.
//
// What runs on the host:
// - Whatever the device cannot do exactly: dtypes it cannot hold (float64 on a GPU), and ops
//   whose kernels refuse a dtype (a device holds narrow dtypes widened, but a sum that could
//   wrap where the host saturates stays here; see backend/webgpu/dtypes.js). GPUs have no
//   float64, and the built-in losses, metrics and Adam use it for their scalar sums, so this is
//   common, but the work is small.
// - Small work whose inputs are all on the host already, where the host has a kernel for it: a
//   few scalars, such as the step counter and the bias correction of Adam. A GPU kernel would
//   cost more to start than the work itself, and running it on the device would mean reading
//   its result back.
// - The update of a small accumulator, a variable that nothing in the step reads but the update
//   of its own value (a metric's sums), where it takes no more than small values from the device:
//   the host reads a metric after every batch, which a variable kept on the device would make
//   wait for it again. The small values are read back with the step's results. On a GPU without
//   float64, which the built-in metrics sum in, that is where their work is anyway.
// - `dim`: its value follows from shapes alone, so it never needs its input's data.
//
// What shares its input's memory (a passthrough: a reshape) stays where its input is, but one of a
// fed input goes to the device where all that reads it runs there (passthroughsOfInputs()).
//
// Moving a value to the device costs little: it is written into the device's queue. Moving
// one back makes the step wait for the device, so placement avoids it where it can. A step
// such as Adam's then waits once, at its end, where the losses are read anyway.
//
// Variables are where their values were last written. This pass guesses that: a variable
// assigned from a value computed on the device lives there; otherwise a small variable lives
// on the host and a large one on the device. A wrong guess costs a transfer, never a wrong
// result: the variable store moves values where they are asked for. A value that a step keeps
// between its runs (core/runtime/executable/kept-work.js) says where it lives (`home`): where
// the work that keeps it runs.

import { hasBatch } from "../graph/batch.js";
import { sizeOf } from "../graph/shape.js";

// Results up to this many elements, without a batch dimension, count as small.
const SMALL = 16;

export const HOST = "host";
export const DEVICE = "device";

const isSmall = (value) => !hasBatch(value.shape) && sizeOf(value.shape) <= SMALL;

/**
 * Returns an array with the location of each instruction of the program, HOST or DEVICE.
 * - canRun(instruction): true if the device can run it (its dtypes and a kernel)
 * - hostCanRun(instruction): true if the host has a kernel for it, which small work needs to
 *                        stay there (an op of a plugin may have a kernel on the device alone)
 * - canStore(dtype):     true if the device can hold values of this dtype
 * - forced(instruction): HOST or DEVICE if the location is forced (a kernel chosen by name),
 *                        undefined otherwise
 * - smallOnHost:         false places small work on the device too (tests do, to run small
 *                        cases on it)
 * - inputsOnDevice:      the names of the inputs that are fed as tensors on the device, which
 *                        count as being there, as the other inputs count as being on the host
 */
export function place(program, { canRun, hostCanRun = () => true, canStore, forced = () => undefined, smallOnHost = true, inputsOnDevice = new Set() }) {
    const { values, instructions, assigns } = program;
    const producer = new Map(instructions.map((instruction, position) => [instruction.output, position]));

    // Where each variable is assumed to live. Only ever moves from the host to the device, so
    // the loop below ends.
    const home = new Map();
    for (const value of values) {
        if (value.kind === "variable") {
            home.set(value.name, value.home ?? (canStore(value.dtype) && !isSmall(value) ? DEVICE : HOST));
        }
    }

    const updates = accumulatorUpdates(program, producer);
    const location = new Array(instructions.length);
    const onHost = (index) => {
        const value = values[index];
        switch (value.kind) {
            case "constant":
                return true;
            case "input":
                return !inputsOnDevice.has(value.name);
            case "variable":
                return home.get(value.name) === HOST;
            default:
                return location[producer.get(index)] === HOST;
        }
    };

    for (;;) {
        instructions.forEach((instruction, position) => {
            const chosen = forced(instruction);
            if (chosen !== undefined) {
                location[position] = chosen;
            } else if (instruction.op === "dim") {
                location[position] = HOST;
            } else if (instruction.passthrough) {
                // Shares the memory of its input, so it stays where the input is.
                location[position] = onHost(instruction.inputs[0]) ? HOST : DEVICE;
            } else if (!canRun(instruction)) {
                location[position] = HOST;
            } else {
                const output = instruction.output;
                // An accumulator's update takes small values from the device too.
                const takes = updates.has(output) && home.get(updates.get(output)) === HOST ? (index) => onHost(index) || isSmall(values[index]) : onHost;
                const small = smallOnHost && isSmall(values[output]) && instruction.inputs.every(takes) && hostCanRun(instruction);
                location[position] = small ? HOST : DEVICE;
            }
        });
        passthroughsOfInputs(program, location, forced);
        let changed = false;
        for (const { variable, value } of assigns) {
            const computedOnDevice = values[value].kind === "computed" && location[producer.get(value)] === DEVICE;
            if (computedOnDevice && home.get(variable) === HOST && canStore(values[value].dtype)) {
                home.set(variable, DEVICE);
                changed = true;
            }
        }
        if (!changed) {
            return location;
        }
    }
}

// Moves to the device each passthrough of an input placed on the host whose result is not fetched
// and every reader takes on the device. The input then goes to the device, as the passthrough's
// value would have gone, and one fed on the device (a dataset's sample kept there) is not read
// back to share its memory on the host and sent again: the reshape that drops a graph network's
// batch of one did, 15.5 MB of Cora's features each step
// (docs/plans/done/2026-12-21-zoo-gaps-and-float32.md, step 9). A program's passthroughs of
// passthroughs are one (a reshape of a reshape), or gone (stopGradient).
function passthroughsOfInputs(program, location, forced) {
    const { values, instructions, fetches } = program;
    const readers = new Map();
    instructions.forEach((instruction, position) => instruction.inputs.forEach((input) => {
        readers.set(input, [...(readers.get(input) ?? []), position]);
    }));
    instructions.forEach((instruction, position) => {
        const its = readers.get(instruction.output) ?? [];
        if (location[position] === HOST && instruction.passthrough && forced(instruction) === undefined && values[instruction.inputs[0]].kind === "input"
            && its.length > 0 && !fetches.includes(instruction.output) && its.every((reader) => location[reader] === DEVICE)) {
            location[position] = DEVICE;
        }
    });
}

// The updates of the program's accumulators: assigned value -> variable, for each variable whose
// value only the instruction that computes its assigned value reads, a value that nothing else
// reads (a metric's `count = count + n`).
function accumulatorUpdates(program, producer) {
    const { values, instructions, assigns, fetches } = program;
    const readers = new Map();
    instructions.forEach((instruction, position) => instruction.inputs.forEach((input) => {
        readers.set(input, [...(readers.get(input) ?? []), position]);
    }));
    const updates = new Map();
    for (const { variable, value } of assigns) {
        const read = values.findIndex((each) => each.kind === "variable" && each.name === variable);
        const position = producer.get(value);
        const own = read >= 0 && position !== undefined && (readers.get(read) ?? []).every((reader) => reader === position) && !readers.has(value) && !fetches.includes(read);
        if (own) {
            updates.set(value, variable);
        }
    }
    return updates;
}
