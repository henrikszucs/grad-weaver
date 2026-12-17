// A WebAssembly kernel's operands in one memory. A module's instance sees one WebAssembly memory,
// and a device that needs more than 4 GiB has several (memories.js), so a kernel in WebAssembly
// whose operands are not all in one has them brought together for its call: the memory that
// holds most of their bytes stays as it is, and the others are copied into regions borrowed
// there, the results copied back afterwards, and the regions given back. Where that memory has
// no room, the next one is tried, and at last a memory apart from all, which takes every operand.
// Copies change no value, so the results are those of one memory, bit for bit. On a device of one
// memory, every model that fits 4 GiB, none of this runs: the kernels are called as they are.
//
// Operands that cannot be in one memory (one of them is a value outside the memories, larger than
// a memory: outside.js; or they are more than a memory holds together; or the engine has no
// memory left for the copies) are no error: the call is computed by the kernel's `apart`, which
// is JavaScript (the "js" kernel of the op, the "js" generator's code), reads each operand where
// it is, and gives the same results bit for bit, more slowly.

/**
 * What kernels' operands were moved for, since the process started: `calls` of kernels whose
 * operands were in several memories, and the `bytes` copied for them, in and back. Not public:
 * tests and tests/bench/memory/wasm-memory.mjs read it.
 */
export const MOVED = { "calls": 0, "bytes": 0, "apart": 0 };

/** What together() returns for operands that cannot be in one memory. */
export const APART = Symbol("apart");

// The memory, of those the arrays are in (`homes`), to bring them together in, with regions for
// those that are elsewhere: the memories by the bytes they hold of the arrays, then the memory apart.
function place(memories, arrays, homes) {
    if (arrays.some((array) => memories.outside(array.buffer)) || arrays.reduce((sum, array) => sum + array.byteLength, 0) > memories.capacity) {
        return null;
    }
    const held = new Map();
    arrays.forEach((array, index) => {
        if (homes[index] !== null) {
            held.set(homes[index], (held.get(homes[index]) ?? 0) + array.byteLength);
        }
    });
    for (const [home] of [...held].sort((a, b) => b[1] - a[1])) {
        const moving = arrays.filter((_, index) => homes[index] !== home);
        const regions = memories.borrow(home, moving.map((array) => array.byteLength));
        if (regions !== null) {
            return { moving, regions };
        }
    }
    try {
        return { "moving": arrays, "regions": memories.borrowApart(arrays.map((array) => array.byteLength)) };
    } catch (error) {
        // No memory holds them together, or the engine has none left.
        if (!(error instanceof RangeError)) {
            throw error;
        }
        return null;
    }
}

/**
 * Brings a kernel's operands into one memory of `memories` (a WasmMemories): the typed arrays it
 * reads, those it writes, and its scratch memory or null. Returns null where they are in one
 * already; otherwise { of(array), finish(failed) }: of() gives the array to use in an operand's
 * place, and finish() copies what was written back (unless the kernel failed) and gives the
 * borrowed regions back. Returns APART where no memory holds them all: the caller computes the
 * call with code that reads them where they are (MOVED.apart counts those).
 */
export function together(memories, reads, writes, scratch = null) {
    const arrays = [...new Set([...reads, ...writes, ...(scratch === null ? [] : [scratch])])];
    // By their memories, not their buffers: a shared memory's arrays may be over several buffer
    // objects (memory.js).
    const homes = arrays.map((array) => memories.of(array.buffer));
    if (homes[0] !== null && homes.every((home) => home === homes[0])) {
        return null;
    }
    const placed = place(memories, arrays, homes);
    if (placed === null) {
        MOVED.apart += 1;
        return APART;
    }
    const { moving, regions } = placed;
    // Made once every region is there: borrowing may have grown the memory apart.
    const copies = new Map(moving.map((array, index) => [array, memories.arrayOf(regions[index], array.constructor, array.length)]));
    MOVED.calls += 1;
    for (const array of reads) {
        const copy = copies.get(array);
        if (copy !== undefined) {
            copy.set(array);
            MOVED.bytes += array.byteLength;
        }
    }
    return {
        "of": (array) => copies.get(array) ?? array,
        "finish": (failed = false) => {
            for (const array of failed ? [] : new Set(writes)) {
                const copy = copies.get(array);
                if (copy !== undefined) {
                    array.set(copy);
                    MOVED.bytes += array.byteLength;
                }
            }
            memories.giveBack(regions);
        }
    };
}

// What a kernel's call returned, once its operands are back where they were: `result`, or a
// Promise of it where the kernel returned one (a device whose threads are waited for
// asynchronously), and the failure as it was.
function after(moved, pending, result) {
    if (pending instanceof Promise) {
        return pending.then(() => {
            moved.finish();
            return result;
        }, (error) => {
            moved.finish(true);
            throw error;
        });
    }
    moved.finish();
    return result;
}

// Calls `run` with the operands brought together, or as they are (`moved` null).
function call(moved, run, result) {
    let pending;
    try {
        pending = run(moved.of);
    } catch (error) {
        moved.finish(true);
        throw error;
    }
    return after(moved, pending, result);
}

/**
 * A kernel's run(inputs, output, scratch, constants) on `device` (records with `data`, and the
 * scratch memory, a Uint8Array or undefined) with its operands in one memory; where they cannot
 * be, `apart(inputs, output)` computes the call instead. Returns what the one that ran returns,
 * with the result in `output.data`.
 */
export function kernelTogether(device, run, apart) {
    return (inputs, output, scratch, constants) => {
        if (device.inOneMemory) {
            return run(inputs, output, scratch, constants);
        }
        const moved = device.together(inputs.map((input) => input.data), [output.data], scratch ?? null);
        if (moved === null) {
            return run(inputs, output, scratch, constants);
        }
        if (moved === APART) {
            return apart(inputs, output);
        }
        const record = (value) => ({ ...value, "data": moved.of(value.data) });
        // A kernel returns the array it wrote: the caller's, not the copy's.
        return call(moved, (of) => run(inputs.map(record), record(output), scratch ? of(scratch) : scratch, constants), output.data);
    };
}

/**
 * A generated kernel's run(inputs, outputs) on `device` (typed arrays) with its operands in one
 * memory; where they cannot be, `apart(inputs, outputs)` computes the call instead. Returns what
 * the one that ran returns: nothing, or a Promise.
 */
export function generatedTogether(device, run, apart) {
    return (inputs, outputs) => {
        if (device.inOneMemory) {
            return run(inputs, outputs);
        }
        const moved = device.together(inputs, outputs);
        if (moved === null) {
            return run(inputs, outputs);
        }
        if (moved === APART) {
            return apart(inputs, outputs);
        }
        return call(moved, (of) => run(inputs.map(of), outputs.map(of)), undefined);
    };
}
