// Slices read where they are used, on a device with memory of its own (core/runtime/executable/
// sides.js), after fusion and the joins after it (docs/plans/done/2026-12-22-webgpu-speed.md, step 3).
// A slice copies part of a value; a fused unit that reads the part can read it from the value
// itself, at the slice's offset and with the value's strides. Where every reader of a part (or of
// a reshape or a slice of it: a reshape keeps the order of the elements) is a fused unit whose
// kernel reads through views (canView()), each reads the value the slices start from, and the
// slices and reshapes go: an LSTM's step copied its part of the projected sequence and its four
// gates out of their sum, 5 copies for each step of the sequence. A part that leaves the step, or
// that other work reads (a product, the host), keeps its slice. A variable is never read through a
// view: the unit that reads it may assign it in place (executable/in-place.js), and a quantized one
// is held packed.
//
// A unit that reads through views has `views`, value -> { source, chain }: `chain` the slices and
// reshapes from `source` to the value, in order. Its `inputs` hold the source in the value's place
// (once, however many views of it the unit reads). The generators work out where an element of the
// value is in the source at concrete shapes (viewIndex() of backend/webgpu/wgsl/indexing.js).

// The ops that a view goes through.
const VIEWS = new Set(["slice", "reshape"]);

/**
 * Returns the fused program with the units that read slices through views, and the slices and
 * reshapes that nothing else reads then removed; the program itself where nothing changes.
 * - canView(unit):         whether a fused unit's kernel reads its inputs through views
 * - onDevice(instruction): whether a slice or a reshape runs on the device
 */
export function readThroughViews(fused, canView, onDevice) {
    const { values, instructions: units, fetches, assigns } = fused;
    // Value -> the slice or reshape on the device that makes it.
    const maker = new Map();
    // Value -> the units that read it (not `dim`, which reads its shape alone).
    const readers = new Map();
    for (const unit of units) {
        if (!unit.fused && VIEWS.has(unit.op) && onDevice(unit)) {
            maker.set(unit.output, unit);
        }
        if (!unit.fused && unit.op === "dim") {
            continue;
        }
        for (const input of new Set(unit.inputs)) {
            if (!readers.has(input)) {
                readers.set(input, []);
            }
            readers.get(input).push(unit);
        }
    }
    const leaving = new Set([...fetches, ...assigns.map((assign) => assign.value)]);
    // The view a value is read through: back from it through the slices and reshapes on the device
    // to the value they start from; null where they hold no slice, or start from a variable.
    const viewOf = (value) => {
        const chain = [];
        let source = value;
        while (maker.has(source)) {
            chain.unshift(maker.get(source));
            source = chain[0].inputs[0];
        }
        return chain.some((instruction) => instruction.op === "slice") && values[source].kind !== "variable" ? { source, chain } : null;
    };
    // Whether a slice or a reshape goes: its value is a view's, leaves nothing, and each of its
    // readers reads it through a view or goes too.
    const goes = new Map();
    const gone = (instruction) => {
        if (!goes.has(instruction)) {
            const value = instruction.output;
            goes.set(instruction, viewOf(value) !== null && !leaving.has(value)
                && (readers.get(value) ?? []).every((reader) => (reader.fused ? canView(reader) : maker.get(reader.output) === reader && gone(reader))));
        }
        return goes.get(instruction);
    };
    const viewed = (input) => maker.has(input) && gone(maker.get(input));
    const result = [];
    for (const unit of units) {
        if (!unit.fused && maker.get(unit.output) === unit && gone(unit)) {
            continue;
        }
        if (!unit.fused || !unit.inputs.some(viewed)) {
            result.push(unit);
            continue;
        }
        const views = new Map(unit.views ?? []);
        const inputs = [];
        for (const input of unit.inputs) {
            const view = viewed(input) ? viewOf(input) : null;
            if (view !== null) {
                views.set(input, view);
            }
            const read = view === null ? input : view.source;
            if (!inputs.includes(read)) {
                inputs.push(read);
            }
        }
        result.push({ ...unit, inputs, views });
    }
    return result.length === units.length && result.every((unit, index) => unit === units[index]) ? fused : { ...fused, "instructions": result };
}
