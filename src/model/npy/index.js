// NumPy's files as files of tensors, for gw.data.readTensors(), Model.importWeights() and
// gw.data.writeTensors(): a .npy, one array under the key "array"; a .npz, a zip of .npy entries,
// each under its name without ".npy" (what numpy.savez writes), read where its entries are; int64
// and uint64 read as int32 and uint32 where every value fits, as safetensors' are. And an .npz
// written of tensors, each entry stored as numpy.savez stores them.

import { formats } from "../../formats/load.js";
import { bytesOf } from "../safetensors/dtypes.js";

// Values of a .npy as GradWeaver holds them: { dtype, values }, 64-bit integers narrowed where they fit.
function narrowed({ dtype, values }, key) {
    if (dtype !== "int64" && dtype !== "uint64") {
        return { dtype, values };
    }
    const [ours, least, most] = dtype === "int64" ? ["int32", -(2n ** 31n), 2n ** 31n - 1n] : ["uint32", 0n, 2n ** 32n - 1n];
    if (values.some((value) => value < least || value > most)) {
        throw new RangeError(`Array "${key}" of the NumPy file has ${dtype} values beyond ${ours}, which GradWeaver reads it as.`);
    }
    return { "dtype": ours, "values": (ours === "int32" ? Int32Array : Uint32Array).from(values, Number) };
}

/**
 * Opens a NumPy file (`format` "npy" or "npz"): { format, metadata, entries [{ key, dtype, shape }],
 * skipped, read(wanted, take), close }, as openSafetensors() gives.
 */
export async function openNumpy(source, format) {
    const { openZip, readNpy } = await formats();
    const arrays = [];
    if (format === "npy") {
        const bytes = source instanceof Uint8Array ? source : new Uint8Array(await source.arrayBuffer());
        arrays.push({ "key": "array", "load": async () => readNpy(bytes) });
    } else {
        const zip = await openZip(source, "NumPy .npz file");
        for (const entry of zip.entries.filter(({ name }) => name.endsWith(".npy"))) {
            arrays.push({ "key": entry.name.slice(0, -4), "load": async () => readNpy(await zip.read(entry)) });
        }
    }
    // Their headers, for the entries' dtypes and shapes, read with the values (NumPy files are small next to their values).
    const loaded = await Promise.all(arrays.map(async (array) => ({ ...array, "array": await array.load() })));
    return {
        format,
        "metadata": {},
        "entries": loaded.map(({ key, array }) => ({ key, "dtype": array.dtype === "int64" ? "int32" : array.dtype === "uint64" ? "uint32" : array.dtype, "shape": array.shape })),
        "skipped": [],
        async read(wanted, take) {
            for (const { key, array } of loaded.filter((each) => wanted(each.key))) {
                await take(key, { ...narrowed(array, key), "shape": array.shape });
            }
        },
        "close": () => {}
    };
}

/** The chunks of an .npz of `entries` ([{ key, dtype, shape, values() }]), an async generator. */
export async function* writeNpz(entries) {
    const { writeNpy, writeZip } = await formats();
    yield* writeZip(entries.map(({ key, dtype, shape, values }) => ({ "name": `${key}.npy`, "bytes": async () => writeNpy(dtype, shape, bytesOf(await values(), dtype)) })), { "align": 1 });
}
