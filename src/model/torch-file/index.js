// Reading what torch.save() writes (a zip of `<name>/data.pkl`, the pickled object, and
// `<name>/data/<key>`, each storage's bytes; and `<name>/byteorder`), with no Python and without
// running the pickle: the codecs of src/formats/ (loaded on demand, formats()), the records of
// records.js, the dtypes of dtypes.js. openTorchFile() gives an open file of the shape
// openSafetensors() gives, so that importWeights() and readTensors() take it as they take one.
//
// torch.save writes each entry's sizes after its data (data descriptors), so a stream is read whole
// first (up to 2 GB; a Blob is read where its parts are), by the archive's directory. A file of the
// format before PyTorch 1.6 (pickles, then the storages one after another) is read by legacy.js.

import { formats } from "../../formats/load.js";
import { isBlob } from "../../formats/part-reader.js";
import { readDType } from "../safetensors/dtypes.js";
import { openLegacy } from "./legacy.js";
import { recordsOf } from "./records.js";
import { byStorage, damaged, refuseUnread, takeFromStorage } from "./storages.js";

// Whether a source starts as a zip does ("PK"), where the format before PyTorch 1.6 starts
// with a pickle.
async function isZip(source) {
    const start = source instanceof Uint8Array ? source.subarray(0, 4)
        : (typeof source?.peek === "function" ? await source.peek(4) : (isBlob(source) ? new Uint8Array(await source.slice(0, 4).arrayBuffer()) : null));
    return start === null || (start[0] === 0x50 && start[1] === 0x4b && start[2] === 0x03 && start[3] === 0x04);
}

/**
 * Opens a file torch.save() wrote (a Uint8Array, a Blob, a stream, or a byte reader already
 * started): resolves to { metadata, entries, skipped, read(wanted, take), close }, as
 * openSafetensors() gives (entries [{ key, dtype, shape }], dtype null for a dtype GradWeaver
 * lacks). `key` chooses the state dict of a checkpoint (records.js).
 */
export async function openTorchFile(source, { key } = {}) {
    const codecs = await formats();
    if (!(await isZip(source))) {
        return openLegacy(source, codecs, key);
    }
    const zip = await codecs.openZip(source, "PyTorch file");
    const pickles = zip.entries.filter(({ name }) => name === "data.pkl" || name.endsWith("/data.pkl"));
    if (pickles.length !== 1) {
        throw damaged(pickles.length === 0 ? "it has no data.pkl" : "it has several data.pkl");
    }
    const prefix = pickles[0].name.slice(0, -"data.pkl".length);
    const order = zip.find(`${prefix}byteorder`);
    const byteOrder = order === null ? "little" : new TextDecoder().decode(await zip.read(order)).trim();
    if (byteOrder !== "little" && byteOrder !== "big") {
        throw damaged(`its byteorder is ${JSON.stringify(byteOrder.slice(0, 20))}`);
    }
    const { value } = codecs.readPickle(await zip.read(pickles[0]));
    const { tensors, skipped } = recordsOf(codecs, damaged).stateDictOf(value, key);
    const entries = [...tensors].map(([name, tensor]) => ({ "key": name, "dtype": tensor.code === null ? null : readDType(tensor.code), "shape": [...tensor.shape] }));
    return {
        "format": "pytorch",
        "metadata": {},
        entries,
        skipped,
        async read(wanted, take) {
            const chosen = [...tensors].filter(([name]) => wanted(name));
            refuseUnread(chosen);
            // A storage at a time, its tensors read from it, so that one storage is held at once.
            for (const [storageKey, list] of byStorage(chosen)) {
                const entry = zip.find(`${prefix}data/${storageKey}`);
                if (entry === null) {
                    throw damaged(`it has no bytes for storage "${storageKey}"`);
                }
                await takeFromStorage(await zip.read(entry), list, { storageKey, byteOrder, take });
            }
        },
        "close": () => {}
    };
}
