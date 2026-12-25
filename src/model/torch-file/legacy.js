// The format torch.save() wrote before PyTorch 1.6, and still writes with
// _use_new_zipfile_serialization=False: five pickles one after another (a magic number, the protocol
// version, the system's information, the object, the keys of its storages in order), then each
// storage's bytes after an 8-byte count of its elements, in that order and without an index. So it
// is read front to back, from any source, never buffered whole: each pickle as far as it goes, then
// the storages, those no tensor wanted passed over.

import { byteReader } from "../../formats/byte-reader.js";
import { readDType, widthOf } from "../safetensors/dtypes.js";
import { recordsOf } from "./records.js";
import { byStorage, damaged, refuseUnread, takeFromStorage } from "./storages.js";

const MAGIC = 0x1950a86a20f9469cfc6cn;
const PROTOCOL = 1001;

// The next pickle of a byte reader: read from its first bytes, more of them each time, up to the
// structure limit, until it ends; its bytes are then taken off the reader.
async function nextPickle(reader, codecs, what) {
    for (let length = 64 * 1024; ; length *= 2) {
        const bytes = await reader.peek(Math.min(length, codecs.STRUCTURE_LIMIT + 1));
        try {
            const { value, end } = codecs.readPickle(bytes);
            await reader.skip(end, what);
            return value;
        } catch (error) {
            const truncated = error instanceof RangeError && /it is truncated/.test(error.message);
            if (!truncated || bytes.length < Math.min(length, codecs.STRUCTURE_LIMIT + 1) || length > codecs.STRUCTURE_LIMIT) {
                throw error;
            }
        }
    }
}

/**
 * Opens a file of the format before PyTorch 1.6 (any source, or a byte reader already started), as
 * openTorchFile() opens one: { format, metadata, entries, skipped, read(wanted, take), close }.
 * read() can be called once: it reads the storages as they come.
 */
export async function openLegacy(source, codecs, key) {
    const reader = typeof source?.skip === "function" ? source.named("PyTorch file") : byteReader(source, "PyTorch file");
    try {
        if ((await nextPickle(reader, codecs, "its magic number")) !== MAGIC) {
            throw damaged("it is neither a zip archive nor of the format before PyTorch 1.6 (its magic number is not there)");
        }
        if ((await nextPickle(reader, codecs, "its protocol version")) !== PROTOCOL) {
            throw new TypeError(`The PyTorch file is of a protocol version other than ${PROTOCOL}, which is read.`);
        }
        const system = await nextPickle(reader, codecs, "its system's information");
        const byteOrder = system instanceof Map && system.get("little_endian") === false ? "big" : "little";
        const value = await nextPickle(reader, codecs, "its object");
        const keys = await nextPickle(reader, codecs, "the keys of its storages");
        if (!Array.isArray(keys) || !keys.every((each) => typeof each === "string")) {
            throw damaged("the keys of its storages are not a list of strings");
        }
        const records = recordsOf(codecs, damaged);
        const { tensors, skipped } = records.stateDictOf(value, key);
        const entries = [...tensors].map(([name, tensor]) => ({ "key": name, "dtype": tensor.code === null ? null : readDType(tensor.code), "shape": [...tensor.shape] }));
        // The width of each storage's elements, from its class: every storage's, those the state dict
        // does not use too (a checkpoint's optimizer's), whose bytes are passed over.
        const widths = new Map([...records.storagesOf(value)].map(([storageKey, { code }]) => [storageKey, code === null ? undefined : widthOf(code)]));
        let read = false;
        return {
            "format": "pytorch",
            "metadata": {},
            entries,
            skipped,
            async read(wanted, take) {
                if (read) {
                    throw new Error("A PyTorch file of the format before 1.6 is read once: its storages come one after another.");
                }
                read = true;
                try {
                    const chosen = [...tensors].filter(([name]) => wanted(name));
                    refuseUnread(chosen);
                    const groups = byStorage(chosen);
                    const absent = [...groups.keys()].find((storageKey) => !keys.includes(storageKey));
                    if (absent !== undefined) {
                        throw damaged(`it has no bytes for storage "${absent}"`);
                    }
                    for (const storageKey of keys) {
                        const count = new DataView((await reader.read(8, `the size of storage "${storageKey}"`)).buffer).getBigInt64(0, true);
                        const width = widths.get(storageKey);
                        if (count < 0n || count > BigInt(Number.MAX_SAFE_INTEGER) || (width === undefined && groups.has(storageKey))) {
                            throw damaged(`storage "${storageKey}" has no size it could have`, RangeError);
                        }
                        const length = Number(count) * (width ?? 0);
                        if (!groups.has(storageKey)) {
                            if (width === undefined) {
                                throw damaged(`storage "${storageKey}" is of no tensor, so its size in bytes is not known`);
                            }
                            await reader.skip(length, `storage "${storageKey}"`);
                            continue;
                        }
                        await takeFromStorage(await reader.read(length, `storage "${storageKey}"`), groups.get(storageKey), { storageKey, byteOrder, take });
                    }
                } finally {
                    reader.cancel();
                }
            },
            "close": () => reader.cancel()
        };
    } catch (error) {
        reader.cancel();
        throw error;
    }
}
