// Sharded checkpoints, as Hugging Face publishes large models: an index (model.safetensors.index.json,
// pytorch_model.bin.index.json: JSON whose `weight_map` gives each tensor's file) and the shards it
// names, safetensors or PyTorch files, which `files(name)` gives. openSharded() opens every shard's
// header first, so that importWeights() checks the model against all of them together (`strict`),
// then reads the shards' tensors one shard after another, as one open file of the shape
// openSafetensors() gives.

import { STRUCTURE_LIMIT } from "../formats/limits.js";

const damaged = (what) => new TypeError(`The index of the sharded checkpoint is damaged: ${what}.`);

/**
 * Opens a sharded checkpoint from its index (a byte reader already started): resolves to {
 * format, metadata, entries, skipped, read(wanted, take), close }. `files(name)` resolves to a
 * shard's source; `openShard(source, name)` to its open file (a safetensors or PyTorch file);
 * `caller` names the function for the messages.
 */
export async function openSharded(reader, { files, openShard, caller }) {
    let index;
    try {
        index = JSON.parse(new TextDecoder("utf-8", { "fatal": true }).decode(await reader.rest(STRUCTURE_LIMIT, "as JSON")));
    } catch (error) {
        throw error instanceof SyntaxError ? damaged("it is not JSON") : error;
    }
    const map = index?.weight_map;
    if (map === null || typeof map !== "object" || Array.isArray(map) || !Object.values(map).every((file) => typeof file === "string" && file !== "")) {
        throw damaged("its weight_map does not give a file for each tensor");
    }
    const names = [...new Set(Object.values(map))];
    if (typeof files !== "function") {
        throw new TypeError(`${caller}: this is the index of a checkpoint in ${names.length} files (${names.join(", ")}); give { files: (name) => source }, which gives each one.`);
    }
    const shards = [];
    try {
        for (const name of names) {
            const file = await openShard(await files(name), name);
            const keys = new Set(file.entries.map((entry) => entry.key));
            const missing = Object.keys(map).filter((key) => map[key] === name && !keys.has(key));
            if (missing.length > 0) {
                throw damaged(`it puts ${missing.slice(0, 3).map((key) => `"${key}"`).join(", ")} in "${name}", which does not have ${missing.length > 1 ? "them" : "it"}`);
            }
            shards.push({ name, file });
        }
    } catch (error) {
        shards.forEach(({ file }) => file.close());
        throw error;
    }
    const metadata = Object.fromEntries(Object.entries(index.metadata ?? {}).map(([key, value]) => [key, typeof value === "string" ? value : JSON.stringify(value)]));
    const entries = shards.flatMap(({ name, file }) => file.entries.filter((entry) => map[entry.key] === name));
    return {
        "format": shards[0]?.file.format,
        metadata,
        entries,
        "skipped": [...new Set(shards.flatMap(({ file }) => file.skipped ?? []))].sort(),
        async read(wanted, take) {
            for (const { name, file } of shards) {
                await file.read((key) => map[key] === name && wanted(key), take);
            }
        },
        "close": () => shards.forEach(({ file }) => file.close())
    };
}
