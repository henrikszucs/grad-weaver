// TensorFlow.js's layers format read: model.json (its modelTopology, a Keras configuration in
// Keras 2's dialect, in either of its shapes: the configuration itself, as TensorFlow.js saves a
// model, or { keras_version, backend, model_config, training_config }, as its converter writes
// one from Keras; and its weightsManifest), and the weights of its shards ("group1-shard1of2.bin",
// ...), which `files(name)` gives: each group's shards one after another, its weights in the order
// the manifest lists them, quantized ones (uint8, uint16: value = code * scale + min; float16)
// made float32.

const KIND = "TensorFlow.js model";

/** Whether the first bytes of a file are TensorFlow.js's model.json: JSON with a modelTopology. */
export const looksLikeTfjs = (text) => /^\s*\{/.test(text) && text.includes("\"modelTopology\"");

// float16's bits as a number.
function half(bits) {
    const exponent = (bits >> 10) & 0x1f;
    const fraction = bits & 0x3ff;
    const sign = bits & 0x8000 ? -1 : 1;
    if (exponent === 0x1f) {
        return fraction ? NaN : sign * Infinity;
    }
    return sign * (exponent === 0 ? fraction * 2 ** -24 : (1 + fraction / 1024) * 2 ** (exponent - 15));
}

// The bytes one element of a stored dtype takes.
const WIDTHS = { "float32": 4, "int32": 4, "bool": 1, "uint8": 1, "uint16": 2, "float16": 2 };

// The values of a weight from its bytes: its dtype's, or float32 where quantized.
function valuesOf(bytes, { dtype, quantization }, count) {
    const copy = bytes.slice();
    if (quantization) {
        const { scale = 1, min = 0 } = quantization;
        const codes = quantization.dtype === "uint8" ? copy : quantization.dtype === "uint16" ? new Uint16Array(copy.buffer, 0, count) : null;
        if (quantization.dtype === "float16") {
            return Float32Array.from(new Uint16Array(copy.buffer, 0, count), half);
        }
        if (codes === null) {
            throw new TypeError(`The ${KIND} quantizes a weight as ${quantization.dtype}, which is not read.`);
        }
        return Float32Array.from(codes, (code) => code * scale + min);
    }
    if (dtype === "float32") {
        return new Float32Array(copy.buffer, 0, count);
    }
    if (dtype === "int32") {
        return new Int32Array(copy.buffer, 0, count);
    }
    if (dtype === "bool") {
        return Uint8Array.from(copy, (value) => (value ? 1 : 0));
    }
    throw new TypeError(`The ${KIND} holds a weight of dtype ${dtype}, which is not read.`);
}

/**
 * Opens a TensorFlow.js layers model of model.json's bytes: { config (the model's configuration),
 * compile (its training_config, or null), weights: [{ name, shape, dtype, read() }] in the manifest's
 * order }. `files(name)` resolves to a shard's bytes (a Uint8Array or a Blob).
 */
export async function openTfjs(bytes, files) {
    const model = JSON.parse(new TextDecoder("utf-8", { "fatal": true }).decode(bytes));
    const topology = model.modelTopology;
    if (topology === null || typeof topology !== "object" || !Array.isArray(model.weightsManifest)) {
        throw new TypeError(`The ${KIND} is damaged: its model.json has no modelTopology or no weightsManifest.`);
    }
    const config = topology.model_config ?? (topology.class_name ? topology : null);
    if (config === null) {
        throw new TypeError(`The ${KIND} is not a layers model (its modelTopology has no Keras configuration): a graph model, which is not read.`);
    }
    const weights = [];
    for (const group of model.weightsManifest) {
        // A group's shards read once, when the first of its weights is.
        let joined = null;
        const shards = async () => {
            if (joined === null) {
                if (typeof files !== "function") {
                    throw new TypeError(`The ${KIND}'s weights are in ${group.paths.join(", ")}: give { files: (name) => bytes }, which gives each.`);
                }
                const parts = await Promise.all(group.paths.map(async (path) => {
                    const part = await files(path);
                    return part instanceof Uint8Array ? part : new Uint8Array(await part.arrayBuffer());
                }));
                joined = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
                parts.reduce((at, part) => (joined.set(part, at), at + part.length), 0);
            }
            return joined;
        };
        let offset = 0;
        for (const weight of group.weights) {
            const count = weight.shape.reduce((product, size) => product * size, 1);
            const at = offset;
            const width = WIDTHS[weight.quantization?.dtype ?? weight.dtype] ?? 4;
            offset += count * width;
            weights.push({
                "name": weight.name, "shape": weight.shape, "dtype": weight.quantization ? "float32" : weight.dtype,
                "read": async () => {
                    const all = await shards();
                    if (at + count * width > all.length) {
                        throw new RangeError(`The ${KIND}'s shards end before weight "${weight.name}": they are truncated, or of another model.`);
                    }
                    return { "values": valuesOf(all.subarray(at, at + count * width), weight, count), "shape": weight.shape };
                }
            });
        }
    }
    return { config, "compile": topology.training_config ?? null, weights };
}
