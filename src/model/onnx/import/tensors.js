// The values of an ONNX TensorProto, from every field they come in: raw_data (little-endian, int4
// two to a byte), the typed fields (float_data, int32_data, which also holds the bits of float16,
// bfloat16 and fp8 and the packed bytes of int4, int64_data, double_data, uint64_data), and
// external data (a file beside model.onnx, which the option `files`, a function of its name, gives). Values come in the typed
// array of the GradWeaver dtype they are read as; ONNX's int64 and uint64, which GradWeaver lacks,
// as a Float64Array of their values (exact to 2^53, enough for shapes, axes and indices), where the
// import uses them; as tensors of the graph they become int32.

import { castValues, getDType } from "../../../core/dtype/index.js";
import { formats } from "../../../formats/load.js";
import { decodeValues } from "../../file/format.js";
import { valuesOf } from "../../safetensors/dtypes.js";
import { DATA_TYPES, ENTRY, INT64, TENSOR } from "../schema.js";

const UINT64 = 13;

/** ONNX's dtype code -> the GradWeaver dtype (int64 and uint64 as "int64": numbers the import reads). */
export const DTYPES = new Map([...Object.entries(DATA_TYPES).map(([dtype, code]) => [code, dtype]), [INT64, "int64"], [UINT64, "int64"]]);

// ONNX's names of its dtype codes, for the messages.
const NAMES = { 0: "undefined", 8: "string", 14: "complex64", 15: "complex128", 18: "float8e4m3fnuz", 20: "float8e5m2fnuz", 23: "float4e2m1", 24: "float8e8m0" };

/** The words for an ONNX dtype code GradWeaver has no dtype for. */
export const dtypeName = (code) => NAMES[code] ?? `of code ${code}`;

// The safetensors code of a dtype whose bytes valuesOf() reads (bfloat16 among them).
const SAFETENSORS = { "bfloat16": "BF16" };

/** A tensor's description: { name, dims, code, dtype, fields, external } (fields: by field number). */
export async function tensorOf(bytes, range, kind) {
    const { protobuf } = await formats();
    const { fieldsOf, packedOf, signed64, textOf } = protobuf;
    const fields = fieldsOf(bytes, range.start, range.end, kind);
    const tensor = { "name": "", "dims": [], "code": 1, "fields": new Map(), "external": null };
    const external = {};
    for (const { field, wire, value } of fields) {
        if (field === TENSOR.dims) {
            tensor.dims.push(...(wire === 2 ? packedOf(bytes, value, kind) : [value]).map(signed64));
        } else if (field === TENSOR.dataType) {
            tensor.code = value;
        } else if (field === TENSOR.name) {
            tensor.name = textOf(bytes, value);
        } else if (field === TENSOR.externalData) {
            const entry = fieldsOf(bytes, value.start, value.end, kind);
            const text = (number) => entry.filter((each) => each.field === number).map((each) => textOf(bytes, each.value))[0];
            external[text(ENTRY.key)] = text(ENTRY.value);
        } else if (field === TENSOR.dataLocation) {
            tensor.location = value;
        } else {
            tensor.fields.set(field, [...(tensor.fields.get(field) ?? []), { wire, value }]);
        }
    }
    tensor.dtype = DTYPES.get(tensor.code) ?? null;
    if (tensor.location === 1) {
        tensor.external = { "location": external.location, "offset": Number(external.offset ?? 0), "length": external.length === undefined ? null : Number(external.length) };
    }
    return tensor;
}

/** How many elements a tensor of `dims` holds. */
export const countOf = (dims) => dims.reduce((product, size) => product * size, 1);

// The bytes a tensor's values take in raw_data: int4 two to a byte, int64 eight.
const lengthOf = (dtype, count) => (dtype === "int64" ? count * 8 : Math.ceil(count * getDType(dtype).bits / 8));

// A copy of bytes from `start` to `end`, in a buffer of its own (a Node Buffer's slice() is a view).
const copyOf = (bytes, start, end) => new Uint8Array(bytes.subarray(start, end));

// Values of `dtype` from little-endian bytes of their own.
function fromBytes(bytes, dtype, count) {
    if (dtype === "int64") {
        return Float64Array.from(new BigInt64Array(bytes.buffer, bytes.byteOffset, count), Number);
    }
    return SAFETENSORS[dtype] ? valuesOf(bytes, SAFETENSORS[dtype], count) : decodeValues(bytes, dtype, count);
}

// The numbers of a repeated field, packed or not: varints (signed as int64 where `signed`), or
// fixed 32 or 64 bits read as `fixed` ("float32", "float64").
function numbersOf(bytes, entries, protobuf, { fixed = null, signed = false } = {}) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const numbers = [];
    for (const { wire, value } of entries) {
        if (fixed !== null) {
            const width = fixed === "float32" ? 4 : 8;
            const offsets = wire === 2 ? Array.from({ "length": (value.end - value.start) / width }, (_, index) => value.start + index * width) : [value];
            numbers.push(...offsets.map((at) => (width === 4 ? view.getFloat32(at, true) : view.getFloat64(at, true))));
        } else {
            const values = wire === 2 ? protobuf.packedOf(bytes, value) : [value];
            numbers.push(...values.map((each) => Number(signed ? protobuf.signed64(each) : each)));
        }
    }
    return numbers;
}

/**
 * The values of a tensor (tensorOf()) read from `bytes` (the file it is in), or from external data
 * that `files(name)` gives (a Uint8Array or a Blob). Resolves to the typed array of its dtype.
 */
export async function tensorValues(tensor, bytes, files, kind) {
    const { name, dims, dtype, code } = tensor;
    if (dtype === null) {
        throw new TypeError(`Tensor "${name}" of the ONNX file is ${dtypeName(code)}, which GradWeaver has no dtype for.`);
    }
    const count = countOf(dims);
    if (tensor.external !== null) {
        return fromBytes(await externalBytes(tensor, lengthOf(dtype, count), files), dtype, count);
    }
    const raw = tensor.fields.get(TENSOR.rawData);
    if (raw !== undefined) {
        const { start, end } = raw.at(-1).value;
        if (end - start !== lengthOf(dtype, count)) {
            throw new RangeError(`The ONNX file is damaged: tensor "${name}" has ${end - start} bytes of data, not the ${lengthOf(dtype, count)} its shape needs.`);
        }
        return fromBytes(copyOf(bytes, start, end), dtype, count);
    }
    const { protobuf } = await formats();
    const typed = (field, options) => numbersOf(bytes, tensor.fields.get(field) ?? [], protobuf, options);
    let numbers;
    if (dtype === "float32") {
        numbers = typed(TENSOR.floatData, { "fixed": "float32" });
    } else if (dtype === "float64") {
        numbers = typed(TENSOR.doubleData, { "fixed": "float64" });
    } else if (dtype === "int64") {
        numbers = code === UINT64 ? typed(TENSOR.uint64Data) : typed(TENSOR.int64Data, { "signed": true });
    } else if (dtype === "uint32") {
        numbers = typed(TENSOR.uint64Data);
    } else {
        numbers = typed(TENSOR.int32Data, { "signed": true });
        // The bits of float16, bfloat16 and fp8, and int4's bytes two values each, as in raw_data.
        const bits = getDType(dtype).bits;
        if (getDType(dtype).kind === "float" || bits === 4) {
            const words = bits === 16 ? new Uint16Array(numbers) : new Uint8Array(numbers);
            return fromBytes(new Uint8Array(words.buffer), dtype, count);
        }
    }
    if (numbers.length !== count && !(numbers.length === 0 && count === 0)) {
        throw new RangeError(`The ONNX file is damaged: tensor "${name}" has ${numbers.length} values, not the ${count} of its shape.`);
    }
    return dtype === "int64" ? Float64Array.from(numbers) : castValues(numbers, dtype);
}

// The bytes of a tensor's external data, from the file it names, which `files(name)` gives.
async function externalBytes({ name, external }, length, files) {
    const source = typeof files === "function" ? await files(external.location) : undefined;
    if (!(source instanceof Uint8Array) && typeof source?.slice !== "function") {
        throw new TypeError(`Tensor "${name}" of the ONNX file is in "${external.location}", beside it: give { files: (name) => source }, which gives that file as a Uint8Array or a Blob.`);
    }
    if (external.length !== null && external.length !== length) {
        throw new RangeError(`Tensor "${name}" of the ONNX file takes ${external.length} bytes of "${external.location}", not the ${length} its shape needs.`);
    }
    const end = external.offset + length;
    const size = source instanceof Uint8Array ? source.length : source.size;
    if (end > size) {
        throw new RangeError(`Tensor "${name}" of the ONNX file lies past the end of "${external.location}" (${size} bytes): the file is truncated, or another one.`);
    }
    return source instanceof Uint8Array ? copyOf(source, external.offset, end) : new Uint8Array(await source.slice(external.offset, end).arrayBuffer());
}
