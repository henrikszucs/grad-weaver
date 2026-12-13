// Writing a file as torch.save(state_dict) writes one, which torch.load(path, weights_only=True)
// reads: a zip (src/formats/zip/writer.js: stored entries, 64-byte aligned) of `archive/data.pkl`,
// an OrderedDict of _rebuild_tensor_v2 records (_v3 with an untyped storage for the dtypes that
// PyTorch writes so: uint16, uint32, the fp8s), protocol 2 (src/formats/pickle/writer.js), then
// `archive/byteorder`, a storage per tensor (`archive/data/<n>`, little-endian, the bytes a
// safetensors file holds of the dtype) and `archive/version`. A tensor's values are asked for as its
// storage is written, so that the host holds one at a time.

import { formats } from "../../formats/load.js";
import { sameDType } from "../../core/dtype/index.js";
import { bytesOf } from "../safetensors/dtypes.js";

// GradWeaver dtype -> [the storage class of a v2 record, bytes per element], or [the torch dtype of
// a v3 record, bytes per element].
const STORAGES = [["float32", "FloatStorage", 4], ["float64", "DoubleStorage", 8], ["float16", "HalfStorage", 2], ["bfloat16", "BFloat16Storage", 2],
    ["int32", "IntStorage", 4], ["int16", "ShortStorage", 2], ["int8", "CharStorage", 1], ["uint8", "ByteStorage", 1], ["bool", "BoolStorage", 1]];
const UNTYPED = [["uint16", "uint16", 2], ["uint32", "uint32", 4], ["fp8_e4m3", "float8_e4m3fn", 1], ["fp8_e5m2", "float8_e5m2", 1]];

/** The PyTorch storage of a GradWeaver dtype: { name, width, untyped }, or null where PyTorch has none. */
export function torchStorage(dtype) {
    const typed = STORAGES.find(([name]) => sameDType(name, dtype));
    if (typed) {
        return { "name": typed[1], "width": typed[2], "untyped": false };
    }
    const untyped = UNTYPED.find(([name]) => sameDType(name, dtype));
    return untyped ? { "name": untyped[1], "width": untyped[2], "untyped": true } : null;
}

/**
 * The chunks of a PyTorch file of a state dict, an async generator. `tensors`: [{ key, dtype,
 * shape, values }], values() resolving to the values in the typed array the dtype calculates in,
 * asked for as the tensor is written.
 */
export async function* writeTorchFile(tensors) {
    const { PickleCall, PickleGlobal, PicklePersistent, PickleTuple, writePickle, writeZip } = await formats();
    const ordered = (entries) => Object.assign(new PickleCall(new PickleGlobal("collections", "OrderedDict"), []), { entries });
    const records = tensors.map(({ key, dtype, shape }, index) => {
        const storage = torchStorage(dtype);
        if (storage === null) {
            throw new TypeError(`Tensor "${key}" is of ${dtype}, which a PyTorch file has no dtype for.`);
        }
        const count = shape.reduce((a, b) => a * b, 1);
        const stride = shape.map((_, axis) => shape.slice(axis + 1).reduce((a, b) => a * b, 1));
        const type = storage.untyped ? new PickleGlobal("torch.storage", "UntypedStorage") : new PickleGlobal("torch", storage.name);
        const id = new PicklePersistent(new PickleTuple(["storage", type, String(index), "cpu", storage.untyped ? count * storage.width : count]));
        const args = [id, 0, new PickleTuple([...shape]), new PickleTuple(stride), false, ordered([])];
        return [key, storage.untyped
            ? new PickleCall(new PickleGlobal("torch._utils", "_rebuild_tensor_v3"), [...args, new PickleGlobal("torch", storage.name)])
            : new PickleCall(new PickleGlobal("torch._utils", "_rebuild_tensor_v2"), args)];
    });
    const text = (value) => new TextEncoder().encode(value);
    yield* writeZip([
        { "name": "archive/data.pkl", "bytes": writePickle(ordered(records)) },
        { "name": "archive/byteorder", "bytes": text("little") },
        ...tensors.map((tensor, index) => ({
            "name": `archive/data/${index}`,
            "bytes": async () => {
                const bytes = bytesOf(await tensor.values(), tensor.dtype);
                // A copy: the model's own values go on changing.
                return bytes.slice();
            }
        })),
        { "name": "archive/version", "bytes": text("3\n") }
    ]);
}
