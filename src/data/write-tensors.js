// gw.data.writeTensors(): tensors written as a file of another tool, with no model: a safetensors
// file ("tensors.safetensors"), a PyTorch file as torch.save(state_dict) writes one
// ("tensors.pt"), or NumPy's .npz as numpy.savez writes one ("tensors.npz"), their chunks given to a callback as export() gives a model's (decision 14 of the
// model formats plan). Each tensor's values are read as it is written, so that one is held at a
// time.

import { requireOptions } from "../core/options.js";
import { Tensor } from "../core/tensor/index.js";
import { fileDType } from "../model/safetensors/dtypes.js";
import { writeSafetensors } from "../model/safetensors/index.js";
import { torchStorage, writeTorchFile } from "../model/torch-file/writer.js";
import { formats } from "../formats/load.js";
import { writeNpz } from "../model/npy/index.js";

const FILES = { "safetensors": "tensors.safetensors", "pytorch": "tensors.pt", "npz": "tensors.npz" };

/**
 * Writes `tensors` (name -> Tensor, on the host or a GPU; they stay the caller's) as a file of
 * `options.format` ("safetensors" or "pytorch"): awaits callback(chunk, file) for every chunk, in
 * order. A dtype the format has none for is refused before anything is written.
 */
export async function writeTensors(callback, tensors, options) {
    const { format } = requireOptions(options ?? {}, ["format"], "The options of writeTensors()");
    if (!Object.hasOwn(FILES, format)) {
        throw new TypeError("writeTensors(): \"format\" must be \"safetensors\", \"pytorch\" or \"npz\".");
    }
    if (typeof callback !== "function") {
        throw new TypeError("writeTensors() needs a callback, which is given each chunk and the name of its file.");
    }
    if (tensors === null || typeof tensors !== "object" || !Object.values(tensors).every((tensor) => tensor instanceof Tensor)) {
        throw new TypeError("writeTensors() writes an object of tensors by name: { name: gw.data.Tensor }.");
    }
    const { descrOf } = await formats();
    const entries = Object.entries(tensors).map(([key, tensor]) => ({ key, "dtype": tensor.dtype, "shape": [...tensor.shape], "values": () => tensor.data() }));
    for (const { key, dtype } of entries) {
        const kind = format === "safetensors" ? fileDType(dtype) : format === "npz" ? descrOf(dtype) : torchStorage(dtype);
        if (kind === undefined || kind === null) {
            throw new TypeError(`writeTensors(): tensor "${key}" is of ${dtype}, which a ${format} file has no dtype for.`);
        }
    }
    const chunks = format === "pytorch" ? writeTorchFile(entries) : format === "npz" ? writeNpz(entries) : writeSafetensors(entries, {});
    for await (const chunk of chunks) {
        await callback(chunk, FILES[format]);
    }
}
