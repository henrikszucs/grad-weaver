// The initializers of an ONNX file as a file of tensors, for gw.data.readTensors() and
// Model.importWeights(): what openSafetensors() gives (entries by name, read(wanted, take)), each
// initializer's values read as it is taken, external data through `files`. ONNX's int64 is read as
// int32 where every value fits, as safetensors' is. For importWeights(), whose layouts look weights
// up by names with "." ("dense.kernel"), an initializer's "/"s are "."s (`dotted`): the export
// names them after the variables ("dense/kernel"), tf2onnx after TensorFlow's ("model/dense/kernel:0").

import { readOnnx } from "./read.js";
import { tensorValues } from "./tensors.js";

const INT32 = [-(2 ** 31), 2 ** 31 - 1];

/**
 * Opens the initializers of the ONNX file in `bytes`: { format, metadata, entries, skipped,
 * read(wanted, take), close }, entries [{ key, dtype, shape }] (dtype null where GradWeaver has
 * none), take(key, { dtype, shape, values }). `files(name)` gives a file of external data.
 */
export async function openOnnxTensors(bytes, { files, dotted = false } = {}) {
    const model = await readOnnx(bytes);
    const tensors = new Map(model.graph.initializers.map((tensor) => [dotted ? tensor.name.replaceAll("/", ".") : tensor.name, tensor]));
    const dtypeOf = (dtype) => (dtype === "int64" ? "int32" : dtype);
    // Keys as given, with "/" as "." where `dotted`.
    return {
        "format": "onnx",
        "metadata": { ...model.metadata, ...(model.producer ? { "producer": model.producer } : {}) },
        "entries": [...tensors].map(([key, { dtype, dims }]) => ({ key, "dtype": dtypeOf(dtype), "shape": [...dims] })),
        "skipped": [],
        async read(wanted, take) {
            for (const [name, tensor] of tensors) {
                if (!wanted(name)) {
                    continue;
                }
                let values = await tensorValues(tensor, bytes, files, "ONNX file");
                if (tensor.dtype === "int64") {
                    if (values.some((value) => value < INT32[0] || value > INT32[1])) {
                        throw new RangeError(`Tensor "${tensor.name}" of the ONNX file has int64 values beyond int32, which GradWeaver reads it as.`);
                    }
                    values = Int32Array.from(values);
                }
                await take(name, { "dtype": dtypeOf(tensor.dtype), "shape": [...tensor.dims], values });
            }
        },
        "close": () => {}
    };
}
