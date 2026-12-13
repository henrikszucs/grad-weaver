// Export to PyTorch (Model.export(callback, { format: "pytorch" })): two files, model.py, a
// PyTorch module that computes the model's inference pass (module.js), and model.safetensors,
// its weights (../safetensors/). Made from what a saved model holds, so that a quantized model
// and a loaded one export as any other.

import { castValues } from "../../core/dtype/index.js";
import { deserializeGraph } from "../../core/graph/serialize.js";
import { predictedOf } from "../build/description.js";
import { VERSION } from "../../version.js";
import { pythonModule } from "./module.js";
import { writeSafetensors } from "../safetensors/index.js";

const PYTORCH_MODULE = "model.py";
const PYTORCH_WEIGHTS = "model.safetensors";

/**
 * The files of a model exported to PyTorch, an async generator of { file, chunk }: model.py,
 * then model.safetensors. `saved` is what a saved model holds (savedModel() in save.js):
 * { graph, model, entries }.
 */
export async function* writePyTorch({ graph: data, model, entries }) {
    const graph = deserializeGraph(data);
    // What predict() gives: an output's prediction where it has one.
    const outputs = predictedOf(model, "inference").map(([node, index]) => graph.nodes[node].outputs[index]);
    const { source, tensors } = pythonModule(graph, model.inputs, outputs, VERSION);
    const byName = new Map(entries.map((entry) => [entry.name, entry]));
    const files = tensors.map((tensor) => ({
        ...tensor,
        // A variable's values as the module keeps them (int4 codes in int8, say); a constant's own.
        "values": tensor.variable === undefined
            ? async () => tensor.values
            : async () => castValues(await byName.get(tensor.variable).values(), tensor.dtype)
    }));
    yield { "file": PYTORCH_MODULE, "chunk": new TextEncoder().encode(source) };
    for await (const chunk of writeSafetensors(files, { "format": "pt", "producer": `GradWeaver ${VERSION}` })) {
        yield { "file": PYTORCH_WEIGHTS, chunk };
    }
}
