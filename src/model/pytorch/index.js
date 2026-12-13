// Export to PyTorch (Model.export(callback, { format: "pytorch" })): two files, model.py, a
// PyTorch module that computes the model's inference pass (module.js), and its weights:
// model.safetensors (../safetensors/), or with { weights: "pt" } model.pt, as torch.save writes a
// state dict (../torch-file/writer.js), which PyTorch alone loads. Made from what a saved model holds, so that a quantized model
// and a loaded one export as any other.

import { castValues } from "../../core/dtype/index.js";
import { deserializeGraph } from "../../core/graph/serialize.js";
import { predictedOf } from "../build/description.js";
import { VERSION } from "../../version.js";
import { pythonModule } from "./module.js";
import { writeSafetensors } from "../safetensors/index.js";
import { writeTorchFile } from "../torch-file/writer.js";

const PYTORCH_MODULE = "model.py";

/**
 * The files of a model exported to PyTorch, an async generator of { file, chunk }: model.py,
 * then model.safetensors (or model.pt, `weights` "pt"). `saved` is what a saved model holds
 * (savedModel() in save.js): { graph, model, entries }.
 */
export async function* writePyTorch({ graph: data, model, entries }, weights = "safetensors") {
    const graph = deserializeGraph(data);
    // What predict() gives: an output's prediction where it has one.
    const outputs = predictedOf(model, "inference").map(([node, index]) => graph.nodes[node].outputs[index]);
    const { source, tensors } = pythonModule(graph, model.inputs, outputs, VERSION, weights);
    const byName = new Map(entries.map((entry) => [entry.name, entry]));
    const files = tensors.map((tensor) => ({
        ...tensor,
        // A variable's values as the module keeps them (int4 codes in int8, say); a constant's own.
        "values": tensor.variable === undefined
            ? async () => tensor.values
            : async () => castValues(await byName.get(tensor.variable).values(), tensor.dtype)
    }));
    yield { "file": PYTORCH_MODULE, "chunk": new TextEncoder().encode(source) };
    const file = weights === "pt" ? "model.pt" : "model.safetensors";
    const chunks = weights === "pt" ? writeTorchFile(files) : writeSafetensors(files, { "format": "pt", "producer": `GradWeaver ${VERSION}` });
    for await (const chunk of chunks) {
        yield { file, chunk };
    }
}
