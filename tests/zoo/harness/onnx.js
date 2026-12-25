// The zoo's second path in: the PyTorch side's model as PyTorch's exporter writes it to ONNX
// (python/zoo.py), imported with gw.model.import() (channels last), on one resource, in float32:
// the predictions of its default export, and of the export that keeps its batch normalizations
// apart, which fine-tunes from inference mode (their averages as they are) as PyTorch's model does
// in inference mode, step by step, each against PyTorch's by the yardstick (agreement.js).

import gw from "../../../src/index.js";
import { against, largestDifference, lossesAgainst } from "./agreement.js";

const REFERENCE = "float64-cpu";

// A tensor of an array, { values, shape }, and a dataset of samples `x` and `y` in their order.
const tensorOf = ({ values, shape }) => new gw.data.Tensor(values, shape, { "dtype": values instanceof Int32Array ? "int32" : "float32" });
function datasetOf({ x, y }, batch) {
    const at = ({ values, shape }, index) => {
        const size = values.length / shape[0];
        return tensorOf({ "values": values.slice(index * size, (index + 1) * size), "shape": shape.slice(1) });
    };
    const dataset = new gw.data.Dataset(async (index) => ({ "x": at(x, index), "y": at(y, index) }), { batch });
    dataset.add(...Array.from({ "length": x.shape[0] }, (_, index) => index));
    return dataset;
}

/**
 * The ONNX path's fine-tuning: SGD at PyTorch's learning rate, `rounds` steps on the step's batch,
 * as the PyTorch side fine-tunes its model in inference mode (zoo.py's fine_tuning()). PyTorch's
 * exporter folds each batch normalization into the convolution before it by its default
 * optimization (torch.onnx.export's optimize=True): an import of that file trains the folded
 * weights, another parametrization than PyTorch's, on which a rate that suits PyTorch's model
 * diverges (EfficientNet-B0 on one batch: SGD at 0.01 and 0.001, where PyTorch's, fine-tuned in
 * inference mode with its normalizations apart, trains at both; its import of the folded file
 * trained at 0.0001). Exported with optimize=False, the normalizations stay BatchNormalization
 * nodes, which the import reads apart, their averages frozen: that file fine-tunes here.
 */
export const FINE_TUNING = { "learningRate": 0.01, "rounds": 4 };

// The predictions of an imported model on the predict batch, as float64 values.
async function predictionsOf(model, data) {
    const input = tensorOf(data.predict.x);
    const output = await model.predict(input);
    const predictions = Float64Array.from(await output.data());
    input.dispose();
    output.dispose();
    return predictions;
}

/**
 * The rows of the ONNX path on `resource`: `pytorch` (runPyTorch()'s, with its `onnx`), `data`
 * the arrays, `loss()` the model's loss. Throws where the export with optimize=False folded a
 * batch normalization anyway (a torch whose exporter does), which the fine-tuning compared needs
 * apart.
 */
export async function onnxRows(resource, pytorch, data, loss) {
    const { runs, "onnx": counts, versions } = pytorch.results;
    if (counts.kept !== counts.normalizations) {
        throw new Error(`PyTorch's exporter (torch ${versions.torch}) kept ${counts.kept} of the model's ${counts.normalizations} batch normalizations as BatchNormalization nodes with optimize=False: the ONNX path fine-tunes a file that keeps them apart.`);
    }
    const reference = runs.find(({ name }) => name === REFERENCE);
    const yardsticks = runs.filter(({ name }) => name.startsWith("float32-"));
    const imported = (file, options = {}) => gw.model.import(file, { "resources": [resource], "channels": "last", ...options });
    const folded = await imported(pytorch.onnx.folded);
    const rows = [];
    try {
        rows.push(against("the ONNX import's predictions", await predictionsOf(folded, data), reference.predictions, yardsticks.map((run) => run.predictions), largestDifference));
    } finally {
        await folded.dispose();
    }
    const model = await imported(pytorch.onnx.unfolded, { "losses": [loss()], "optimizer": new gw.optimizers.SGD({ "learningRate": FINE_TUNING.learningRate, "form": "pytorch" }) });
    try {
        rows.push(against("the ONNX import's predictions, its normalizations apart", await predictionsOf(model, data), reference.predictions, yardsticks.map((run) => run.predictions), largestDifference));
        const losses = [];
        const step = datasetOf(data.step, data.step.x.shape[0]);
        for (let round = 0; round < FINE_TUNING.rounds; round++) {
            await model.fit(step, { "epochs": 1, "callbacks": { "onBatchEnd": (_, logs) => void losses.push(logs.losses[0]) } });
        }
        const before = against("the ONNX import's training loss", [losses[0]], [reference.step.inferenceLoss], yardsticks.map((run) => [run.step.inferenceLoss]), largestDifference);
        rows.push(before);
        rows.push(...lossesAgainst("the ONNX import's fine-tuning loss", losses, reference.fineTuning, yardsticks.map((run) => run.fineTuning), before.pytorch));
        // Fine-tuned on its batch, the imported model fits it better.
        rows.push({ "what": "the ONNX import's loss after fine-tuning, against before", "ours": losses.at(-1) / losses[0], "pytorch": 1, "passes": losses.at(-1) < losses[0] });
        return rows;
    } finally {
        await model.dispose();
    }
}
