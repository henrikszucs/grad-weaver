// The zoo's second path in: the PyTorch side's model as PyTorch's exporter writes it to ONNX
// (python/zoo.py), imported with gw.model.import() (channels last), on one resource, in float32:
// its predictions, and a fine-tuning step's loss, which an imported model trains from in inference
// mode (its batch normalizations' averages as they are), each against PyTorch's by the yardstick
// (agreement.js); and that a few steps of fine-tuning lower the loss.

import gw from "../../../src/index.js";
import { against, largestDifference } from "./agreement.js";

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

// The import folds each batch normalization into the convolution before it, which then trains as
// one weight: another parametrization than PyTorch's, on which a learning rate that suits
// PyTorch's model diverges (EfficientNet-B0 on one batch: SGD at 0.01 and 0.001 diverge, where
// PyTorch's, fine-tuned in inference mode with its normalizations apart, trains at both; at 0.05
// both diverge). Fine-tuning here takes a small one.
const FINE_TUNING = 0.0001;

/**
 * The rows of the ONNX path on `resource`: `pytorch` (runPyTorch()'s, with its `onnx`), `data`
 * the arrays, `loss()` the model's loss.
 */
export async function onnxRows(resource, pytorch, data, loss) {
    const { runs } = pytorch.results;
    const reference = runs.find(({ name }) => name === REFERENCE);
    const yardsticks = runs.filter(({ name }) => name.startsWith("float32-"));
    const model = await gw.model.import(pytorch.onnx, {
        "resources": [resource], "channels": "last", "losses": [loss()], "optimizer": new gw.optimizers.SGD({ "learningRate": FINE_TUNING })
    });
    try {
        const input = tensorOf(data.predict.x);
        const output = await model.predict(input);
        const predictions = Float64Array.from(await output.data());
        input.dispose();
        output.dispose();
        const losses = [];
        const step = datasetOf(data.step, data.step.x.shape[0]);
        for (let round = 0; round < 4; round++) {
            await model.fit(step, { "epochs": 1, "callbacks": { "onBatchEnd": (_, logs) => void losses.push(logs.losses[0]) } });
        }
        const rows = [
            against("the ONNX import's predictions", predictions, reference.predictions, yardsticks.map((run) => run.predictions), largestDifference),
            against("the ONNX import's training loss", [losses[0]], [reference.step.inferenceLoss], yardsticks.map((run) => [run.step.inferenceLoss]), largestDifference)
        ];
        // Fine-tuned on its batch, the imported model fits it better.
        rows.push({ "what": "the ONNX import's loss after fine-tuning, against before", "ours": losses.at(-1) / losses[0], "pytorch": 1, "passes": losses.at(-1) < losses[0] });
        return rows;
    } finally {
        await model.dispose();
    }
}
