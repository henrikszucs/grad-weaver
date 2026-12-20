// A graph attention network (Veličković et al., 2018: 8 heads of 8 features, then one head of the classes), written in torch as its paper describes it (python/graphs.py) and
// ported (models/graphs.js), from PyTorch's initialization (seeded), classifying Cora's papers by
// subject from their words and citations, the graph one sample whose edges are lists of indices
// (gathers, sums by index; harness/cora.js), trained on 20 papers of each subject: the scores of
// every paper, one training step of SGD, and 30 steps of AdamW on the graph, in float64, float32
// and bfloat16 (harness/model-test.js). Dropout at 0.

import gw from "../../src/index.js";
import { coraGraph, IGNORED } from "./harness/cora.js";
import { modelTest } from "./harness/model-test.js";
import { importWithOwn } from "./models/own-layers.js";
import { gat } from "./models/graphs.js";

const { batches, graph } = await coraGraph();
// A cross-entropy of the classes the training sees: the mean over the papers whose class counts.
const loss = () => new gw.losses.SparseSoftmaxCrossEntropy({ "ignoreClass": IGNORED, "classWeights": new Array(graph.classes).fill(1) });

await modelTest("A graph attention network (as its paper describes it) classifies Cora's papers, takes a training step and trains as PyTorch's", {
    "needs": ["cora"],
    "spec": {
        "model": "graphs.gat",
        "options": { "features": graph.features, "heads": 8, "hidden": 8, "classes": graph.classes, "sources": graph.sources, "targets": graph.targets },
        "seed": 3,
        "inputs": "series",
        "loss": "crossEntropy",
        "ignoreClass": IGNORED,
        "predict": {},
        "step": { "learningRate": 0.5 },
        "run": { "batch": 1, "epochs": 30, "optimizer": { "name": "adamw", "learningRate": 0.01, "epsilon": 1e-8, "weightDecay": 0.0005 } }
    },
    "data": async () => batches,
    "make": (options, { dtype }) => {
        const { input, output } = gat(gw, { graph, "heads": 8, "hidden": 8, dtype });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [loss()], ...options });
    },
    "load": (model, initial) => importWithOwn(gw, model, initial),
    loss
});
