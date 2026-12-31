// The zoo's networks as its benchmark times them (zoo.mjs, zoo-browser-page.mjs): each the port of
// tests/zoo/models/ with the loss and optimizer its test trains it with, the batch it trains in on
// a GPU and on a CPU, made-up samples (speed does not depend on the values), and the PyTorch side's
// model (tests/zoo/python/) that zoo_reference.py times beside it. Free of Node, so that a page
// imports it. Each step of the zoo's plan adds its network (docs/plans/done/2026-12-20-model-zoo.md).

import { bertClassifier } from "../../zoo/models/bert.js";
import { ddpmUnet } from "../../zoo/models/ddpm.js";
import { convnextTiny } from "../../zoo/models/convnext.js";
import { efficientnetB0 } from "../../zoo/models/efficientnet.js";
import { gpt2 } from "../../zoo/models/gpt2.js";
import { gat, gcn } from "../../zoo/models/graphs.js";
import { llama } from "../../zoo/models/llama.js";
import { mobilenetV3Small } from "../../zoo/models/mobilenet.js";
import { resnet } from "../../zoo/models/resnet.js";
import { recurrent, tcn } from "../../zoo/models/sequences.js";
import { tableMlp, twoTower } from "../../zoo/models/tables.js";
import { dqnError, qNetwork } from "../../zoo/models/reinforcement.js";
import { translator } from "../../zoo/models/translation.js";
import { unet } from "../../zoo/models/unet.js";
import { vit } from "../../zoo/models/vit.js";

// Made-up samples' values, a few of each shape made once and taken in turn: steady, of both signs,
// as normalized data is, without the loader's time going into making them.
const POOL = 16;
const pools = new Map();
function madeUp(size) {
    if (!pools.has(size)) {
        pools.set(size, Array.from({ "length": POOL }, (_, sample) => Float32Array.from({ "length": size }, (_, k) => Math.sin((sample * size + k) * 0.37))));
    }
    return pools.get(size);
}

// A made-up image of `shape` and its class, of `classes`, for sample `index`.
export const imageSample = (gw, shape, classes) => (index) => ({
    "x": new gw.data.Tensor(madeUp(shape.reduce((a, b) => a * b, 1))[index % POOL], shape),
    "y": new gw.data.Tensor(Int32Array.of(index % classes), [], { "dtype": "int32" })
});

// A made-up image of `shape` [height, width, channels] and a class of `classes` for each of its
// pixels (a pattern, as zoo_reference.py makes them), as the classes and one-hot, the targets of
// a segmentation's cross-entropy and Dice loss.
const segmentationSample = (gw, shape, classes) => (index) => {
    const [height, width] = shape;
    const labels = Int32Array.from({ "length": height * width }, (_, k) => (index + 7 * k) % classes);
    const oneHot = new Float32Array(labels.length * classes);
    labels.forEach((label, k) => {
        oneHot[k * classes + label] = 1;
    });
    return {
        "x": new gw.data.Tensor(madeUp(shape.reduce((a, b) => a * b, 1))[index % POOL], shape),
        "y": [new gw.data.Tensor(labels, [height, width], { "dtype": "int32" }), new gw.data.Tensor(oneHot, [height, width, classes])]
    };
};

// A made-up series of `steps` and `features` (as an image's values) and a value to forecast.
const seriesSample = (gw, steps, features) => (index) => ({
    "x": new gw.data.Tensor(madeUp(steps * features)[index % POOL], [steps, features]),
    "y": new gw.data.Tensor(Float32Array.of(Math.sin(index * 0.5)), [1])
});

// A forecaster of a series, trained with the mean squared error and Adam, as the zoo's tests.
const SERIES_ADAMW = { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 };
const seriesModel = (gw, { input, output }, options) => gw.model.create({
    "inputs": [input], "outputs": [output], ...options,
    "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 })
});
const SERIES = { "inputs": "series", "steps": 200, "features": 5, "loss": "meanSquaredError", "optimizer": SERIES_ADAMW };

// A made-up graph of Cora's size: 2,708 nodes of 1,433 features and 7 classes, each node linked
// both ways to those 1, 7 and 31 after it (and so before it), and to itself; the edges ordered by
// their target, then their source; a graph convolution's weights, 1 / sqrt(degree · degree): 7 each.
function madeUpGraph(nodes = 2708, features = 1433, classes = 7) {
    const edges = [];
    for (let node = 0; node < nodes; node++) {
        for (const step of [0, 1, 7, 31, nodes - 1, nodes - 7, nodes - 31]) {
            edges.push([(node + step) % nodes, node]);
        }
    }
    edges.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    return { nodes, features, classes, "sources": edges.map(([source]) => source), "targets": edges.map(([, target]) => target), "weights": edges.map(() => 1 / 7) };
}
const GRAPH = madeUpGraph();

// The made-up graph as the one sample of a step: its nodes' features, and a class each.
const graphSample = (gw) => () => ({
    "x": new gw.data.Tensor(madeUp(GRAPH.nodes * GRAPH.features)[0], [GRAPH.nodes, GRAPH.features]),
    "y": new gw.data.Tensor(Int32Array.from({ "length": GRAPH.nodes }, (_, node) => node % GRAPH.classes), [GRAPH.nodes], { "dtype": "int32" })
});
const GRAPH_ADAMW = { "name": "adamw", "learningRate": 0.01, "epsilon": 1e-8, "weightDecay": 0.0005 };
const graphModel = (gw, { input, output }, options) => gw.model.create({
    "inputs": [input], "outputs": [output], ...options,
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01, "epsilon": 1e-8, "weightDecay": 0.0005 })
});
const GRAPH_SPEC = { "inputs": "graph", "nodes": GRAPH.nodes, "features": GRAPH.features, "classes": GRAPH.classes, "optimizer": GRAPH_ADAMW };

// Adult's table as the zoo's MLP takes it: 6 numbers, and 8 categories of these many values.
const TABLE = { "numbers": 6, "vocabularies": [9, 16, 7, 15, 6, 5, 2, 42], "size": 8, "hidden": 64, "classes": 2 };
// A made-up row of TABLE: its numbers (from a sine), each category from a pattern, and a class.
const tableSample = (gw) => (index) => ({
    "x": [
        new gw.data.Tensor(Float32Array.from({ "length": TABLE.numbers }, (_, k) => Math.sin((index * TABLE.numbers + k) * 0.37)), [TABLE.numbers]),
        ...TABLE.vocabularies.map((count, k) => new gw.data.Tensor(Int32Array.of((index * 7 + k) % count), [1], { "dtype": "int32" }))
    ],
    "y": new gw.data.Tensor(Int32Array.of(index % TABLE.classes), [], { "dtype": "int32" })
});
// MovieLens 100K's numbers of users and films, and the zoo's towers.
const RATINGS = { "users": 943, "items": 1682, "size": 32, "hidden": 64, "out": 32 };
// A made-up rating: a user and a film from patterns, and its stars.
const ratingSample = (gw) => (index) => ({
    "x": [new gw.data.Tensor(Int32Array.of((index * 13) % RATINGS.users), [1], { "dtype": "int32" }), new gw.data.Tensor(Int32Array.of((index * 29) % RATINGS.items), [1], { "dtype": "int32" })],
    "y": new gw.data.Tensor(Float32Array.of(index % 5 + 1), [1])
});
const SMALL_ADAMW = { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 };
const smallAdamW = (gw) => new gw.optimizers.AdamW({ "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 });

// A translator of the size of a small one in use: width 256, 8 heads, 3 layers each side,
// vocabularies of 8,000, 32 steps each.
const TRANSLATOR = { "sourceVocabulary": 8000, "targetVocabulary": 8000, "sourceSteps": 32, "targetSteps": 32, "width": 256, "heads": 8, "layers": 3, "feedforward": 1024 };
// A made-up pair: its source's and target's tokens from patterns (no padding), and as classes the
// target's moved by one.
const pairSample = (gw) => (index) => {
    const id = (k, offset) => ((index * 32 + k) * 7919 + offset) % (TRANSLATOR.targetVocabulary - 3) + 3;
    const tokens = (offset) => new gw.data.Tensor(Int32Array.from({ "length": 32 }, (_, k) => id(k, offset)), [32], { "dtype": "int32" });
    return { "x": [tokens(13), tokens(29)], "y": new gw.data.Tensor(Int32Array.from({ "length": 32 }, (_, k) => id(k + 1, 29)), [32], { "dtype": "int32" }) };
};

// DQN's Q-network of the zoo's cart-pole: 4 numbers, 2 actions, 64 units twice, discount 0.99.
const DQN = { "features": 4, "actions": 2, "hidden": 64, "gamma": 0.99 };
const states = (index, offset) => Float32Array.from({ "length": 4 }, (_, k) => Math.sin((index * 4 + k + offset) * 0.37) * 0.05);
// A made-up transition: a state, the next, and (action, reward 1, not done); its error's target 0.
const transitionSample = (gw) => (index) => ({
    "x": [new gw.data.Tensor(states(index, 0), [4]), new gw.data.Tensor(states(index, 1), [4]), new gw.data.Tensor(Float32Array.of(index % 2, 1, 0), [3])],
    "y": new gw.data.Tensor(new Float32Array(1), [1])
});
// A made-up state, and targets of its actions' values.
const stateSample = (gw) => (index) => ({ "x": new gw.data.Tensor(states(index, 0), [4]), "y": new gw.data.Tensor(new Float32Array(2), [2]) });
const DQN_ADAMW = { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 };

// DDPM's U-Net for CIFAR-10 at its paper's size: 128 channels, levels of 1, 2, 2 and 2 times
// them, two ResNet blocks a level, attention at 16 x 16, groups of 32 (35.7 million weights).
const DDPM = { "ch": 128, "mults": [1, 2, 2, 2], "blocks": 2, "attention": [16], "resolution": 32, "groups": 32 };
// A made-up noisy image, its timestep, and the noise to tell.
const noisedSample = (gw) => (index) => ({
    "x": [new gw.data.Tensor(madeUp(3072)[index % POOL], [32, 32, 3]), new gw.data.Tensor(Float32Array.of((index * 37) % 1000), [1])],
    "y": new gw.data.Tensor(madeUp(3072)[(index + 1) % POOL], [32, 32, 3])
});

// Made-up token ids of sample `index`: `steps` of them, the last `padding` 0 (padding), the others
// from a pattern within the vocabulary, as zoo_reference.py makes them; and their token types, 0.
const tokenSample = (gw, steps, padding, vocabulary, classes) => (index) => {
    const ids = Int32Array.from({ "length": steps }, (_, k) => (k < steps - padding ? ((index * steps + k) * 7919 + 13) % (vocabulary - 1000) + 1000 : 0));
    return {
        "x": [new gw.data.Tensor(ids, [steps], { "dtype": "int32" }), new gw.data.Tensor(new Int32Array(steps), [steps], { "dtype": "int32" })],
        "y": new gw.data.Tensor(Int32Array.of(index % classes), [], { "dtype": "int32" })
    };
};

// Made-up token ids of sample `index` for a language model: `steps` of them from the pattern of
// tokenSample(), and as its classes the same moved by one (each step's next token), as
// zoo_reference.py makes them.
const textSample = (gw, steps, vocabulary) => (index) => {
    const id = (k) => ((index * steps + k) * 7919 + 13) % (vocabulary - 1000) + 1000;
    return {
        "x": new gw.data.Tensor(Int32Array.from({ "length": steps }, (_, k) => id(k)), [steps], { "dtype": "int32" }),
        "y": new gw.data.Tensor(Int32Array.from({ "length": steps }, (_, k) => id(k + 1)), [steps], { "dtype": "int32" })
    };
};

// BERT-base's sizes (Devlin et al., 2019), as transformers' BertConfig names them and as the port does.
const BERT_BASE = { "vocab_size": 30522, "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "max_position_embeddings": 512 };

// DeiT-tiny's sizes (its config.json), as transformers' ViTConfig names them; the port's defaults.
const DEIT_TINY = { "hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3, "intermediate_size": 768, "patch_size": 16, "layer_norm_eps": 1e-12, "hidden_act": "gelu", "qkv_bias": true };

// AdamW as the vision transformers and ConvNeXt are fine-tuned with.
const VISION_ADAMW = { "name": "adamw", "learningRate": 0.0001, "epsilon": 1e-8, "weightDecay": 0.05 };

// A classifier of images' model from its layers ({ input, output }), trained with VISION_ADAMW.
const visionModel = (gw, { input, output }, options) => gw.model.create({
    "inputs": [input], "outputs": [output], ...options,
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.0001, "epsilon": 1e-8, "weightDecay": 0.05 })
});

// SmolLM-135M's sizes (its config.json), as transformers' LlamaConfig names them; the port's defaults.
const SMOLLM = {
    "vocab_size": 49152, "hidden_size": 576, "intermediate_size": 1536, "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3,
    "rms_norm_eps": 1e-5, "rope_theta": 10000, "max_position_embeddings": 2048, "tie_word_embeddings": true
};

// A language model's model from its layers ({ input, output }): the loss of each step's next token,
// and AdamW as a fine-tuning has it.
const languageModel = (gw, { input, output }, options) => gw.model.create({
    "inputs": [input], "outputs": [output], ...options,
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.0001, "epsilon": 1e-8, "weightDecay": 0.01 })
});
const LANGUAGE_OPTIMIZER = { "name": "adamw", "learningRate": 0.0001, "epsilon": 1e-8, "weightDecay": 0.01 };

/**
 * Each network: `title`; `batch` and `cpuBatch`, the samples of a step on a GPU and on a CPU;
 * `create(gw, options)`, its model from create()'s options (resources, compile) and `dtype`, its
 * input's; `sample(gw)`, which gives the loader of its made-up samples by index; `pytorch`, what
 * zoo_reference.py builds and feeds (model, options, inputs, shape, classes, optimizer).
 */
export const NETWORKS = {
    "resnet18": {
        "title": "ResNet-18 (torchvision's) on images of 32 x 32, 10 classes",
        "batch": 128,
        "cpuBatch": 32,
        "create": (gw, { dtype = "float32", ...options }) => {
            const { input, output } = resnet(gw, { "classes": 10, "size": [32, 32], dtype });
            return gw.model.create({
                "inputs": [input], "outputs": [output], ...options,
                "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.02, "momentum": 0.9 })
            });
        },
        "sample": (gw) => imageSample(gw, [32, 32, 3], 10),
        "pytorch": { "model": "vision.resnet18", "options": { "classes": 10 }, "inputs": "images", "shape": [32, 32, 3], "classes": 10, "optimizer": { "name": "sgd", "learningRate": 0.02, "momentum": 0.9 } }
    },
    "mobilenet-v3-small": {
        "title": "MobileNetV3-Small (torchvision's) on ImageNet's 224 x 224, 1000 classes",
        "batch": 128,
        "cpuBatch": 8,
        "create": (gw, { dtype = "float32", ...options }) => {
            const { input, output } = mobilenetV3Small(gw, { "classes": 1000, "size": [224, 224], dtype, "dropout": 0 });
            return gw.model.create({
                "inputs": [input], "outputs": [output], ...options,
                "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01, "momentum": 0.9 })
            });
        },
        "sample": (gw) => imageSample(gw, [224, 224, 3], 1000),
        "pytorch": { "model": "vision.mobilenet_v3_small", "options": { "classes": 1000 }, "inputs": "images", "shape": [224, 224, 3], "classes": 1000, "optimizer": { "name": "sgd", "learningRate": 0.01, "momentum": 0.9 } }
    },
    "efficientnet-b0": {
        "title": "EfficientNet-B0 (torchvision's) on ImageNet's 224 x 224, 1000 classes",
        "batch": 64,
        "cpuBatch": 4,
        "create": (gw, { dtype = "float32", ...options }) => {
            const { input, output } = efficientnetB0(gw, { "classes": 1000, "size": [224, 224], dtype, "dropout": 0 });
            return gw.model.create({
                "inputs": [input], "outputs": [output], ...options,
                "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.0003, "epsilon": 1e-8, "weightDecay": 0.01 })
            });
        },
        "sample": (gw) => imageSample(gw, [224, 224, 3], 1000),
        "pytorch": { "model": "vision.efficientnet_b0", "options": { "classes": 1000 }, "inputs": "images", "shape": [224, 224, 3], "classes": 1000, "optimizer": { "name": "adamw", "learningRate": 0.0003, "epsilon": 1e-8, "weightDecay": 0.01 } }
    },
    "bert-base": {
        "title": "BERT-base (transformers') classifying texts of 128 tokens, 16 of them padding",
        "batch": 32,
        "cpuBatch": 2,
        "create": (gw, options) => {
            const { inputs, output } = bertClassifier(gw, { "steps": 128, "width": 768, "layers": 12, "heads": 12, "inner": 3072, "classes": 2 });
            return gw.model.create({
                inputs, "outputs": [output], ...options,
                "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.00002, "epsilon": 1e-8, "weightDecay": 0.01 })
            });
        },
        "sample": (gw) => tokenSample(gw, 128, 16, 30522, 2),
        "pytorch": { "model": "text.bert_classifier", "options": { "classes": 2, "config": BERT_BASE, "attention": "sdpa" }, "inputs": "tokens", "steps": 128, "padding": 16, "vocabulary": 30522, "classes": 2, "optimizer": { "name": "adamw", "learningRate": 0.00002, "epsilon": 1e-8, "weightDecay": 0.01 } }
    },
    "convnext-tiny": {
        "title": "ConvNeXt-Tiny (torchvision's) on ImageNet's 224 x 224, 1000 classes",
        "batch": 64,
        "cpuBatch": 2,
        "create": (gw, { dtype = "float32", ...options }) => visionModel(gw, convnextTiny(gw, { "classes": 1000, "size": [224, 224], dtype }), options),
        "sample": (gw) => imageSample(gw, [224, 224, 3], 1000),
        "pytorch": { "model": "vision.convnext_tiny", "options": { "classes": 1000 }, "inputs": "images", "shape": [224, 224, 3], "classes": 1000, "optimizer": VISION_ADAMW }
    },
    "deit-tiny": {
        "title": "DeiT-tiny (transformers' ViT) on ImageNet's 224 x 224, 1000 classes",
        "batch": 128,
        "cpuBatch": 4,
        "create": (gw, { dtype = "float32", ...options }) => visionModel(gw, vit(gw, { "classes": 1000, "size": [224, 224], dtype }), options),
        "sample": (gw) => imageSample(gw, [224, 224, 3], 1000),
        "pytorch": { "model": "vision.vit", "options": { "classes": 1000, "size": 224, "config": DEIT_TINY, "attention": "sdpa" }, "inputs": "images", "shape": [224, 224, 3], "classes": 1000, "optimizer": VISION_ADAMW }
    },
    "unet": {
        "title": "A U-Net (as its paper describes it) segmenting images of 128 x 128 into 3 classes",
        "batch": 16,
        "cpuBatch": 2,
        "create": (gw, { dtype = "float32", ...options }) => {
            const { input, outputs } = unet(gw, { "classes": 3, "size": [128, 128], dtype });
            return gw.model.create({
                "inputs": [input], outputs, ...options,
                "losses": [new gw.losses.SparseSoftmaxCrossEntropy(), new gw.losses.Dice()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 })
            });
        },
        "sample": (gw) => segmentationSample(gw, [128, 128, 3], 3),
        "pytorch": { "model": "segmentation.unet", "options": { "classes": 3 }, "inputs": "segmentation", "shape": [128, 128, 3], "classes": 3, "loss": "crossEntropyDice", "optimizer": { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "lstm": {
        "title": "An LSTM (torch.nn's, 64 units) forecasting from series of 200 steps",
        "batch": 32,
        "cpuBatch": 32,
        "create": (gw, { dtype = "float32", ...options }) => seriesModel(gw, recurrent(gw, { "kind": "LSTM", "steps": 200, "features": 5, "units": 64, dtype }), options),
        "sample": (gw) => seriesSample(gw, 200, 5),
        "pytorch": { "model": "sequences.lstm", "options": { "features": 5, "units": 64 }, ...SERIES }
    },
    "gru": {
        "title": "A GRU (torch.nn's, 64 units) forecasting from series of 200 steps",
        "batch": 32,
        "cpuBatch": 32,
        "create": (gw, { dtype = "float32", ...options }) => seriesModel(gw, recurrent(gw, { "kind": "GRU", "steps": 200, "features": 5, "units": 64, dtype }), options),
        "sample": (gw) => seriesSample(gw, 200, 5),
        "pytorch": { "model": "sequences.gru", "options": { "features": 5, "units": 64 }, ...SERIES }
    },
    "tcn": {
        "title": "A temporal convolutional network (6 levels of 32) forecasting from series of 200 steps",
        "batch": 32,
        "cpuBatch": 32,
        "create": (gw, { dtype = "float32", ...options }) => seriesModel(gw, tcn(gw, { "steps": 200, "features": 5, "filters": 32, "levels": 6, "kernel": 3, dtype }), options),
        "sample": (gw) => seriesSample(gw, 200, 5),
        "pytorch": { "model": "sequences.tcn", "options": { "features": 5, "filters": 32, "levels": 6, "kernel": 3 }, ...SERIES }
    },
    "gcn": {
        "title": "A graph convolutional network (16 hidden) classifying a graph of Cora's size",
        "batch": 1,
        "cpuBatch": 1,
        "create": (gw, { dtype = "float32", ...options }) => graphModel(gw, gcn(gw, { "graph": GRAPH, "hidden": 16, dtype }), options),
        "sample": graphSample,
        "pytorch": { "model": "graphs.gcn", "options": { "features": GRAPH.features, "hidden": 16, "classes": GRAPH.classes, "sources": GRAPH.sources, "targets": GRAPH.targets, "weights": GRAPH.weights }, ...GRAPH_SPEC }
    },
    "gat": {
        "title": "A graph attention network (8 heads of 8) classifying a graph of Cora's size",
        "batch": 1,
        "cpuBatch": 1,
        "create": (gw, { dtype = "float32", ...options }) => graphModel(gw, gat(gw, { "graph": GRAPH, "heads": 8, "hidden": 8, dtype }), options),
        "sample": graphSample,
        "pytorch": { "model": "graphs.gat", "options": { "features": GRAPH.features, "heads": 8, "hidden": 8, "classes": GRAPH.classes, "sources": GRAPH.sources, "targets": GRAPH.targets }, ...GRAPH_SPEC }
    },
    "adult-mlp": {
        "title": "An MLP of Adult's table (6 numbers, 8 embedded categories, two layers of 64): a small step's fixed cost",
        "batch": 256,
        "cpuBatch": 256,
        "create": (gw, { dtype = "float32", ...options }) => {
            const { inputs, output } = tableMlp(gw, { ...TABLE, dtype });
            return gw.model.create({ inputs, "outputs": [output], ...options, "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": smallAdamW(gw) });
        },
        "sample": tableSample,
        "pytorch": { "model": "tables.table_mlp", "options": TABLE, "inputs": "table", ...TABLE, "optimizer": SMALL_ADAMW }
    },
    "two-tower": {
        "title": "A two-tower recommender of MovieLens 100K's users and films: a small step's fixed cost",
        "batch": 512,
        "cpuBatch": 512,
        "create": (gw, options) => {
            const { inputs, output } = twoTower(gw, RATINGS);
            return gw.model.create({ inputs, "outputs": [output], ...options, "losses": [new gw.losses.MeanSquaredError()], "optimizer": smallAdamW(gw) });
        },
        "sample": ratingSample,
        "pytorch": { "model": "tables.two_tower", "options": RATINGS, "inputs": "ratings", ...RATINGS, "loss": "meanSquaredError", "optimizer": SMALL_ADAMW }
    },
    "translator": {
        "title": "A translator, torch.nn.Transformer of width 256 and 3 layers each side, of pairs of 32 tokens",
        "batch": 64,
        "cpuBatch": 4,
        "create": (gw, options) => {
            const { inputs, output } = translator(gw, TRANSLATOR);
            const loss = new gw.losses.SparseSoftmaxCrossEntropy({ "labelSmoothing": 0.1 });
            return gw.model.create({ inputs, "outputs": [output], ...options, "losses": [loss], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.0005, "epsilon": 1e-8, "weightDecay": 0.0001 }) });
        },
        "sample": pairSample,
        "pytorch": { "model": "translation.translator", "options": TRANSLATOR, "inputs": "pairs", "steps": 32, "vocabulary": TRANSLATOR.targetVocabulary, "labelSmoothing": 0.1, "optimizer": { "name": "adamw", "learningRate": 0.0005, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "dqn": {
        "title": "DQN's learning step on a cart-pole's transitions (64 units twice, Huber's loss of the error)",
        "batch": 64,
        "cpuBatch": 64,
        "create": (gw, { dtype = "float32", ...options }) => {
            const { inputs, output } = dqnError(gw, { ...DQN, dtype });
            return gw.model.create({ inputs, "outputs": [output], ...options, "losses": [new gw.losses.Huber()], "optimizer": smallAdamW(gw) });
        },
        "sample": transitionSample,
        "pytorch": { "model": "reinforcement.td_error", "options": DQN, "inputs": "transitions", "loss": "huber", "optimizer": DQN_ADAMW }
    },
    "q-act": {
        "title": "DQN's Q-network on one state, as an agent's loop asks it a step (its prediction); and a step of one",
        "batch": 1,
        "cpuBatch": 1,
        "create": (gw, options) => {
            const { input, output } = qNetwork(gw, DQN);
            return gw.model.create({ "inputs": [input], "outputs": [output], ...options, "losses": [new gw.losses.MeanSquaredError()], "optimizer": smallAdamW(gw) });
        },
        "sample": stateSample,
        "pytorch": { "model": "reinforcement.q_network", "options": DQN, "inputs": "states", "loss": "meanSquaredError", "optimizer": DQN_ADAMW }
    },
    "ddpm": {
        "title": "DDPM's U-Net at its paper's size for CIFAR-10 (35.7 million weights), telling the noise of images of 32 x 32",
        "batch": 64,
        "cpuBatch": 2,
        "create": (gw, { dtype = "float32", ...options }) => {
            const { inputs, output } = ddpmUnet(gw, { ...DDPM, dtype });
            return gw.model.create({ inputs, "outputs": [output], ...options, "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.0002, "epsilon": 1e-8, "weightDecay": 0.0001 }) });
        },
        "sample": noisedSample,
        "pytorch": { "model": "diffusion.ddpm_unet", "options": DDPM, "inputs": "images-and-steps", "shape": [32, 32, 3], "loss": "meanSquaredError", "optimizer": { "name": "adamw", "learningRate": 0.0002, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "gpt2": {
        "title": "GPT-2 small (transformers') learning texts of 256 tokens",
        "batch": 8,
        "cpuBatch": 1,
        "create": (gw, options) => languageModel(gw, gpt2(gw, { "steps": 256 }), options),
        "sample": (gw) => textSample(gw, 256, 50257),
        "pytorch": { "model": "text.gpt2", "options": { "attention": "sdpa" }, "inputs": "text", "steps": 256, "vocabulary": 50257, "optimizer": LANGUAGE_OPTIMIZER }
    },
    "smollm-135m": {
        "title": "SmolLM-135M (transformers' Llama) learning texts of 256 tokens",
        "batch": 8,
        "cpuBatch": 1,
        "create": (gw, options) => languageModel(gw, llama(gw, { "steps": 256 }), options),
        "sample": (gw) => textSample(gw, 256, 49152),
        "pytorch": { "model": "text.llama", "options": { "config": SMOLLM, "attention": "sdpa" }, "inputs": "text", "steps": 256, "vocabulary": 49152, "optimizer": LANGUAGE_OPTIMIZER }
    }
};
