// The zoo's graph networks (python/graphs.py), ported to GradWeaver's layers as a user porting them
// would: each layer's projection a Dense layer ("<layer>.lin", no bias), its propagation over the
// graph's edges a layer of the port's own (models/own-layers.js, its bias and attention vectors
// set by hand). The graph is one sample, [1, nodes, features]; its edges are constants.

import { graphAttentionOf, graphConvolutionOf } from "./own-layers.js";

/**
 * A graph convolutional network (Kipf & Welling, 2017) of `graph` ({ nodes, features, classes,
 * sources, targets, weights }): two graph convolutions ("conv1" of `hidden`, ReLU; "conv2" of the
 * classes), on an Input of `dtype`. Gives { input, output }: each node's class scores.
 */
export function gcn(gw, { graph, hidden, dtype = "float32" }) {
    const L = gw.layers;
    const GraphConvolution = graphConvolutionOf(gw);
    const input = new L.Input({ "shape": [graph.nodes, graph.features], dtype, "name": "words" });
    const layer = (name, units, x) => new GraphConvolution({ "edges": graph, name }).connect(new L.Dense({ units, "useBias": false, "name": `${name}.lin` }).connect(x));
    const hiddenLayer = new L.Activation({ "activation": "relu" }).connect(layer("conv1", hidden, input));
    return { input, "output": layer("conv2", graph.classes, hiddenLayer) };
}

/**
 * A graph attention network (Veličković et al., 2018) of `graph`: "conv1" of `heads` heads of
 * `hidden`, ELU; "conv2" of one head of the classes. Gives { input, output }.
 */
export function gat(gw, { graph, heads, hidden, dtype = "float32" }) {
    const L = gw.layers;
    const GraphAttention = graphAttentionOf(gw);
    const input = new L.Input({ "shape": [graph.nodes, graph.features], dtype, "name": "words" });
    const layer = (name, count, size, x) => new GraphAttention({ "edges": graph, "heads": count, name }).connect(new L.Dense({ "units": count * size, "useBias": false, "name": `${name}.lin` }).connect(x));
    const hiddenLayer = new L.Activation({ "activation": "elu" }).connect(layer("conv1", heads, hidden, input));
    return { input, "output": layer("conv2", 1, graph.classes, hiddenLayer) };
}
