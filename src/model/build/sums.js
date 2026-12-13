// The compile option `accumulate` in a model's graph: what its products' float sums are added up
// in (ops/definitions/linalg.js ACCUMULATE). A new model's graph gives it to every product made in
// it (Graph's `accumulate`), those of the training pass included; a saved model's products keep
// what they were saved with, unless the option is given again, and products a rebuilt graph adds
// follow its products. Decision 1 of the inference-speed plan.

// The ops that have the attribute: the matrix products and the forward convolutions.
const PRODUCTS = new Set(["matmul", "matmulTransposed", "dense", "conv2d", "conv2dBias"]);

// The graph data (serialize.js) with every product's `accumulate` set to `accumulate`.
export function withAccumulate(data, accumulate) {
    return { ...data, "nodes": data.nodes.map((node) => (PRODUCTS.has(node?.op) ? { ...node, "attrs": { ...node.attrs, accumulate } } : node)) };
}

// What a graph made from `data` gives the products it adds: "float32" where its products sum in
// float32, else null (the op's default).
export function accumulateOf(data) {
    return data.nodes.some((node) => PRODUCTS.has(node?.op) && node.attrs?.accumulate === "float32") ? "float32" : null;
}
