// Cora for the zoo's graph networks (datasets/: cora), as Kipf and Welling take it: the graph one
// sample, [1, papers, words], each paper's words divided by their number; its citations as edges
// both ways, without repeats, and a self-loop at each paper, ordered by their target, then their
// source; each edge's weight for a graph convolution, 1 / sqrt(degree of source · degree of
// target), the degrees counting the self-loops; and as classes the subjects of the first 20 papers
// of each subject, the others IGNORED (a class that counts no loss).

import { load } from "../../../datasets/index.mjs";

/** The class of the papers whose subject the training does not see. */
export const IGNORED = 7;

/**
 * The batches of a graph network (modelTest()'s data: the one sample, in each part) and its graph:
 * { batches, graph: { nodes, features, classes, sources, targets, weights } }.
 */
export async function coraGraph() {
    const cora = await load("cora", { "download": false });
    const { count } = cora;
    const width = cora.words.length / count;
    const x = new Float32Array(count * width);
    for (let paper = 0; paper < count; paper++) {
        const row = cora.words.subarray(paper * width, (paper + 1) * width);
        const total = row.reduce((sum, word) => sum + word, 0);
        row.forEach((word, column) => {
            x[paper * width + column] = word / total;
        });
    }
    const pairs = new Set();
    for (let k = 0; k < cora.cites.length; k += 2) {
        const [a, b] = [cora.cites[k], cora.cites[k + 1]];
        if (a !== b) {
            pairs.add(`${a},${b}`).add(`${b},${a}`);
        }
    }
    const edges = [...pairs].map((pair) => pair.split(",").map(Number)).concat(Array.from({ "length": count }, (_, paper) => [paper, paper]));
    edges.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    const degree = new Float64Array(count);
    edges.forEach(([, target]) => {
        degree[target] += 1;
    });
    const graph = {
        "nodes": count,
        "features": width,
        "classes": cora.classes.length,
        "sources": edges.map(([source]) => source),
        "targets": edges.map(([, target]) => target),
        "weights": edges.map(([source, target]) => 1 / Math.sqrt(degree[source] * degree[target]))
    };
    const seen = new Array(cora.classes.length).fill(0);
    const y = Int32Array.from(cora.labels, (label) => (seen[label]++ < 20 ? label : IGNORED));
    const sample = { "x": { "values": x, "shape": [1, count, width] }, "y": { "values": y, "shape": [1, count] } };
    return { "batches": { "predict": { "x": sample.x }, "step": sample, "run": sample }, graph };
}
