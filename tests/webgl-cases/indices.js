// WebGL cases: int32 as indices on "webgl" (src/backend/webgl/indices.js), which holds int32
// values as float32 numbers, exact below 2^24: the instructions whose results are exact from them
// run on the GPU, with values beyond 2^24 and at int32's limits, as on the host; the others run
// on the host. On "webgl2", which holds int32 as it is, everything runs on the GPU.

import { BATCH } from "../../src/core/graph/batch.js";
import { caseList, check, compare, kernelsOf, newGraph } from "../webgpu-cases/checks.js";

export const { cases, add } = caseList();

const BIG = 2 ** 24;
// Values around 2^24, where float32 stops holding every int32, and int32's limits.
const EDGES = [BIG - 1, BIG, BIG + 1, BIG + 3, -BIG + 1, -BIG, -BIG - 1, 2 ** 31 - 1, -(2 ** 31), 0, -1, 1, 2, 3, 4, 5];

// Where each fetch's own node runs, by its op and the fetch's position: "device" or "host".
function placesOf(device, graph, step, backend) {
    const { nodes } = kernelsOf(device, graph, step, 2, {}, backend);
    return nodes.filter((node) => !node.kernel.startsWith("(")).map((node) => `${node.op}: ${node.kernel.startsWith(`${backend}.`) ? "device" : "host"}`);
}

add("int32 indices beyond 2^24 and at int32's limits name no row on the GPU, as on the host: gather, scatterAdd, indexSelect, indexAdd", async ({ device, backend }) => {
    const { graph, ops } = newGraph();
    const table = ops.input("table", [6, 3]);
    const indices = ops.input("indices", [BATCH, 8], "int32");
    const values = ops.input("values", [BATCH, 8, 3]);
    const x = ops.input("x", [BATCH, 6]);
    const flat = ops.input("flat", [16], "int32");
    const fetches = [
        ops.gather(table, indices), ops.scatterAdd(indices, values, 6),
        ops.indexSelect(x, flat, 1), ops.indexAdd(ops.indexSelect(x, flat, 1), flat, 1, 6)
    ];
    const rows = [...EDGES.slice(0, 8), ...EDGES.slice(8)];
    await compare(device, graph, { fetches }, {
        "table": [Array.from({ "length": 18 }, (_, i) => i - 4.5), [6, 3]],
        "indices": [rows, [2, 8], "int32"],
        "values": [Array.from({ "length": 48 }, (_, i) => (i % 7) - 3), [2, 8, 3]],
        "x": [Array.from({ "length": 12 }, (_, i) => i * 0.5), [2, 6]],
        "flat": [EDGES, [16], "int32"]
    }, { "tolerance": 0, backend });
    // indexSelect(x, flat, 1) is one node, used twice.
    const places = placesOf(device, graph, { fetches }, backend).filter((place) => /^(gather|scatterAdd|indexSelect|indexAdd):/.test(place));
    check(places.length === 4 && places.every((place) => place.endsWith("device")), `where they run: ${places.join(", ")}`);
});

add("comparisons of int32 with values known below 2^24 (constants, argMax's indices) and casts to bool run on the GPU, exactly; other int32 work on the host of \"webgl\"", async ({ device, backend }) => {
    const { graph, ops } = newGraph();
    const numbers = ops.input("numbers", [BATCH, 16], "int32");
    const others = ops.input("others", [BATCH, 16], "int32");
    const scores = ops.input("scores", [BATCH, 16, 5]);
    const classes = ops.constant(Int32Array.from({ "length": 16 }, (_, i) => i - 8), [16], "int32");
    const large = ops.constant(Int32Array.from({ "length": 16 }, (_, i) => BIG + i), [16], "int32");
    const best = ops.argMax(scores);
    const fetches = [
        // On the GPU: a side known below 2^24.
        ops.greater(classes, numbers), ops.greater(numbers, classes), ops.equal(numbers, classes),
        ops.notEqual(ops.reshape(numbers, [-1, 16, 1]), classes),
        ops.equal(best, numbers), ops.greater(numbers, best), ops.cast(numbers, "bool"), ops.cast(best, "float32"),
        // On the host of "webgl": no side known below 2^24, or an int32 result.
        ops.greater(numbers, others), ops.equal(large, numbers), ops.cast(numbers, "float32"), ops.add(numbers, 1), ops.argMax(numbers)
    ];
    await compare(device, graph, { fetches }, {
        "numbers": [[...EDGES, ...EDGES.map((each) => -each)].map((each) => Math.max(-(2 ** 31), Math.min(2 ** 31 - 1, each))), [2, 16], "int32"],
        "others": [[...EDGES.slice().reverse(), ...EDGES], [2, 16], "int32"],
        "scores": [Array.from({ "length": 160 }, (_, i) => ((i * 7) % 11) - (i % 3)), [2, 16, 5]]
    }, { "tolerance": 0, backend });
    if (backend !== "webgl") {
        return;
    }
    const places = placesOf(device, graph, { fetches }, backend);
    const hosted = places.filter((place) => place.endsWith("host")).map((place) => place.split(":")[0]).sort();
    // greater(numbers, others), equal(large, numbers) in a group with cast(numbers, "float32") and add; argMax of int32.
    check(hosted.length > 0 && hosted.every((op) => /^(fused\(|greater|equal|cast|add|argMax)/.test(op)), `on the host: ${hosted.join(", ")}`);
    check(places.includes("argMax: device"), `argMax of scores on the device: ${places.join(", ")}`);
    const onDevice = (step) => placesOf(device, graph, step, backend).every((place) => place.endsWith("device"));
    check(onDevice({ "fetches": fetches.slice(0, 8) }), `known below 2^24, on the device: ${placesOf(device, graph, { "fetches": fetches.slice(0, 8) }, backend).join(", ")}`);
    for (const fetch of fetches.slice(8)) {
        check(!onDevice({ "fetches": [fetch] }), `${fetch.op}: on the host`);
    }
});
