// The table of ONNX ops an import translates: ONNX op type -> the entry that writes it in our ops
// (context.js gives it its inputs and attributes), a file per family. The ops evaluated only at
// import (Constant, Shape, Size, Range, ReduceProd: shapes, mostly) have an entry that refuses
// what is not known then, naming the node.

import { EINSUM } from "./einsum.js";
import { ELEMENTWISE } from "./elementwise.js";
import { LINALG } from "./linalg.js";
import { NORMALIZE } from "./normalize.js";
import { PICKS } from "./picks.js";
import { RECURRENT } from "./recurrent.js";
import { RESIZE } from "./resize.js";
import { SHAPE } from "./shape.js";
import { SPATIAL } from "./spatial.js";

// An op GradWeaver has no counterpart for in the graph, which a file may use on known values.
const knownOnly = (what) => (ctx) => {
    throw ctx.fail(`needs ${what} known when the model is imported (GradWeaver has no op for it), and it depends on the model's inputs`);
};

export const ONNX_OPS = {
    // Without a prototype: an op type of a file ("toString") is no entry.
    "__proto__": null,
    ...ELEMENTWISE,
    ...SHAPE,
    ...PICKS,
    ...LINALG,
    ...NORMALIZE,
    ...SPATIAL,
    ...RESIZE,
    ...EINSUM,
    ...RECURRENT,
    "Constant": knownOnly("its value"),
    "Shape": knownOnly("its input's shape"),
    "Size": knownOnly("its input's size, without the batch,"),
    "Range": knownOnly("its start, limit and delta"),
    "ReduceProd": knownOnly("its input")
};
