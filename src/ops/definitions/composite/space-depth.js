// spaceToDepth and depthToSpace: images [batch, height, width, channels] whose blocks of
// blockSize x blockSize pixels become the channels of one pixel, and back, in TensorFlow's order
// (the channels of the block's pixels in turn, row by row: channels last). Composite: a reshape,
// a transpose and a reshape, which copy every element exactly, of any dtype; each is the other's
// inverse, and so its gradient.

import { isBatch } from "../../../core/graph/batch.js";
import { formatShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";

// Checks an image and a block size for `op`; returns [height, width, channels].
function requireImage(shape, blockSize, op) {
    if (shape.length !== 4 || shape.slice(1).some((size) => isBatch(size))) {
        throw new RangeError(`${op} needs images [batch, height, width, channels] of known sizes, not ${formatShape(shape)}.`);
    }
    if (!Number.isInteger(blockSize) || blockSize < 1) {
        throw new RangeError(`${op} needs a block size of at least 1, not ${blockSize}.`);
    }
    return shape.slice(1);
}

// The two ops swap axes 2 and 3 of [batch, a, b, c, d, rest]: the rows of blocks and the block's rows.
const SWAP = [0, 1, 3, 2, 4, 5];

/** Each block of blockSize x blockSize pixels as the channels of one pixel: [batch, h / b, w / b, b * b * c]. */
defineOp({
    "name": "spaceToDepth",
    "inputs": ["x"],
    "attrs": { "blockSize": { "type": "int" } },
    "args": ["blockSize"],
    "shape": ([x], { blockSize }) => {
        const [height, width, channels] = requireImage(x, blockSize, "spaceToDepth");
        if (height % blockSize !== 0 || width % blockSize !== 0) {
            throw new RangeError(`spaceToDepth needs a height and width that blocks of ${blockSize} divide, not ${formatShape(x)}.`);
        }
        return [x[0], height / blockSize, width / blockSize, blockSize * blockSize * channels];
    },
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { blockSize: b }) => {
        const [batch, height, width, channels] = x.shape;
        const blocks = ops.reshape(x, [batch, height / b, b, width / b, b, channels]);
        return ops.reshape(ops.transpose(blocks, SWAP), [batch, height / b, width / b, b * b * channels]);
    }
});

/** The channels of each pixel as a block of blockSize x blockSize pixels: [batch, h * b, w * b, c / (b * b)]. */
defineOp({
    "name": "depthToSpace",
    "inputs": ["x"],
    "attrs": { "blockSize": { "type": "int" } },
    "args": ["blockSize"],
    "shape": ([x], { blockSize }) => {
        const [height, width, channels] = requireImage(x, blockSize, "depthToSpace");
        if (channels % (blockSize * blockSize) !== 0) {
            throw new RangeError(`depthToSpace needs channels that blocks of ${blockSize} x ${blockSize} divide, not ${formatShape(x)}.`);
        }
        return [x[0], height * blockSize, width * blockSize, channels / (blockSize * blockSize)];
    },
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { blockSize: b }) => {
        const [batch, height, width, channels] = x.shape;
        const pixels = ops.reshape(x, [batch, height, width, b, b, channels / (b * b)]);
        return ops.reshape(ops.transpose(pixels, SWAP), [batch, height * b, width * b, channels / (b * b)]);
    }
});
