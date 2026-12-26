// Registers the built-in ops, one file per family; composite/ holds the ops that are defined by
// their decomposition, rules.js the dtype rules and gradient helpers that the families share.
// Import this module for its side effect.

import "./state.js";
import "./elementwise.js";
import "./math.js";
import "./logical.js";
import "./shape.js";
import "./linalg.js";
import "./reduce.js";
import "./scan.js";
import "./conv.js";
import "./gather.js";
import "./pick.js";
import "./along.js";
import "./sort.js";
import "./resample.js";
import "./random.js";
import "./composite/index.js";
import "./quantize.js";
// Products of a quantized weight, composite, after the dense and dequantize they are made of.
import "./composite/dequantized.js";
