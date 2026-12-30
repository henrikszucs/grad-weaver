// The kernels of the "js" backend; importing this module registers them all. reference.js comes
// first: it loads every op, which registering a kernel needs, and registers each reference
// kernel as the general kernel of its op, which the op then lists before its faster kernels.
// The faster ones sum blocks of results in local variables (matmul.js, conv.js), walk their
// input a row at a time (reduce.js) or keep a heap of a row's best (top.js); the kernels of
// composite ops do their decompositions' arithmetic (composite.js has the rule). All give the
// reference's results bit for bit.

import "./reference.js";
import "./reduce.js";
import "./matmul.js";
import "./dequantized.js";
import "./conv.js";
import "./softmax.js";
import "./normalize.js";
import "./max-grad.js";
import "./attention.js";
import "./resample.js";
import "./top.js";
