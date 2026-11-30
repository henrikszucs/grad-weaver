// The kernels of the "js" backend; importing this module registers them all. reference.js comes
// first: it loads every op, which registering a kernel needs, and registers each reference
// kernel as the general kernel of its op, which the op then lists before its faster kernels.
// Those compute a row at a time (matmul.js, conv.js); the kernels of composite ops do their
// decompositions' arithmetic (composite.js has the rule). All give the reference's results bit
// for bit.

import "./reference.js";
import "./matmul.js";
import "./conv.js";
import "./softmax.js";
import "./normalize.js";
import "./max-grad.js";
import "./attention.js";
