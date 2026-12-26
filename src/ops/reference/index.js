// JavaScript reference kernels: the "js" backend's implementation of every primitive op, and
// the reference that other backends are tested against. Written for clarity, not speed. One
// file per family of ops, named as the file of their definitions in ops/definitions/ (a composite
// op has none: its decomposition is the reference); registry.js says what a kernel is.
// Importing this module registers every op and its reference kernel.

import "../definitions/index.js";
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
import "./quantize.js";

export { defineReferenceKernel, getReferenceKernel, hasReferenceKernel } from "./registry.js";
