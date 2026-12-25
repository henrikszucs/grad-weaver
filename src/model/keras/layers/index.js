// The Keras layers an import makes, by class name -> { make(options), spec, weights(config) }, a
// file per family of layers.

import { CONV } from "./conv.js";
import { CORE } from "./core.js";
import { SEQUENCE } from "./sequence.js";
import { SHAPE } from "./shape.js";

// Without a prototype: a class name of a file ("toString", "constructor") is no entry.
export const LAYERS = { "__proto__": null, ...CORE, ...CONV, ...SEQUENCE, ...SHAPE };
