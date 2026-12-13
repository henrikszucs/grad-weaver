// The Keras layers an import makes, by class name -> { make(options), spec, weights(config) }, a
// file per family of layers.

import { CONV } from "./conv.js";
import { CORE } from "./core.js";
import { SEQUENCE } from "./sequence.js";
import { SHAPE } from "./shape.js";

export const LAYERS = { ...CORE, ...CONV, ...SEQUENCE, ...SHAPE };
