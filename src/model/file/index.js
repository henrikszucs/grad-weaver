// The native file format of a saved model, "model.gw": format.js describes its layout and how
// values are stored, writer.js writes a file as a stream of chunks, and reader.js reads one
// from a stream, checking it before anything is allocated for it. Model.export() (save.js),
// model.import() and Model.importWeights() (load.js, import-model.js) use it.

export { damaged, MAGIC, MODEL_FILE } from "./format.js";
export { openModelFile } from "./reader.js";
export { writeModelFile } from "./writer.js";
