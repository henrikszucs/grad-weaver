// The native file format of a saved model, "model.gw": format.js describes its layout and how
// values are stored, writer.js writes a file as a stream of chunks, and reader.js reads one
// from a stream, checking it before anything is allocated for it. Model.export() (save.js),
// model.load() and Model.loadWeights() (load.js) use it.

export { damaged, MODEL_FILE, MODEL_FORMAT } from "./format.js";
export { openModelFile } from "./reader.js";
export { writeModelFile } from "./writer.js";
