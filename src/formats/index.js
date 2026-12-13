// The containers that the formats of other tools are built from, as codecs that know nothing of
// models (docs/plans/done/2026-12-12-model-formats.md, "Codecs"): zip/, pickle/, protobuf/, hdf5/
// (read and written) and npy.js.
// Code outside src/formats/ reaches them through load.js alone, so that they can move into a
// bundle of their own, loaded on demand, by a change of the build rather than of the code.

export { crc32, openZip, writeZip, zipEntries } from "./zip/index.js";
export { MARK_LIMIT, PickleCall, PickleGlobal, PicklePersistent, PickleTuple, readPickle, writePickle } from "./pickle/index.js";
export * as protobuf from "./protobuf/index.js";
export { openHdf5 } from "./hdf5/index.js";
export { writeHdf5 } from "./hdf5/writer.js";
export { descrOf, isNpy, readNpy, writeNpy } from "./npy.js";
export { BUFFER_LIMIT, STRUCTURE_LIMIT } from "./limits.js";
