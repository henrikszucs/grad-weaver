// Python's pickles: readPickle() reads one as a stack machine with no calls (reader.js), into the
// values of values.js; writePickle() writes one of protocol 2, as torch.save does (writer.js).

export { MARK_LIMIT, readPickle } from "./reader.js";
export { writePickle } from "./writer.js";
export { PickleCall, PickleGlobal, PicklePersistent, PickleTuple } from "./values.js";
