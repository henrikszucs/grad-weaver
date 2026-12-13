// Zip archives (PKWARE's APPNOTE): openZip() reads one by its directory (reader.js), zipEntries()
// front to back from a stream (stream.js), writeZip() writes one as torch.save does (writer.js).

export { openZip } from "./reader.js";
export { zipEntries } from "./stream.js";
export { writeZip } from "./writer.js";
export { crc32 } from "./crc32.js";
