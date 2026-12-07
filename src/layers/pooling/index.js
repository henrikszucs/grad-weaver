// The pooling layers: over windows (windows.js), the largest value or the mean of each window of
// a sequence, an image or a volume; and over the whole input (global.js).

export { GlobalAveragePooling1D, GlobalAveragePooling2D, GlobalAveragePooling3D, GlobalMaxPooling1D, GlobalMaxPooling2D, GlobalMaxPooling3D } from "./global.js";
export { AveragePooling1D, AveragePooling2D, AveragePooling3D, MaxPooling1D, MaxPooling2D, MaxPooling3D } from "./windows.js";
