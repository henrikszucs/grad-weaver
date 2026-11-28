// The variable stores: they hold the current values of a graph's variables between steps, in
// host memory (VariableStore) or on a device with memory of its own (DeviceVariableStore).
// Either one's withOwn() makes a store with some variables of its own (local.js).

export { DeviceVariableStore } from "./device-store.js";
export { VariableStore } from "./store.js";
