// Stands for the batch dimension in a symbolic shape (public: gw.ops.BATCH).
// Shape rules may copy it, but cannot calculate with it.
export const BATCH = Symbol("gradweaver.batch");
