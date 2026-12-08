// Public gw.initializers: how a variable gets its starting values, on the CPU in doubles from a
// seeded stream per variable (initializer.js), so that starting weights do not depend on the
// device a model runs on. The initializers of fixed values and the base (initializer.js), of a
// distribution with given parameters (distributions.js), scaled to the kernel's size
// (scaling.js) and of matrices (matrices.js).

export { Constant, Initializer, Ones, Zeros } from "./initializer.js";
export { RandomNormal, RandomUniform, TruncatedNormal } from "./distributions.js";
export { GlorotNormal, GlorotUniform, HeNormal, HeUniform, LecunNormal, LecunUniform, VarianceScaling } from "./scaling.js";
export { Identity, Orthogonal } from "./matrices.js";
