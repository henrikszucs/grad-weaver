// Finds a Python for what runs in PyTorch or TensorFlow: the tests of tests/reference/ and the speed
// comparison (tests/bench/training/compare.mjs). Both are optional, since not every machine has them (or a
// Python at all): what finds none skips itself. The finding is npm run dependency's own
// (src/dependency/python/find.js), so that the tool and the tests mean the same by "there":
// GRADWEAVER_PYTHON where it is set, else the framework's environment in .venvs/, else the system's.

export { findPython, venvPython, VENVS } from "../../src/dependency/python/find.js";
