// A BatchNormalization on two paths (share()) against PyTorch's BatchNorm1d called twice in a
// step: the running statistics after the step, and gamma and beta after SGD. PyTorch's running
// variance averages Bessel's estimate (n / (n - 1) times the batch's variance), GradWeaver's the
// batch's variance as it normalizes with it (as Keras does), so the variances are compared through
// that factor. PyTorch is optional: where no Python has torch the test is skipped (under
// GRADWEAVER_STRICT it fails: strict.js).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { test } from "node:test";
import gw from "../../src/index.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";
import { EPSILON, LEFT, MOMENTUM, RATE, RIGHT, TARGETS, twoPathDataset, twoPaths, weightsOf } from "../helpers/shared-norm-models.js";
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch"], "pytorch");
requireOnStrict("a Python with PyTorch is here", problem);

// One module, called on the first path's batch and then on the second's, `steps` times.
const TWICE = `import json, sys
import torch
case = json.load(sys.stdin)
norm = torch.nn.BatchNorm1d(2, eps=case["epsilon"], momentum=1 - case["momentum"])
optimizer = torch.optim.SGD(norm.parameters(), lr=case["rate"])
batch = lambda values: torch.tensor(values, dtype=torch.float32).reshape(-1, 2)
for step in range(case["steps"]):
    optimizer.zero_grad()
    output = norm(batch(case[case["order"][0]])) + norm(batch(case[case["order"][1]]))
    torch.nn.functional.mse_loss(output, batch(case["targets"])).backward()
    optimizer.step()
flat = lambda tensor: tensor.detach().to(torch.float64).tolist()
print(json.dumps({"mean": flat(norm.running_mean), "variance": flat(norm.running_var), "gamma": flat(norm.weight), "beta": flat(norm.bias)}))
`;

test("a shared BatchNormalization's averages after training are PyTorch's running statistics of a module called twice", { "skip": problem ?? false }, async () => {
    for (const first of ["norm", "twin"]) {
        const steps = 3;
        const model = await gw.model.create(twoPaths({ first }));
        await model.fit(twoPathDataset(), { "epochs": steps });
        const ours = await weightsOf(model);
        await model.dispose();

        const order = first === "norm" ? ["left", "right"] : ["right", "left"];
        const run = spawnSync(PYTHON, ["-c", TWICE], { "encoding": "utf8", "timeout": 120000, "input": JSON.stringify({ "left": LEFT, "right": RIGHT, "targets": TARGETS, order, steps, "epsilon": EPSILON, "momentum": MOMENTUM, "rate": RATE }) });
        assert.equal(run.status, 0, `PyTorch failed:\n${run.stderr}`);
        const theirs = JSON.parse(run.stdout);

        assertClose(ours["norm/movingMean"], theirs.mean, 1e-5);
        assertClose(ours["norm/gamma"], theirs.gamma, 1e-5);
        assertClose(ours["norm/beta"], theirs.beta, 1e-5);
        // Both start at 1, of which momentum^(2 * steps) is left; the rest is the batches' part.
        const kept = MOMENTUM ** (2 * steps);
        const samples = LEFT.length / 2;
        assertClose(ours["norm/movingVariance"].map((value) => kept + (value - kept) * samples / (samples - 1)), theirs.variance, 1e-5);
    }
});
