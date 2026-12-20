// DQN (Mnih et al., 2015) learning from a cart-pole simulated with Gym's equations in float64
// (harness/cartpole.js), its Q-network of torch.nn (python/reinforcement.py: 64 units twice)
// ported (models/reinforcement.js), from PyTorch's initialization (seeded): the temporal-difference
// errors of 64 fixed transitions of a random policy, one training step of SGD on 64 more, and 30
// steps of AdamW, with Huber's loss of the errors, in float64, float32 and bfloat16
// (harness/model-test.js). The next state's values are held fixed as the online network gives
// them (no target network), so that the error is a function of the weights alone.

import gw from "../../src/index.js";
import { cartPoleTransitions, transitionsOf } from "./harness/cartpole.js";
import { modelTest } from "./harness/model-test.js";
import { dqnError } from "./models/reinforcement.js";

const BATCH = 64;
const RUN = 30;
const SIZES = { "features": 4, "actions": 2, "hidden": 64, "gamma": 0.99 };

await modelTest("DQN (torch.nn's Q-network) learns a cart-pole's transitions as PyTorch's", {
    "needs": [],
    "spec": {
        "model": "reinforcement.td_error",
        "options": SIZES,
        "seed": 3,
        "inputs": "series",
        "loss": "huber",
        "predict": {},
        "step": { "learningRate": 0.01 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "data": async () => {
        const all = cartPoleTransitions(BATCH * (RUN + 2), 7);
        return { "predict": { "x": transitionsOf(all, 0, BATCH).x }, "step": transitionsOf(all, BATCH, 2 * BATCH), "run": transitionsOf(all, 2 * BATCH, BATCH * (RUN + 2)) };
    },
    "make": (options, { dtype }) => {
        const { inputs, output } = dqnError(gw, { ...SIZES, dtype });
        return gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.Huber()], ...options });
    },
    "loss": () => new gw.losses.Huber()
});
