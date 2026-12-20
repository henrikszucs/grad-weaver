// The zoo's DQN (python/reinforcement.py), ported as a user porting it would: the Q-network's Dense
// layers ("q.layers.0", ".2", ".4", as the PyTorch module names them) on the state, and shared
// (share()) on the next state; and the temporal-difference error, a layer of the port's own:
// Q(state)[action] - (reward + gamma (1 - done) max Q(next state)), the next state's values held
// fixed (stopGradient). Inputs: the state [4], the next state [4], the transition (action, reward,
// done) [3]; the output the error [batch, 1].

const made = new WeakMap();

// The layer of the error for `gw`, made once.
function tdErrorOf(gw) {
    if (!made.has(gw)) {
        made.set(gw, class TdError extends gw.layers.Layer {
            static typeName = "tdError";

            constructor({ gamma, ...options }) {
                super(options);
                this.gamma = gamma;
            }

            call([values, nextValues, transition], ops) {
                const action = ops.reshape(ops.cast(ops.slice(transition, 1, 0, 1), "int32"), [-1]);
                const chosen = ops.reduceSum(ops.mul(values, ops.oneHot(action, values.shape.at(-1), values.dtype)), [1], true);
                const [reward, done] = [ops.slice(transition, 1, 1, 1), ops.slice(transition, 1, 2, 1)];
                const best = ops.reduceMax(ops.stopGradient(nextValues), [1], true);
                return ops.sub(chosen, ops.add(reward, ops.mul(ops.mul(ops.sub(done, 1), -this.gamma), best)));
            }
        });
    }
    return made.get(gw);
}

/**
 * The Q-network alone, of `hidden` units twice over `features` numbers and `actions`: what an
 * agent's loop asks a step (a predict() of one state). Gives { input, output }.
 */
export function qNetwork(gw, { features, actions, hidden }) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [features], "name": "state" });
    const hiddenLayers = [0, 2].reduce((x, at) => new L.Dense({ "units": hidden, "activation": "relu", "name": `q.layers.${at}` }).connect(x), input);
    return { input, "output": new L.Dense({ "units": actions, "name": "q.layers.4" }).connect(hiddenLayers) };
}

/**
 * DQN's error of a Q-network of `hidden` units twice over `features` numbers and `actions`, its
 * discount `gamma`; Inputs of `dtype`. Gives { inputs: [state, nextState, transition], output }.
 */
export function dqnError(gw, { features, actions, hidden, gamma, dtype = "float32" }) {
    const L = gw.layers;
    const inputs = [["state", features], ["next_state", features], ["transition", 3]].map(([name, size]) => new L.Input({ "shape": [size], dtype, name }));
    const layers = [new L.Dense({ "units": hidden, "activation": "relu", "name": "q.layers.0" }), new L.Dense({ "units": hidden, "activation": "relu", "name": "q.layers.2" }), new L.Dense({ "units": actions, "name": "q.layers.4" })];
    const values = layers.reduce((x, layer) => layer.connect(x), inputs[0]);
    const nextValues = layers.reduce((x, layer) => layer.share().connect(x), inputs[1]);
    const TdError = tdErrorOf(gw);
    return { inputs, "output": new TdError({ gamma, "name": "td" }).connect(values, nextValues, inputs[2]) };
}
