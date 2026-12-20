// Gym's cart-pole (CartPoleEnv, its equations in float64: Euler's steps of 0.02 s, a push of 10 N
// either way, done past 2.4 m or 12 degrees), played by a random policy from a seed, as the
// transitions the zoo's DQN learns from: each { state, action, reward, nextState, done }, a new
// episode where one is done, its start drawn uniform in [-0.05, 0.05) as Gym's reset draws it.

const [GRAVITY, MASS_CART, MASS_POLE, LENGTH, FORCE, TAU] = [9.8, 1.0, 0.1, 0.5, 10.0, 0.02];
const [TOTAL_MASS, POLE_MASS_LENGTH] = [MASS_CART + MASS_POLE, MASS_POLE * LENGTH];
const [X_LIMIT, THETA_LIMIT] = [2.4, 12 * 2 * Math.PI / 360];

/** One step of Gym's cart-pole from `state` ([x, x', θ, θ']) with `action` (0 left, 1 right). */
export function cartPoleStep([x, xDot, theta, thetaDot], action) {
    const force = action === 1 ? FORCE : -FORCE;
    const [cos, sin] = [Math.cos(theta), Math.sin(theta)];
    const temp = (force + POLE_MASS_LENGTH * thetaDot ** 2 * sin) / TOTAL_MASS;
    const thetaAcc = (GRAVITY * sin - cos * temp) / (LENGTH * (4 / 3 - MASS_POLE * cos ** 2 / TOTAL_MASS));
    const xAcc = temp - POLE_MASS_LENGTH * thetaAcc * cos / TOTAL_MASS;
    const next = [x + TAU * xDot, xDot + TAU * xAcc, theta + TAU * thetaDot, thetaDot + TAU * thetaAcc];
    return { "state": next, "done": Math.abs(next[0]) > X_LIMIT || Math.abs(next[2]) > THETA_LIMIT };
}

/**
 * `count` transitions of a random policy (a linear congruential generator from `seed`) as
 * modelTest()'s arrays: x [states [count, 4], next states [count, 4], transitions [count, 3]
 * (action, reward, done)], y [count, 1] of zeros (the temporal-difference error's target).
 */
export function cartPoleTransitions(count, seed) {
    let draw = seed;
    const random = () => ((draw = (draw * 1103515245 + 12345) % 2147483648) / 2147483648);
    const reset = () => Array.from({ "length": 4 }, () => random() * 0.1 - 0.05);
    const states = new Float32Array(count * 4);
    const nexts = new Float32Array(count * 4);
    const transitions = new Float32Array(count * 3);
    let state = reset();
    for (let k = 0; k < count; k++) {
        const action = random() < 0.5 ? 0 : 1;
        const { "state": next, done } = cartPoleStep(state, action);
        states.set(state, 4 * k);
        nexts.set(next, 4 * k);
        transitions.set([action, 1, done ? 1 : 0], 3 * k);
        state = done ? reset() : next;
    }
    const array = (values, width) => ({ values, "shape": [count, width] });
    return { "x": [array(states, 4), array(nexts, 4), array(transitions, 3)], "y": array(new Float32Array(count), 1) };
}

/** The arrays of transitions `from` to `to` of `all` (cartPoleTransitions()'s). */
export function transitionsOf(all, from, to) {
    const part = ({ values, shape }) => ({ "values": values.slice(from * shape[1], to * shape[1]), "shape": [to - from, shape[1]] });
    return { "x": all.x.map(part), "y": part(all.y) };
}
