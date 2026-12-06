// What the steps on a device do after their turns (device-run.js): a step whose turn ends at its
// submit reads back its results, runs its last host work and gives variables on the host their
// new values afterwards, its *tail*. The tails run in the order of the turns, and a step that
// reads a variable waits for the tails of the steps before it that assign it: its turn has come,
// but that variable's value has not.

import { takeTurn } from "../turns.js";

// Device -> the tail of the last step that ended its turn early.
const tails = new WeakMap();
// Device -> variable name -> the end of the last tail that assigns the variable. By name: stores
// that share a variable (see VariableStore.withOwn()) are different objects.
const assigning = new WeakMap();

/**
 * Takes a step's place among the tails on `device`; `names` are the variables its tail assigns.
 * Returns { previous, done }: `previous` resolves once the tail before has ended, `done()` ends
 * this one.
 */
export function startTail(device, names) {
    const { previous, done } = takeTurn(tails, device);
    const ended = tails.get(device);
    const pending = assigning.get(device) ?? new Map();
    assigning.set(device, pending);
    names.forEach((name) => pending.set(name, ended));
    return {
        previous,
        done() {
            for (const name of names) {
                if (pending.get(name) === ended) {
                    pending.delete(name);
                }
            }
            done();
        }
    };
}

// Resolves once no tail on `device` has yet to assign any of the variables `names`. A step calls
// it within its turn, before it reads them: no later step can start a tail meanwhile.
export async function assignedBy(device, names) {
    const pending = assigning.get(device);
    const waits = pending === undefined ? [] : names.map((name) => pending.get(name)).filter((wait) => wait !== undefined);
    if (waits.length > 0) {
        await Promise.all(waits);
    }
}
