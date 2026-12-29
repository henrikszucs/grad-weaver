// The run of a step on a device whose memory is host memory ("js", "wasm"), from its prepared plan
// (host-plan.js). Kernels run when they are called, so a run returns its results at once; on a
// device whose threads are waited for asynchronously (backend/cpu/threads/pool.js), a kernel that
// shares its work with them returns a Promise, and so does the run. They are the interpreter's
// results, value for value (see the note on NaN in compiler/program/index.js).

import { Tensor } from "../../tensor/index.js";
import { feedValue, requireVariables } from "../step.js";
import { takeExternal } from "./host-memory.js";

// The data of the values that come from outside the step (inputs and variables), by value, as
// functions that give it. Checked before anything is prepared, so that a missing or misshapen
// input is reported as such. A variable's data is taken when the step runs: on a device whose
// memory grows, preparing the plan can make the arrays it had stale. `batch`: see feedValue().
export function outsideValues(program, feeds, variables, batch) {
    const outside = new Map();
    program.values.forEach((value, index) => {
        if (value.kind === "input") {
            const { data } = feedValue({ "attrs": value }, feeds[value.name], null, batch);
            outside.set(index, () => data);
        } else if (value.kind === "variable") {
            requireVariables(variables, value.name);
            outside.set(index, () => variables.get(value.name).data);
        }
    });
    if (program.assigns.length > 0) {
        requireVariables(variables, program.assigns[0].variable);
    }
    return outside;
}

// Runs a prepared plan on `device` with the data from outside the step (see outsideValues()).
// Returns one new Tensor per fetch, and gives the assigned variables their new values. Where a
// step returns a Promise (a CPU device whose threads are waited for asynchronously), the steps
// after it wait for it, and the run returns a Promise of the results.
export function runHostPlan(plan, program, outside, variables, device) {
    // A store that copies what it is given (`copiesOnSet`: MemoryVariableStore) takes the new
    // values from the plan's own memory as they are (finishHostPlan()). Every variable the run
    // assigns has its memory before the run takes its arrays: one that got it only when it is
    // set could grow the device's memory, and the plan's arrays would be stale by then.
    const direct = variables?.copiesOnSet === true;
    takeExternal(plan, outside, device, direct ? () => program.assigns.forEach(({ variable }) => variables.get(variable)) : null);
    let pending;
    try {
        pending = runSteps(plan.steps, 0);
    } catch (error) {
        letGo(plan);
        throw error;
    }
    if (pending === null) {
        return finishHostPlan(plan, program, variables, direct);
    }
    return pending.then(() => finishHostPlan(plan, program, variables, direct), (error) => {
        letGo(plan);
        throw error;
    });
}

// Runs steps from `from` on, at once until one returns a Promise; then null, or a Promise of the
// rest, run after it.
function runSteps(steps, from) {
    for (let index = from; index < steps.length; index++) {
        const pending = steps[index]();
        if (pending !== undefined) {
            return pending.then(() => runSteps(steps, index + 1));
        }
    }
    return null;
}

// A run's results and its variables' new values, once its steps are done. `direct`: the store
// copies what it is given, so a value in the plan's own memory needs no copy here.
function finishHostPlan(plan, program, variables, direct) {
    let results;
    let updates;
    // The variables a unit wrote in place, whose stores did not see the write.
    let inPlace;
    try {
        // Results are copied out: the buffers they are in are used again by the next run.
        results = program.fetches.map((index) => {
            const { data, shape, dtype } = plan.data[index];
            return new Tensor(data.slice(), [...shape], { dtype });
        });
        // Every new value is taken before any variable changes: an assigned value may be
        // another variable's current data, and is copied. One in the plan's own memory (`owned`)
        // is no variable's, and no assignment changes it: a store that copies takes it as it is,
        // where the copy of every weight at every step took a tenth to a third of a step.
        // One assigned in place is in the variable's memory already (host-in-place.js).
        updates = program.assigns.filter(({ value }) => !plan.data[value].inPlace).map(({ variable, value }) => {
            const { data, owned } = plan.data[value];
            return [variable, direct && owned ? data : data.slice()];
        });
        inPlace = program.assigns.filter(({ value }) => plan.data[value].inPlace).map(({ variable }) => variable);
    } finally {
        letGo(plan);
    }
    for (const [variable, data] of updates) {
        variables.set(variable, data);
    }
    // Their values have new stamps (variables/stamps.js), as a set() gives them.
    inPlace.forEach((variable) => variables.written?.(variable));
    return results;
}

// The plan does not hold on to what was fed.
function letGo(plan) {
    for (const record of plan.data) {
        if (!record.owned) {
            record.data = record.constant;
        }
    }
}
