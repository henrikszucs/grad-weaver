// The options of gw.precision.suggest() and its goal (see "Measuring" in
// docs/plans/done/2026-12-01-precision-optimization.md): what may get worse, and by how much, in
// absolute numbers. costOf() turns a goal into how much worse a measurement is than the baseline,
// and the budget that may not be exceeded.

import { requireDataset, requireObject } from "../model/checks.js";
import { weightDTypeOf } from "./plan.js";

const DEFAULT_DTYPES = ["float16", "bfloat16", "fp8_e4m3", "fp8_e5m2"];

const ACCURACY = ["maxLossRise", "maxMetricDrop", "maxMetricRise"];

// A number of the goal: finite and not negative (maxBytes: positive).
function amount(goal, key) {
    const value = goal[key];
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || (key === "maxBytes" && value === 0)) {
        throw new TypeError(`gw.precision.suggest(): the goal's "${key}" must be a ${key === "maxBytes" ? "positive" : "non-negative"} finite number.`);
    }
    return value;
}

/**
 * The checked goal, for a model with `metricCount` metrics: { key, budget, metric, maxBytes },
 * where `key` is the accuracy key (null with maxBytes alone) and `budget` its amount (Infinity
 * without one).
 */
export function checkGoal(goal, metricCount) {
    requireObject(goal, "gw.precision.suggest(): \"goal\"");
    const extra = Object.keys(goal).filter((key) => ![...ACCURACY, "metric", "maxBytes"].includes(key));
    if (extra.length > 0) {
        throw new TypeError(`gw.precision.suggest(): a goal has "maxLossRise", "maxMetricDrop", "maxMetricRise", "metric" and "maxBytes", not ${extra.map((key) => `"${key}"`).join(", ")}.`);
    }
    const keys = ACCURACY.filter((key) => goal[key] !== undefined);
    if (keys.length > 1) {
        throw new TypeError(`gw.precision.suggest(): a goal has one of "maxLossRise", "maxMetricDrop" and "maxMetricRise", not ${keys.map((key) => `"${key}"`).join(" and ")}.`);
    }
    if (keys.length === 0 && goal.maxBytes === undefined) {
        throw new TypeError("gw.precision.suggest(): the goal needs \"maxLossRise\", \"maxMetricDrop\" or \"maxMetricRise\" (how much worse the model may get), or \"maxBytes\".");
    }
    const [key = null] = keys;
    const metric = goal.metric ?? 0;
    if (key === "maxMetricDrop" || key === "maxMetricRise") {
        if (metricCount === 0) {
            throw new RangeError(`gw.precision.suggest(): the goal's "${key}" needs a metric, and the model has none.`);
        }
        if (!Number.isInteger(metric) || metric < 0 || metric >= metricCount) {
            throw new RangeError(`gw.precision.suggest(): the goal's "metric" must be the index of one of the model's ${metricCount} metric(s).`);
        }
    } else if (goal.metric !== undefined) {
        throw new TypeError("gw.precision.suggest(): the goal's \"metric\" goes with \"maxMetricDrop\" or \"maxMetricRise\".");
    }
    return { key, "budget": key === null ? Infinity : amount(goal, key), metric, "maxBytes": goal.maxBytes === undefined ? null : amount(goal, "maxBytes") };
}

/**
 * The options of suggest(), checked, but the goal (checkGoal(), which needs the model):
 * { data, goal, dtypes, resource }.
 */
export function checkSuggestOptions(options) {
    requireObject(options, "The options of gw.precision.suggest()");
    const extra = Object.keys(options).filter((key) => !["data", "goal", "dtypes", "resource"].includes(key));
    if (extra.length > 0) {
        throw new TypeError(`gw.precision.suggest() takes the options "data", "goal", "dtypes" and "resource", not ${extra.map((key) => `"${key}"`).join(", ")}.`);
    }
    const { data, goal, dtypes = DEFAULT_DTYPES, resource } = options;
    requireDataset(data, "gw.precision.suggest(): \"data\"");
    if (!Array.isArray(dtypes) || dtypes.length === 0) {
        throw new TypeError("gw.precision.suggest(): \"dtypes\" must be a non-empty array of dtypes: floats, \"int8\" and \"int4\".");
    }
    if (resource !== undefined && typeof resource !== "string") {
        throw new TypeError("gw.precision.suggest(): \"resource\" must be the id of a resource.");
    }
    const names = [...new Set(dtypes.map((dtype) => weightDTypeOf(dtype, "gw.precision.suggest(): \"dtypes\"")))];
    return { data, goal, "dtypes": names, resource };
}

/**
 * How much worse a measurement ({ loss, metrics }) is than the baseline's, for a checked goal:
 * the loss's rise, the metric's drop or rise; the loss's rise for maxBytes alone.
 */
export function costOf({ key, metric }, baseline) {
    if (key === "maxMetricDrop") {
        return (measured) => baseline.metrics[metric] - measured.metrics[metric];
    }
    if (key === "maxMetricRise") {
        return (measured) => measured.metrics[metric] - baseline.metrics[metric];
    }
    return (measured) => measured.loss - baseline.loss;
}
