// Windows of Beijing's air (datasets/: beijing-pm25) for the zoo's models of sequences: each `steps`
// hours of five measurements (PM2.5, dew point, temperature, pressure, the wind's speed), each
// standardized by its mean and deviation over the five years, the hours PM2.5 was not measured
// taking the last that was; and as the value to forecast, the next hour's PM2.5, standardized.

import { load } from "../../../datasets/index.mjs";

/** The measurements of each hour, in their order in a window. */
export const MEASUREMENTS = ["pm2.5", "DEWP", "TEMP", "PRES", "Iws"];

// Each measurement over the hours, standardized: a Float64Array each.
function standardized(rows) {
    return MEASUREMENTS.map((column) => {
        const values = Float64Array.from(rows, (row) => row[column] ?? Number.NaN);
        let last = values.find((value) => !Number.isNaN(value));
        values.forEach((value, hour) => {
            last = Number.isNaN(value) ? last : value;
            values[hour] = last;
        });
        const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
        const deviation = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
        return values.map((value) => (value - mean) / deviation);
    });
}

// `count` windows of `steps` hours from hour `start` on, a day apart: { x: [count, steps,
// measurements], y: [count, 1] }.
function windowsOf(series, start, count, steps) {
    const x = new Float32Array(count * steps * MEASUREMENTS.length);
    const y = new Float32Array(count);
    for (let window = 0; window < count; window++) {
        const first = start + 24 * window;
        for (let step = 0; step < steps; step++) {
            series.forEach((values, measurement) => {
                x[(window * steps + step) * MEASUREMENTS.length + measurement] = values[first + step];
            });
        }
        y[window] = series[0][first + steps];
    }
    return { "x": { "values": x, "shape": [count, steps, MEASUREMENTS.length] }, "y": { "values": y, "shape": [count, 1] } };
}

/**
 * The batches of a model of sequences (modelTest()'s data): predict, `predict` windows of the last
 * year; step, `batch` windows from hour 1,000 on; run, `run` batches of windows after those.
 */
export async function seriesBatches({ steps, predict, batch, run }) {
    const series = standardized((await load("beijing-pm25", { "download": false })).rows);
    const hours = series[0].length;
    const step = windowsOf(series, 1000, batch, steps);
    return {
        "predict": { "x": windowsOf(series, hours - 365 * 24, predict, steps).x },
        step,
        "run": windowsOf(series, 1000 + 24 * batch, batch * run, steps)
    };
}
