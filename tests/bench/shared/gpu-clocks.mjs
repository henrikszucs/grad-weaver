// The GPU's SM clock while a benchmark runs, as nvidia-smi reads it every 100 ms: by it a benchmark
// tells which of its timings ran at the clocks the GPU boosts to, and which in a slower power state
// (the RTX 3090 drops to P3, about 800 MHz, after a few seconds without work, and climbs back over
// three to five seconds of it). Where there is no nvidia-smi, every reading is null.

import { spawn } from "node:child_process";

// Starts reading: clockBetween(start, end) is the median MHz of the readings between two
// performance.now() times, or null; stop() ends nvidia-smi.
export function sampleClocks() {
    const samples = [];
    let child = null;
    try {
        child = spawn("nvidia-smi", ["--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "-lms", "100"], { "stdio": ["ignore", "pipe", "ignore"] });
        child.on("error", () => {});
        // A line can come in pieces: only whole lines are read.
        let partial = "";
        child.stdout.on("data", (chunk) => {
            const lines = (partial + String(chunk)).split("\n");
            partial = lines.pop();
            lines.filter((line) => line.trim() !== "").forEach((line) => samples.push([performance.now(), Number(line)]));
        });
    } catch {
        child = null;
    }
    return {
        "clockBetween": (start, end) => {
            const within = samples.filter(([at]) => at >= start && at <= end).map(([, mhz]) => mhz).sort((a, b) => a - b);
            return within.length === 0 ? null : within[Math.floor(within.length / 2)];
        },
        "stop": () => child?.kill()
    };
}
