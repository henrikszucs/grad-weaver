// The turns of a device: work that waits for the device between two of its calls (a step's
// phases, a tensor's read back, see core/tensor/) must not let other work in between change what
// it reads, nor take its reads. Each runs in a turn of the device, in the order they asked.
// Steps on a device with memory of its own take turns (executable/device-run.js), and so do
// steps on a CPU device whose threads are waited for asynchronously (executable/index.js); on
// any other CPU device, a step runs from start to end without waiting.

// Device -> the turn of the last work that asked for one on it.
const turns = new WeakMap();

// Device -> the last turn taken in a chain of turns on it (`turns`, or another chain): resolves
// `previous` once the one before has ended; `done()` ends this one.
export function takeTurn(chain, device) {
    const previous = chain.get(device) ?? Promise.resolve();
    let done;
    chain.set(device, new Promise((resolve) => {
        done = resolve;
    }));
    return { previous, done };
}

// Runs `work(release)` once the work started earlier on the device has ended its turn, and
// returns what it returns. Its turn ends when it ends, or earlier, when it calls release(). That
// also keeps two runs of one executable from using its buffers at the same time. Work that fails
// within its turn leaves nothing behind for the next: a device that records work before it sends
// it gives up what was recorded (abandon()). Not after release(): what is recorded then is the
// next turn's.
export async function inTurn(device, work) {
    const { previous, done } = takeTurn(turns, device);
    let released = false;
    try {
        await previous;
        return await work(() => {
            released = true;
            done();
        });
    } catch (error) {
        if (!released) {
            device.abandon?.(error);
        }
        throw error;
    } finally {
        done();
    }
}
