// What the connection to another instance is like, from the requests made on it (connection.js):
// each answer says how long the request waited there and how long it was handled (protocol 3), and
// the rest of its round trip is transfer, its latency both ways and its bytes both ways over the
// bandwidth. Small requests (the handshake, reading a value) tell the latency; large ones (a step
// with its samples, the weights) the bandwidth. A thread that was busy when an answer arrived makes
// a transfer look longer than it was, so the latency is the shortest of the last small requests,
// and the bandwidth the median of the last large ones. The first request, the handshake, can
// also have waited for the other instance to start, which it cannot tell: the connection pings
// after it, and now and then (connection.js), so that small requests keep coming. A large request
// back sooner than a round trip of the latency shows the latency too long (pings that a busy
// thread held, or a link that became faster), and the connection pings again.

// Requests of fewer bytes (both ways) tell the latency; of more, the bandwidth.
const SMALL = 16 * 1024;
const LARGE = 64 * 1024;
// The large requests the bandwidth is the median of, and the small ones the latency is the
// shortest of.
const KEPT = 16;
const SMALL_KEPT = 8;

export class LinkEstimate {
    #small = [];
    #rates = [];

    get #latency() {
        return this.#small.length === 0 ? Infinity : Math.min(...this.#small);
    }

    /**
     * A request of `bytes` both ways whose transfer took `seconds`. True where it shows the latency
     * too long, so that a small request may measure it again.
     */
    observe(bytes, seconds) {
        if (!Number.isFinite(seconds) || seconds < 0) {
            return false;
        }
        if (bytes <= SMALL) {
            this.#small.push(seconds / 2);
            this.#small.splice(0, this.#small.length - SMALL_KEPT);
        } else if (bytes >= LARGE && this.#latency < Infinity) {
            // Faster than no time at all gives no bandwidth: the latency is too long.
            const sending = seconds - 2 * this.#latency;
            if (sending <= 0) {
                return true;
            }
            this.#rates.push(bytes / sending);
            this.#rates.splice(0, this.#rates.length - KEPT);
        }
        return false;
    }

    /** { bytesPerSecond, latency } (latency one way, in seconds), or null before both are known. */
    get link() {
        if (this.#latency === Infinity || this.#rates.length === 0) {
            return null;
        }
        const sorted = [...this.#rates].sort((a, b) => a - b);
        return { "bytesPerSecond": sorted[Math.floor(sorted.length / 2)], "latency": this.#latency };
    }
}
