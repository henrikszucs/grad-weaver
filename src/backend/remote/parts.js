// A message in parts (protocol 3): for a transport that limits the size of a message, a channel
// with a `partSize` cuts every longer message into parts, and the other side puts them together
// again. A part starts with a mark that no whole message starts with (the length of a message's
// header, which is far smaller), the message's number, the part's number and whether it is the
// last: 13 bytes, all little-endian. Parts of a message follow each other, in order; one that is
// not where it should be is a damaged message.

const MARK = 0xffffffff;
const HEADER = 13;

/** The smallest `partSize` a channel takes: room for a part's header and some bytes. */
export const SMALLEST_PART = 64;

/** True where bytes are a part of a message. */
export function isPart(bytes) {
    return bytes.length >= 4 && new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true) === MARK;
}

/** The parts of message number `number`, at most `size` bytes each with their header. */
export function cutMessage(bytes, size, number) {
    const room = size - HEADER;
    const count = Math.max(1, Math.ceil(bytes.length / room));
    return Array.from({ "length": count }, (_, index) => {
        const piece = bytes.subarray(index * room, (index + 1) * room);
        const part = new Uint8Array(HEADER + piece.length);
        const view = new DataView(part.buffer);
        view.setUint32(0, MARK, true);
        view.setUint32(4, number >>> 0, true);
        view.setUint32(8, index, true);
        view.setUint8(12, index === count - 1 ? 1 : 0);
        part.set(piece, HEADER);
        return part;
    });
}

/** Puts parts together: take(part) gives the whole message once its last part came, else null. */
export class PartJoiner {
    #number = null;
    #pieces = [];

    take(part) {
        if (part.length < HEADER) {
            throw new TypeError("A part of a message from the other instance is shorter than its header.");
        }
        const view = new DataView(part.buffer, part.byteOffset, HEADER);
        const number = view.getUint32(4, true);
        const index = view.getUint32(8, true);
        const last = view.getUint8(12);
        if (index !== this.#pieces.length || (index > 0 && number !== this.#number) || last > 1) {
            throw new TypeError(`A part of a message from the other instance is out of order: part ${index} of message ${number}, where part ${this.#pieces.length}${this.#number === null ? "" : ` of message ${this.#number}`} was due.`);
        }
        this.#number = number;
        this.#pieces.push(part.slice(HEADER));
        if (last === 0) {
            return null;
        }
        const whole = new Uint8Array(this.#pieces.reduce((sum, piece) => sum + piece.length, 0));
        this.#pieces.reduce((at, piece) => (whole.set(piece, at), at + piece.length), 0);
        this.#pieces = [];
        this.#number = null;
        return whole;
    }
}
