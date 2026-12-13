// CRC-32, the checksum a zip archive holds of each entry (ISO 3309, the polynomial 0xEDB88320
// reflected), by a table of 256 values.

const TABLE = Uint32Array.from({ "length": 256 }, (_, index) => {
    let value = index;
    for (let bit = 0; bit < 8; bit++) {
        value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
    }
    return value;
});

/** The CRC-32 of `bytes`, continuing from `crc` (the CRC-32 of the bytes before them), unsigned. */
export function crc32(bytes, crc = 0) {
    let value = ~crc;
    for (let index = 0; index < bytes.length; index++) {
        value = TABLE[(value ^ bytes[index]) & 0xff] ^ (value >>> 8);
    }
    return ~value >>> 0;
}
