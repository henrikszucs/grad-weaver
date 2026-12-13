// Files that Python 3.14.10's own pickle and zipfile modules wrote, for the readers of
// src/formats/ to read as those tools write them (base64). Made by this script:
//
//     shared = [1, 2]
//     value = collections.OrderedDict([("weight", (3, -7, 2**70, 0.5, "héllo", True, None)),
//                                      ("bias", [shared, shared, {"k": 1.25}])])
//     PICKLES[p] = pickle.dumps(value, protocol=p) for p in 0 to 5
//     BYTES_PICKLE = pickle.dumps([b"\x00\x01", {1, 2}, frozenset([3])], protocol=4)
//     ZIP: zipfile to a BytesIO: "archive/data.pkl" stored (b"stored bytes " * 3), "archive/data/0"
//          deflated (b"deflated " * 50)
//     DESCRIPTOR_ZIP: zipfile to a stream that cannot seek, deflated: "a.txt" (b"first " * 20) and
//          "b.txt" (b"second " * 20), each with a data descriptor
//     ZIP64: zipfile to a BytesIO, "big.bin" (b"z" * 100) opened with force_zip64=True

export const PICKLES = [
    "Y2NvbGxlY3Rpb25zCk9yZGVyZWREaWN0CnAwCih0UnAxClZ3ZWlnaHQKcDIKKEkzCkktNwpMMTE4MDU5MTYyMDcxNzQxMTMwMzQyNEwKRjAuNQpWaOlsbG8KcDMKSTAxCk50cDQKc1ZiaWFzCnA1CihscDYKKGxwNwpJMQphSTIKYWFnNwphKGRwOApWawpwOQpGMS4yNQpzYXMu",
    "Y2NvbGxlY3Rpb25zCk9yZGVyZWREaWN0CnEAKVJxAShYBgAAAHdlaWdodHECKEsDSvn///9MMTE4MDU5MTYyMDcxNzQxMTMwMzQyNEwKRz/gAAAAAAAAWAYAAABow6lsbG9xA0kwMQpOdHEEWAQAAABiaWFzcQVdcQYoXXEHKEsBSwJlaAd9cQhYAQAAAGtxCUc/9AAAAAAAAHNldS4=",
    "gAJjY29sbGVjdGlvbnMKT3JkZXJlZERpY3QKcQApUnEBKFgGAAAAd2VpZ2h0cQIoSwNK+f///4oJAAAAAAAAAABARz/gAAAAAAAAWAYAAABow6lsbG9xA4hOdHEEWAQAAABiaWFzcQVdcQYoXXEHKEsBSwJlaAd9cQhYAQAAAGtxCUc/9AAAAAAAAHNldS4=",
    "gANjY29sbGVjdGlvbnMKT3JkZXJlZERpY3QKcQApUnEBKFgGAAAAd2VpZ2h0cQIoSwNK+f///4oJAAAAAAAAAABARz/gAAAAAAAAWAYAAABow6lsbG9xA4hOdHEEWAQAAABiaWFzcQVdcQYoXXEHKEsBSwJlaAd9cQhYAQAAAGtxCUc/9AAAAAAAAHNldS4=",
    "gASVewAAAAAAAACMC2NvbGxlY3Rpb25zlIwLT3JkZXJlZERpY3SUk5QpUpQojAZ3ZWlnaHSUKEsDSvn///+KCQAAAAAAAAAAQEc/4AAAAAAAAIwGaMOpbGxvlIhOdJSMBGJpYXOUXZQoXZQoSwFLAmVoCX2UjAFrlEc/9AAAAAAAAHNldS4=",
    "gAWVewAAAAAAAACMC2NvbGxlY3Rpb25zlIwLT3JkZXJlZERpY3SUk5QpUpQojAZ3ZWlnaHSUKEsDSvn///+KCQAAAAAAAAAAQEc/4AAAAAAAAIwGaMOpbGxvlIhOdJSMBGJpYXOUXZQoXZQoSwFLAmVoCX2UjAFrlEc/9AAAAAAAAHNldS4="
];

export const BYTES_PICKLE = "gASVFwAAAAAAAABdlChDAgABlI+UKEsBSwKQKEsDkZRlLg==";

export const ZIP = "UEsDBBQAAAAAAAAAIQC3MAOZJwAAACcAAAAQAAAAYXJjaGl2ZS9kYXRhLnBrbHN0b3JlZCBieXRlcyBzdG9yZWQgYnl0ZXMgc3RvcmVkIGJ5dGVzIFBLAwQUAAAACAAAACEAcmKYxBEAAADCAQAADgAAAGFyY2hpdmUvZGF0YS8wS0lNy0ksSU1RSBllpAxJBgBQSwECFAAUAAAAAAAAACEAtzADmScAAAAnAAAAEAAAAAAAAAAAAAAAgAEAAAAAYXJjaGl2ZS9kYXRhLnBrbFBLAQIUABQAAAAIAAAAIQByYpjEEQAAAMIBAAAOAAAAAAAAAAAAAACAAVUAAABhcmNoaXZlL2RhdGEvMFBLBQYAAAAAAgACAHoAAACSAAAAAAA=";

export const DESCRIPTOR_ZIP = "UEsDBBQACAAIAECkjV0AAAAAAAAAAAAAAAAFAAAAYS50eHRLyywqLlFIozsJAFBLBwjW2j9VCwAAAHgAAABQSwMEFAAIAAgAQKSNXQAAAAAAAAAAAAAAAAUAAABiLnR4dCtOTc7PS1EoHgwUAFBLBwgbZPHQDAAAAIwAAABQSwECFAAUAAgACABApI1d1to/VQsAAAB4AAAABQAAAAAAAAAAAAAAgAEAAAAAYS50eHRQSwECFAAUAAgACABApI1dG2Tx0AwAAACMAAAABQAAAAAAAAAAAAAAgAE+AAAAYi50eHRQSwUGAAAAAAIAAgBmAAAAfQAAAAAA";

export const ZIP64 = "UEsDBC0AAAAAAAAAIQClsq+t//////////8HABQAYmlnLmJpbgEAEABkAAAAAAAAAGQAAAAAAAAAenp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6enp6elBLAQItAC0AAAAAAAAAIQClsq+tZAAAAGQAAAAHAAAAAAAAAAAAAACAAQAAAABiaWcuYmluUEsFBgAAAAABAAEANQAAAJ0AAAAAAA==";

/** The bytes of a fixture. */
export const bytesOf = (base64) => Uint8Array.from(atob(base64), (character) => character.charCodeAt(0));
