// Tests of the WebAssembly assembler of the "wasm" backend (src/backend/wasm/assembler/): the
// bytes of every instruction of its table, pinned against wabt's (the reference toolkit, run once
// to make them; it is not a dependency); the kernels of the experiments, assembled to exactly
// wabt's bytes; modules that run; and the errors.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { assemble, compileModule } from "../../../src/backend/wasm/assembler/index.js";
import { INSTRUCTIONS } from "../../../src/backend/wasm/assembler/opcodes.js";

const hex = (bytes) => Buffer.from(bytes).toString("hex");

// Modules and the bytes wabt 1.0.39 gives for them (parseWat with SIMD and threads, then
// toBinary without debug names), checked against the specification. Together they use every
// instruction of the table, and every kind of immediate.
const CASES = [
    {
        "name": "a memory of a minimum size, an export",
        "text": "(module (import \"env\" \"memory\" (memory 1)) (func (export \"a\")))",
        "bytes": "0061736d01000000010401600000020f0103656e76066d656d6f727902000103020100070501016100000a040102000b"
    },
    {
        "name": "a memory with a maximum, exports",
        "text": "(module (import \"env\" \"memory\" (memory 0 2)) (func $f (export \"a\") (export \"b\")) (func (export \"c\")))",
        "bytes": "0061736d0100000001040160000002100103656e76066d656d6f7279020100020303020000070d030161000001620000016300010a070202000b02000b"
    },
    {
        "name": "a shared memory",
        "text": "(module (import \"env\" \"memory\" (memory 1 65536 shared)) (func (export \"first\")))",
        "bytes": "0061736d0100000001040160000002120103656e76066d656d6f72790203018080040302010007090105666972737400000a040102000b"
    },
    {
        "name": "params, results, locals and types",
        "text": `(module
  (func $a (param $x i32) (param f32 f64) (result v128) (local $y i32) (local f32 f32) (local $z f64)
    (local v128 i32 i32) (local i64)
    (local.set 3 (local.get $x))
    (local.set $y (local.tee 8 (local.get 0)))
    (v128.const i64x2 0 0))
  (func $b (param i32 f32 f64) (result v128) (v128.const i32x4 1 2 3 4))
  (func $c (param i64))
  (func $d)
  (func $e (param i32 f32 f64) (result v128) (call $b (local.get 0) (local.get 1) (local.get 2))))`,
        "bytes": "0061736d01000000010f0360037f7d7c017b60017e0060000003060500000102000a52052a06017f027d017c017b027f017e20002103200022082103fd0c000000000000000000000000000000000b1400fd0c010000000200000003000000040000000b02000b02000b0a0020002001200210010b"
    },
    {
        "name": "control",
        "text": `(module
  (func $helper (param i32 f64) (result i32) (local.get 0))
  (func $exit (param $x i32) (br_if 0 (local.get $x)) (br 0))
  (func $control (export "control") (param $x i32) (result i32) (local $y i32)
    (nop)
    (block $done
      (loop $again
        (br_if $done (i32.eqz (local.get $x)))
        (local.set $x (i32.sub (local.get $x) (i32.const 1)))
        (block (br_if 0 (local.get $x)) (br 2))
        (br $again)))
    (drop (call $helper (local.get $x) (f64.const 1)))
    (drop (call 0 (i32.const 2) (f64.const 2)))
    (call $exit (local.get $x))
    (local.set $y (block $value (result i32) (br $value (i32.const 3))))
    (local.set $y (loop (result i32) (i32.const 4)))
    (local.set $y (if (result i32) (local.get $x) (then (i32.const 7)) (else (i32.const 8))))
    (if (local.get $y) (then (nop)))
    (if $named (local.get $y) (then (br $named)) (else (br 0)))
    (block $a (block $b (block $c (br_if $a (local.get $x)) (br_if $b (local.get $x)) (br $c))))
    (local.set $y (select (i32.const 1) (i32.const 2) (local.get $x)))
    (if (i32.eqz (local.get $y)) (then (unreachable)))
    (return (local.tee $y (local.get $y)))))`,
        "bytes": "0061736d0100000001100360027f7c017f60017f0060017f017f030403000102070b0107636f6e74726f6c00020aa70103040020000b080020000d000c000b960101017f01024003402000450d01200041016b2100024020000d000c020b0c000b0b200044000000000000f03f10001a410244000000000000004010001a20001001027f41030c000b2101037f41040b21012000047f41070541080b210120010440010b200104400c00050c000b02400240024020000d0220000d010c000b0b0b4101410220001b21012001450440000b200122010f0b"
    },
    {
        "name": "memory",
        "text": `(module (import "env" "memory" (memory 1))
  (func $memory (param $p i32) (result i32)
    (i32.store (local.get $p) (i32.load (local.get $p)))
    (i32.store offset=4 align=2 (local.get $p) (i32.load offset=8 align=1 (local.get $p)))
    (f32.store offset=4294967295 (local.get $p) (f32.load align=4 (local.get $p)))
    (f64.store align=8 (local.get $p) (f64.load offset=128 (local.get $p)))
    (f64.store offset=0x10 align=4 (local.get $p) (f64.load align=1 (local.get $p)))
    (memory.size)))`,
        "bytes": "0061736d0100000001060160017f017f020f0103656e76066d656d6f7279020001030201000a3d013b002000200028020036020020002000280008360104200020002a02003802ffffffff0f200020002b038001390300200020002b00003902103f000b"
    },
    {
        "name": "i32",
        "text": `(module
  (func $i32 (param $a i32) (param $b i32)
    (drop (i32.const 0)) (drop (i32.const -1)) (drop (i32.const 63)) (drop (i32.const 64))
    (drop (i32.const -64)) (drop (i32.const -65)) (drop (i32.const 8191)) (drop (i32.const 8192))
    (drop (i32.const -8193)) (drop (i32.const 2147483647)) (drop (i32.const -2147483648))
    (drop (i32.const 4294967295)) (drop (i32.const 0xff)) (drop (i32.const -0x80)) (drop (i32.const +5))
    (drop (i32.eqz (local.get $a)))
    (drop (i32.eq (local.get $a) (local.get $b))) (drop (i32.ne (local.get $a) (local.get $b)))
    (drop (i32.lt_s (local.get $a) (local.get $b))) (drop (i32.lt_u (local.get $a) (local.get $b)))
    (drop (i32.gt_s (local.get $a) (local.get $b))) (drop (i32.gt_u (local.get $a) (local.get $b)))
    (drop (i32.le_s (local.get $a) (local.get $b))) (drop (i32.le_u (local.get $a) (local.get $b)))
    (drop (i32.ge_s (local.get $a) (local.get $b))) (drop (i32.ge_u (local.get $a) (local.get $b)))
    (drop (i32.add (local.get $a) (local.get $b))) (drop (i32.sub (local.get $a) (local.get $b)))
    (drop (i32.mul (local.get $a) (local.get $b))) (drop (i32.div_s (local.get $a) (local.get $b)))
    (drop (i32.div_u (local.get $a) (local.get $b))) (drop (i32.rem_s (local.get $a) (local.get $b)))
    (drop (i32.rem_u (local.get $a) (local.get $b))) (drop (i32.and (local.get $a) (local.get $b)))
    (drop (i32.or (local.get $a) (local.get $b))) (drop (i32.xor (local.get $a) (local.get $b)))
    (drop (i32.shl (local.get $a) (local.get $b))) (drop (i32.shr_s (local.get $a) (local.get $b)))
    (drop (i32.shr_u (local.get $a) (local.get $b)))))`,
        "bytes": "0061736d0100000001060160027f7f00030201000ad10101ce010041001a417f1a413f1a41c0001a41401a41bf7f1a41ff3f1a4180c0001a41ffbf7f1a41ffffffff071a4180808080781a417f1a41ff011a41807f1a41051a2000451a20002001461a20002001471a20002001481a20002001491a200020014a1a200020014b1a200020014c1a200020014d1a200020014e1a200020014f1a200020016a1a200020016b1a200020016c1a200020016d1a200020016e1a200020016f1a20002001701a20002001711a20002001721a20002001731a20002001741a20002001751a20002001761a0b"
    },
    {
        "name": "f32",
        "text": `(module
  (func $f32 (param $a f32) (param $b f32) (param $i i32) (param $d f64)
    (drop (f32.const 0)) (drop (f32.const -0)) (drop (f32.const 1.5)) (drop (f32.const -2.25e-3))
    (drop (f32.const 0.1)) (drop (f32.const 3.4028234663852886e38)) (drop (f32.const 1e-45))
    (drop (f32.const 1E10)) (drop (f32.const 2.)) (drop (f32.const inf)) (drop (f32.const -inf))
    (drop (f32.const +inf)) (drop (f32.const nan)) (drop (f32.const -nan))
    (drop (f32.const 1.000000059604644775390625)) (drop (f32.const 1.0000000596046447753906250001))
    (drop (f32.const 1.0000000596046447753906249999)) (drop (f32.const 1.000000178813934326171875))
    (drop (f32.const -1.00000017881393432617187499))
    (drop (f32.const 7.00649232162408535461864791644958065640130970938257885878534141944895541342930300743319094181060791015625e-46))
    (drop (f32.const 7.006492321624085354618647916449580656401309709382578858785341419448955413429303007433190941810607910156251e-46))
    (drop (f32.eq (local.get $a) (local.get $b))) (drop (f32.ne (local.get $a) (local.get $b)))
    (drop (f32.lt (local.get $a) (local.get $b))) (drop (f32.gt (local.get $a) (local.get $b)))
    (drop (f32.le (local.get $a) (local.get $b))) (drop (f32.ge (local.get $a) (local.get $b)))
    (drop (f32.abs (local.get $a))) (drop (f32.neg (local.get $a))) (drop (f32.sqrt (local.get $a)))
    (drop (f32.add (local.get $a) (local.get $b))) (drop (f32.sub (local.get $a) (local.get $b)))
    (drop (f32.mul (local.get $a) (local.get $b))) (drop (f32.div (local.get $a) (local.get $b)))
    (drop (f32.min (local.get $a) (local.get $b))) (drop (f32.max (local.get $a) (local.get $b)))
    (drop (f32.demote_f64 (local.get $d)))
    (drop (f32.convert_i32_s (local.get $i))) (drop (f32.convert_i32_u (local.get $i)))))`,
        "bytes": "0061736d0100000001080160047d7d7f7c00030201000ae30101e0010043000000001a43000000801a430000c03f1a43bc7413bb1a43cdcccc3d1a43ffff7f7f1a43010000001a43f90215501a43000000401a430000807f1a43000080ff1a430000807f1a430000c07f1a430000c0ff1a430000803f1a430100803f1a430000803f1a430200803f1a43010080bf1a43000000001a43010000001a200020015b1a200020015c1a200020015d1a200020015e1a200020015f1a20002001601a20008b1a20008c1a2000911a20002001921a20002001931a20002001941a20002001951a20002001961a20002001971a2003b61a2002b21a2002b31a0b"
    },
    {
        "name": "f64",
        "text": `(module
  (func $f64 (param $a f64) (param $b f64) (param $i i32) (param $f f32)
    (drop (f64.const 0)) (drop (f64.const -0)) (drop (f64.const 1.5)) (drop (f64.const -2.25e-3))
    (drop (f64.const 0.1)) (drop (f64.const 1.7976931348623157e308)) (drop (f64.const 5e-324))
    (drop (f64.const 123456789012345678)) (drop (f64.const inf)) (drop (f64.const -inf))
    (drop (f64.const nan)) (drop (f64.const -nan))
    (drop (f64.eq (local.get $a) (local.get $b))) (drop (f64.ne (local.get $a) (local.get $b)))
    (drop (f64.lt (local.get $a) (local.get $b))) (drop (f64.gt (local.get $a) (local.get $b)))
    (drop (f64.le (local.get $a) (local.get $b))) (drop (f64.ge (local.get $a) (local.get $b)))
    (drop (f64.abs (local.get $a))) (drop (f64.neg (local.get $a))) (drop (f64.sqrt (local.get $a)))
    (drop (f64.add (local.get $a) (local.get $b))) (drop (f64.sub (local.get $a) (local.get $b)))
    (drop (f64.mul (local.get $a) (local.get $b))) (drop (f64.div (local.get $a) (local.get $b)))
    (drop (f64.min (local.get $a) (local.get $b))) (drop (f64.max (local.get $a) (local.get $b)))
    (drop (f64.promote_f32 (local.get $f)))
    (drop (f64.convert_i32_s (local.get $i))) (drop (f64.convert_i32_u (local.get $i)))))`,
        "bytes": "0061736d0100000001080160047c7c7f7d00030201000add0101da01004400000000000000001a4400000000000000801a44000000000000f83f1a443bdf4f8d976e62bf1a449a9999999999b93f1a44ffffffffffffef7f1a4401000000000000001a44350f63bab4697b431a44000000000000f07f1a44000000000000f0ff1a44000000000000f87f1a44000000000000f8ff1a20002001611a20002001621a20002001631a20002001641a20002001651a20002001661a2000991a20009a1a20009f1a20002001a01a20002001a11a20002001a21a20002001a31a20002001a41a20002001a51a2003bb1a2002b71a2002b81a0b"
    },
    {
        "name": "SIMD memory and lanes",
        "text": `(module (import "env" "memory" (memory 1 1 shared))
  (func $lanes (param $p i32) (param $v v128) (param $f f32) (param $d f64) (param $i i32)
    (v128.store (local.get $p) (v128.load (local.get $p)))
    (v128.store offset=16 align=4 (local.get $p) (v128.load offset=32 align=16 (local.get $p)))
    (drop (v128.load32_zero (local.get $p))) (drop (v128.load32_zero offset=4 align=1 (local.get $p)))
    (drop (v128.load64_zero (local.get $p))) (drop (v128.load64_zero offset=8 align=4 (local.get $p)))
    (v128.store32_lane 3 (local.get $p) (local.get $v))
    (v128.store32_lane offset=12 align=2 0 (local.get $p) (local.get $v))
    (v128.store64_lane 1 (local.get $p) (local.get $v))
    (v128.store64_lane offset=200 align=1 0 (local.get $p) (local.get $v))
    (drop (i32x4.splat (local.get $i))) (drop (f32x4.splat (local.get $f))) (drop (f64x2.splat (local.get $d)))
    (drop (i32x4.extract_lane 3 (local.get $v))) (drop (f32x4.extract_lane 2 (local.get $v)))
    (drop (f32x4.replace_lane 1 (local.get $v) (local.get $f))) (drop (f64x2.extract_lane 1 (local.get $v)))
    (drop (f64x2.replace_lane 0 (local.get $v) (local.get $d)))
    (drop (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 31 (local.get $v) (local.get $v)))))`,
        "bytes": "0061736d0100000001090160057f7b7d7c7f0002100103656e76066d656d6f727902030101030201000aa60101a3010020002000fd000400fd0b040020002000fd000420fd0b02102000fd5c02001a2000fd5c00041a2000fd5d03001a2000fd5d02081a20002001fd5a02000320002001fd5a010c0020002001fd5b03000120002001fd5b00c801002004fd111a2002fd131a2003fd141a2001fd1b031a2001fd1f021a20012002fd20011a2001fd21011a20012003fd22001a20012001fd0d0001020304050607101112131415161f1a0b"
    },
    {
        "name": "SIMD constants",
        "text": `(module
  (func $constants
    (drop (v128.const i8x16 0 1 -1 127 -128 255 0x10 -0x10 2 3 4 5 6 7 8 9))
    (drop (v128.const i16x8 0 -1 32767 -32768 65535 0x1234 7 8))
    (drop (v128.const i32x4 0 -1 2147483647 4294967295))
    (drop (v128.const i64x2 -9223372036854775808 18446744073709551615))
    (drop (v128.const i64x2 0x0123456789abcdef 1))
    (drop (v128.const f32x4 0 -0 1.5 nan))
    (drop (v128.const f32x4 inf -inf 3.4028234663852886e38 0.1))
    (drop (v128.const f64x2 -0 nan))
    (drop (v128.const f64x2 0.1 -inf))))`,
        "bytes": "0061736d01000000010401600000030201000ab00101ad0100fd0c0001ff7f80ff10f002030405060708091afd0c0000ffffff7f0080ffff3412070008001afd0c00000000ffffffffffffff7fffffffff1afd0c0000000000000080ffffffffffffffff1afd0cefcdab896745230101000000000000001afd0c00000000000000800000c03f0000c07f1afd0c0000807f000080ffffff7f7fcdcccc3d1afd0c0000000000000080000000000000f87f1afd0c9a9999999999b93f000000000000f0ff1a0b"
    },
    {
        "name": "SIMD arithmetic",
        "text": `(module
  (func $simd (param $a v128) (param $b v128) (param $c v128)
    (drop (v128.not (local.get $a))) (drop (v128.and (local.get $a) (local.get $b)))
    (drop (v128.or (local.get $a) (local.get $b))) (drop (v128.xor (local.get $a) (local.get $b)))
    (drop (v128.bitselect (local.get $a) (local.get $b) (local.get $c)))
    (drop (f32x4.eq (local.get $a) (local.get $b))) (drop (f32x4.lt (local.get $a) (local.get $b)))
    (drop (f32x4.gt (local.get $a) (local.get $b))) (drop (f32x4.le (local.get $a) (local.get $b)))
    (drop (f32x4.ge (local.get $a) (local.get $b)))
    (drop (f64x2.eq (local.get $a) (local.get $b))) (drop (f64x2.lt (local.get $a) (local.get $b)))
    (drop (f64x2.gt (local.get $a) (local.get $b))) (drop (f64x2.le (local.get $a) (local.get $b)))
    (drop (f64x2.ge (local.get $a) (local.get $b)))
    (drop (f32x4.abs (local.get $a))) (drop (f32x4.neg (local.get $a))) (drop (f32x4.sqrt (local.get $a)))
    (drop (f32x4.add (local.get $a) (local.get $b))) (drop (f32x4.sub (local.get $a) (local.get $b)))
    (drop (f32x4.mul (local.get $a) (local.get $b))) (drop (f32x4.div (local.get $a) (local.get $b)))
    (drop (f64x2.abs (local.get $a))) (drop (f64x2.neg (local.get $a))) (drop (f64x2.sqrt (local.get $a)))
    (drop (f64x2.add (local.get $a) (local.get $b))) (drop (f64x2.sub (local.get $a) (local.get $b)))
    (drop (f64x2.mul (local.get $a) (local.get $b))) (drop (f64x2.div (local.get $a) (local.get $b)))
    (drop (f32x4.demote_f64x2_zero (local.get $a))) (drop (f64x2.promote_low_f32x4 (local.get $a)))))`,
        "bytes": "0061736d0100000001070160037b7b7b00030201000adc0101d901002000fd4d1a20002001fd4e1a20002001fd501a20002001fd511a200020012002fd521a20002001fd411a20002001fd431a20002001fd441a20002001fd451a20002001fd461a20002001fd471a20002001fd491a20002001fd4a1a20002001fd4b1a20002001fd4c1a2000fde0011a2000fde1011a2000fde3011a20002001fde4011a20002001fde5011a20002001fde6011a20002001fde7011a2000fdec011a2000fded011a2000fdef011a20002001fdf0011a20002001fdf1011a20002001fdf2011a20002001fdf3011a2000fd5e1a2000fd5f1a0b"
    },
    {
        "name": "SIMD largest",
        "text": `(module
  (func $largest (param $a v128) (param $b v128)
    (drop (f32x4.max (local.get $a) (local.get $b))) (drop (f64x2.max (local.get $a) (local.get $b)))))`,
        "bytes": "0061736d0100000001060160027b7b00030201000a1401120020002001fde9011a20002001fdf5011a0b"
    },
    {
        "name": "SIMD comparisons, rounding, smallest and a lane replaced",
        "text": `(module
  (func $more (param $a v128) (param $b v128)
    (drop (i32x4.ne (local.get $a) (local.get $b))) (drop (f32x4.ne (local.get $a) (local.get $b)))
    (drop (f32x4.ceil (local.get $a))) (drop (f32x4.floor (local.get $a)))
    (drop (f32x4.trunc (local.get $a))) (drop (f32x4.nearest (local.get $a)))
    (drop (f32x4.min (local.get $a) (local.get $b)))
    (drop (i32x4.replace_lane 2 (local.get $a) (i32.const 7)))))`,
        "bytes": "0061736d0100000001060160027b7b00030201000a3601340020002001fd381a20002001fd421a2000fd671a2000fd681a2000fd691a2000fd6a1a20002001fde8011a20004107fd1c021a0b"
    },
    {
        "name": "bytes, and imported functions (numbered first, imports in the text's order)",
        "text": `(module
  (import "Math" "exp" (func $exp (param f64) (result f64)))
  (import "env" "memory" (memory 1))
  (import "Math" "pow" (func $pow (param f64 f64) (result f64)))
  (func $bytes (export "bytes") (param $p i32) (result f64)
    (i32.store8 offset=1 (local.get $p) (i32.load8_u (local.get $p)))
    (call $pow (call $exp (f64.const 1)) (f64.const 2))))`,
        "bytes": "0061736d0100000001110360017c017c60027c7c017c60017f017c022503044d61746803657870000003656e76066d656d6f7279020001044d61746803706f7700010302010207090105627974657300020a24012200200020002d00003a000144000000000000f03f100044000000000000004010010b"
    }
];

const KERNEL_BYTES = {
    "gemm R4 C8 simd": { "length": 1265, "sha256": "83d1a388951590687c4f154f01fa57a52c9caa51d830e679158cc65810fa0999" },
    "gemm R4 C4 scalar shared": { "length": 873, "sha256": "91f2e74f591c3dbe3433469c4a86e2edc70379d1fb137f7cc78cfa971196c300" },
    "conv taps and kgrad 4x4": { "length": 2477, "sha256": "fbd231fbd150969afd921b327246d783680f33993846695646ec219168d6fae2" },
    "conv taps 2x8 and kgrad 1x4, shared": { "length": 1864, "sha256": "5c27628ba37a66387656de5dc79c3079b6d7011b7ed524409800e2a075fa350d" }
};

// The kernels of the experiments (docs/plans/done/2026-11-30-webassembly-backend.md): a matrix
// product in blocks of R rows by C columns, scalar or SIMD, and the convolutions' taps and kernel
// gradient, as their generators wrote them. KERNEL_BYTES above pins the SHA-256 of wabt's bytes for
// each.

const range = (n) => Array.from({ "length": n }, (_, index) => index);

// The text of a module with gemm(a, ais, aks, b, c, K, N, rowStart, rowsEnd, columnsEnd), which
// computes the full blocks of rows [rowStart, rowsEnd) and columns [0, columnsEnd).
function gemmText({ R, C, simd, shared }) {
    if (simd && C % 4 !== 0) {
        throw new Error("SIMD blocks take columns in fours.");
    }
    const groups = simd ? C / 4 : 0;
    const locals = [
        "(local $i i32) (local $j i32) (local $k i32) (local $bp i32) (local $nb i32) (local $akb i32) (local $cp i32)",
        ...range(R).map((r) => `(local $ap${r} i32)`),
        simd ? "(local $bv v128) (local $av v128)" : "(local $av f64)",
        ...(simd
            ? range(groups).map((g) => `(local $bl${g} v128) (local $bh${g} v128)`)
            : range(C).map((col) => `(local $b${col} f64)`)),
        ...range(R).flatMap((r) => (simd
            ? range(groups).map((g) => `(local $s${r}_${g}l v128) (local $s${r}_${g}h v128)`)
            : range(C).map((col) => `(local $s${r}_${col} f64)`)))
    ];
    const zero = range(R).flatMap((r) => (simd
        ? range(groups).flatMap((g) => [`(local.set $s${r}_${g}l (v128.const i64x2 0 0))`, `(local.set $s${r}_${g}h (v128.const i64x2 0 0))`])
        : range(C).map((col) => `(local.set $s${r}_${col} (f64.const 0))`)));
    const loadB = simd
        ? range(groups).flatMap((g) => [
            `(local.set $bv (v128.load offset=${g * 16} align=4 (local.get $bp)))`,
            `(local.set $bl${g} (f64x2.promote_low_f32x4 (local.get $bv)))`,
            `(local.set $bh${g} (f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 (local.get $bv) (local.get $bv))))`
        ])
        : range(C).map((col) => `(local.set $b${col} (f64.promote_f32 (f32.load offset=${col * 4} (local.get $bp))))`);
    const multiplyAdd = range(R).flatMap((r) => [
        simd
            ? `(local.set $av (f64x2.splat (f64.promote_f32 (f32.load (local.get $ap${r})))))`
            : `(local.set $av (f64.promote_f32 (f32.load (local.get $ap${r}))))`,
        ...(simd
            ? range(groups).flatMap((g) => [
                `(local.set $s${r}_${g}l (f64x2.add (local.get $s${r}_${g}l) (f64x2.mul (local.get $av) (local.get $bl${g}))))`,
                `(local.set $s${r}_${g}h (f64x2.add (local.get $s${r}_${g}h) (f64x2.mul (local.get $av) (local.get $bh${g}))))`
            ])
            : range(C).map((col) => `(local.set $s${r}_${col} (f64.add (local.get $s${r}_${col}) (f64.mul (local.get $av) (local.get $b${col}))))`)),
        `(local.set $ap${r} (i32.add (local.get $ap${r}) (local.get $akb)))`
    ]);
    const store = range(R).flatMap((r) => [
        `(local.set $cp (i32.add (local.get $c) (i32.shl (i32.add (i32.mul (i32.add (local.get $i) (i32.const ${r})) (local.get $N)) (local.get $j)) (i32.const 2))))`,
        ...(simd
            ? range(groups).map((g) => `(v128.store offset=${g * 16} align=4 (local.get $cp) (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (f32x4.demote_f64x2_zero (local.get $s${r}_${g}l)) (f32x4.demote_f64x2_zero (local.get $s${r}_${g}h))))`)
            : range(C).map((col) => `(f32.store offset=${col * 4} (local.get $cp) (f32.demote_f64 (local.get $s${r}_${col})))`))
    ]);
    return `(module
  (import "env" "memory" (memory 1 65536${shared ? " shared" : ""}))
  (func (export "gemm") (param $a i32) (param $ais i32) (param $aks i32) (param $b i32) (param $c i32)
      (param $K i32) (param $N i32) (param $rowStart i32) (param $rowsEnd i32) (param $columnsEnd i32)
    ${locals.join("\n    ")}
    (local.set $nb (i32.shl (local.get $N) (i32.const 2)))
    (local.set $akb (i32.shl (local.get $aks) (i32.const 2)))
    (local.set $i (local.get $rowStart))
    (block $rowsDone (loop $rows
      (br_if $rowsDone (i32.ge_u (local.get $i) (local.get $rowsEnd)))
      (local.set $j (i32.const 0))
      (block $columnsDone (loop $columns
        (br_if $columnsDone (i32.ge_u (local.get $j) (local.get $columnsEnd)))
        ${zero.join("\n        ")}
        (local.set $bp (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
        ${range(R).map((r) => `(local.set $ap${r} (i32.add (local.get $a) (i32.shl (i32.mul (i32.add (local.get $i) (i32.const ${r})) (local.get $ais)) (i32.const 2))))`).join("\n        ")}
        (local.set $k (local.get $K))
        (block $kDone (loop $ks
          (br_if $kDone (i32.eqz (local.get $k)))
          ${loadB.join("\n          ")}
          ${multiplyAdd.join("\n          ")}
          (local.set $bp (i32.add (local.get $bp) (local.get $nb)))
          (local.set $k (i32.sub (local.get $k) (i32.const 1)))
          (br $ks)))
        ${store.join("\n        ")}
        (local.set $j (i32.add (local.get $j) (i32.const ${C})))
        (br $columns)))
      (local.set $i (i32.add (local.get $i) (i32.const ${R})))
      (br $rows)))))`;
}

// Shared pieces: zeroing, loading C columns of B as f64x2 pairs, multiply-adding row r, storing.
function pieces(R, C) {
    const groups = C / 4;
    const accumulators = range(R).flatMap((r) => range(groups).map((g) => `(local $s${r}_${g}l v128) (local $s${r}_${g}h v128)`));
    const vectors = ["(local $bv v128) (local $av v128)", ...range(groups).map((g) => `(local $bl${g} v128) (local $bh${g} v128)`)];
    const zero = range(R).flatMap((r) => range(groups).flatMap((g) => [`(local.set $s${r}_${g}l (v128.const i64x2 0 0))`, `(local.set $s${r}_${g}h (v128.const i64x2 0 0))`]));
    const loadB = (pointer) => range(groups).flatMap((g) => [
        `(local.set $bv (v128.load offset=${g * 16} align=4 (local.get ${pointer})))`,
        `(local.set $bl${g} (f64x2.promote_low_f32x4 (local.get $bv)))`,
        `(local.set $bh${g} (f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 (local.get $bv) (local.get $bv))))`
    ]);
    const multiplyAdd = (r, address) => [
        `(local.set $av (f64x2.splat (f64.promote_f32 (f32.load ${address}))))`,
        ...range(groups).flatMap((g) => [
            `(local.set $s${r}_${g}l (f64x2.add (local.get $s${r}_${g}l) (f64x2.mul (local.get $av) (local.get $bl${g}))))`,
            `(local.set $s${r}_${g}h (f64x2.add (local.get $s${r}_${g}h) (f64x2.mul (local.get $av) (local.get $bh${g}))))`
        ])
    ];
    const store = (r, address) => range(groups).map((g) => `(v128.store offset=${g * 16} align=4 ${address} (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (f32x4.demote_f64x2_zero (local.get $s${r}_${g}l)) (f32x4.demote_f64x2_zero (local.get $s${r}_${g}h))))`);
    return { accumulators, vectors, zero, loadB, multiplyAdd, store };
}

function tapsFunction(R, C) {
    const { accumulators, vectors, zero, loadB, multiplyAdd, store } = pieces(R, C);
    const all = range(R).slice(1).reduce((expression, r) => `(i32.and ${expression} (local.get $v${r}))`, "(local.get $v0)");
    return `(func (export "taps") (param $in i32) (param $inH i32) (param $inW i32) (param $Kc i32) (param $w i32) (param $out i32)
      (param $outH i32) (param $outW i32) (param $N i32) (param $tapsP i32) (param $taps i32) (param $rowStart i32) (param $rowEnd i32)
    (local $row i32) (local $b i32) (local $oh i32) (local $w0 i32) (local $j i32) (local $t i32) (local $dh i32) (local $dw i32)
    (local $ih i32) (local $base i32) (local $bp i32) (local $bpk i32) (local $k i32) (local $kcb i32) (local $nb i32)
    ${range(R).map((r) => `(local $iw${r} i32) (local $v${r} i32) (local $ap${r} i32)`).join(" ")}
    ${vectors.join(" ")}
    ${accumulators.join(" ")}
    (local.set $kcb (i32.shl (local.get $Kc) (i32.const 2)))
    (local.set $nb (i32.shl (local.get $N) (i32.const 2)))
    (local.set $row (local.get $rowStart))
    (block $rowsDone (loop $rows
      (br_if $rowsDone (i32.ge_u (local.get $row) (local.get $rowEnd)))
      (local.set $b (i32.div_u (local.get $row) (local.get $outH)))
      (local.set $oh (i32.rem_u (local.get $row) (local.get $outH)))
      (local.set $w0 (i32.const 0))
      (block $pixelsDone (loop $pixels
        (br_if $pixelsDone (i32.ge_u (local.get $w0) (local.get $outW)))
        (local.set $j (i32.const 0))
        (block $columnsDone (loop $columns
          (br_if $columnsDone (i32.ge_u (local.get $j) (local.get $N)))
          ${zero.join(" ")}
          (local.set $t (i32.const 0))
          (block $tapsDone (loop $tapLoop
            (br_if $tapsDone (i32.ge_u (local.get $t) (local.get $taps)))
            (block $skip
              (local.set $dh (i32.load (i32.add (local.get $tapsP) (i32.shl (local.get $t) (i32.const 3)))))
              (local.set $dw (i32.load offset=4 (i32.add (local.get $tapsP) (i32.shl (local.get $t) (i32.const 3)))))
              (local.set $ih (i32.add (local.get $oh) (local.get $dh)))
              (br_if $skip (i32.lt_s (local.get $ih) (i32.const 0)))
              (br_if $skip (i32.ge_s (local.get $ih) (local.get $inH)))
              (local.set $base (i32.add (local.get $in) (i32.mul (i32.mul (i32.add (i32.mul (local.get $b) (local.get $inH)) (local.get $ih)) (local.get $inW)) (local.get $kcb))))
              (local.set $bp (i32.add (local.get $w) (i32.shl (i32.add (i32.mul (i32.mul (local.get $t) (local.get $Kc)) (local.get $N)) (local.get $j)) (i32.const 2))))
              ${range(R).map((r) => `(local.set $iw${r} (i32.add (i32.add (local.get $w0) (i32.const ${r})) (local.get $dw)))
              (local.set $v${r} (i32.and (i32.and (i32.lt_u (i32.add (local.get $w0) (i32.const ${r})) (local.get $outW)) (i32.ge_s (local.get $iw${r}) (i32.const 0))) (i32.lt_s (local.get $iw${r}) (local.get $inW))))
              (local.set $ap${r} (i32.add (local.get $base) (i32.mul (local.get $iw${r}) (local.get $kcb))))`).join("\n              ")}
              (if ${all}
                (then
                  (local.set $bpk (local.get $bp))
                  (local.set $k (local.get $Kc))
                  (block $kDone (loop $kLoop
                    (br_if $kDone (i32.eqz (local.get $k)))
                    ${loadB("$bpk").join(" ")}
                    ${range(R).flatMap((r) => [...multiplyAdd(r, `(local.get $ap${r})`), `(local.set $ap${r} (i32.add (local.get $ap${r}) (i32.const 4)))`]).join(" ")}
                    (local.set $bpk (i32.add (local.get $bpk) (local.get $nb)))
                    (local.set $k (i32.sub (local.get $k) (i32.const 1)))
                    (br $kLoop))))
                (else
                  ${range(R).map((r) => `(if (local.get $v${r}) (then
                    (local.set $bpk (local.get $bp))
                    (local.set $k (local.get $Kc))
                    (block (loop
                      (br_if 1 (i32.eqz (local.get $k)))
                      ${loadB("$bpk").join(" ")}
                      ${[...multiplyAdd(r, `(local.get $ap${r})`), `(local.set $ap${r} (i32.add (local.get $ap${r}) (i32.const 4)))`].join(" ")}
                      (local.set $bpk (i32.add (local.get $bpk) (local.get $nb)))
                      (local.set $k (i32.sub (local.get $k) (i32.const 1)))
                      (br 0)))))`).join("\n                  ")})))
            (local.set $t (i32.add (local.get $t) (i32.const 1)))
            (br $tapLoop)))
          ${range(R).map((r) => `(if (i32.lt_u (i32.add (local.get $w0) (i32.const ${r})) (local.get $outW)) (then ${store(r, `(i32.add (local.get $out) (i32.shl (i32.add (i32.mul (i32.add (i32.mul (local.get $row) (local.get $outW)) (i32.add (local.get $w0) (i32.const ${r}))) (local.get $N)) (local.get $j)) (i32.const 2)))`).join(" ")}))`).join("\n          ")}
          (local.set $j (i32.add (local.get $j) (i32.const ${C})))
          (br $columns)))
        (local.set $w0 (i32.add (local.get $w0) (i32.const ${R})))
        (br $pixels)))
      (local.set $row (i32.add (local.get $row) (i32.const 1)))
      (br $rows))))`;
}

function kgradFunction(R, C) {
    const { accumulators, vectors, zero, loadB, multiplyAdd, store } = pieces(R, C);
    return `(func (export "kgrad") (param $x i32) (param $H i32) (param $W i32) (param $Cin i32) (param $g i32) (param $OH i32)
      (param $OW i32) (param $Cout i32) (param $B i32) (param $out i32) (param $tap i32) (param $dh i32) (param $dw i32)
      (param $ohLo i32) (param $ohHi i32) (param $owLo i32) (param $owHi i32) (param $c0 i32) (param $c1 i32)
    (local $c i32) (local $o i32) (local $b i32) (local $oh i32) (local $k i32) (local $ap i32) (local $bp i32)
    (local $cinb i32) (local $coutb i32) (local $count i32)
    ${vectors.join(" ")}
    ${accumulators.join(" ")}
    (local.set $cinb (i32.shl (local.get $Cin) (i32.const 2)))
    (local.set $coutb (i32.shl (local.get $Cout) (i32.const 2)))
    (local.set $count (i32.sub (local.get $owHi) (local.get $owLo)))
    (local.set $c (local.get $c0))
    (block $channelsDone (loop $channels
      (br_if $channelsDone (i32.ge_u (local.get $c) (local.get $c1)))
      (local.set $o (i32.const 0))
      (block $columnsDone (loop $columns
        (br_if $columnsDone (i32.ge_u (local.get $o) (local.get $Cout)))
        ${zero.join(" ")}
        (local.set $b (i32.const 0))
        (block $batchDone (loop $batch
          (br_if $batchDone (i32.ge_u (local.get $b) (local.get $B)))
          (local.set $oh (local.get $ohLo))
          (block $rowsDone (loop $rows
            (br_if $rowsDone (i32.ge_s (local.get $oh) (local.get $ohHi)))
            (local.set $ap (i32.add (local.get $x) (i32.shl (i32.add (i32.mul (i32.add (i32.mul (i32.add (i32.mul (local.get $b) (local.get $H)) (i32.add (local.get $oh) (local.get $dh))) (local.get $W)) (i32.add (local.get $owLo) (local.get $dw))) (local.get $Cin)) (local.get $c)) (i32.const 2))))
            (local.set $bp (i32.add (local.get $g) (i32.shl (i32.add (i32.mul (i32.add (i32.mul (i32.add (i32.mul (local.get $b) (local.get $OH)) (local.get $oh)) (local.get $OW)) (local.get $owLo)) (local.get $Cout)) (local.get $o)) (i32.const 2))))
            (local.set $k (local.get $count))
            (block $kDone (loop $kLoop
              (br_if $kDone (i32.le_s (local.get $k) (i32.const 0)))
              ${loadB("$bp").join(" ")}
              ${range(R).flatMap((r) => multiplyAdd(r, `offset=${r * 4} (local.get $ap)`)).join(" ")}
              (local.set $ap (i32.add (local.get $ap) (local.get $cinb)))
              (local.set $bp (i32.add (local.get $bp) (local.get $coutb)))
              (local.set $k (i32.sub (local.get $k) (i32.const 1)))
              (br $kLoop)))
            (local.set $oh (i32.add (local.get $oh) (i32.const 1)))
            (br $rows)))
          (local.set $b (i32.add (local.get $b) (i32.const 1)))
          (br $batch)))
        ${range(R).flatMap((r) => store(r, `(i32.add (local.get $out) (i32.shl (i32.add (i32.mul (i32.add (i32.mul (local.get $tap) (local.get $Cin)) (i32.add (local.get $c) (i32.const ${r}))) (local.get $Cout)) (local.get $o)) (i32.const 2)))`)).join("\n        ")}
        (local.set $o (i32.add (local.get $o) (i32.const ${C})))
        (br $columns)))
      (local.set $c (i32.add (local.get $c) (i32.const ${R})))
      (br $channels))))`;
}

function convText({ tapsBlock = [4, 4], kgradBlock = [4, 4], shared = false } = {}) {
    return `(module
  (import "env" "memory" (memory 1 65536${shared ? " shared" : ""}))
  ${tapsFunction(...tapsBlock)}
  ${kgradFunction(...kgradBlock)})`;
}

const KERNELS = {
    "gemm R4 C8 simd": gemmText({ "R": 4, "C": 8, "simd": true, "shared": false }),
    "gemm R4 C4 scalar shared": gemmText({ "R": 4, "C": 4, "simd": false, "shared": true }),
    "conv taps and kgrad 4x4": convText(),
    "conv taps 2x8 and kgrad 1x4, shared": convText({ "tapsBlock": [2, 8], "kgradBlock": [1, 4], "shared": true })
};

test("each instruction assembles to wabt's bytes", () => {
    for (const { name, text, bytes } of CASES) {
        const assembled = assemble(text);
        assert.equal(hex(assembled), bytes, name);
        assert.ok(WebAssembly.validate(assembled), name);
    }
});

test("the pinned modules use every instruction of the table", () => {
    const texts = CASES.map(({ text }) => text).join("\n");
    const missing = [...INSTRUCTIONS.keys()].filter((name) => !new RegExp(`\\(${name.replace(".", "\\.")}[\\s)]`).test(texts));
    assert.deepEqual(missing, []);
});

test("a memory import may come after the functions", () => {
    const first = "(module (import \"env\" \"memory\" (memory 1 65536 shared)) (func (export \"first\")))";
    const last = "(module (func (export \"first\")) (import \"env\" \"memory\" (memory 1 65536 shared)))";
    assert.equal(hex(assemble(last)), hex(assemble(first)));
});

test("the experiments' kernels assemble to wabt's bytes", () => {
    for (const [name, text] of Object.entries(KERNELS)) {
        const assembled = assemble(text);
        const digest = createHash("sha256").update(assembled).digest("hex");
        assert.deepEqual({ "length": assembled.length, "sha256": digest }, KERNEL_BYTES[name], name);
        assert.ok(WebAssembly.validate(assembled), name);
    }
});

// The exports of a module instantiated over a new memory of one page (up to `maximum` pages).
function instantiate(text, { maximum, shared = false } = {}) {
    const memory = new WebAssembly.Memory({ "initial": 1, maximum, shared });
    const instance = new WebAssembly.Instance(compileModule(text), { "env": { memory } });
    return { memory, ...instance.exports };
}

// A view of `length` numbers of `type` at `offset` in a memory, filled by value(index).
function filled(type, memory, offset, length, value) {
    const view = new type(memory.buffer, offset, length);
    view.forEach((_, index) => {
        view[index] = value(index);
    });
    return view;
}

test("a loop sums a float32 array from memory", () => {
    const { memory, sum } = instantiate(`(module (import "env" "memory" (memory 1))
  (func (export "sum") (param $p i32) (param $n i32) (result f32) (local $s f32)
    (block $done (loop $next
      (br_if $done (i32.eqz (local.get $n)))
      (local.set $s (f32.add (local.get $s) (f32.load (local.get $p))))
      (local.set $p (i32.add (local.get $p) (i32.const 4)))
      (local.set $n (i32.sub (local.get $n) (i32.const 1)))
      (br $next)))
    (local.get $s)))`);
    const values = filled(Float32Array, memory, 64, 100, (index) => Math.sin(index) * 1000);
    const expected = values.reduce((total, value) => Math.fround(total + value), 0);
    assert.equal(sum(64, 100), expected);
    assert.equal(sum(64, 0), 0);
});

test("SIMD multiplies and adds float64 pairs", () => {
    const { memory, multiplyAdd } = instantiate(`(module (import "env" "memory" (memory 1 1 shared))
  (func (export "multiplyAdd") (param $p i32)
    (v128.store (local.get $p)
      (f64x2.add (v128.load (local.get $p)) (f64x2.mul (v128.load offset=16 (local.get $p)) (v128.load offset=32 (local.get $p)))))))`, { "maximum": 1, "shared": true });
    const inputs = [0.1, -2, 3.5, 1e300, 7, 1e10];
    const values = filled(Float64Array, memory, 0, 6, (index) => inputs[index]);
    multiplyAdd(0);
    assert.deepEqual([...values.slice(0, 2)], [0.1 + 3.5 * 7, -2 + 1e300 * 1e10]);
});

test("calls, if and br_if count the steps of a Collatz sequence", () => {
    const { collatz } = instantiate(`(module
  (func $step (param $n i32) (result i32)
    (if (result i32) (i32.rem_u (local.get $n) (i32.const 2))
      (then (i32.add (i32.mul (local.get $n) (i32.const 3)) (i32.const 1)))
      (else (i32.div_u (local.get $n) (i32.const 2)))))
  (func (export "collatz") (param $n i32) (result i32) (local $count i32)
    (block $done (loop $next
      (br_if $done (i32.le_u (local.get $n) (i32.const 1)))
      (local.set $n (call $step (local.get $n)))
      (local.set $count (i32.add (local.get $count) (i32.const 1)))
      (br $next)))
    (local.get $count)))`);
    assert.equal(collatz(27), 111);
    assert.equal(collatz(1), 0);
});

test("the product kernels compute the reference's sums bit for bit", () => {
    const [M, N, K] = [8, 8, 5];
    for (const variant of [{ "R": 4, "C": 8, "simd": true, "shared": false }, { "R": 4, "C": 4, "simd": false, "shared": true }]) {
        const { memory, gemm } = instantiate(gemmText(variant), { "maximum": 65536, "shared": variant.shared });
        const a = filled(Float32Array, memory, 0, M * K, (index) => Math.sin(index + 1) * 3);
        const b = filled(Float32Array, memory, a.byteLength, K * N, (index) => Math.cos(index) / 3);
        const c = new Float32Array(memory.buffer, a.byteLength + b.byteLength, M * N);
        gemm(a.byteOffset, K, 1, b.byteOffset, c.byteOffset, K, N, 0, M, N);
        const expected = Array.from({ "length": M * N }, (_, index) => {
            let sum = 0;
            for (let k = 0; k < K; k += 1) {
                sum += a[Math.floor(index / N) * K + k] * b[k * N + index % N];
            }
            return Math.fround(sum);
        });
        assert.deepEqual([...c], expected, JSON.stringify(variant));
    }
});

test("compileModule compiles each text once", () => {
    const text = "(module (func (export \"answer\") (result i32) (i32.const 42)))";
    const module = compileModule(text);
    assert.ok(module instanceof WebAssembly.Module);
    assert.equal(compileModule(text), module);
    assert.notEqual(compileModule(`${text} `), module);
});

test("errors name what is wrong and the function", () => {
    const fails = (text, message) => assert.throws(() => assemble(text), message, text);
    // Instructions outside the table, and instructions not in folded form.
    fails("(module (func $gemm (drop (i32.popcnt (i32.const 1)))))", /^Error: Unknown instruction "i32\.popcnt" in function \$gemm \(line 1, column 27\)$/);
    fails("(module (func (export \"run\") (i64.const 1)))", /Unknown instruction "i64\.const" in function "run"/);
    fails("(module (func) (func (else)))", /Unknown instruction "else" in function 1/);
    fails("(module (func $f i32.const 1))", /Expected a folded instruction "\(\.\.\.\)", not "i32\.const" in function \$f/);
    // Names and labels.
    fails("(module (func $f (drop (local.get $y))))", /Unknown local "\$y" of "local\.get" in function \$f/);
    fails("(module (func $f (param i32) (drop (local.get 1))))", /Unknown local "1" of "local\.get" in function \$f/);
    fails("(module (func $f (call $g)))", /Unknown function "\$g" of "call" in function \$f/);
    fails("(module (func $f (block $a) (br $a)))", /Label "\$a" of "br" is not in scope in function \$f/);
    fails("(module (func $f (block (br_if 2 (i32.const 1)))))", /Label "2" of "br_if" is not in scope in function \$f/);
    fails("(module (func $f (if (i32.const 1) (br $f))))", /Missing "\(then \.\.\.\)" of "if" in function \$f/);
    // Immediates.
    fails("(module (func $f (drop (i32.const))))", /Missing i32 value of "i32\.const" in function \$f/);
    fails("(module (func $f (drop (local.get))))", /Missing local of "local\.get" in function \$f/);
    fails("(module (func $f (drop (i32.const 1.5))))", /Invalid i32 value "1\.5" of "i32\.const" in function \$f/);
    fails("(module (func $f (drop (i32.const 4294967296))))", /Invalid i32 value "4294967296"/);
    fails("(module (func $f (drop (f32.const 1e39))))", /Invalid f32 value "1e39" of "f32\.const" in function \$f/);
    fails("(module (func $f (drop (f32.const 0x1p3))))", /Invalid f32 value "0x1p3"/);
    fails("(module (func $f (drop (f64x2.extract_lane 2 (v128.const i64x2 0 0)))))", /Invalid lane index \(below 2\) "2" of "f64x2\.extract_lane" in function \$f/);
    fails("(module (func $f (drop (v128.const i32x4 1 2 3))))", /Missing i32x4 lane value of "v128\.const" in function \$f/);
    fails("(module (func $f (drop (v128.const i16x8 0 0 0 0 0 0 0 65536))))", /Invalid i16x8 lane value "65536"/);
    fails("(module (func $f (drop (f32.load align=3 (i32.const 0)))))", /Invalid alignment \(a power of two\) "align=3" of "f32\.load"/);
    fails("(module (func $f (drop (i32.add 1 (i32.const 2) (i32.const 3)))))", /Unexpected "1" after the immediates of "i32\.add" in function \$f/);
    // Headers and the module.
    fails("(module (func $f (result i32 i32) (unreachable)))", /A function may have at most one result in function \$f/);
    fails("(module (func $f (local i32) (param i32)))", /"\(param \.\.\.\)" after "\(local \.\.\.\)" in function \$f/);
    fails("(module (func $f (local i33)))", /Unknown value type "i33" in function \$f/);
    fails("(module (import \"env\" \"memory\" (memory 1 shared)))", /A shared memory needs a maximum size/);
    fails("(module (memory 1))", /Unexpected "memory" in a module/);
    // Parentheses, comments and strings.
    fails("(module (func $f (drop (i32.const 1))", /^Error: Unclosed "\(" of "func" in function \$f at line 1, column 9$/);
    fails("(module\n  (func $f\n    (drop (i32.add (i32.const 1)", /Unclosed "\(" of "i32\.add" in function \$f at line 3, column 11/);
    fails("(module (func $f))) ", /Unexpected "\)" at line 1, column 19/);
    fails("(module (; never closed", /Unclosed block comment at line 1, column 9/);
    fails("(module (func (export \"a)))", /Unclosed string at line 1, column 23/);
});

test("comments and named or numbered locals assemble alike", () => {
    const named = `(module ;; a comment
  (func $f (param $a i32) (param $b i32) (result i32) (local $c i32) (; a block
    comment ;)
    (local.set $c (i32.add (local.get $a) (local.get $b)))
    (local.get $c)))`;
    const numbered = "(module (func (param i32 i32) (result i32) (local i32) (local.set 2 (i32.add (local.get 0) (local.get 1))) (local.get 2)))";
    assert.equal(hex(assemble(named)), hex(assemble(numbered)));
});
