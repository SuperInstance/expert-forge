//! 0.3.0 integration suite: taskvec arithmetic (lambda anchors, requant
//! stats, refusals), batch MODIFY ops-files (single journal + undo + overlap
//! refusal) and COMPOSE digest-anchor enforcement. Fixtures go through
//! gguf-mmap's writer with q4_0/q8_0/f16/f32 tensors, multi-layer MoE naming
//! plus a dense embedding tensor.

use std::path::{Path, PathBuf};
use std::process::Command;

use expert_forge::gguf_mmap::{write_gguf, DType, GgufFile, GgufSpec, Sha256, SpecTensor, Value};
use expert_forge::quant::{self, QKind};

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("expert-forge-tv-{}-{tag}", std::process::id()));
    std::fs::remove_dir_all(&p).ok();
    std::fs::create_dir_all(&p).unwrap();
    p
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() & 0xFF) as u8).collect()
    }
}

/// q4_0 bytes with plausible nonzero f16 scales (32 weights -> 18 bytes).
fn q4_0_bytes(seed: u64, blocks: usize) -> Vec<u8> {
    let mut r = Lcg(seed);
    let mut out = Vec::with_capacity(blocks * 18);
    for _ in 0..blocks {
        // small normal f16 scale (mantissa 0), then 16 nibble bytes
        let hi = 0x30u8 + (r.next() as u8 % 5);
        out.extend_from_slice(&[0x00, hi]);
        out.extend(r.bytes(16));
    }
    out
}

fn q8_0_bytes(seed: u64, blocks: usize) -> Vec<u8> {
    let mut r = Lcg(seed);
    let mut out = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        out.extend_from_slice(&[0x00, 0x30 + (r.next() as u8 % 4)]);
        out.extend(r.bytes(32));
    }
    out
}

fn f16_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut r = Lcg(seed);
    (0..n)
        .flat_map(|_| {
            let h = 0x2C00u16 | ((r.next() as u16) & 0x0C00) | ((r.next() as u16) & 0x03FF);
            h.to_le_bytes()
        })
        .collect()
}

fn f32_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut r = Lcg(seed);
    (0..n)
        .flat_map(|_| {
            let bits = 0x3C00_0000u32 | ((r.next() as u32) & 0x03FF_FFFF);
            bits.to_le_bytes()
        })
        .collect()
}

fn meta() -> Vec<(String, Value)> {
    vec![
        ("general.architecture".into(), Value::Str("tvtest".into())),
        ("general.name".into(), Value::Str("taskvec-fixture".into())),
    ]
}

/// Two 2-layer MoE-shaped files + dense embd: {q4_0 x2 layers, q8_0 x1, f16,
/// f32}; base A=seed 1 family, target = seed 2 family. `same_embd` keeps
/// token_embd byte-identical (the "identical tensors" leg of the census).
fn pair(dir: &Path, a_name: &str, b_name: &str) -> (PathBuf, PathBuf) {
    let mk = |name: &str, seed: u64| {
        let tensors = vec![
            SpecTensor { name: "token_embd.weight".into(), dims: vec![64, 64], dtype: DType::F32, data: f32_bytes(7, 64 * 64) },
            SpecTensor { name: "blk.0.ffn_gate_exps.weight".into(), dims: vec![64, 32], dtype: DType::new(2), data: q4_0_bytes(seed, 64) },
            SpecTensor { name: "blk.1.ffn_gate_exps.weight".into(), dims: vec![64, 32], dtype: DType::new(2), data: q4_0_bytes(seed + 100, 64) },
            SpecTensor { name: "blk.0.ffn_up_exps.weight".into(), dims: vec![64, 32], dtype: DType::new(8), data: q8_0_bytes(seed + 200, 64) },
            SpecTensor { name: "blk.0.attn_q.weight".into(), dims: vec![64, 64], dtype: DType::F16, data: f16_bytes(seed + 300, 64 * 64) },
            SpecTensor { name: "blk.0.attn_norm.weight".into(), dims: vec![64], dtype: DType::F32, data: f32_bytes(11, 64) },
        ];
        let p = dir.join(name);
        write_gguf(&p, &GgufSpec { version: 3, alignment: Some(32), metadata: meta(), tensors }).unwrap();
        p
    };
    (mk(a_name, 1), mk(b_name, 2))
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

fn ef(dir: &Path, args: &[&str]) -> Run {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_expert-forge"));
    cmd.args(args).current_dir(dir);
    let o = cmd.output().unwrap();
    Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into(), err: String::from_utf8_lossy(&o.stderr).into() }
}

fn tensor_bytes(g: &GgufFile, name: &str) -> Vec<u8> {
    g.read_tensor_bytes(g.tensor(name).unwrap()).unwrap()
}

#[test]
fn taskvec_lambda1_reconstructs_target_byte_exact() {
    let dir = tmpdir("lam1");
    let (a, b) = pair(&dir, "base.gguf", "target.gguf");
    let r = ef(&dir, &["taskvec", "base.gguf", "target.gguf", "--lambda", "1.0", "-o", "out.gguf", "--json"]);
    assert_eq!(r.code, 0, "{}{}", r.out, r.err);
    let rep = expert_forge::fleet_cell::json::Value::parse(&r.out).unwrap();
    assert_eq!(rep.get("op").and_then(|v| v.as_str()), Some("taskvec"));
    assert_eq!(rep.get("schema").and_then(|v| v.as_str()), Some("expert-forge/v1"));
    let sel = rep.get("selection").unwrap();
    assert_eq!(sel.get("tensors_changed").and_then(|v| v.as_u64()), Some(4));
    assert_eq!(sel.get("tensors_identical").and_then(|v| v.as_u64()), Some(2));
    let ex = sel.get("exactness_at_lambda1").unwrap();
    assert_eq!(ex.get("tensors_exact").and_then(|v| v.as_u64()), Some(4));
    assert!(r.err.contains("RESULT status=ok op=taskvec") && r.err.contains("exact1=4/4"));
    let og = GgufFile::open(dir.join("out.gguf")).unwrap();
    let tg = GgufFile::open(&b).unwrap();
    let bg = GgufFile::open(&a).unwrap();
    for t in og.tensors() {
        let want = if t.name == "token_embd.weight" || t.name == "blk.0.attn_norm.weight" {
            tensor_bytes(&bg, &t.name)
        } else {
            tensor_bytes(&tg, &t.name)
        };
        assert_eq!(tensor_bytes(&og, &t.name), want, "{} not target-exact", t.name);
    }
    // journal: one PatchRecord per changed tensor
    let jtxt = std::fs::read_to_string(dir.join("out.gguf.taskvec.journal.jsonl")).unwrap();
    assert_eq!(jtxt.lines().filter(|l| !l.trim().is_empty()).count(), 4);
    // undo restores the pure-base repack (data-wise identical to base)
    let u = ef(&dir, &["undo", "out.gguf.taskvec.journal.jsonl", "--file", "out.gguf", "--json"]);
    assert_eq!(u.code, 0, "{}{}", u.out, u.err);
    let og2 = GgufFile::open(dir.join("out.gguf")).unwrap();
    for t in og2.tensors() {
        assert_eq!(tensor_bytes(&og2, &t.name), tensor_bytes(&bg, &t.name), "undo left {} changed", t.name);
    }
}

#[test]
fn taskvec_lambda0_equals_base() {
    let dir = tmpdir("lam0");
    let (a, _b) = pair(&dir, "base.gguf", "target.gguf");
    let r = ef(&dir, &["taskvec", "base.gguf", "target.gguf", "--lambda", "0.0", "-o", "out.gguf", "--json"]);
    assert_eq!(r.code, 0, "{}{}", r.out, r.err);
    let og = GgufFile::open(dir.join("out.gguf")).unwrap();
    let bg = GgufFile::open(&a).unwrap();
    for t in og.tensors() {
        assert_eq!(tensor_bytes(&og, &t.name), tensor_bytes(&bg, &t.name));
    }
}

#[test]
fn taskvec_lambda05_lands_between_with_stats() {
    let dir = tmpdir("lam05");
    let (a, b) = pair(&dir, "base.gguf", "target.gguf");
    let r = ef(&dir, &["taskvec", "base.gguf", "target.gguf", "--lambda", "0.5", "-o", "out.gguf", "--json"]);
    assert_eq!(r.code, 0, "{}{}", r.out, r.err);
    let rep = expert_forge::fleet_cell::json::Value::parse(&r.out).unwrap();
    let sel = rep.get("selection").unwrap();
    let dts = sel.get("requant_error_by_dtype").unwrap();
    let q4 = dts.get("q4_0").expect("q4_0 stats");
    assert!(q4.get("err_mean_abs").and_then(|v| v.as_f64()).unwrap() > 0.0, "q4_0 requant err should be > 0 mid-lambda");
    // random-nibble fixtures put targets on the full +-8d grid (unlike real
    // weights ~ #14's 0.34%): mean err <= ~half a grid step over |q-8|~3.5d
    assert!(q4.get("err_mean_relative").and_then(|v| v.as_f64()).unwrap() < 0.2, "relative err sane");
    let em = q4.get("err_mean_abs").and_then(|v| v.as_f64()).unwrap();
    let mx = q4.get("err_max_abs").and_then(|v| v.as_f64()).unwrap();
    assert!(mx <= 2.0 * em.max(1e-12) * 20.0, "max/mean spread sane: {mx} vs {em}");
    let og = GgufFile::open(dir.join("out.gguf")).unwrap();
    let bg = GgufFile::open(&a).unwrap();
    let tg = GgufFile::open(&b).unwrap();
    for name in ["blk.0.ffn_gate_exps.weight", "blk.0.attn_q.weight"] {
        let ob = tensor_bytes(&og, name);
        assert_ne!(ob, tensor_bytes(&bg, name), "{name} stuck at base");
        assert_ne!(ob, tensor_bytes(&tg, name), "{name} jumped to target");
    }
    // elementwise: |out_deq - ideal| within one grid step of the block scale
    let dt = { og.tensor("blk.0.attn_q.weight").unwrap().dtype };
    let kind = quant::kind_of(dt).unwrap();
    assert_eq!(kind, QKind::F16);
    let dv = quant::dequant_slice(QKind::F16, &tensor_bytes(&og, "blk.0.attn_q.weight")).unwrap();
    let av = quant::dequant_slice(QKind::F16, &tensor_bytes(&bg, "blk.0.attn_q.weight")).unwrap();
    let bv = quant::dequant_slice(QKind::F16, &tensor_bytes(&tg, "blk.0.attn_q.weight")).unwrap();
    for i in 0..dv.len() {
        let ideal = av[i] + 0.5 * (bv[i] - av[i]);
        let ulp = ideal.abs().max(1e-3) * 0.003;
        assert!((dv[i] - ideal).abs() <= ulp + 1e-3, "elem {i}: {} vs {ideal}", dv[i]);
        assert!((dv[i] - av[i]).abs() < (bv[i] - av[i]).abs() * 1.5 + 1e-3);
    }
}

#[test]
fn taskvec_refuses_layout_and_dtype_mismatches() {
    let dir = tmpdir("refuse");
    // dtype mismatch: target makes blk.0.attn_q f32 instead of f16
    let a = dir.join("base.gguf");
    let b = dir.join("target.gguf");
    let base_tensors = vec![
        SpecTensor { name: "blk.0.attn_q.weight".into(), dims: vec![8, 8], dtype: DType::F16, data: f16_bytes(3, 64) },
        SpecTensor { name: "blk.1.attn_q.weight".into(), dims: vec![8, 8], dtype: DType::F32, data: f32_bytes(4, 64) },
    ];
    let bad_dtype = vec![
        SpecTensor { name: "blk.0.attn_q.weight".into(), dims: vec![8, 8], dtype: DType::F32, data: f32_bytes(5, 64) },
        SpecTensor { name: "blk.1.attn_q.weight".into(), dims: vec![8, 8], dtype: DType::F32, data: f32_bytes(6, 64) },
    ];
    let bad_dims = vec![
        SpecTensor { name: "blk.0.attn_q.weight".into(), dims: vec![8, 8], dtype: DType::F16, data: f16_bytes(7, 64) },
        SpecTensor { name: "blk.1.attn_q.weight".into(), dims: vec![8, 16], dtype: DType::F32, data: f32_bytes(8, 128) },
    ];
    write_gguf(&a, &GgufSpec { version: 3, alignment: Some(32), metadata: meta(), tensors: base_tensors }).unwrap();
    write_gguf(&b, &GgufSpec { version: 3, alignment: Some(32), metadata: meta(), tensors: bad_dtype }).unwrap();
    let r = ef(&dir, &["taskvec", "base.gguf", "target.gguf", "--lambda", "0.5", "-o", "out.gguf"]);
    assert_eq!(r.code, 2, "{}{}", r.out, r.err);
    assert!(r.err.contains("layout mismatch"), "{}", r.err);
    write_gguf(&b, &GgufSpec { version: 3, alignment: Some(32), metadata: meta(), tensors: bad_dims }).unwrap();
    let r = ef(&dir, &["taskvec", "base.gguf", "target.gguf", "--lambda", "0.5", "-o", "out.gguf"]);
    assert_eq!(r.code, 2);
    assert!(r.err.contains("layout mismatch"), "{}", r.err);
}

#[test]
fn taskvec_refuses_unimplemented_dtype() {
    let dir = tmpdir("unsup");
    let a = dir.join("base.gguf");
    let b = dir.join("target.gguf");
    // q2_K: code 10, block 256 -> 84 bytes; changed between the files
    write_gguf(&a, &GgufSpec { version: 3, alignment: Some(32), metadata: meta(), tensors: vec![
        SpecTensor { name: "blk.0.attn_q.weight".into(), dims: vec![256, 1], dtype: DType::new(10), data: (0..84).map(|i| (i % 251) as u8).collect() },
    ] }).unwrap();
    write_gguf(&b, &GgufSpec { version: 3, alignment: Some(32), metadata: meta(), tensors: vec![
        SpecTensor { name: "blk.0.attn_q.weight".into(), dims: vec![256, 1], dtype: DType::new(10), data: (0..84).map(|i| (i * 7 + 3) as u8).collect() },
    ] }).unwrap();
    let r = ef(&dir, &["taskvec", "base.gguf", "target.gguf", "--lambda", "0.5", "-o", "out.gguf"]);
    assert_eq!(r.code, 2, "{}{}", r.out, r.err);
    assert!(r.err.contains("no exact dequant/requant path"), "{}", r.err);
    assert!(r.err.contains("refusing rather than approximating"), "{}", r.err);
}

#[test]
fn taskvec_layer_filter_moves_only_that_layer() {
    let dir = tmpdir("layer");
    let (_a, _b) = pair(&dir, "base.gguf", "target.gguf");
    let r = ef(&dir, &["taskvec", "base.gguf", "target.gguf", "--lambda", "1.0", "--layer", "1", "-o", "out.gguf", "--json"]);
    assert_eq!(r.code, 0, "{}{}", r.out, r.err);
    let rep = expert_forge::fleet_cell::json::Value::parse(&r.out).unwrap();
    let sel = rep.get("selection").unwrap();
    assert_eq!(sel.get("tensors_changed").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(sel.get("tensors_filtered_out").and_then(|v| v.as_u64()), Some(3));
    let og = GgufFile::open(dir.join("out.gguf")).unwrap();
    let tg = GgufFile::open(dir.join("target.gguf")).unwrap();
    let bg = GgufFile::open(dir.join("base.gguf")).unwrap();
    assert_eq!(tensor_bytes(&og, "blk.1.ffn_gate_exps.weight"), tensor_bytes(&tg, "blk.1.ffn_gate_exps.weight"));
    assert_eq!(tensor_bytes(&og, "blk.0.ffn_gate_exps.weight"), tensor_bytes(&bg, "blk.0.ffn_gate_exps.weight"));
}

fn sha_file(p: &Path) -> String {
    let bytes = std::fs::read(p).unwrap();
    Sha256::new().update(&bytes).finish_hex()
}

#[test]
fn ops_file_batch_one_journal_undo_and_overlap_refusal() {
    let dir = tmpdir("opsfile");
    let (a, _b) = pair(&dir, "base.gguf", "target.gguf");
    std::fs::copy(&a, dir.join("work.gguf")).unwrap();
    let orig_sha = sha_file(&dir.join("work.gguf"));
    let blob = vec![0xABu8; 40];
    std::fs::write(dir.join("blob.bin"), &blob).unwrap();
    // three ops across two tensors, adjacency but no overlap
    std::fs::write(
        dir.join("ops.json"),
        r#"[{"tensor":"blk.0.ffn_gate_exps.weight","offset":0,"bytes_hex":"deadbeef"},
            {"tensor":"blk.0.ffn_gate_exps.weight","offset":4,"bytes_file":"blob.bin"},
            {"tensor":"blk.0.attn_norm.weight","offset":0,"bytes_hex":"0011223344556677"}]"#,
    ).unwrap();
    let r = ef(&dir, &["modify", "work.gguf", "--ops", "ops.json", "--journal", "j.jsonl", "--sha", "--json"]);
    assert_eq!(r.code, 0, "{}{}", r.out, r.err);
    let rep = expert_forge::fleet_cell::json::Value::parse(&r.out).unwrap();
    assert_eq!(rep.get("selection").unwrap().get("ops_count").and_then(|v| v.as_u64()), Some(3));
    assert!(r.err.contains("op=modify batch=true ops=3"), "{}", r.err);
    let jtxt = std::fs::read_to_string(dir.join("j.jsonl")).unwrap();
    assert_eq!(jtxt.lines().filter(|l| !l.trim().is_empty()).count(), 3, "one journal, three records");
    let g = GgufFile::open(dir.join("work.gguf")).unwrap();
    let tb = tensor_bytes(&g, "blk.0.ffn_gate_exps.weight");
    assert_eq!(&tb[0..4], &[0xde, 0xad, 0xbe, 0xef]);
    assert!(tb[4..44].iter().all(|x| *x == 0xAB));
    assert_ne!(sha_file(&dir.join("work.gguf")), orig_sha);
    // undo: byte-identity back to the original file
    let u = ef(&dir, &["undo", "j.jsonl", "--file", "work.gguf", "--sha", "--json"]);
    assert_eq!(u.code, 0, "{}{}", u.out, u.err);
    assert_eq!(sha_file(&dir.join("work.gguf")), orig_sha, "undo must restore byte-identity");
    // overlap: refused, file untouched
    std::fs::write(
        dir.join("bad.json"),
        r#"[{"tensor":"blk.0.attn_q.weight","offset":0,"bytes_hex":"00000000000000000000"},
            {"tensor":"blk.0.attn_q.weight","offset":8,"bytes_hex":"11111111111111111111"}]"#,
    ).unwrap();
    let before = sha_file(&dir.join("work.gguf"));
    let r = ef(&dir, &["modify", "work.gguf", "--ops", "bad.json", "--journal", "j2.jsonl"]);
    assert_eq!(r.code, 2, "{}{}", r.out, r.err);
    assert!(r.err.contains("overlap"), "{}", r.err);
    assert_eq!(sha_file(&dir.join("work.gguf")), before, "refused batch moved no bytes");
}

#[test]
fn compose_enforces_digest_anchors_then_transplants() {
    let dir = tmpdir("compose");
    let (a, b) = pair(&dir, "base.gguf", "donor.gguf");
    // hand-built weight-diff/v1 report (0.2.0 fields): whole-file anchors +
    // per-tensor status rows for every tensor in A's order.
    let ga = GgufFile::open(&a).unwrap();
    let gb = GgufFile::open(&b).unwrap();
    let mut rows: Vec<String> = Vec::new();
    for t in ga.tensors() {
        let sa = Sha256::new().update(&tensor_bytes(&ga, &t.name)).finish_hex();
        let sb = Sha256::new().update(&tensor_bytes(&gb, &t.name)).finish_hex();
        let status = if sa == sb { "equal" } else { "bytes_differ" };
        rows.push(format!("{{\"name\":\"{}\",\"status\":\"{status}\",\"sha256_a\":\"{sa}\",\"sha256_b\":\"{sb}\"}}", t.name));
    }
    let a_sha = sha_file(&a);
    let b_sha = sha_file(&b);
    let report = format!(
        "{{\"schema\":\"weight-diff/v1\",\"a\":\"base.gguf\",\"b\":\"donor.gguf\",\"tensors\":[{}],\"a_sha256\":\"{a_sha}\",\"b_sha256\":\"{b_sha}\"}}",
        rows.join(",")
    );
    std::fs::write(dir.join("diff.json"), &report).unwrap();
    // 1) wrong base anchor: point a_sha256 at something else
    std::fs::write(dir.join("bad.json"), report.replace(&a_sha, &b_sha)).unwrap();
    let r = ef(&dir, &["compose", "base.gguf", "bad.json", "-o", "out.gguf"]);
    assert_eq!(r.code, 2, "{}{}", r.out, r.err);
    assert!(r.err.contains("content anchor mismatch"), "{}", r.err);
    // 2) right anchors: transplant the differing tensors
    let r = ef(&dir, &["compose", "base.gguf", "diff.json", "-o", "out.gguf", "--json"]);
    assert_eq!(r.code, 0, "{}{}", r.out, r.err);
    let rep = expert_forge::fleet_cell::json::Value::parse(&r.out).unwrap();
    let sel = rep.get("selection").unwrap();
    assert!(sel.get("anchors").unwrap().get("a_match").map(|v| matches!(v, expert_forge::fleet_cell::json::Value::Bool(true))).unwrap_or(false));
    assert_eq!(sel.get("tensors_transplanted").and_then(|v| v.as_u64()), Some(4));
    let og = GgufFile::open(dir.join("out.gguf")).unwrap();
    for t in og.tensors() {
        let want = if t.name == "token_embd.weight" || t.name == "blk.0.attn_norm.weight" {
            tensor_bytes(&ga, &t.name)
        } else {
            tensor_bytes(&gb, &t.name)
        };
        assert_eq!(tensor_bytes(&og, &t.name), want, "{} not transplanted", t.name);
    }
    assert!(dir.join("out.gguf.compose.journal.jsonl").exists(), "compose must journal");
    // 3) missing per-tensor b digest on a listed tensor still verifies the
    //    whole-file b anchor; a donor tampered after the report is refused
    std::fs::write(&b, b"not the donor anymore").unwrap();
    let r = ef(&dir, &["compose", "base.gguf", "diff.json", "-o", "out2.gguf"]);
    assert_eq!(r.code, 2, "{}{}", r.out, r.err);
    assert!(r.err.contains("content anchor mismatch"), "{}", r.err);
}

#[test]
fn taskvec_tape_and_cell_witness_paths() {
    let dir = tmpdir("witness");
    let (_a, _b) = pair(&dir, "base.gguf", "target.gguf");
    let r = ef(&dir, &["taskvec", "base.gguf", "target.gguf", "--lambda", "0.5", "-o", "out.gguf", "--cell", "--tape", "witness.tape.jsonl"]);
    assert_eq!(r.code, 0, "{}{}", r.out, r.err);
    assert!(dir.join("out.gguf.expert-forge.json.cell.json").exists());
    let tape = dir.join("witness.tape.jsonl");
    let v = expert_forge::fleet_cell::tape::verify_tape(&tape).unwrap();
    assert!(v.verified, "tape chain must verify: {:?}", v.errors);
    assert_eq!(v.records, 1);
}
