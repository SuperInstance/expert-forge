//! Integration suite: synthetic MoE fixtures (built with the now-public
//! gguf-mmap fixture writer) through the real CLI binary. Covers inventory
//! exactness, extract/prune/glue round-trips, gate behavior (including the
//! contradiction gate), expert-forge/v1 report shape, tape/cell witnesses and
//! the energy-wrapper path with a fake box-state.

use std::path::{Path, PathBuf};
use std::process::Command;

use expert_forge::fleet_cell::json::Value as J;
use expert_forge::fleet_cell::tape::verify_tape;
use expert_forge::gguf_mmap::{write_gguf, DType, GgufFile, GgufSpec, RepackEdits, RepackError, SpecTensor, Value};

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("expert-forge-it-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Deterministic expert-slice bytes: pure function of (role, layer, expert).
fn expert_bytes(role: u64, layer: u64, expert: u64, len: usize) -> Vec<u8> {
    let seed = (role * 29 + layer * 7 + expert * 3) as u8;
    (0..len).map(|i| seed.wrapping_add(i as u8)).collect()
}

fn flat_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| seed.wrapping_add(i as u8)).collect()
}

fn meta(arch: &str, experts: u64) -> Vec<(String, Value)> {
    vec![
        ("general.architecture".into(), Value::Str(arch.into())),
        ("general.name".into(), Value::Str("forge-test-fixture".into())),
        (format!("{arch}.expert_count"), Value::U32(experts as u32)),
        (format!("{arch}.expert_used_count"), Value::U32(2)),
    ]
}

/// Packed-3D MoE fixture: layers x {gate,up,down}_exps + router + attn + embd.
fn packed_fixture(dir: &Path, name: &str, arch: &str, layers: u32, experts: u64, role_seed: u64) -> PathBuf {
    let mut tensors = vec![SpecTensor { name: "token_embd.weight".into(), dims: vec![8, 8], dtype: DType::F32, data: flat_bytes(9, 8 * 8 * 4) }];
    for l in 0..layers {
        tensors.push(SpecTensor { name: format!("blk.{l}.attn_q.weight"), dims: vec![8, 8], dtype: DType::F32, data: flat_bytes(50 + l as u8, 8 * 8 * 4) });
        for (role, dims) in [(0u64, vec![8u64, 4, experts]), (1, vec![8, 4, experts]), (2, vec![4, 8, experts])] {
            let suf = ["gate", "up", "down"][role as usize];
            let len = (dims[0] * dims[1] * dims[2] * 4) as usize;
            let data: Vec<u8> = (0..experts).flat_map(|e| expert_bytes(role + role_seed, l as u64, e, len / experts as usize)).collect();
            tensors.push(SpecTensor { name: format!("blk.{l}.ffn_{suf}_exps.weight"), dims, dtype: DType::F32, data });
        }
        tensors.push(SpecTensor { name: format!("blk.{l}.ffn_gate_inp.weight"), dims: vec![8, experts], dtype: DType::F32, data: flat_bytes((70 + l as u64 + role_seed * 3) as u8, (8 * experts * 4) as usize) });
    }
    let spec = GgufSpec { version: 3, alignment: Some(32), metadata: meta(arch, experts), tensors };
    let p = dir.join(name);
    write_gguf(&p, &spec).unwrap();
    p
}

/// Split (per-expert) MoE fixture.
fn split_fixture(dir: &Path, name: &str, arch: &str, layers: u32, experts: u64, role_seed: u64) -> PathBuf {
    let mut tensors = vec![SpecTensor { name: "token_embd.weight".into(), dims: vec![8, 8], dtype: DType::F32, data: flat_bytes(11, 8 * 8 * 4) }];
    for l in 0..layers {
        for e in 0..experts {
            for (role, dims) in [(0u64, vec![8u64, 4]), (1, vec![8, 4]), (2, vec![4, 8])] {
                let suf = ["gate", "up", "down"][role as usize];
                let len = (dims[0] * dims[1] * 4) as usize;
                tensors.push(SpecTensor { name: format!("blk.{l}.ffn_{suf}_exps.{e}.weight"), dims, dtype: DType::F32, data: expert_bytes(role + role_seed, l as u64, e, len) });
            }
        }
        tensors.push(SpecTensor { name: format!("blk.{l}.ffn_gate_inp.weight"), dims: vec![8, experts], dtype: DType::F32, data: flat_bytes((80 + l as u64 + role_seed * 3) as u8, (8 * experts * 4) as usize) });
    }
    let spec = GgufSpec { version: 3, alignment: Some(32), metadata: meta(arch, experts), tensors };
    let p = dir.join(name);
    write_gguf(&p, &spec).unwrap();
    p
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

fn ef(dir: &Path, args: &[&str], envs: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_expert-forge"));
    cmd.args(args).current_dir(dir);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let o = cmd.output().unwrap();
    Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into(), err: String::from_utf8_lossy(&o.stderr).into() }
}

fn json_of(s: &str) -> J {
    J::parse(s).unwrap_or_else(|e| panic!("not valid JSON: {e}\n---\n{}", &s[..s.len().min(400)]))
}

fn first_json_obj(s: &str) -> String {
    // tolerate RESULT lines appended on stdout in some modes: take from first
    // '{' to its matching last '}' line ending with '}' before RESULT lines
    let start = s.find('{').unwrap();
    let bytes: Vec<char> = s[start..].chars().collect();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, c) in bytes.iter().enumerate() {
        if esc {
            esc = false;
            continue;
        }
        match c {
            '\\' if in_str => esc = true,
            '"' => in_str = !in_str,
            '{' if !in_str => depth += 1,
            '}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return s[start..=start + i].to_string();
                }
            }
            _ => {}
        }
    }
    panic!("no balanced JSON object in output");
}

#[test]
fn t01_version_and_usage() {
    let d = tmpdir("v");
    let r = ef(&d, &["--version"], &[]);
    assert_eq!(r.code, 0);
    assert_eq!(r.out.trim(), format!("expert-forge {}", env!("CARGO_PKG_VERSION")));
    let r2 = ef(&d, &[], &[]);
    assert_eq!(r2.code, 2);
    assert!(r2.err.contains("USAGE"), "{}", r2.err);
    let r3 = ef(&d, &["--bogus"], &[]);
    assert_eq!(r3.code, 2);
    assert!(r3.err.contains("unknown flag"), "{}", r3.err);
}

#[test]
fn t02_inventory_packed_exact() {
    let d = tmpdir("inv-p");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 2, 4, 0);
    let r = ef(&d, &["inventory", &f.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}", r.err);
    let j = json_of(&first_json_obj(&r.out));
    assert!(r.out.trim_start().starts_with("{\n  \"schema\": \"expert-forge/v1\""), "schema must be first key:\n{}", &r.out[..120.min(r.out.len())]);
    assert_eq!(j.get("op").unwrap().as_str(), Some("inventory"));
    let c = j.get("census").unwrap();
    assert_eq!(c.get("moe_layers").unwrap().as_u64(), Some(2));
    assert_eq!(c.get("architecture").unwrap().as_str(), Some("qwen3vlmoe"));
    let layers = c.get("layers").unwrap();
    match layers {
        J::Arr(a) => {
            let l0 = &a[0];
            assert_eq!(l0.get("pattern").unwrap().as_str(), Some("packed_3d"));
            assert_eq!(l0.get("n_experts").unwrap().as_u64(), Some(4));
            let roles = l0.get("roles").unwrap();
            let gate = match roles {
                J::Arr(rs) => rs.iter().find(|x| x.get("role").unwrap().as_str() == Some("gate")).unwrap().clone(),
                _ => panic!(),
            };
            assert_eq!(gate.get("bytes_per_expert").unwrap().as_u64(), Some(128));
            assert_eq!(gate.get("dims").unwrap(), &J::Arr(vec![J::num_u(8), J::num_u(4), J::num_u(4)]));
        }
        _ => panic!(),
    }
    assert!(r.err.contains("RESULT status=ok op=inventory"), "{}", r.err);
}

#[test]
fn t03_inventory_split_and_sha() {
    let d = tmpdir("inv-s");
    let f = split_fixture(&d, "s.gguf", "qwen3vlmoe", 1, 3, 0);
    let r = ef(&d, &["inventory", &f.to_string_lossy(), "--json", "--sha"], &[]);
    assert_eq!(r.code, 0, "{}", r.err);
    let j = json_of(&first_json_obj(&r.out));
    let c = j.get("census").unwrap();
    let layers = match c.get("layers").unwrap() {
        J::Arr(a) => a.clone(),
        _ => panic!(),
    };
    assert_eq!(layers[0].get("pattern").unwrap().as_str(), Some("per_expert"));
    assert_eq!(layers[0].get("n_experts").unwrap().as_u64(), Some(3));
    let (sha, _) = expert_forge::ops::sha256_file(&f).unwrap();
    let inputs = match j.get("inputs").unwrap() {
        J::Arr(a) => a.clone(),
        _ => panic!(),
    };
    assert_eq!(inputs[0].get("sha256").unwrap().as_str(), Some(sha.as_str()));
    assert_eq!(c.get("exactness").unwrap().as_str().unwrap().starts_with("exact"), true);
}

#[test]
fn t04_inventory_findings_and_no_moe() {
    let d = tmpdir("inv-f");
    // metadata says 9 experts, tensors have 4 -> findings, exit 1
    let mut tensors = vec![SpecTensor { name: "blk.0.ffn_gate_exps.weight".into(), dims: vec![8, 4, 4], dtype: DType::F32, data: flat_bytes(1, 8 * 4 * 4 * 4) }];
    tensors.push(SpecTensor { name: "blk.0.ffn_gate_inp.weight".into(), dims: vec![8, 4], dtype: DType::F32, data: flat_bytes(2, 8 * 4 * 4) });
    let spec = GgufSpec { version: 3, alignment: Some(32), metadata: meta("qwen3vlmoe", 9), tensors };
    let bad = d.join("bad.gguf");
    write_gguf(&bad, &spec).unwrap();
    let r = ef(&d, &["inventory", &bad.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 1, "findings must exit 1: {}", r.out);
    let j = json_of(&first_json_obj(&r.out));
    assert_eq!(j.get("status").unwrap().as_str(), Some("findings"));
    let mm = match j.get("census").unwrap().get("mismatches").unwrap() {
        J::Arr(a) => a.clone(),
        _ => panic!(),
    };
    assert!(!mm.is_empty());
    assert!(mm[0].as_str().unwrap().contains("expert_count=9"), "{}", mm[0].canonical());
    // dense-only file -> no-moe, exit 1
    let dense = d.join("dense.gguf");
    let ds = GgufSpec {
        version: 3,
        alignment: Some(32),
        metadata: vec![("general.architecture".into(), Value::Str("llama".into()))],
        tensors: vec![SpecTensor { name: "blk.0.ffn_gate.weight".into(), dims: vec![4, 4], dtype: DType::F32, data: flat_bytes(3, 64) }],
    };
    write_gguf(&dense, &ds).unwrap();
    let r2 = ef(&d, &["inventory", &dense.to_string_lossy()], &[]);
    assert_eq!(r2.code, 1);
    assert!(r2.out.contains("RESULT status=no-moe"), "{}", r2.out);
}

#[test]
fn t05_extract_packed_roundtrip() {
    let d = tmpdir("ex-p");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 2, 4, 0);
    let out = d.join("keep.gguf");
    let r = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "1,3", "-o", &out.to_string_lossy(), "--json", "--spot-all"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let j = json_of(&first_json_obj(&r.out));
    assert_eq!(j.get("op").unwrap().as_str(), Some("extract"));
    assert_eq!(j.get("journal").unwrap().get("method").unwrap().as_str(), Some("write_gguf-rewrite"));
    let man = j.get("journal").unwrap().get("rewrite_manifest").unwrap();
    assert_eq!(man.get("verified").unwrap().as_u64(), None); // bool not u64
    // (bool check via canonical text)
    assert!(man.canonical().contains("\"verified\":true"));
    assert_eq!(man.get("spot_checked").unwrap().as_u64(), Some(man.get("output_tensor_count").unwrap().as_u64().unwrap()));
    let (osha, _) = expert_forge::ops::sha256_file(&out).unwrap();
    assert_eq!(j.get("output").unwrap().get("sha256").unwrap().as_str(), Some(osha.as_str()));

    let g = GgufFile::open(&out).unwrap();
    assert_eq!(g.get("qwen3vlmoe.expert_count").unwrap().as_u64(), Some(2));
    assert_eq!(g.get("general.name").unwrap().as_str(), Some("forge-test-fixture")); // unknown keys kept
    let gate = g.tensor("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(gate.dims, vec![8, 4, 2]);
    let want: Vec<u8> = [1usize, 3].iter().flat_map(|e| expert_bytes(0, 0, *e as u64, 128)).collect();
    let got = g.read_tensor_bytes(gate).unwrap();
    assert_eq!(got, want, "kept expert slices must be byte-exact");
    let router = g.tensor("blk.0.ffn_gate_inp.weight").unwrap();
    assert_eq!(router.dims, vec![8, 2]);
    let attn = g.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(g.read_tensor_bytes(attn).unwrap(), flat_bytes(50, 8 * 8 * 4));

    // per-tensor digests in the manifest match the actual files
    let rows = match man.get("tensors").unwrap() {
        J::Arr(a) => a.clone(),
        _ => panic!(),
    };
    let row = rows.iter().find(|x| x.get("name").unwrap().as_str() == Some("blk.0.ffn_gate_exps.weight")).unwrap();
    assert_eq!(row.get("sha256").unwrap().as_str(), Some(expert_forge::gguf_mmap::sha256_hex(&want).as_str()));
    assert!(r.err.contains("RESULT status=ok op=extract"), "{}", r.err);
    assert!(r.err.contains("method=write_gguf-rewrite"), "{}", r.err);
    assert!(out.with_extension("gguf.expert-forge.json").exists() || d.join("keep.gguf.expert-forge.json").exists());
}

#[test]
fn t06_extract_split_renumbers() {
    let d = tmpdir("ex-s");
    let f = split_fixture(&d, "s.gguf", "qwen3vlmoe", 1, 4, 0);
    let out = d.join("k2.gguf");
    let r = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "3", "--expert", "1", "-o", &out.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let g = GgufFile::open(&out).unwrap();
    // kept {1,3} -> renumbered {0,1}
    assert!(g.tensor("blk.0.ffn_gate_exps.0.weight").is_some());
    assert!(g.tensor("blk.0.ffn_gate_exps.1.weight").is_some());
    assert!(g.tensor("blk.0.ffn_gate_exps.2.weight").is_none());
    let n0 = g.tensor("blk.0.ffn_gate_exps.0.weight").unwrap();
    assert_eq!(g.read_tensor_bytes(n0).unwrap(), expert_bytes(0, 0, 1, 8 * 4 * 4));
    let n1 = g.tensor("blk.0.ffn_gate_exps.1.weight").unwrap();
    assert_eq!(g.read_tensor_bytes(n1).unwrap(), expert_bytes(0, 0, 3, 8 * 4 * 4));
    assert_eq!(g.tensor("blk.0.ffn_gate_inp.weight").unwrap().dims, vec![8, 2]);
    assert_eq!(g.get("qwen3vlmoe.expert_count").unwrap().as_u64(), Some(2));
    // 2 experts x 3 roles removed vs original 4 x 3
    let j = json_of(&first_json_obj(&r.out));
    assert_eq!(j.get("selection").unwrap().get("tensors_dropped").unwrap().as_u64(), Some(6));
}

#[test]
fn t07_prune_scores_file_and_inline_and_errors() {
    let d = tmpdir("pr");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 2, 4, 0);
    let scores = d.join("scores.json");
    std::fs::write(&scores, r#"{"0": 0.4, "1": 0.9, "2": 0.5, "3": 0.1}"#).unwrap();
    let out = d.join("top2.gguf");
    let r = ef(&d, &["prune", &f.to_string_lossy(), "--keep-top", "2", "--scores", &scores.to_string_lossy(), "-o", &out.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let g = GgufFile::open(&out).unwrap();
    let want: Vec<u8> = [1usize, 2].iter().flat_map(|e| expert_bytes(0, 0, *e as u64, 128)).collect();
    assert_eq!(g.read_tensor_bytes(g.tensor("blk.0.ffn_gate_exps.weight").unwrap()).unwrap(), want);
    let j = json_of(&first_json_obj(&r.out));
    assert_eq!(j.get("selection").unwrap().get("scores_source").unwrap().as_str().unwrap(), format!("file:{}", scores.display()));
    assert_eq!(j.get("op").unwrap().as_str(), Some("prune"));
    // inline form works identically
    let out2 = d.join("top2b.gguf");
    let r2 = ef(&d, &["prune", &f.to_string_lossy(), "--keep-top", "2", "--scores", r#"{"0":0.4,"1":0.9,"2":0.5,"3":0.1}"#, "-o", &out2.to_string_lossy(), "--json"], &[]);
    assert_eq!(r2.code, 0, "{}", r2.err);
    // content identity, not whole-file sha: the provenance metadata embeds a
    // wall-clock second (`expert-forge.timestamp_utc`), so byte equality of two
    // runs straddling a second boundary would flake for a reason that is not
    // the scores parser's contract. Compare tensor tables + bytes + the keys
    // the op owns.
    let (a, b) = (GgufFile::open(&out).unwrap(), GgufFile::open(&out2).unwrap());
    assert_eq!(a.tensor_count(), b.tensor_count());
    for (ta, tb) in a.tensors().iter().zip(b.tensors()) {
        assert_eq!(ta.name, tb.name);
        assert_eq!(ta.dims, tb.dims);
        assert_eq!(a.read_tensor_bytes(ta).unwrap(), b.read_tensor_bytes(tb).unwrap(), "file/inline score paths must land identical tensors: {}", ta.name);
    }
    assert_eq!(a.get("expert-forge.surgery").unwrap().as_str(), b.get("expert-forge.surgery").unwrap().as_str());
    assert_eq!(a.get("qwen3vlmoe.expert_count").unwrap().as_u64(), b.get("qwen3vlmoe.expert_count").unwrap().as_u64());
    // missing coverage -> exit 2
    let out3 = d.join("bad.gguf");
    let r3 = ef(&d, &["prune", &f.to_string_lossy(), "--keep-top", "2", "--scores", r#"{"0":0.5}"#, "-o", &out3.to_string_lossy()], &[]);
    assert_eq!(r3.code, 2);
    assert!(r3.err.contains("missing"), "{}", r3.err);
    assert!(!out3.exists());
}

#[test]
fn t08_glue_packed_witnessed() {
    let d = tmpdir("gl-p");
    let base = packed_fixture(&d, "base.gguf", "qwen3vlmoe", 2, 4, 0);
    let donor = packed_fixture(&d, "donor.gguf", "qwen3vlmoe", 2, 4, 100);
    let out = d.join("glued.gguf");
    let r = ef(&d, &["glue", &base.to_string_lossy(), &donor.to_string_lossy(), "--expert", "2", "--from-donor", "-o", &out.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let j = json_of(&first_json_obj(&r.out));
    assert_eq!(j.get("journal").unwrap().get("method").unwrap().as_str(), Some("repack"));
    let rep = j.get("journal").unwrap().get("gguf_repack").unwrap();
    assert!(rep.canonical().contains("\"verified\":true"), "repack gate must be in journal");
    assert_eq!(rep.get("edits").unwrap().get("replaced").cloned().map(|v| match v {
        J::Arr(a) => a.len(),
        _ => 0,
    }), Some(6));
    let g = GgufFile::open(&out).unwrap();
    let gate = g.tensor("blk.0.ffn_gate_exps.weight").unwrap();
    let bytes = g.read_tensor_bytes(gate).unwrap();
    let want: Vec<u8> = [0u64, 1, 2, 3].iter().flat_map(|e| {
        if *e == 2 {
            expert_bytes(100, 0, 2, 128)
        } else {
            expert_bytes(0, 0, *e, 128)
        }
    }).collect();
    assert_eq!(bytes, want, "expert 2 must carry donor bytes, others base");
    // untouched non-MoE tensor keeps base digest
    let emb = g.tensor("token_embd.weight").unwrap();
    assert_eq!(g.read_tensor_bytes(emb).unwrap(), flat_bytes(9, 8 * 8 * 4));
    // router kept from base (donor seed offset 100 would differ)
    let rt = g.tensor("blk.0.ffn_gate_inp.weight").unwrap();
    assert_eq!(g.read_tensor_bytes(rt).unwrap(), flat_bytes(70, 8 * 4 * 4));
    // swapped region digests are in the journal
    let regions = match j.get("journal").unwrap().get("swapped_regions").unwrap() {
        J::Arr(a) => a.clone(),
        _ => panic!(),
    };
    assert_eq!(regions.len(), 6);
    let r0 = &regions[0];
    assert_eq!(r0.get("donor_slice_sha256").unwrap().as_str(), Some(expert_forge::gguf_mmap::sha256_hex(&expert_bytes(100, 0, 2, 128)).as_str()));
    // provenance landed in the file
    assert!(g.get("expert-forge.surgery").unwrap().as_str().unwrap().contains("glue: expert 2"));
}

#[test]
fn t09_glue_split_streams_fromtensor() {
    let d = tmpdir("gl-s");
    let base = split_fixture(&d, "base.gguf", "qwen3vlmoe", 1, 3, 0);
    let donor = split_fixture(&d, "donor.gguf", "qwen3vlmoe", 1, 3, 100);
    let out = d.join("g.gguf");
    let r = ef(&d, &["glue", &base.to_string_lossy(), &donor.to_string_lossy(), "--expert", "1", "-o", &out.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let j = json_of(&first_json_obj(&r.out));
    assert_eq!(j.get("journal").unwrap().get("method").unwrap().as_str(), Some("repack"));
    let g = GgufFile::open(&out).unwrap();
    let e1 = g.tensor("blk.0.ffn_gate_exps.1.weight").unwrap();
    assert_eq!(g.read_tensor_bytes(e1).unwrap(), expert_bytes(100, 0, 1, 8 * 4 * 4));
    let e0 = g.tensor("blk.0.ffn_gate_exps.0.weight").unwrap();
    assert_eq!(g.read_tensor_bytes(e0).unwrap(), expert_bytes(0, 0, 0, 8 * 4 * 4));
    let sel = j.get("selection").unwrap();
    assert_eq!(sel.get("pattern").unwrap().as_str(), Some("per_expert"));
    assert!(sel.get("router_handling").unwrap().as_str().unwrap().contains("NOT taken from donor"));
}

#[test]
fn t10_glue_preflight_refusals() {
    let d = tmpdir("gl-ref");
    let base = packed_fixture(&d, "base.gguf", "qwen3vlmoe", 2, 4, 0);
    let other_arch = packed_fixture(&d, "other.gguf", "deepseek2", 2, 4, 100);
    let out = d.join("x.gguf");
    let r = ef(&d, &["glue", &base.to_string_lossy(), &other_arch.to_string_lossy(), "--expert", "1", "-o", &out.to_string_lossy()], &[]);
    assert_eq!(r.code, 2);
    assert!(r.err.contains("arch mismatch"), "{}", r.err);
    assert!(!out.exists());
    // dtype-mismatched donor (same arch + layer count, BF16 expert roles)
    let bf = d.join("bfpair.gguf");
    let mut bf_tensors = Vec::new();
    for l in 0..2u32 {
        bf_tensors.push(SpecTensor { name: format!("blk.{l}.ffn_gate_exps.weight"), dims: vec![8, 4, 4], dtype: DType::BF16, data: flat_bytes(1, 8 * 4 * 4 * 2) });
        bf_tensors.push(SpecTensor { name: format!("blk.{l}.ffn_up_exps.weight"), dims: vec![8, 4, 4], dtype: DType::BF16, data: flat_bytes(2, 8 * 4 * 4 * 2) });
        bf_tensors.push(SpecTensor { name: format!("blk.{l}.ffn_down_exps.weight"), dims: vec![4, 8, 4], dtype: DType::BF16, data: flat_bytes(3, 4 * 8 * 4 * 2) });
        bf_tensors.push(SpecTensor { name: format!("blk.{l}.ffn_gate_inp.weight"), dims: vec![8, 4], dtype: DType::F32, data: flat_bytes((4 + l as u64) as u8, 8 * 4 * 4) });
    }
    let spec = GgufSpec {
        version: 3,
        alignment: Some(32),
        metadata: meta("qwen3vlmoe", 4),
        tensors: bf_tensors,
    };
    write_gguf(&bf, &spec).unwrap();
    let r2 = ef(&d, &["glue", &base.to_string_lossy(), &bf.to_string_lossy(), "--expert", "1", "-o", &out.to_string_lossy()], &[]);
    assert_eq!(r2.code, 2);
    assert!(r2.err.contains("incompatible"), "{}", r2.err);
    // out-of-range expert
    let r3 = ef(&d, &["glue", &base.to_string_lossy(), &other_arch.to_string_lossy(), "--expert", "9", "-o", &out.to_string_lossy()], &[]);
    assert_eq!(r3.code, 2);
    assert!(r3.err.contains("out of range"), "{}", r3.err);
}

#[test]
fn t11_contradiction_gate_fires_on_bad_metadata() {
    // direct gguf-mmap gate probe: shrinking metadata WITHOUT shrinking the
    // tensor table must abort the repack (the CLI never builds such edits, but
    // the suite witnesses the gate the lane doc leans on).
    let d = tmpdir("gate");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 1, 4, 0);
    let g = GgufFile::open(&f).unwrap();
    let edits = RepackEdits {
        set_metadata: vec![("qwen3vlmoe.expert_count".into(), Value::U32(2))],
        ..Default::default()
    };
    let e = g.repack(&d.join("never.gguf"), &edits).unwrap_err();
    assert!(matches!(e, RepackError::MetadataContradiction { .. }), "got {e:?}");
    assert!(!d.join("never.gguf").exists(), ".part staging: failed repack leaves no output");
    // and the correct two-step repack (remove + metadata) passes
    let edits2 = RepackEdits {
        remove_tensors: vec!["blk.0.ffn_gate_exps.weight".into(), "blk.0.ffn_up_exps.weight".into(), "blk.0.ffn_down_exps.weight".into(), "blk.0.ffn_gate_inp.weight".into()],
        set_metadata: vec![("qwen3vlmoe.expert_count".into(), Value::U32(4))],
        ..Default::default()
    };
    let rep = g.repack(&d.join("drop.gguf"), &edits2).unwrap();
    assert!(rep.verified);
}

#[test]
fn t12_tape_chain_and_cell() {
    let d = tmpdir("tape");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 2, 4, 0);
    let out = d.join("k.gguf");
    let tape = d.join("tape.jsonl");
    let r = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "0", "-o", &out.to_string_lossy(), "--json", "--tape", &tape.to_string_lossy(), "--cell"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    assert!(r.err.contains("tape_seq=0"), "{}", r.err);
    // rust-twin verification of the chain
    let v = verify_tape(&tape).unwrap();
    assert!(v.verified, "chain must verify: {:?}", v.errors);
    assert_eq!(v.records, 1);
    // cell envelope
    let cp = out.with_extension("gguf.expert-forge.json.cell.json");
    assert!(cp.exists(), "cell file at {}", cp.display());
    let ctext = std::fs::read_to_string(&cp).unwrap();
    let c = json_of(&ctext);
    assert_eq!(c.get("schema").unwrap().as_str(), Some("quilt-cell/v1"));
    assert_eq!(c.get("payload_schema").unwrap().as_str(), Some("expert-forge/v1"));
    let cell_addr = c.get("cell").unwrap().as_str().unwrap().to_string();
    assert!(cell_addr.starts_with("artifact."), "{cell_addr}");
    let rp = d.join("k.gguf.expert-forge.json");
    let rbytes = std::fs::read(&rp).unwrap();
    let rsha = expert_forge::gguf_mmap::sha256_hex(&rbytes);
    assert_eq!(c.get("payload_sha256").unwrap().as_str(), Some(rsha.as_str()));
    // second op chains onto the tape
    let out2 = d.join("k2.gguf");
    let r2 = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "1", "-o", &out2.to_string_lossy(), "--tape", &tape.to_string_lossy()], &[]);
    assert_eq!(r2.code, 0, "{}", r2.err);
    let v2 = verify_tape(&tape).unwrap();
    assert!(v2.verified && v2.records == 2);
    // tamper -> chain fails
    let t2 = d.join("tampered.jsonl");
    let mut bytes = std::fs::read(&tape).unwrap();
    bytes[5] ^= 0x01; // flip a byte of the first record -> hash + chain break
    std::fs::write(&t2, &bytes).unwrap();
    let v3 = verify_tape(&t2).unwrap();
    assert!(!v3.verified, "tampered tape must fail");
    // python tape.py semantics cross-check (skip if no python3)
    if Command::new("python3").arg("--version").output().is_ok() {
        let script = r#"
import json,sys,hashlib
prev="0"*64
n=0
for line in open(sys.argv[1]):
    line=line.strip()
    if not line: continue
    rec=json.loads(line)
    fields={k:rec[k] for k in ("seq","ts","measurement","prev_hash")}
    can=json.dumps(fields,sort_keys=True,separators=(",",":")).encode()
    h=hashlib.sha256(can).hexdigest()
    assert h==rec["sha256"], "hash mismatch line %d"%(n+1)
    assert rec["prev_hash"]==prev, "chain mismatch line %d"%(n+1)
    prev=h
    n+=1
print("PYOK",n)
"#;
        let p = d.join("pyverify.py");
        std::fs::write(&p, script).unwrap();
        let pr = Command::new("python3").arg(&p).arg(&tape).output().unwrap();
        assert!(pr.status.success(), "python verify failed: {}", String::from_utf8_lossy(&pr.stderr));
        assert!(String::from_utf8_lossy(&pr.stdout).contains("PYOK 2"), "{}", String::from_utf8_lossy(&pr.stdout));
    }
}

fn fake_boxstate(dir: &Path) -> PathBuf {
    let p = dir.join("box-state");
    std::fs::write(
        &p,
        "#!/bin/sh\nif [ \"$1\" = \"label\" ]; then echo 'load=1.2 tj-thermal(tz0)=41.0C gpu-gc=1575MHz avail=50G'; exit 0; fi\nwhile [ $# -gt 0 ]; do if [ \"$1\" = \"--\" ]; then shift; break; fi; shift; done\n\"$@\"\ncode=$?\necho \"RESULT cmd=[wrapped] exit=Some($code) wall_s=0.100 samples=8\"\necho \"RESULT rail=VDD_GPU joules=1.500\"\necho \"RESULT rail=VDD_CPU joules=0.250\"\necho \"RESULT rails=2\"\necho \"RESULT mean_total_w=17.5\"\necho \"RESULT before: load=1.2 tj-thermal(tz0)=41.0C\"\necho \"RESULT after:  load=1.3 tj-thermal(tz0)=41.2C\"\nexit $code\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    p
}

#[test]
fn t13_energy_wrapper_merges_and_witnesses() {
    let d = tmpdir("en");
    let bs = fake_boxstate(&d);
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 2, 4, 0);
    let out = d.join("e.gguf");
    let tape = d.join("tape.jsonl");
    let r = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "2,3", "-o", &out.to_string_lossy(), "--json", "--energy", "--interval-ms", "20", "--tape", &tape.to_string_lossy()], &[("EXPERT_FORGE_BOX_STATE", bs.to_str().unwrap())]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    // stdout = inner report (now energy-merged? inner text printed pre-merge is
    // replaced by the merged report being re-emitted... inner prints first;
    // assert on the REPORT FILE, the durable artifact).
    let rp = d.join("e.gguf.expert-forge.json");
    let j = json_of(&std::fs::read_to_string(&rp).unwrap());
    let e = j.get("energy").unwrap();
    assert_eq!(e.get("joules_total").unwrap().as_f64(), Some(1.75));
    assert_eq!(e.get("rails_detected").unwrap().as_u64(), Some(2));
    let rails = match e.get("joules_by_rail").unwrap() {
        J::Arr(a) => a.clone(),
        _ => panic!(),
    };
    assert_eq!(rails.len(), 2);
    assert_eq!(rails[0].get("rail").unwrap().as_str(), Some("VDD_CPU"));
    // tape record was written by the OUTER pass and contains the energy
    let v = verify_tape(&tape).unwrap();
    assert!(v.verified && v.records == 1, "tape after energy merge: {v:?}");
    let rec = std::fs::read_to_string(&tape).unwrap();
    assert!(rec.contains("\"joules_total\":1.75") || rec.contains("1.75"), "energy must ride inside the tape payload");
    assert!(r.out.contains("RESULT status=ok op=extract energy=joules_total:1.750"), "{}", r.out);
    // exactly one tape record (inner pass must NOT double-witness)
    let lines = rec.lines().count();
    assert_eq!(lines, 1, "inner+outer must not both append");
}

#[test]
fn t14_thermal_refusal_exit3() {
    let d = tmpdir("th");
    let bs = fake_boxstate(&d); // reports 41.0C
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 1, 4, 0);
    let out = d.join("t.gguf");
    let r = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "0", "-o", &out.to_string_lossy(), "--max-temp", "35"], &[("EXPERT_FORGE_BOX_STATE", bs.to_str().unwrap())]);
    assert_eq!(r.code, 3, "expected refusal:\n{}\n{}", r.out, r.err);
    assert!(r.err.contains("RESULT status=error") && r.err.contains("exit=3"), "{}", r.err);
    assert!(!out.exists(), "refused op must not write the output");
}

#[test]
fn t15_honesty_and_witness_shape() {
    let d = tmpdir("hon");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 1, 4, 0);
    let out = d.join("h.gguf");
    let r = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "0", "-o", &out.to_string_lossy(), "--json", "--no-report"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let j = json_of(&first_json_obj(&r.out));
    let honesty = match j.get("honesty").unwrap() {
        J::Arr(a) => a.iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>(),
        _ => panic!(),
    };
    assert!(honesty.iter().any(|h| h.contains("does NOT compute importance scores")), "{honesty:?}");
    assert_eq!(j.get("witness").unwrap().get("report_path").unwrap(), &J::Null);
    assert_eq!(j.get("tool").unwrap().get("version").unwrap().as_str(), Some(env!("CARGO_PKG_VERSION")));
    assert!(j.get("journal").unwrap().get("reason").unwrap().as_str().unwrap().contains("repack keeps directory entries"), "rewrite reason must be stated");
    assert!(!out.with_extension("gguf.expert-forge.json").exists(), "--no-report must not write");
}

#[test]
fn t16_extract_no_moe_and_missing_flags() {
    let d = tmpdir("neg");
    let dense = d.join("dense.gguf");
    let ds = GgufSpec {
        version: 3,
        alignment: Some(32),
        metadata: vec![("general.architecture".into(), Value::Str("llama".into()))],
        tensors: vec![SpecTensor { name: "blk.0.ffn_gate.weight".into(), dims: vec![4, 4], dtype: DType::F32, data: flat_bytes(3, 64) }],
    };
    write_gguf(&dense, &ds).unwrap();
    let out = d.join("z.gguf");
    let r = ef(&d, &["extract", &dense.to_string_lossy(), "--expert", "0", "-o", &out.to_string_lossy()], &[]);
    assert_eq!(r.code, 2);
    assert!(r.err.contains("no MoE expert tensors"), "{}", r.err);
    let r2 = ef(&d, &["extract", &dense.to_string_lossy(), "-o", &out.to_string_lossy()], &[]);
    assert_eq!(r2.code, 2);
    assert!(r2.err.contains("at least one --expert"), "{}", r2.err);
    let r3 = ef(&d, &["extract", &dense.to_string_lossy(), "--expert", "0"], &[]);
    assert_eq!(r3.code, 2);
    assert!(r3.err.contains("needs -o/--output"), "{}", r3.err);
}

#[test]
fn t17_spot_digest_corruption_visible_in_manifest() {
    // --spot-all with a multi-tensor output checks every digest; witness the
    // count in the manifest for audit.
    let d = tmpdir("spot");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 2, 4, 0);
    let out = d.join("s.gguf");
    let r = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "1", "-o", &out.to_string_lossy(), "--json", "--spot-all"], &[]);
    assert_eq!(r.code, 0, "{}", r.err);
    let j = json_of(&first_json_obj(&r.out));
    let man = j.get("journal").unwrap().get("rewrite_manifest").unwrap();
    let rows = match man.get("tensors").unwrap() {
        J::Arr(a) => a.len(),
        _ => panic!(),
    };
    assert_eq!(man.get("spot_checked").unwrap().as_u64(), Some(rows as u64));
}

#[test]
fn t18_roster_prune_per_layer_mixed() {
    let d = tmpdir("roster");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 3, 4, 0);
    let rosters = d.join("rosters.json");
    std::fs::write(&rosters, r#"{"schema": "expert-forge-rosters/v1", "absent": "untouched", "layers": {"0": {"keep": [1, 3]}, "1": {"keep": [0, 2, 3]}}}"#).unwrap();
    let out = d.join("mixed.gguf");
    let r = ef(&d, &["prune", &f.to_string_lossy(), "--rosters", &rosters.to_string_lossy(), "-o", &out.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let g = GgufFile::open(&out).unwrap();
    // different kept counts per layer
    assert_eq!(g.tensor("blk.0.ffn_gate_exps.weight").unwrap().dims, vec![8, 4, 2]);
    assert_eq!(g.tensor("blk.1.ffn_gate_exps.weight").unwrap().dims, vec![8, 4, 3]);
    assert_eq!(g.tensor("blk.2.ffn_gate_exps.weight").unwrap().dims, vec![8, 4, 4]);
    assert_eq!(g.tensor("blk.0.ffn_gate_inp.weight").unwrap().dims, vec![8, 2]);
    assert_eq!(g.tensor("blk.1.ffn_gate_inp.weight").unwrap().dims, vec![8, 3]);
    // roster bytes land in kept order: layer 0 keeps experts 1,3
    let want0: Vec<u8> = [1usize, 3].iter().flat_map(|e| expert_bytes(0, 0, *e as u64, 128)).collect();
    assert_eq!(g.read_tensor_bytes(g.tensor("blk.0.ffn_gate_exps.weight").unwrap()).unwrap(), want0);
    // untouched layer is byte-exact source
    let g0 = GgufFile::open(&f).unwrap();
    assert_eq!(g.read_tensor_bytes(g.tensor("blk.2.ffn_gate_exps.weight").unwrap()).unwrap(), g0.read_tensor_bytes(g0.tensor("blk.2.ffn_gate_exps.weight").unwrap()).unwrap());
    // mixed counts: expert_count metadata REMOVED, never left lying
    assert!(g.get("qwen3vlmoe.expert_count").is_none(), "mixed roster must remove the scalar expert_count");
    let j = json_of(&first_json_obj(&r.out));
    let sel = j.get("selection").unwrap();
    assert!(matches!(sel.get("kept_counts_mixed").unwrap(), J::Bool(true)));
    assert_eq!(sel.get("kept_count").unwrap(), &J::Null);
    let per = match sel.get("per_layer").unwrap() { J::Arr(a) => a.clone(), _ => panic!() };
    assert_eq!(per.len(), 3);
    assert_eq!(per[0].get("origin").unwrap().as_str(), Some("roster"));
    assert_eq!(per[2].get("origin").unwrap().as_str(), Some("untouched"));
    assert_eq!(per[2].get("key").unwrap().as_str(), Some("blk.2"));
    let honesty = j.get("honesty").unwrap();
    assert!(honesty.canonical().contains("expert_count metadata was REMOVED"), "mixed-count warning must be loud");
    assert!(honesty.canonical().contains("untouched"));
}

#[test]
fn t19_roster_scores_and_absent_flat_and_errors() {
    let d = tmpdir("roster2");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 2, 4, 0);
    // scores-entry form: layer 0 scores + per-entry keep_top; layer 1 absent -> flat
    let out = d.join("a.gguf");
    let rs = r#"{"0": {"scores": {"0": 0.1, "1": 0.9, "2": 0.5, "3": 0.2}, "keep_top": 2}, "blk.1": [0, 3]}"#;
    let r = ef(&d, &["prune", &f.to_string_lossy(), "--rosters", rs, "-o", &out.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let g = GgufFile::open(&out).unwrap();
    let want0: Vec<u8> = [1usize, 2].iter().flat_map(|e| expert_bytes(0, 0, *e as u64, 128)).collect();
    assert_eq!(g.read_tensor_bytes(g.tensor("blk.0.ffn_gate_exps.weight").unwrap()).unwrap(), want0, "top-2 by score, ascending renumber");
    let want1: Vec<u8> = [0usize, 3].iter().flat_map(|e| expert_bytes(0, 1, *e as u64, 128)).collect();
    assert_eq!(g.read_tensor_bytes(g.tensor("blk.1.ffn_gate_exps.weight").unwrap()).unwrap(), want1);
    assert_eq!(g.get("qwen3vlmoe.expert_count").unwrap().as_u64(), Some(2), "uniform counts still rewrite metadata");
    // absent=flat needs scores + keep-top
    let out2 = d.join("b.gguf");
    let r2 = ef(&d, &["prune", &f.to_string_lossy(), "--rosters", r#"{"0": [2]}"#, "--absent", "flat", "--scores", r#"{"0":0.1,"1":0.9,"2":0.5,"3":0.2}"#, "--keep-top", "3", "-o", &out2.to_string_lossy(), "--json"], &[]);
    assert_eq!(r2.code, 0, "{}\n{}", r2.out, r2.err);
    let j2 = json_of(&first_json_obj(&r2.out));
    let per = match j2.get("selection").unwrap().get("per_layer").unwrap() { J::Arr(a) => a.clone(), _ => panic!() };
    assert_eq!(per[1].get("origin").unwrap().as_str(), Some("flat"));
    // errors: unknown layer, both keep+scores, bare number
    let r3 = ef(&d, &["prune", &f.to_string_lossy(), "--rosters", r#"{"9": [0]}"#, "-o", &d.join("no1.gguf").to_string_lossy()], &[]);
    assert_eq!(r3.code, 2);
    assert!(r3.err.contains("unknown layer"), "{}", r3.err);
    let r4 = ef(&d, &["prune", &f.to_string_lossy(), "--rosters", r#"{"0": {"scores": {"0": 1, "1": 2, "2": 3, "3": 4}}}"#, "-o", &d.join("no2.gguf").to_string_lossy()], &[]);
    assert_eq!(r4.code, 2);
    assert!(r4.err.contains("keep_top"), "{}", r4.err);
    let r5 = ef(&d, &["extract", &f.to_string_lossy(), "--layer", "7", "--expert", "0", "-o", &d.join("no3.gguf").to_string_lossy()], &[]);
    assert_eq!(r5.code, 2);
    assert!(r5.err.contains("not found in file"), "{}", r5.err);
}

#[test]
fn t20_extract_layer_targeted() {
    let d = tmpdir("exlayer");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 3, 4, 0);
    let out = d.join("l1.gguf");
    let r = ef(&d, &["extract", &f.to_string_lossy(), "--layer", "1", "--expert", "0,2", "-o", &out.to_string_lossy(), "--json", "--spot-all"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let g = GgufFile::open(&out).unwrap();
    assert_eq!(g.tensor("blk.1.ffn_gate_exps.weight").unwrap().dims, vec![8, 4, 2]);
    assert_eq!(g.tensor("blk.0.ffn_gate_exps.weight").unwrap().dims, vec![8, 4, 4]);
    assert_eq!(g.tensor("blk.2.ffn_gate_exps.weight").unwrap().dims, vec![8, 4, 4]);
    let want: Vec<u8> = [0usize, 2].iter().flat_map(|e| expert_bytes(0, 1, *e as u64, 128)).collect();
    assert_eq!(g.read_tensor_bytes(g.tensor("blk.1.ffn_gate_exps.weight").unwrap()).unwrap(), want);
    let j = json_of(&first_json_obj(&r.out));
    assert_eq!(j.get("selection").unwrap().get("target_layer").unwrap().as_u64(), Some(1));
    // untouched non-target layers keep their metadata-consistent size -> expert_count removed (mixed 4/2/4)
    assert!(g.get("qwen3vlmoe.expert_count").is_none());
}

#[test]
fn t21_modify_journal_undo_tamper() {
    let d = tmpdir("mod");
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 1, 4, 0);
    let work = d.join("work.gguf");
    std::fs::copy(&f, &work).unwrap();
    let backups = d.join("backups");
    let (orig_sha, _) = expert_forge::ops::sha256_file(&work).unwrap();
    let patch = vec![0xABu8; 8];
    let hex: String = patch.iter().map(|b| format!("{b:02x}")).collect();
    let r = ef(&d, &["modify", &work.to_string_lossy(), "--tensor", "blk.0.ffn_gate_exps.weight", "--offset", "16", "--bytes", &hex, "--backup", &backups.to_string_lossy(), "--sha"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    // journal + backup landed under the --backup dir
    let jl = backups.join("work.expert-forge.journal.jsonl");
    assert!(jl.exists(), "journal at {}", jl.display());
    let jline = std::fs::read_to_string(&jl).unwrap();
    assert!(jline.contains("\"sha256_before\"") && jline.contains("\"target\":\"file\""), "PatchRecord family: {jline}");
    assert!(backups.join("work.expert-forge.journal.jsonl.d").exists(), "backup dir");
    // report evidence
    let rp = PathBuf::from(format!("{}.expert-forge.json", jl.display()));
    let rep = json_of(&std::fs::read_to_string(&rp).unwrap());
    assert_eq!(rep.get("schema").unwrap().as_str(), Some("expert-forge/v1"));
    assert_eq!(rep.get("journal").unwrap().get("method").unwrap().as_str(), Some("file-journal"));
    let rec = match rep.get("journal").unwrap().get("records").unwrap() { J::Arr(a) => a[0].clone(), _ => panic!() };
    assert_eq!(rec.get("sha256_after").unwrap().as_str(), Some(expert_forge::gguf_mmap::sha256_hex(&patch).as_str()));
    assert_eq!(rep.get("output").unwrap().get("sha256_before").unwrap().as_str(), Some(orig_sha.as_str()));
    let (now_sha, _) = expert_forge::ops::sha256_file(&work).unwrap();
    assert_ne!(now_sha, orig_sha, "patch must change the file");
    // TAMPER: outside edit of the patched region AFTER the backup exists
    {
        use std::io::{Seek, SeekFrom, Write};
        let g = GgufFile::open(&work).unwrap();
        let t = g.tensor("blk.0.ffn_gate_exps.weight").unwrap().clone();
        let mut file = std::fs::OpenOptions::new().write(true).open(&work).unwrap();
        file.seek(SeekFrom::Start(g.data_start() + t.offset + 16)).unwrap();
        file.write_all(&[0x5Au8; 8]).unwrap();
    }
    let r2 = ef(&d, &["undo", &jl.to_string_lossy(), "--file", &work.to_string_lossy(), "--sha", "--json"], &[]);
    assert_eq!(r2.code, 0, "{}\n{}", r2.out, r2.err);
    let j2 = json_of(&first_json_obj(&r2.out));
    assert_eq!(j2.get("journal").unwrap().get("method").unwrap().as_str(), Some("file-journal-undo"));
    assert_eq!(j2.get("selection").unwrap().get("tamper_mismatched_before_undo").unwrap().as_u64(), Some(1), "tamper must be flagged");
    assert_eq!(j2.get("selection").unwrap().get("records_undone").unwrap().as_u64(), Some(1));
    let restored = match j2.get("journal").unwrap().get("restored").unwrap() { J::Arr(a) => a[0].clone(), _ => panic!() };
    assert!(matches!(restored.get("byte_identity").unwrap(), J::Bool(true)));
    let (final_sha, _) = expert_forge::ops::sha256_file(&work).unwrap();
    assert_eq!(final_sha, orig_sha, "undo after tamper must restore the ORIGINAL byte-for-byte");
    assert!(r2.err.contains("RESULT status=ok op=undo"), "{}", r2.err);
    // undo with no file-target records -> usage error, journal untouched
    let empty = d.join("empty.journal.jsonl");
    std::fs::write(&empty, "").unwrap();
    let r3 = ef(&d, &["undo", &empty.to_string_lossy(), "--file", &work.to_string_lossy()], &[]);
    assert_eq!(r3.code, 2);
    assert!(r3.err.contains("no file-target records"), "{}", r3.err);
    let r4 = ef(&d, &["undo", &d.join("ghost.jsonl").to_string_lossy(), "--file", &work.to_string_lossy()], &[]);
    assert_eq!(r4.code, 2);
    assert!(!d.join("ghost.jsonl").exists(), "undo never fabricates a journal");
}

#[test]
fn t22_glue_streamed_journal_and_stage_bytes() {
    let d = tmpdir("glstream");
    let base = packed_fixture(&d, "base.gguf", "qwen3vlmoe", 2, 4, 0);
    let donor = packed_fixture(&d, "donor.gguf", "qwen3vlmoe", 2, 4, 100);
    let out = d.join("g.gguf");
    let r = ef(&d, &["glue", &base.to_string_lossy(), &donor.to_string_lossy(), "--expert", "1", "-o", &out.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}\n{}", r.out, r.err);
    let j = json_of(&first_json_obj(&r.out));
    let jj = j.get("journal").unwrap();
    assert_eq!(jj.get("method").unwrap().as_str(), Some("repack"));
    assert_eq!(j.get("selection").unwrap().get("staging").unwrap().as_str(), Some("streamed"));
    let pj = jj.get("patch_journal").expect("streamed glue must journal its slices");
    let jpath = PathBuf::from(pj.get("path").unwrap().as_str().unwrap());
    assert!(jpath.exists());
    let recs = match pj.get("records").unwrap() { J::Arr(a) => a.clone(), _ => panic!() };
    assert_eq!(recs.len(), 6);
    // streamed: repack digest is pre-patch, output digest is post-patch — they must differ
    let pre = jj.get("gguf_repack").unwrap().get("output_sha256").unwrap().as_str().unwrap().to_string();
    let post = j.get("output").unwrap().get("sha256").unwrap().as_str().unwrap().to_string();
    assert_ne!(pre, post, "gate covers pre-patch; final sha recomputed after patches");
    let g = GgufFile::open(&out).unwrap();
    let gate = g.read_tensor_bytes(g.tensor("blk.0.ffn_gate_exps.weight").unwrap()).unwrap();
    let want: Vec<u8> = [0u64, 1, 2, 3].iter().flat_map(|e| if *e == 1 { expert_bytes(100, 0, 1, 128) } else { expert_bytes(0, 0, *e, 128) }).collect();
    assert_eq!(gate, want);
    // glue is now UNDOABLE: replaying its journal restores base slices
    let r2 = ef(&d, &["undo", &jpath.to_string_lossy(), "--file", &out.to_string_lossy(), "--json"], &[]);
    assert_eq!(r2.code, 0, "{}\n{}", r2.out, r2.err);
    let g2 = GgufFile::open(&out).unwrap();
    let back = g2.read_tensor_bytes(g2.tensor("blk.0.ffn_gate_exps.weight").unwrap()).unwrap();
    let basewant: Vec<u8> = (0..4u64).flat_map(|e| expert_bytes(0, 0, e, 128)).collect();
    assert_eq!(back, basewant, "glue undo restores base slices");
    // --stage-bytes keeps the 0.1 fallback (no journal, bytes staging)
    let out2 = d.join("g2.gguf");
    let r3 = ef(&d, &["glue", &base.to_string_lossy(), &donor.to_string_lossy(), "--expert", "1", "--stage-bytes", "-o", &out2.to_string_lossy(), "--json"], &[]);
    assert_eq!(r3.code, 0, "{}\n{}", r3.out, r3.err);
    assert!(!PathBuf::from(format!("{}.glue.journal.jsonl", out2.display())).exists(), "staged mode writes no journal");
    let j3 = json_of(&first_json_obj(&r3.out));
    assert!(j3.get("journal").unwrap().get("patch_journal").is_none());
    let g3 = GgufFile::open(&out2).unwrap();
    assert_eq!(g3.read_tensor_bytes(g3.tensor("blk.0.ffn_gate_exps.weight").unwrap()).unwrap(), want);
}

#[test]
fn t23_inventory_addressable_per_layer() {
    let d = tmpdir("addr");
    let sp = split_fixture(&d, "s.gguf", "qwen3vlmoe", 2, 3, 0);
    let r = ef(&d, &["inventory", &sp.to_string_lossy(), "--json"], &[]);
    assert_eq!(r.code, 0, "{}", r.err);
    let j = json_of(&first_json_obj(&r.out));
    let layers = match j.get("census").unwrap().get("layers").unwrap() { J::Arr(a) => a.clone(), _ => panic!() };
    assert_eq!(layers.len(), 2);
    assert_eq!(layers[0].get("key").unwrap().as_str(), Some("blk.0"));
    assert_eq!(layers[1].get("key").unwrap().as_str(), Some("blk.1"));
    let gate = match &layers[1].get("roles").unwrap() {
        J::Arr(rs) => rs.iter().find(|x| x.get("role").unwrap().as_str() == Some("gate")).unwrap().clone(),
        _ => panic!(),
    };
    assert_eq!(gate.get("name_pattern").unwrap().as_str(), Some("blk.1.ffn_gate_exps.{expert}.weight"));
    let pk = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 1, 4, 0);
    let r2 = ef(&d, &["inventory", &pk.to_string_lossy(), "--json"], &[]);
    let j2 = json_of(&first_json_obj(&r2.out));
    let l0 = match j2.get("census").unwrap().get("layers").unwrap() { J::Arr(a) => a[0].clone(), _ => panic!() };
    let gate2 = match l0.get("roles").unwrap() { J::Arr(rs) => rs.iter().find(|x| x.get("role").unwrap().as_str() == Some("gate")).unwrap().clone(), _ => panic!() };
    assert_eq!(gate2.get("name_pattern").unwrap(), &J::Null, "packed has no per-expert name template — not guessed");
}

#[test]
fn t24_energy_report_shape() {
    let d = tmpdir("en2");
    let bs = fake_boxstate(&d);
    let f = packed_fixture(&d, "p.gguf", "qwen3vlmoe", 1, 4, 0);
    let out = d.join("e.gguf");
    let rn = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "2", "-o", &out.to_string_lossy(), "--energy", "--no-report"], &[("EXPERT_FORGE_BOX_STATE", bs.to_str().unwrap())]);
    assert_eq!(rn.code, 2, "--energy + --no-report must refuse honestly:\n{}\n{}", rn.out, rn.err);
    assert!(rn.err.contains("no report file"), "{}", rn.err);
    let r2 = ef(&d, &["extract", &f.to_string_lossy(), "--expert", "2", "-o", &out.to_string_lossy(), "--energy", "--json"], &[("EXPERT_FORGE_BOX_STATE", bs.to_str().unwrap())]);
    assert_eq!(r2.code, 0, "{}\n{}", r2.out, r2.err);
    let rp2 = d.join("e.gguf.expert-forge.json");
    let j2 = json_of(&std::fs::read_to_string(&rp2).unwrap());
    assert_energy_shape(&j2);
    assert!(r2.out.contains("wall_joules_total:1.750"), "{}", r2.out);
    assert!(r2.out.contains("largest_rail=VDD_GPU:1.500"), "{}", r2.out);
    assert!(r2.out.contains("energy=joules_total:1.750"), "compat token stays: {}", r2.out);
}

fn assert_energy_shape(j: &J) {
    let e = j.get("energy").unwrap();
    assert_ne!(e, &J::Null, "energy must be merged");
    let rails = match e.get("rails").unwrap() { J::Arr(a) => a.clone(), _ => panic!("rails array") };
    assert_eq!(rails.len(), 2);
    for row in rails.iter() {
        assert!(row.get("label").unwrap().as_str().unwrap().contains("may overlap"), "per-rail label");
        assert!(row.get("rail").unwrap().as_str().is_some());
        assert!(row.get("joules").unwrap().as_f64().is_some());
    }
    assert_eq!(e.get("wall_joules_total").unwrap().as_f64(), Some(1.75));
    assert!(e.get("wall_joules_total_note").unwrap().as_str().unwrap().contains("NOT energy-per-operation"));
    assert_eq!(e.get("joules_total").unwrap().as_f64(), Some(1.75), "compat alias");
    let big = e.get("largest_rail").unwrap();
    assert_eq!(big.get("rail").unwrap().as_str(), Some("VDD_GPU"));
    assert_eq!(big.get("joules").unwrap().as_f64(), Some(1.5));
}

