//! `expert-forge/v1` report assembly plus the witness integrations:
//! box-state energy labels, quilt-cell/v1 envelopes (fleet-cell) and
//! hash-chained tape records byte-compatible with the unoq-witness
//! `tape.py` / `verify_tape.py` semantics (fleet-cell's tape module is the
//! Rust twin of that format).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fleet_cell::cell;
use fleet_cell::json::Value as J;

use crate::ops::{ForgeError, ForgeResult, OpOutcome};
use crate::{SCHEMA, VERSION};

/// Current UTC time as `YYYY-MM-DDTHH:MM:SSZ` (proleptic Gregorian, days-from-
/// epoch civil algorithm — no chrono, this is a family zero-dep crate).
pub fn utc_now() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("{}Z", civil(secs))
}

fn civil(secs: u64) -> String {
    let days = (secs / 86400) as i64;
    let sod = secs % 86400;
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = (yoe as i64 + era * 400) + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}", sod / 3600, (sod / 60) % 60, sod % 60)
}

/// Assemble the top-level `expert-forge/v1` report from an op outcome.
///
/// `schema` is the first key (family convention). The `energy` field is a
/// placeholder null here — the `--energy` wrapper merges real joules into the
/// report file afterwards (see [`add_energy`]).
pub fn assemble(outcome: &OpOutcome, started_utc: &str, started: &Instant, argv: &[String], extra: Vec<(&'static str, J)>) -> J {
    let mut pairs = vec![
        ("schema".to_string(), J::Str(SCHEMA.into())),
        ("tool".to_string(), J::obj(vec![("name", J::Str("expert-forge".into())), ("version", J::Str(VERSION.into()))])),
        ("op".to_string(), J::Str(outcome.op.into())),
        ("command".to_string(), J::Arr(argv.iter().map(|a| J::Str(a.clone())).collect())),
        ("started_utc".to_string(), J::Str(started_utc.into())),
        ("elapsed_ms".to_string(), J::num_u(started.elapsed().as_millis() as u64)),
        ("inputs".to_string(), J::Arr(outcome.inputs.clone())),
        ("selection".to_string(), outcome.selection.clone()),
        ("output".to_string(), outcome.output.clone()),
        ("journal".to_string(), outcome.journal.clone()),
        ("honesty".to_string(), J::Arr(outcome.honesty.iter().map(|s| J::Str(s.clone())).collect())),
        ("energy".to_string(), J::Null),
    ];
    pairs.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v)));
    J::Obj(pairs)
}

/// Serialize a report the way it lives on disk (pretty, trailing newline).
/// The report's `payload_sha256` in cells/tapes is the sha256 of these exact
/// bytes.
pub fn report_text(report: &J) -> String {
    let mut t = report.pretty();
    t.push('\n');
    t
}

/// Write the report file, returning its bytes.
pub fn write_report_file(report: &J, path: &Path) -> ForgeResult<String> {
    let text = report_text(report);
    fs::write(path, &text).map_err(|e| ForgeError::Witness(format!("{}: {e}", path.display())))?;
    Ok(text)
}

/// Default report path for an op output: `<output>.expert-forge.json`.
pub fn default_report_path(output: Option<&Path>) -> Option<PathBuf> {
    output.map(|o| {
        let mut s = o.as_os_str().to_os_string();
        s.push(".expert-forge.json");
        PathBuf::from(s)
    })
}

/// Default cell envelope path: `<report>.cell.json` next to the report.
pub fn default_cell_path(report_path: &Path) -> PathBuf {
    let mut s = report_path.as_os_str().to_os_string();
    s.push(".cell.json");
    PathBuf::from(s)
}

/// Locate the box-state binary: `EXPERT_FORGE_BOX_STATE`, then
/// `~/fleet-handoff/bin/box-state`, then PATH.
pub fn find_boxstate() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("EXPERT_FORGE_BOX_STATE") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(h) = std::env::var("HOME") {
        let pb = PathBuf::from(h).join("fleet-handoff/bin/box-state");
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(paths) = std::env::var("PATH") {
        for d in paths.split(':') {
            let pb = PathBuf::from(d).join("box-state");
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    None
}

/// Parse `box-state energy` RESULT lines into the report's `energy` object.
pub fn parse_energy(stdout: &str) -> J {
    let mut rails: BTreeMap<String, f64> = BTreeMap::new();
    let mut wall_s: Option<f64> = None;
    let mut samples: Option<u64> = None;
    let mut rails_detected: Option<u64> = None;
    let mut mean_total_w: Option<f64> = None;
    let mut before = String::new();
    let mut after = String::new();
    for line in stdout.lines() {
        let Some(rest) = line.strip_prefix("RESULT ") else { continue };
        if let Some(r) = rest.strip_prefix("rail=") {
            let mut it = r.split_whitespace();
            if let (Some(name), Some(j)) = (it.next(), it.next().and_then(|x| x.strip_prefix("joules=")).and_then(|x| x.parse::<f64>().ok())) {
                rails.insert(name.to_string(), j);
            }
        } else if rest.starts_with("cmd=") {
            wall_s = field(rest, "wall_s=");
            samples = field_u(rest, "samples=");
        } else if let Some(r) = rest.strip_prefix("rails=") {
            rails_detected = r.trim().parse().ok();
        } else if let Some(r) = rest.strip_prefix("mean_total_w=") {
            mean_total_w = r.trim().parse().ok();
        } else if let Some(r) = rest.strip_prefix("before: ") {
            before = r.to_string();
        } else if let Some(r) = rest.strip_prefix("after:  ").or_else(|| rest.strip_prefix("after: ")) {
            after = r.to_string();
        }
    }
    let total: f64 = rails.values().sum();
    // 0.2.0 honesty fix (prune-demo §6): the rails a `box-state energy` run
    // reports OVERLAP (e.g. an ina238 bus rail also carries what a SoC rail
    // counts), so their sum is NOT energy-per-operation — it is the rail sum
    // over the op's wall window. Report it under an explicit label, keep the
    // per-rail integrals first-class, and name the largest single rail as the
    // quotable attribution figure.
    let largest = rails.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let rail_rows = |label: bool| {
        J::Arr(
            rails
                .iter()
                .map(|(k, v)| {
                    let mut p: Vec<(String, J)> = vec![("rail".to_string(), J::Str(k.clone())), ("joules".to_string(), J::num_f(*v))];
                    if label {
                        p.push(("label".to_string(), J::Str("rail integral over the op's wall window (rails may overlap; do not sum)".into())));
                    }
                    J::Obj(p)
                })
                .collect(),
        )
    };
    J::obj(vec![
        ("source", J::Str("box-state energy (hwmon rail sampling around the whole expert-forge run)".into())),
        ("rails", rail_rows(true)),
        ("joules_by_rail", rail_rows(false)),
        ("wall_joules_total", J::num_f(total)),
        ("wall_joules_total_note", J::Str("naive sum of ALL rail integrals over the run window; overlapping bus rails double-count, so this is NOT energy-per-operation — quote a single rail (largest_rail) for attribution".into())),
        ("joules_total", J::num_f(total)),
        ("joules_total_note", J::Str("compat alias of wall_joules_total (same number, same caveat)".into())),
        ("largest_rail", largest.map(|(k, v)| J::obj(vec![("rail", J::Str(k.clone())), ("joules", J::num_f(*v)), ("label", J::Str("single-rail integral — the honest per-op figure".into()))])).unwrap_or(J::Null)),
        ("rails_detected", rails_detected.map(J::num_u).unwrap_or(J::Null)),
        ("samples", samples.map(J::num_u).unwrap_or(J::Null)),
        ("wall_s", wall_s.map(J::num_f).unwrap_or(J::Null)),
        ("mean_total_w", mean_total_w.map(J::num_f).unwrap_or(J::Null)),
        ("box_before", J::Str(before)),
        ("box_after", J::Str(after)),        ("label", J::Str("joules cover the ENTIRE operation (file hashing, repack, gate) on this box; rails can overlap, prefer per-rail values for attribution".into())),
    ])
}

fn field(rest: &str, key: &str) -> Option<f64> {
    rest.split_whitespace().find_map(|w| w.strip_prefix(key)).and_then(|v| v.parse().ok())
}

fn field_u(rest: &str, key: &str) -> Option<u64> {
    rest.split_whitespace().find_map(|w| w.strip_prefix(key)).and_then(|v| v.parse().ok())
}

/// Merge an energy block into an already-written report (used by the outer
/// `--energy` wrapper after the inner run finished).
pub fn add_energy(report: &J, energy: J) -> J {
    let mut pairs = match report {
        J::Obj(m) => m.clone(),
        other => return other.clone(),
    };
    if let Some(slot) = pairs.iter_mut().find(|(k, _)| k == "energy") {
        slot.1 = energy;
    } else {
        pairs.push(("energy".into(), energy));
    }
    J::Obj(pairs)
}

/// Read the box-state label snapshot (for the thermal precheck and the cell
/// `box` field). Returns the raw label string or None.
pub fn boxstate_label() -> Option<String> {
    let bs = find_boxstate()?;
    let out = Command::new(bs).arg("label").stdout(Stdio::piped()).spawn().ok()?.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

/// Thermal precheck from `box-state label` (`tj-thermal(tzN)=NN.NC`); refuses
/// with exit 3 at/above `max_c`. Missing box-state is recorded honestly as
/// unchecked rather than assumed cool.
pub fn thermal_precheck(max_c: f64) -> ForgeResult<J> {
    match boxstate_label() {
        Some(label) => {
            let mut best: Option<f64> = None;
            for w in label.split_whitespace() {
                if let Some(v) = w.strip_prefix("tj-thermal(").and_then(|r| r.rsplit('=').next()).and_then(|r| r.strip_suffix('C')) {
                    if let Ok(v) = v.parse::<f64>() {
                        best = Some(best.map_or(v, |b: f64| b.max(v)));
                    }
                }
            }
            match best {
                Some(v) if v >= max_c => Err(ForgeError::Refused(format!("thermal precheck: tj-thermal {v:.1}C >= limit {max_c:.1}C (wait or raise --max-temp deliberately)"))),
                Some(v) => Ok(J::obj(vec![
                    ("checked", J::Bool(true)),
                    ("tj_thermal_c", J::num_f(v)),
                    ("limit_c", J::num_f(max_c)),
                    ("source", J::Str("box-state label".into())),
                ])),
                None => Ok(J::obj(vec![
                    ("checked", J::Bool(false)),
                    ("note", J::Str("box-state label found but no tj-thermal field parsed".into())),
                ])),
            }
        }
        None => Ok(J::obj(vec![
            ("checked", J::Bool(false)),
            ("note", J::Str("no box-state binary found; thermal precheck skipped (this op ran blind to die temperature)".into())),
        ])),
    }
}

/// Resolve the cell `box` label like fleet-cell ingest does: explicit label,
/// else the box-state label snapshot, else a marker.
pub fn resolve_box_label(override_label: Option<&str>) -> String {
    if let Some(b) = override_label {
        return cell::slug(b);
    }
    match boxstate_label() {
        Some(l) => cell::slug(&l.replace(' ', ",")),
        None => "box-state-unavailable".to_string(),
    }
}

/// Run this same command wrapped in `box-state energy`. The inner process
/// carries `EXPERT_FORGE_ENERGY_INNER=1` so it skips the witness steps (the
/// wrapper adds them AFTER merging joules into the report file, so every
/// tape/cell entry contains the final energy-labeled report).
pub struct EnergyRun {
    /// Inner exit code.
    pub exit: i32,
    /// Captured combined stdout (child output + box-state RESULT lines).
    pub stdout: String,
    /// Parsed energy block.
    pub energy: J,
}

/// Spawn the wrapper. `args` must already exclude `--energy`.
pub fn run_energy_wrapped(boxstate: &Path, interval_ms: u64, exe: &Path, args: &[String]) -> ForgeResult<EnergyRun> {
    let out = Command::new(boxstate)
        .arg("energy")
        .arg("--interval-ms")
        .arg(interval_ms.to_string())
        .arg("--")
        .arg(exe)
        .args(args)
        .env("EXPERT_FORGE_ENERGY_INNER", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| ForgeError::Usage(format!("spawn {}: {e}", boxstate.display())))?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let exit = out.status.code().unwrap_or(if out.status.success() { 0 } else { 2 });
    let energy = parse_energy(&stdout);
    Ok(EnergyRun { exit, stdout, energy })
}

/// True when this process is the inner run of an `--energy` wrapper.
pub fn is_energy_inner() -> bool {
    std::env::var("EXPERT_FORGE_ENERGY_INNER").is_ok()
}

/// Build the quilt-cell/v1 envelope for a report (fleet-cell sniffer override,
/// since `expert-forge/v1` is a new artifact class; the cell address anchors
/// on the output digest, falling back to the payload digest).
pub fn build_envelope(report: &J, report_sha: &str, argv: &[String], box_label: &str, exit: u64, ts_token: &str) -> J {
    let machine = cell::hostname();
    let sniffed = cell::sniff_override(SCHEMA, report, report_sha);
    let command: Vec<String> = argv.to_vec();
    cell::envelope(
        &sniffed.address,
        &sniffed.kind,
        SCHEMA,
        report_sha,
        report,
        exit,
        &command,
        box_label,
        &machine,
        ts_token,
        &sniffed.trace,
        "expert-forge",
    )
}

/// Emit the cell envelope file next to the report.
pub fn emit_cell(envelope: &J, path: &Path) -> ForgeResult<()> {
    let mut t = envelope.pretty();
    t.push('\n');
    fs::write(path, t).map_err(|e| ForgeError::Witness(format!("cell {}: {e}", path.display())))?;
    Ok(())
}

/// Append the report to a hash-chained tape as a fleet-cell measurement
/// record (tape.py-compatible chain). Payload embeds when its canonical JSON
/// is within fleet-cell's `EMBED_MAX`; oversized reports ride as
/// `payload_ref` artifact files in `<tape dir>/artifacts/`.
///
/// Returns `(record_sha256, seq, embedded_or_ref)`.
pub fn append_tape(
    tape: &Path,
    envelope: &J,
    report: &J,
    report_text: &str,
    report_sha: &str,
    ts_token: &str,
) -> ForgeResult<(String, u64, &'static str)> {
    fleet_cell::tape::ensure_parent(tape).map_err(ForgeError::Witness)?;
    let canon_len = report.canonical().len();
    let (key, val, how) = if canon_len <= cell::EMBED_MAX {
        ("payload".to_string(), report.clone(), "embedded")
    } else {
        let dir = tape.parent().unwrap_or_else(|| Path::new(".")).join("artifacts");
        fs::create_dir_all(&dir).map_err(|e| ForgeError::Witness(format!("artifacts {}: {e}", dir.display())))?;
        let ap = dir.join(format!("expert-forge-{}.json", &report_sha[..12]));
        fs::write(&ap, report_text).map_err(|e| ForgeError::Witness(format!("artifact {}: {e}", ap.display())))?;
        ("payload_ref".to_string(), J::Str(rel_to(tape, &ap)), "payload_ref")
    };
    let m = cell::measurement(envelope, (key.as_str(), &val));
    let (rec, _lineno) = fleet_cell::tape::append_record(tape, ts_token.to_string(), &m).map_err(ForgeError::Witness)?;
    let sha = rec.get("sha256").and_then(|v| v.as_str()).unwrap_or_default().to_string();
    let seq = rec.get("seq").and_then(|v| v.as_u64()).unwrap_or(0);
    Ok((sha, seq, how))
}

fn rel_to(tape: &Path, artifact: &Path) -> String {
    let td = tape.parent().unwrap_or_else(|| Path::new("."));
    match artifact.strip_prefix(td) {
        Ok(r) => r.display().to_string(),
        Err(_) => artifact.display().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates_known_points() {
        assert_eq!(civil(0), "1970-01-01T00:00:00");
        assert_eq!(civil(951782400), "2000-02-29T00:00:00"); // leap day
        assert_eq!(civil(1700000000), "2023-11-14T22:13:20");
        let now = utc_now();
        assert_eq!(now.len(), 20, "{now}");
        assert!(now.as_bytes()[4] == b'-' && now.ends_with('Z'), "{now}");
    }

    #[test]
    fn energy_parse_sample() {
        let text = "RESULT cmd=[\"x\"] exit=Some(0) wall_s=1.234 samples=24\nRESULT rail=VDD_GPU joules=5.500\nRESULT rail=VDD_CPU joules=2.250\nRESULT rails=2\nRESULT mean_total_w=6.31\nRESULT before: load=7.6 tj-thermal(tz0)=53.0C\nRESULT after:  load=7.9 tj-thermal(tz0)=54.1C\n";
        let e = parse_energy(text);
        assert_eq!(e.get("joules_total").and_then(|v| v.as_f64()), Some(7.75));
        assert_eq!(e.get("wall_joules_total").and_then(|v| v.as_f64()), Some(7.75));
        assert!(e.get("wall_joules_total_note").unwrap().as_str().unwrap().contains("overlapping"));
        assert_eq!(e.get("rails_detected").and_then(|v| v.as_u64()), Some(2));
        let rails = e.get("joules_by_rail").unwrap();
        match rails {
            J::Arr(a) => assert_eq!(a.len(), 2),
            _ => panic!("rails not array"),
        }
        // 0.2.0: explicit per-rail labeled array + named largest rail
        match e.get("rails").unwrap() {
            J::Arr(a) => {
                assert_eq!(a.len(), 2);
                assert!(a[0].get("label").unwrap().as_str().unwrap().contains("may overlap"));
                assert_eq!(a[0].get("rail").unwrap().as_str(), Some("VDD_CPU"));
            }
            _ => panic!("rails not array"),
        }
        let big = e.get("largest_rail").unwrap();
        assert_eq!(big.get("rail").unwrap().as_str(), Some("VDD_GPU"));
        assert_eq!(big.get("joules").unwrap().as_f64(), Some(5.5));
        assert!(!e.get("box_after").unwrap().as_str().unwrap().is_empty());
    }


    #[test]
    fn add_energy_replaces_placeholder() {
        let r = J::obj(vec![("schema", J::Str(SCHEMA.into())), ("energy", J::Null)]);
        let r2 = add_energy(&r, J::num_f(3.5));
        assert_eq!(r2.get("energy").and_then(|v| v.as_f64()), Some(3.5));
        assert_eq!(r2.get("schema").and_then(|v| v.as_str()), Some(SCHEMA));
    }

    #[test]
    fn rel_to_prefers_tape_relative() {
        let t = Path::new("/d/tape/x.jsonl");
        assert_eq!(rel_to(t, Path::new("/d/tape/artifacts/a.json")), "artifacts/a.json");
        assert_eq!(rel_to(t, Path::new("/elsewhere/a.json")), "/elsewhere/a.json");
    }
}
