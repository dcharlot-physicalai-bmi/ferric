//! Regenerates the text stamp goldens from the contract rules. Not a model output.

use ferric_accept::{hex, repo_root, sha256};
use serde_json::Value;

const ENVELOPE: &str = "ferromorphic-episode 2\nversion 2\nepoch 1\ndt_num_ns 5000000\ndt_den 3\ndt_bits 3f5b4e81b4e81b4f\nperiod_num_ns 100000000\nperiod_den 3\norigin_ns 0\nepisode_nonce 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\n";
const S: u32 = 20;

fn fixture(name: &str) -> Value {
    let path = repo_root().join("docs/acceptance/contracts/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn digest(text: &str) -> String {
    hex(&sha256(text.as_bytes()))
}

fn binding_sha(chunk: &Value) -> String {
    let text = format!(
        "ferromorphic-chunk-binding 1\nenvelope_sha256 {}\nepoch {}\nchunk_index {}\nt0_num_ns {}\nt0_den {}\nperiod_num_ns {}\nperiod_den {}\nn_action_steps {}\nchunk_sha256 {}\n",
        digest(ENVELOPE),
        chunk["epoch"],
        chunk["chunk_index"],
        chunk["t0_num_ns"],
        chunk["t0_den"],
        chunk["period_num_ns"],
        chunk["period_den"],
        chunk["n_action_steps"],
        chunk["digest_sha256"].as_str().unwrap(),
    );
    digest(&text)
}

fn stamp_line(binding: &str, chunk: u64, action: u32, substep: u32, hold: &str) -> String {
    format!("stamp {binding} {chunk} {action} {substep} {hold}\n")
}

fn lines_sha(lines: &[String]) -> String {
    digest(&lines.concat())
}

/// `t0 + n * period <= t`, checked in u128. Times are nanosecond rationals.
fn stale(t0_num: u128, t0_den: u128, n: u128, period_num: u128, period_den: u128, t_num: u128, t_den: u128) -> bool {
    let end_num = t0_num
        .checked_mul(period_den)
        .and_then(|v| {
            n.checked_mul(period_num)
                .and_then(|w| w.checked_mul(t0_den))
                .and_then(|w| v.checked_add(w))
        })
        .unwrap();
    let end_den = t0_den.checked_mul(period_den).unwrap();
    // end_num/end_den <= t_num/t_den
    end_num.checked_mul(t_den).unwrap() <= t_num.checked_mul(end_den).unwrap()
}

fn before(t0_num: u128, t0_den: u128, t_num: u128, t_den: u128) -> bool {
    t0_num.checked_mul(t_den).unwrap() < t_num.checked_mul(t0_den).unwrap()
}

#[test]
fn stamp_lines_regenerate_from_the_sequence_fixture() {
    assert_eq!(digest(ENVELOPE), "4463c0471d8d4bb0451d3170e9a9dcd337662679225639345427f450b380b6ba");
    let seq = fixture("smolvla-chunk-v3-sequence.json");
    let chunks = seq["chunks"].as_array().unwrap();
    let b0 = binding_sha(&chunks[0]);
    let b1 = binding_sha(&chunks[1]);
    let mut lines = Vec::new();
    for sub in 0..S {
        lines.push(stamp_line(&b0, 0, 0, sub, "none"));
    }
    for sub in 0..S {
        lines.push(stamp_line(&b1, 1, 0, sub, "none"));
    }
    for sub in 0..S {
        lines.push(stamp_line(&b1, 1, 0, sub, "exhausted"));
    }
    let golden = fixture("smolvla-stamp-lines-v1.json");
    let want: Vec<String> = golden["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| format!("{}\n", v.as_str().unwrap()))
        .collect();
    assert_eq!(lines, want);
    assert_eq!(lines.len(), 60);
    assert_eq!(lines.concat().len(), golden["byte_length"].as_u64().unwrap() as usize);
    assert_eq!(lines_sha(&lines), golden["stamp_lines_sha256"].as_str().unwrap());
    assert_eq!(b0, golden["binding_sha256"]["0"].as_str().unwrap());
    assert_eq!(b1, golden["binding_sha256"]["1"].as_str().unwrap());
}

#[test]
fn stamp_vectors_regenerate_from_the_text_rules() {
    let seq = fixture("smolvla-chunk-v3-sequence.json");
    let b0 = binding_sha(&seq["chunks"][0]);
    let b1 = binding_sha(&seq["chunks"][1]);

    let none = fixture("smolvla-stamp-vector-nobinding.json");
    assert_eq!(none["expected_error"], "NoBinding");
    assert_eq!(none["stamp_line_emitted"], false);
    assert!(none["accepted_bindings"].as_array().unwrap().is_empty());

    let late = fixture("smolvla-stamp-vector-late.json");
    assert!(before(0, 1, 100_000_000, 3));
    assert_eq!(late["expected_error"], "Late");
    assert_eq!(late["t0_num_ns"], 0);
    assert_eq!(late["previous_t0_num_ns"], 100_000_000);

    let repeated = fixture("smolvla-stamp-vector-repeated-t0.json");
    assert_eq!(repeated["t0_num_ns"], repeated["previous_t0_num_ns"]);
    assert_eq!(repeated["t0_den"], repeated["previous_t0_den"]);
    assert_eq!(repeated["expected_error"], "RepeatedT0");

    let stale_v = fixture("smolvla-stamp-vector-stale.json");
    assert!(stale(0, 1, 1, 100_000_000, 3, 100_000_000, 3));
    // Exact equality: the end time equals plant time.
    assert_eq!(stale_v["equality"], true);
    assert_eq!(stale_v["expected_error"], "Stale");
    let stale_line = stamp_line(&b0, 0, 0, 0, "stale");
    assert_eq!(stale_v["stamp_line"], stale_line.trim_end_matches('\n'));
    assert_eq!(stale_v["stamp_lines_sha256"], digest(&stale_line));

    let both = fixture("smolvla-stamp-vector-late-before-stale.json");
    assert!(before(0, 1, 100_000_000, 3));
    assert!(stale(0, 1, 1, 100_000_000, 3, 100_000_000, 3));
    assert_eq!(both["also_stale"], true);
    assert_eq!(both["expected_error"], "Late");

    let partial = fixture("smolvla-stamp-vector-partial.json");
    let binding = partial["binding_text"].as_str().unwrap();
    let binding_hash = digest(binding);
    assert_eq!(partial["binding_sha256"], binding_hash);
    // plant time 105000000/3, t0 0, period 100000000/3. floor = 1.
    let start_action = 1u32;
    assert_eq!(partial["start_action_index"], start_action);
    assert!(!stale(0, 1, 2, 100_000_000, 3, 105_000_000, 3));
    let mut lines = Vec::new();
    for sub in 1..S {
        lines.push(stamp_line(&binding_hash, 0, start_action, sub, "none"));
    }
    let want: Vec<String> = partial["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| format!("{}\n", v.as_str().unwrap()))
        .collect();
    assert_eq!(lines, want);
    assert_eq!(lines_sha(&lines), partial["stamp_lines_sha256"].as_str().unwrap());
    assert!(lines.iter().all(|line| !line.contains(" 0 0 ") && line.contains(" 0 1 ")));

    let exhausted = fixture("smolvla-stamp-vector-exhausted.json");
    let mut lines = Vec::new();
    for sub in 0..S {
        lines.push(stamp_line(&b1, 1, 0, sub, "exhausted"));
    }
    let want: Vec<String> = exhausted["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| format!("{}\n", v.as_str().unwrap()))
        .collect();
    assert_eq!(lines, want);
    assert_eq!(lines_sha(&lines), exhausted["stamp_lines_sha256"].as_str().unwrap());

    let nonce = fixture("smolvla-stamp-vector-nonce.json");
    assert_ne!(nonce["previous_nonce"], nonce["episode_nonce"]);
    assert_eq!(nonce["expected_error"], "NoBinding");
    assert_eq!(nonce["stamp_line_emitted"], false);

    let range = fixture("smolvla-stamp-vector-range.json");
    let n = range["n_action_steps"].as_u64().unwrap() as u32;
    let s = range["S"].as_u64().unwrap() as u32;
    for case in range["cases"].as_array().unwrap() {
        let line = case["line"].as_str().unwrap();
        let parts: Vec<&str> = line.split(' ').collect();
        assert_eq!(parts.len(), 6);
        assert_eq!(parts[0], "stamp");
        let action: u32 = parts[3].parse().unwrap();
        let sub: u32 = parts[4].parse().unwrap();
        let err = if action >= n {
            "ActionIndex"
        } else if sub >= s {
            "SubstepIndex"
        } else {
            "ok"
        };
        assert_eq!(case["expected_error"], err);
    }
}
