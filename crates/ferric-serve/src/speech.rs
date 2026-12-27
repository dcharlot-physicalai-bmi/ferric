//! **Speech to text from a folder**: Cohere Transcribe 2.0 ([`ferric_llama::cohere_asr`]) behind
//! `POST /v1/audio/transcriptions`, the request OpenAI's clients send. A [`FolderModel`], so the server around it
//! is [`crate::folder`]'s.
use crate::audio::{multipart, wav, Part};
use crate::folder::{FolderModel, Served};
use crate::write_json;
use ferric_core::Context;
use ferric_llama::cohere_asr::{CohereAsr, Transcript};
use serde_json::{json, Value};
use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;

const PATH: &str = "/v1/audio/transcriptions";

struct Speech(CohereAsr);

pub(crate) fn load(ctx: &Arc<Context>, dir: &Path) -> Result<Box<dyn FolderModel>, String> {
    let t = std::time::Instant::now();
    let m = CohereAsr::open(ctx, dir)?;
    // One short pass over a quiet tone, so that the first person does not wait for the kernels to be built.
    let tone: Vec<f32> = (0..m.cfg.sample_rate).map(|i| 1e-3 * (i as f32 * 0.17).sin()).collect();
    let (mel, frames) = m.mel(&tone);
    let memory = m.encode(&mel, frames, |_, _| {});
    let prompt = m.prompt("auto", &m.modes()[0])?;
    let mut w = m.begin(&memory);
    m.step(&mut w, &prompt, false);
    m.step(&mut w, &prompt[..1], false);
    let (held, file, in_place) = m.weights();
    eprintln!("ferric-serve: speech to text in {} languages, {:.1} GB of weights {}, {:.0} MB beside them, ready in {:.1}s", m.languages().len(),
              file as f64 / 1e9, if in_place { "used from the file's own pages" } else { "copied once from the file" }, held as f64 / 1e6, t.elapsed().as_secs_f64());
    Ok(Box::new(Speech(m)))
}

/// What a request asks for.
#[derive(Debug, PartialEq)]
struct Ask { language: String, mode: String, format: Format }
#[derive(Debug, PartialEq, Clone, Copy)]
enum Format { Json, Text, Verbose }

/// Read the fields beside the sound. What cannot be done is refused, not left out quietly.
fn ask(parts: &[Part], languages: &[String], modes: &[String]) -> Result<Ask, String> {
    let field = |n: &str| parts.iter().find(|p| p.name == n).map(|p| String::from_utf8_lossy(p.data).trim().to_string()).filter(|v| !v.is_empty());
    let format = match field("response_format").as_deref() {
        None | Some("json") => Format::Json,
        Some("text") => Format::Text,
        Some("verbose_json") => Format::Verbose,
        Some(f) => return Err(format!("response_format {f:?}: json, text and verbose_json are served")),
    };
    // "en", "EN" and "en-US" are the same to this model; no language, or `auto`, leaves it to the sound.
    let language = field("language").map_or("auto".into(), |l| l.to_lowercase().split(['-', '_']).next().unwrap_or("").to_string());
    if language != "auto" && !languages.contains(&language) {
        return Err(format!("language {:?}: this model writes {}, or auto", field("language").unwrap_or_default(), languages.join(", ")));
    }
    let mode = field("transcript_mode").unwrap_or_else(|| modes[0].clone());
    if !modes.contains(&mode) { return Err(format!("transcript_mode {mode:?}: this model knows {}", modes.join(" and "))); }
    if field("punctuation").is_some_and(|p| matches!(p.to_lowercase().as_str(), "false" | "0" | "no" | "off")) {
        return Err("punctuation: this model always writes it; there is no published way to ask it not to".into());
    }
    if field("stream").is_some_and(|s| s.eq_ignore_ascii_case("true")) { return Err("stream: the transcript is sent whole, when it is finished".into()); }
    if parts.iter().any(|p| p.name.starts_with("timestamp_granularities") && p.data == b"word") {
        return Err("timestamp_granularities: a time for every word is not served; verbose_json gives the times of the pieces a long recording is cut into".into());
    }
    Ok(Ask { language, mode, format })
}

fn answer(r: &Transcript, a: &Ask, secs: f64, name: &str, energy: Value) -> Value {
    if a.format != Format::Verbose { return json!({"text": r.text, "model": name, "energy": energy}); }
    let segments: Vec<Value> = r.segments.iter().enumerate().map(|(i, s)| {
        let mut v = json!({"id": i, "start": s.start, "end": s.end, "text": s.text, "tokens": s.tokens});
        if s.cut { v["incomplete"] = true.into(); }
        v
    }).collect();
    let written: usize = r.segments.iter().map(|s| s.tokens.len()).sum();
    json!({"task": "transcribe", "language": a.language, "duration": secs, "text": r.text, "segments": segments, "transcript_mode": a.mode,
           "usage": {"input_tokens": r.prompt_tokens, "output_tokens": written, "total_tokens": r.prompt_tokens + written}, "model": name, "energy": energy})
}

impl FolderModel for Speech {
    fn what(&self) -> &'static str { "turns speech into text" }
    fn answers(&self) -> &'static [(&'static str, &'static str)] {
        &[("POST /v1/audio/transcriptions", "multipart/form-data: `file`, a WAV; optional `language`, `transcript_mode`, `response_format`")]
    }
    fn answer(&self, at: &Served, method: &str, path: &str, body: &[u8], headers: &[(String, String)], s: &mut TcpStream) -> bool {
        if (method, path) != ("POST", PATH) { return false; }
        let no = |s: &mut TcpStream, m: String| { write_json(s, 400, &json!({"error": {"message": m, "type": "invalid_request_error"}})); true };
        let m = &self.0;
        let kind = headers.iter().find(|(k, _)| k == "content-type").map_or("", |(_, v)| v.as_str());
        if !kind.starts_with("multipart/form-data") { return no(s, "send the sound as multipart/form-data with a `file` field".into()); }
        let parts = match multipart(body, kind) { Ok(p) => p, Err(e) => return no(s, e) };
        let a = match ask(&parts, m.languages(), m.modes()) { Ok(a) => a, Err(e) => return no(s, e) };
        let Some(file) = parts.iter().find(|p| p.name == "file") else { return no(s, "no `file` field".into()) };
        let (sound, rate) = match wav(file.data) { Ok(w) => w, Err(e) => return no(s, format!("{}: {e}", file.filename.as_deref().unwrap_or("file"))) };
        let sound = ferric_llama::mimo_asr::resample(&sound, rate, m.cfg.sample_rate);
        let secs = sound.len() as f64 / m.cfg.sample_rate as f64;
        let ticket = at.energy.begin();
        let done = m.transcribe(&sound, &a.language, &a.mode, |p| {
            if p.cut { eprintln!("ferric-serve: the piece from {:.1}s to {:.1}s used all {} tokens it may and is not whole", p.start, p.end, p.tokens.len()); }
        });
        let r = match done { Ok(r) => r, Err(e) => return no(s, e) };
        let energy = at.energy.end(ticket, r.segments.iter().map(|s| s.tokens.len()).sum());
        if a.format == Format::Text {
            let b = format!("{}\n", r.text);
            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes());
            let _ = s.flush();
        } else {
            write_json(s, 200, &answer(&r, &a, secs, &at.name, json!(energy)));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_llama::cohere_asr::Segment;

    fn asked(fields: &[(&str, &str)]) -> Result<Ask, String> {
        let body: String = fields.iter().map(|(n, v)| format!("--b\r\nContent-Disposition: form-data; name=\"{n}\"\r\n\r\n{v}\r\n")).collect::<String>() + "--b--\r\n";
        let parts = multipart(body.as_bytes(), "multipart/form-data; boundary=b").unwrap();
        ask(&parts, &["en".to_string(), "ja".to_string()], &["verbatim".to_string(), "clean".to_string()])
    }

    #[test]
    fn a_request_says_language_and_manner_or_gets_the_usual_ones() {
        assert_eq!(asked(&[("file", "x")]).unwrap(), Ask { language: "auto".into(), mode: "verbatim".into(), format: Format::Json });
        assert_eq!(asked(&[("language", "en-US"), ("transcript_mode", "clean"), ("response_format", "text"), ("punctuation", "true"), ("stream", "false")]).unwrap(),
                   Ask { language: "en".into(), mode: "clean".into(), format: Format::Text });
        assert_eq!(asked(&[("language", "JA"), ("response_format", "verbose_json"), ("timestamp_granularities[]", "segment")]).unwrap().language, "ja");
        assert_eq!(asked(&[("language", "")]).unwrap().language, "auto");
    }

    #[test]
    fn what_cannot_be_done_is_refused_in_words() {
        for (f, says) in [(("language", "sv"), "en, ja, or auto"), (("transcript_mode", "poem"), "verbatim and clean"), (("response_format", "srt"), "verbose_json"),
                          (("punctuation", "false"), "always writes it"), (("timestamp_granularities[]", "word"), "not served"), (("stream", "true"), "sent whole")] {
            let e = asked(&[f]).unwrap_err();
            assert!(e.contains(says), "{f:?}: {e}");
        }
    }

    #[test]
    fn verbose_names_every_piece_and_one_that_is_not_whole() {
        let piece = |start, end, cut| Segment { start, end, text: "a".into(), tokens: vec![5, 6], cut };
        let r = Transcript { text: "a a".into(), segments: vec![piece(0.0, 31.8, false), piece(31.8, 40.0, true)], prompt_tokens: 12 };
        let mut a = Ask { language: "en".into(), mode: "clean".into(), format: Format::Verbose };
        let v = answer(&r, &a, 40.0, "ears", Value::Null);
        assert_eq!((&v["segments"][1]["start"], &v["segments"][1]["incomplete"], &v["segments"][0]["incomplete"]), (&json!(31.8), &json!(true), &Value::Null));
        assert_eq!((&v["usage"]["total_tokens"], &v["duration"], &v["model"]), (&json!(16), &json!(40.0), &json!("ears")));
        a.format = Format::Json;
        assert_eq!(answer(&r, &a, 40.0, "ears", Value::Null), json!({"text": "a a", "model": "ears", "energy": null}));
    }
}
