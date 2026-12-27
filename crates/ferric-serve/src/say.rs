//! **Text to speech from a folder**: Caramel 2 by Cloudy (<https://cloudy.so>, Apache License 2.0;
//! [`ferric_llama::caramel2`]) behind `POST /v1/audio/speech`, the request OpenAI's clients send. A [`FolderModel`], so the
//! server around it is [`crate::folder`]'s.
use crate::folder::{FolderModel, Served};
use crate::write_json;
use ferric_core::Context;
use ferric_llama::caramel2::{Ask, Caramel2, MOST_TAKES, SEED, STEPS, STEPS_LIVE, TONES};
use serde_json::{json, Map, Value};
use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;

struct Voice(Caramel2);

pub(crate) fn load(ctx: &Arc<Context>, dir: &Path) -> Result<Box<dyn FolderModel>, String> {
    let t = std::time::Instant::now();
    let m = Caramel2::open(ctx, dir)?;
    m.warm()?;
    let (held, file, in_place) = m.weights();
    eprintln!("ferric-serve: text to speech with the voices {}, {:.1} GB of weights {}, {:.0} MB beside them, ready in {:.1}s", m.voices().join(" and "), file as f64 / 1e9,
              if in_place { "used from the file's own pages" } else { "copied once from the file" }, held as f64 / 1e6, t.elapsed().as_secs_f64());
    Ok(Box::new(Voice(m)))
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum Format { Wav, Pcm }
impl Format {
    fn kind(self, rate: usize) -> String { match self { Format::Wav => "audio/wav".into(), Format::Pcm => format!("audio/pcm; rate={rate}; channels=1; bits=16") } }
    /// What comes before the samples. A sound still being made has no length, which a WAV says with the largest there is.
    fn head(self, rate: usize, samples: Option<usize>) -> Vec<u8> {
        if self == Format::Pcm { return Vec::new(); }
        let bytes = samples.map_or(u32::MAX, |n| (3 * n) as u32);
        let mut h = b"RIFF".to_vec();
        h.extend(bytes.saturating_add(36 + bytes % 2).to_le_bytes());
        h.extend(b"WAVEfmt ");
        for v in [16, 0x0001_0001, rate as u32, 3 * rate as u32, 3 | 24 << 16] { h.extend(v.to_le_bytes()); }
        h.extend(b"data");
        h.extend(bytes.to_le_bytes());
        h
    }
    /// 24 bits a sample in a WAV, as the model's makers write it; 16 otherwise.
    fn samples(self, sound: &[f32]) -> Vec<u8> {
        let to = |v: f32, most: f64| (v.clamp(-1.0, 1.0) as f64 * most).round_ties_even() as i32;
        match self {
            Format::Wav => sound.iter().flat_map(|v| { let [a, b, c, _] = to(*v, 8388607.0).to_le_bytes(); [a, b, c] }).collect(),
            Format::Pcm => sound.iter().flat_map(|v| (to(*v, 32767.0) as i16).to_le_bytes()).collect(),
        }
    }
}

/// What a request asks for.
#[derive(Debug, PartialEq)]
struct Wanted { text: String, voice: String, tone: String, seed: u64, steps: usize, best_of: usize, format: Format, stream: bool }

const FIELDS: [&str; 12] = ["input", "voice", "response_format", "tone", "seed", "steps", "best_of", "stream", "stream_format", "speed", "instructions", "model"];

/// Read a request. What cannot be done is refused, not left out quietly.
fn wanted(body: &[u8], voices: &[&str]) -> Result<Wanted, String> {
    let v: Map<String, Value> = serde_json::from_slice(body).map_err(|e| format!("send a JSON object with the text as `input`: {e}"))?;
    if let Some(k) = v.keys().find(|k| !FIELDS.contains(&&k[..])) { return Err(format!("{k}: not a field of this request; it takes {}", FIELDS.join(", "))); }
    let field = |k: &str| v.get(k).filter(|v| !v.is_null());
    let words = |k: &str| field(k).map(|v| v.as_str().map(String::from).ok_or_else(|| format!("{k} {v}: a string is read here"))).transpose();
    let number = |k: &str, or: u64| field(k).map_or(Ok(or), |v| v.as_u64().ok_or_else(|| format!("{k} {v}: a whole number is read here")));
    let truth = |k: &str| field(k).map_or(Ok(false), |v| v.as_bool().ok_or_else(|| format!("{k} {v}: true or false")));

    let text = words("input")?.ok_or("no `input`, the text to speak")?;
    if text.trim().is_empty() { return Err("input: there is no text to speak".into()); }
    let format = match words("response_format")?.as_deref() {
        None | Some("wav") => Format::Wav,
        Some("pcm") => Format::Pcm,
        Some(f) => return Err(format!("response_format {f:?}: wav (24 bits) and pcm (16 bits, 48,000 samples a second) are given")),
    };
    let voice = words("voice")?.unwrap_or_else(|| voices[0].into());
    if !voices.contains(&&voice[..]) { return Err(format!("voice {voice:?}: this model has {}, and learns no others", voices.join(" and "))); }
    let tone = words("tone")?.unwrap_or_else(|| TONES[0].0.into());
    let tones = TONES.map(|t| t.0).join(", ");
    if !TONES.iter().any(|t| t.0 == tone) { return Err(format!("tone {tone:?}: this model has {tones}")); }
    if field("speed").is_some_and(|s| s.as_f64() != Some(1.0)) { return Err("speed: this model speaks at its own pace; <p:200>, <p:500> or <p:900> in the text asks for a pause".into()); }
    if words("instructions")?.is_some_and(|i| !i.trim().is_empty()) { return Err(format!("instructions: this model does not follow any; choose a `tone`: {tones}")); }
    if let Some(f) = words("stream_format")? && f != "audio" { return Err(format!("stream_format {f:?}: a streamed speech is sent as audio")); }
    let stream = truth("stream")?;
    let best_of = number("best_of", if stream { 1 } else { MOST_TAKES as u64 })? as usize;
    if stream && best_of != 1 { return Err("best_of: a streamed speech is heard while it is made, so there is one take of it".into()); }
    Ok(Wanted { text, voice, tone, seed: number("seed", SEED)?, steps: number("steps", if stream { STEPS_LIVE } else { STEPS } as u64)? as usize, best_of, format, stream })
}

impl FolderModel for Voice {
    fn what(&self) -> &'static str { "turns text into speech" }
    fn answers(&self) -> &'static [(&'static str, &'static str)] {
        &[("POST /v1/audio/speech", "JSON: `input`, the text, with <p:200>, <p:500> or <p:900> for a pause; optional `voice`, `tone`, `seed`, `steps`, `best_of`, `response_format` wav or pcm, `stream`")]
    }
    fn answer(&self, at: &Served, method: &str, path: &str, body: &[u8], _: &[(String, String)], s: &mut TcpStream) -> bool {
        if (method, path) != ("POST", "/v1/audio/speech") { return false; }
        let no = |s: &mut TcpStream, m: String| { write_json(s, 400, &json!({"error": {"message": m, "type": "invalid_request_error"}})); true };
        let m = &self.0;
        let w = match wanted(body, &m.voices()) { Ok(w) => w, Err(e) => return no(s, e) };
        let ask = Ask { text: &w.text, voice: &w.voice, tone: &w.tone, seed: w.seed, steps: w.steps, best_of: w.best_of };
        let rate = m.cfg.rate;
        let head = |more: String| format!("HTTP/1.1 200 OK\r\nContent-Type: {}\r\n{more}Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", w.format.kind(rate));
        let cut = |said: &str| eprintln!("ferric-serve: a speech was cut at the length its text may have: the model did not end it by itself{said}");
        if !w.stream {
            let ticket = at.energy.begin();
            let r = match m.say(&ask) { Ok(r) => r, Err(e) => return no(s, e) };
            let energy = at.energy.end(ticket, r.patches);
            if !r.ended { cut(""); }
            let mut b = w.format.head(rate, Some(r.sound.len()));
            b.extend(w.format.samples(&r.sound));
            if b.len() % 2 == 1 { b.push(0); }
            let more = format!("Content-Length: {}\r\nX-Speech-Complete: {}\r\nX-Energy: {energy}\r\n", b.len(), r.ended);
            let _ = s.write_all(head(more).as_bytes()).and_then(|()| s.write_all(&b)).and_then(|()| s.flush());
            return true;
        }
        // The head goes out with the first sound, so what is wrong with a request is still said as an error.
        let mut open = false;
        let mut send = |s: &mut TcpStream, b: &[u8]| -> bool {
            let mut all = Vec::new();
            if !std::mem::replace(&mut open, true) { all.extend(head("Transfer-Encoding: chunked\r\n".into()).into_bytes()); }
            all.extend(format!("{:x}\r\n", b.len()).into_bytes());
            all.extend(b);
            all.extend(b"\r\n");
            s.write_all(&all).and_then(|()| s.flush()).is_ok()
        };
        let mut first = w.format.head(rate, None);
        match m.stream(&ask, &mut |sound| { let mut b = std::mem::take(&mut first); b.extend(w.format.samples(sound)); send(s, &b) }) {
            Ok(ended) => { if !ended { cut(", or nobody listened any more"); } send(s, &[]); }
            Err(e) => { no(s, e); }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asked(v: Value) -> Result<Wanted, String> { wanted(v.to_string().as_bytes(), &["caramel-2-female", "caramel-2-male"]) }

    #[test]
    fn a_request_says_how_to_speak_or_gets_the_makers_way() {
        let usual = Wanted { text: "Hi.".into(), voice: "caramel-2-female".into(), tone: "normal".into(), seed: 697, steps: 16, best_of: 4, format: Format::Wav, stream: false };
        assert_eq!(asked(json!({"input": "Hi."})).unwrap(), usual);
        assert_eq!(asked(json!({"input": "Hi.", "model": "tts-1", "speed": 1.0, "instructions": "", "seed": null, "stream_format": "audio"})).unwrap(), usual);
        assert_eq!(asked(json!({"input": "Hi.", "voice": "caramel-2-male", "tone": "shout", "seed": 5, "steps": 10, "best_of": 1, "response_format": "pcm"})).unwrap(),
                   Wanted { text: "Hi.".into(), voice: "caramel-2-male".into(), tone: "shout".into(), seed: 5, steps: 10, best_of: 1, format: Format::Pcm, stream: false });
        assert_eq!(asked(json!({"input": "Hi.", "stream": true})).unwrap(), Wanted { steps: 7, best_of: 1, stream: true, ..usual });
    }

    #[test]
    fn what_cannot_be_done_is_refused_in_words() {
        for (k, v, says) in [("response_format", json!("mp3"), "wav (24 bits) and pcm"), ("voice", json!("alloy"), "caramel-2-female and caramel-2-male"), ("voice", json!({"id": "x"}), "a string is read"),
                             ("tone", json!("sad"), "thinking, happy"), ("speed", json!(1.5), "its own pace"), ("instructions", json!("whisper"), "choose a `tone`"), ("seed", json!(-1), "whole number"),
                             ("steps", json!("ten"), "whole number"), ("stream", json!("yes"), "true or false"), ("stream_format", json!("sse"), "sent as audio"), ("temperature", json!(1), "not a field"),
                             ("input", json!("  "), "no text"), ("input", json!(null), "no `input`")] {
            let mut q = json!({"input": "Hi."});
            q[k] = v.clone();
            let e = asked(q).unwrap_err();
            assert!(e.contains(says), "{k} {v}: {e}");
        }
        assert!(asked(json!({"input": "Hi.", "stream": true, "best_of": 2})).unwrap_err().contains("one take"));
        assert!(wanted(b"input=hi", &["a"]).unwrap_err().contains("JSON object"));
    }

    #[test]
    fn a_wav_is_24_bits_and_pcm_16() {
        let sound = [0.0, 1.0, -1.0, 0.5, -2.0];
        let b = [Format::Wav.head(48000, Some(5)), Format::Wav.samples(&sound)].concat();
        assert_eq!((&b[..4], &b[8..16], &b[36..40], b.len()), (&b"RIFF"[..], &b"WAVEfmt "[..], &b"data"[..], 44 + 15));
        let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        assert_eq!([word(4), word(16), word(20), word(24), word(28), word(32), word(40)], [36 + 15 + 1, 16, 0x10001, 48000, 144000, 0x180003, 15]);
        assert_eq!(&b[44..], [0, 0, 0, 0xff, 0xff, 0x7f, 1, 0, 0x80, 0, 0, 0x40, 1, 0, 0x80]);
        assert_eq!(Format::Pcm.samples(&sound), [0, 0, 0xff, 0x7f, 1, 0x80, 0, 0x40, 1, 0x80]);
        let open = Format::Wav.head(48000, None);
        assert_eq!((&open[4..8], &open[40..44]), (&[0xff; 4][..], &[0xff; 4][..]));
    }
}
