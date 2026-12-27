//! **A recording as people have them → mono samples and their rate.** WAV in the two forms every tool writes is read by
//! [`crate::audio::wav`]; the rest goes through symphonia: MP3, AAC and Apple Lossless in M4A or MP4 (the sound of a
//! film too), FLAC, Ogg Vorbis, CAF, the other forms of WAV, and Opus in Ogg, WebM or MP4, which is what browsers and
//! messengers record. By its content, never by its name.
use crate::audio;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::errors::Error;
use symphonia::core::formats::TrackType;
use symphonia::core::io::MediaSourceStream;

const READ: &str = "WAV, MP3, M4A, MP4, FLAC, Ogg, WebM and CAF are read; convert it first, e.g. `ffmpeg -i in -ar 16000 -ac 1 out.wav`";

pub(crate) fn mono(b: &[u8]) -> Result<(Vec<f32>, usize), String> {
    match audio::wav(b) { Ok(w) => Ok(w), Err(_) => other(b.to_vec()) }
}

/// symphonia's own, and Opus, which it has no decoder for yet.
fn codecs() -> &'static CodecRegistry {
    static ALL: std::sync::OnceLock<CodecRegistry> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        let mut all = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut all);
        all.register_audio_decoder::<symphonia_opus::OpusDecoder>();
        all
    })
}

fn other(b: Vec<u8>) -> Result<(Vec<f32>, usize), String> {
    let from = MediaSourceStream::new(Box::new(std::io::Cursor::new(b)), Default::default());
    let mut file = symphonia::default::get_probe().probe(&Default::default(), from, Default::default(), Default::default())
        .map_err(|_| format!("not a recording this server knows; {READ}"))?;
    let track = file.default_track(TrackType::Audio).ok_or("there is no sound in this file")?;
    let (id, Some(CodecParameters::Audio(kind))) = (track.id, &track.codec_params) else { return Err(format!("the sound in this file is of an unknown kind; {READ}")) };
    let mut decoder = codecs().make_audio_decoder(kind, &Default::default())
        .map_err(|e| format!("the sound in this file is not read ({e}); {READ}"))?;
    let (mut out, mut rate, mut part, mut bad) = (Vec::new(), 0, Vec::<f32>::new(), 0);
    loop {
        let packet = match file.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            // A recording that was cut off has what came before.
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("the file is damaged: {e}")),
        };
        if packet.track_id != id { continue; }
        let sound = match decoder.decode(&packet) { Ok(s) => s, Err(Error::DecodeError(_)) => { bad += 1; continue } Err(e) => return Err(format!("the file is damaged: {e}")) };
        let (now, n) = (sound.spec().rate() as usize, sound.spec().channels().count());
        if n == 0 || now == 0 || (rate != 0 && now != rate) { return Err("the sound changes its rate on the way, or has none".into()); }
        rate = now;
        sound.copy_to_vec_interleaved(&mut part);
        out.extend(part.chunks_exact(n).map(|f| f.iter().sum::<f32>() / n as f32));
    }
    if out.is_empty() { return Err(if bad > 0 { "the file is damaged: nothing in it could be read" } else { "there is no sound in this file" }.into()); }
    if bad > 0 { eprintln!("ferric-serve: {bad} damaged pieces of a recording were left out"); }
    Ok((out, rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str) -> Vec<u8> { std::fs::read(format!("{}/tests/fixtures/sounds/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap() }

    /// Every file is the same half second: 440 Hz, 0.5 on the left and 0.25 on the right, silent for the last tenth.
    #[test]
    fn every_kind_of_file_gives_the_same_tone() {
        for (name, rate) in [("tone.mp3", 16000), ("tone.m4a", 16000), ("tone-alac.m4a", 16000), ("tone.flac", 16000), ("tone.ogg", 16000), ("tone.opus", 48000), ("tone.webm", 16000)] {
            let (x, got) = mono(&file(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(got, rate, "{name}");
            // Encoders put up to 0.2 s of silence around a sound.
            let secs = x.len() as f64 / got as f64;
            assert!((0.49..0.75).contains(&secs), "{name}: {secs} s");
            let at = x.len() / 2 - got / 10..x.len() / 2 + got / 10; // 0.2 s, 88 whole waves
            let (mut s, mut c) = (0f64, 0f64);
            for (i, v) in x[at.clone()].iter().enumerate() { let a = std::f64::consts::TAU * 440.0 * i as f64 / got as f64; s += f64::from(*v) * a.sin(); c += f64::from(*v) * a.cos(); }
            let tone = 2.0 * s.hypot(c) / at.len() as f64;
            let power = 2.0 * x[at.clone()].iter().map(|v| f64::from(v * v)).sum::<f64>() / at.len() as f64;
            assert!((tone - 0.375).abs() < 0.02, "{name}: 440 Hz at {tone}");
            assert!((power.sqrt() - tone).abs() < 0.02, "{name}: {} of other sound", power.sqrt() - tone);
        }
    }

    #[test]
    fn what_is_not_read_is_named() {
        assert!(mono(b"these are only words, and not few of them, so that there is something to look through").unwrap_err().contains("MP3"));
        assert!(mono(b"").is_err());
        let whole = file("tone.flac");
        assert!(mono(&whole[..whole.len() / 2]).is_ok_and(|(x, _)| x.len() > 1000), "a file cut short has its beginning");
    }
}
