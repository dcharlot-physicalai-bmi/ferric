//! **`POST /v1/images/depth`**: how far away every pixel of a picture is, from a Depth Pro 2 folder.
//!
//! No other server has an address for this, so this one says what it does. `multipart/form-data`:
//! - `image`: a PNG or JPEG. More than one makes a clip, whose frames (all of one size) look at one another.
//! - `focal_px`, or `focal_35mm`: the camera's focal length, in pixels of the picture or as a 35 mm equivalent.
//!   Without either, the one a camera wrote into the photo is used.
//! - `response_format`: `json` (default), `npy` (the values, `[h, w]` or `[frames, h, w]`, float32) or `png`
//!   (16-bit grey, near is white; one picture).
//!
//! With a focal length the values are metres along the camera's view. Without one no model can know the scale, and
//! they are inverse depth: larger is nearer, and `unit` says `relative`.
use crate::audio::multipart;
use crate::folder::{FolderModel, Served};
use crate::{images, write_json};
use ferric_core::Context;
use ferric_llama::depthpro2::{DepthPro2, focal_px, metres};
use ferric_tensor::image::Rgb8;
use serde_json::{Value, json};
use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;

/// What this reader calls such a folder.
pub(crate) const KIND: &str = "depthpro2";

pub(crate) fn load(ctx: &Arc<Context>, dir: &Path) -> Result<Box<dyn FolderModel>, String> { Ok(Box::new(DepthPro2::open(ctx, dir)?)) }

impl FolderModel for DepthPro2 {
    fn what(&self) -> &'static str { "says how far away everything in a picture is" }
    fn answers(&self) -> &'static [(&'static str, &'static str)] {
        &[("POST /v1/images/depth", "multipart/form-data: image, a PNG or JPEG; focal_px or focal_35mm for metres; response_format json, npy or png")]
    }
    fn answer(&self, at: &Served, method: &str, path: &str, body: &[u8], headers: &[(String, String)], stream: &mut TcpStream) -> bool {
        if (method, path) != ("POST", "/v1/images/depth") { return false; }
        depth(self, &at.name, body, headers, stream);
        true
    }
}

/// What a request asked for.
struct Asked { frames: Vec<Rgb8>, focal: Option<f32>, format: String }

fn read(body: &[u8], content_type: &str) -> Result<Asked, String> {
    if !content_type.starts_with("multipart/form-data") { return Err("send the picture as multipart/form-data with an `image` field".into()); }
    let parts = multipart(body, content_type)?;
    let field = |n: &str| parts.iter().find(|p| p.name == n).map(|p| String::from_utf8_lossy(p.data).trim().to_string());
    let number = |n: &str| field(n).map(|v| v.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).ok_or(format!("{n} {v:?} is not a length"))).transpose();
    let sent: Vec<&[u8]> = parts.iter().filter(|p| matches!(p.name.as_str(), "image" | "image[]")).map(|p| p.data).collect();
    let frames = sent.iter().map(|b| images::decode(b)).collect::<Result<Vec<_>, _>>()?;
    let first = frames.first().ok_or("no `image` field")?;
    if frames.iter().any(|f| (f.w, f.h) != (first.w, first.h)) { return Err("the frames of a clip must be of one size; send unrelated pictures one at a time".into()); }
    let mm = number("focal_35mm")?.or_else(|| images::focal_35mm(sent[0]));
    let focal = number("focal_px")?.or_else(|| mm.map(|mm| focal_px(mm, first.w, first.h)));
    let format = field("response_format").unwrap_or_else(|| "json".into());
    match format.as_str() {
        "json" | "npy" => {}
        "png" if frames.len() == 1 => {}
        "png" => return Err("response_format png is for one picture; ask for npy for a clip".into()),
        _ => return Err(format!("response_format {format:?}: json, npy and png are served")),
    }
    Ok(Asked { frames, focal, format })
}

/// A numpy file of float32.
fn npy(values: &[f32], shape: &[usize]) -> Vec<u8> {
    let dims: Vec<String> = shape.iter().map(|n| n.to_string()).collect();
    let mut head = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}", dims.join(", "));
    // Magic, version and length are ten bytes; the header ends in a newline at a multiple of 64.
    while !(head.len() + 11).is_multiple_of(64) { head.push(' '); }
    head.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((head.len() as u16).to_le_bytes());
    out.extend(head.as_bytes());
    out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    out
}

/// Inverse depth as a 16-bit grey PNG: the nearest pixel is white, what is infinitely far is black.
fn png(inverse: &[f32], w: usize, h: usize) -> Result<Vec<u8>, String> {
    let near = inverse.iter().copied().fold(0f32, f32::max).max(f32::MIN_POSITIVE);
    let grey: Vec<u8> = inverse.iter().flat_map(|v| ((v / near * 65535.0).round() as u16).to_be_bytes()).collect();
    let mut out = Vec::new();
    let mut e = ::png::Encoder::new(&mut out, w as u32, h as u32);
    e.set_color(::png::ColorType::Grayscale);
    e.set_depth(::png::BitDepth::Sixteen);
    e.write_header().and_then(|mut p| p.write_image_data(&grey)).map_err(|e| format!("PNG: {e}"))?;
    Ok(out)
}

fn send(stream: &mut TcpStream, kind: &str, body: &[u8]) {
    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", body.len());
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

/// The nearest, the middle and the farthest of the values that are not infinite.
fn range(values: &[f32]) -> Option<[f32; 3]> {
    let mut v: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    v.sort_by(f32::total_cmp);
    Some([*v.first()?, v[v.len() / 2], *v.last()?])
}

fn depth(model: &DepthPro2, name: &str, body: &[u8], headers: &[(String, String)], stream: &mut TcpStream) {
    let bad = |s: &mut TcpStream, code: u16, m: &str| {
        let kind = if code == 400 { "invalid_request_error" } else { "server_error" };
        write_json(s, code, &json!({"error": {"message": m, "type": kind}}));
    };
    let ct = headers.iter().find(|(k, _)| k == "content-type").map_or("", |(_, v)| v.as_str());
    let asked = match read(body, ct) { Ok(a) => a, Err(e) => return bad(stream, 400, &e) };
    let (w, h, n) = (asked.frames[0].w, asked.frames[0].h, asked.frames.len());
    if let Err(e) = model.takes(w, h) { return bad(stream, 400, &e); }
    let inverse = match pollster::block_on(model.infer(&asked.frames.iter().collect::<Vec<_>>())) {
        Ok(v) => v.concat(),
        Err(e) => return bad(stream, 500, &e),
    };
    if asked.format == "png" {
        return match png(&inverse, w, h) { Ok(p) => send(stream, "image/png", &p), Err(e) => bad(stream, 500, &e) };
    }
    let values = match asked.focal { Some(f) => inverse.iter().map(|v| metres(*v, f, w)).collect(), None => inverse };
    if asked.format == "npy" {
        let shape = if n == 1 { vec![h, w] } else { vec![n, h, w] };
        return send(stream, "application/octet-stream", &npy(&values, &shape));
    }
    let frames: Vec<Value> = values.chunks_exact(w * h).map(|v| {
        // A point every eighth of the picture, for a reader that wants the layout and not the pixels.
        let at = |r: usize, c: usize| v[(2 * r + 1) * h / 16 * w + (2 * c + 1) * w / 16];
        let grid: Vec<Vec<Value>> = (0..8).map(|r| (0..8).map(|c| number(at(r, c))).collect()).collect();
        let [low, middle, high] = range(v).map_or([Value::Null, Value::Null, Value::Null], |r| r.map(number));
        json!({"least": low, "median": middle, "most": high, "far_away": v.iter().filter(|v| v.is_infinite()).count(), "grid": grid})
    }).collect();
    let unit = if asked.focal.is_some() { "metres" } else { "relative" };
    write_json(stream, 200, &json!({"model": name, "width": w, "height": h, "unit": unit, "focal_px": asked.focal, "frames": frames}));
}

/// Four figures are more than the model knows; JSON has no infinity.
fn number(v: f32) -> Value {
    if v.is_finite() { json!(format!("{v:.4e}").parse::<f64>().unwrap_or_default()) } else { Value::Null }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(parts: &[(&str, &[u8])]) -> Vec<u8> {
        let mut b = Vec::new();
        for (name, data) in parts {
            b.extend(format!("--X\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes());
            b.extend(*data);
            b.extend(b"\r\n");
        }
        b.extend(b"--X--\r\n");
        b
    }
    const KIND: &str = "multipart/form-data; boundary=X";
    const DOT: &[u8] = b"P6\n2 1\n255\nabcdef";

    #[test]
    fn a_request_says_what_it_wants() {
        let a = read(&form(&[("image", DOT), ("focal_35mm", b"36"), ("response_format", b"png")]), KIND).unwrap();
        assert_eq!((a.frames.len(), a.format.as_str()), (1, "png"));
        assert!((a.focal.unwrap() - focal_px(36.0, 2, 1)).abs() < 1e-6);
        assert_eq!(read(&form(&[("image", DOT), ("focal_px", b"700"), ("focal_35mm", b"36")]), KIND).unwrap().focal, Some(700.0));
        assert_eq!(read(&form(&[("image", DOT)]), KIND).unwrap().focal, None);
        let no = |parts: &[(&str, &[u8])]| read(&form(parts), KIND).err().unwrap();
        assert!(no(&[("focal_px", b"700")]).contains("no `image`"));
        assert!(no(&[("image", DOT), ("focal_px", b"-1")]).contains("not a length"));
        assert!(no(&[("image", DOT), ("image", b"P6\n1 1\n255\nabc")]).contains("one size"));
        assert!(no(&[("image", DOT), ("image", DOT), ("response_format", b"png")]).contains("npy"));
        assert!(no(&[("image", DOT), ("response_format", b"gif")]).contains("gif"));
    }

    #[test]
    fn values_are_written_as_files_others_read() {
        let f = npy(&[1.0, 2.0], &[1, 2]);
        let start = 10 + u16::from_le_bytes([f[8], f[9]]) as usize;
        assert_eq!((start % 64, f[start - 1], &f[start..]), (0, b'\n', &[0, 0, 128, 63, 0, 0, 0, 64][..]));
        assert!(String::from_utf8_lossy(&f[10..start]).contains("'shape': (1, 2,)"));
        let p = png(&[0.5, 0.0], 2, 1).unwrap();
        let mut r = ::png::Decoder::new(std::io::Cursor::new(p)).read_info().unwrap();
        let mut b = vec![0; r.output_buffer_size().unwrap()];
        r.next_frame(&mut b).unwrap();
        assert_eq!(b, [255, 255, 0, 0]);
        assert_eq!(range(&[3.0, f32::INFINITY, 1.0, 2.0]), Some([1.0, 2.0, 3.0]));
        assert_eq!(number(f32::INFINITY), Value::Null);
    }
}
