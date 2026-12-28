//! **A folder on the command line that is not a chat model**: speech to text, text to speech, distances out of a picture, and
//! whatever comes next. `ferric-serve <folder> --name X --port N` reads the folder's `config.json`; when its
//! `model_type` is one of [`FAMILIES`], the model is loaded and this small server runs instead of the chat one.
//!
//! What is the same for all of them is here once: the address, `/health` and `/v1/models` (answered at once, also
//! while the model works), the API key, CORS, reading requests, one request at a time for the model, and a plain
//! refusal for everything the model does not do, chat first of all, which names what it does.
//!
//! **To add a family**: implement [`FolderModel`] in a file of its own and add one line to [`FAMILIES`].
use crate::batch::{authorized, Inbox, Job};
use crate::energy::Energy;
use crate::{now_unix, read_request, write_json, write_preflight};
use ferric_core::Context;
use serde_json::{json, Value};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;

/// What a model's answer may use of the server it runs in.
pub(crate) struct Served {
    /// The name it is served under (`--name`), for a response's `model`.
    pub name: String,
    /// The power meter: `begin()` before the work, `end(ticket, n)` after it, for a response's `energy`.
    pub energy: Energy,
}

pub(crate) trait FolderModel {
    /// What it does, to finish the sentence "`name` …": "turns speech into text".
    fn what(&self) -> &'static str;
    /// The requests it answers and what to put in them, as a person would be told: `("POST /v1/x", "…")`.
    fn answers(&self) -> &'static [(&'static str, &'static str)];
    /// Answer one request on `stream`. `false`, with nothing written, when it is not one of [`Self::answers`].
    /// Called on one thread, one request at a time. Header names are lower-cased.
    fn answer(&self, at: &Served, method: &str, path: &str, body: &[u8], headers: &[(String, String)], stream: &mut TcpStream) -> bool;
}

type Load = fn(&Arc<Context>, &Path) -> Result<Box<dyn FolderModel>, String>;
/// `model_type` of `config.json`, and what loads such a folder.
const FAMILIES: &[(&str, Load)] = &[
    (crate::depth::KIND, crate::depth::load),
    (ferric_llama::cohere_asr::MODEL_TYPE, crate::speech::load),
    (ferric_llama::caramel2::MODEL, crate::say::load),
];

/// Load `path` when it is a folder of one of [`FAMILIES`]. `Ok(None)`: it is not, and the chat server goes on.
pub(crate) fn open(path: &str) -> Result<Option<Box<dyn FolderModel>>, String> {
    let dir = Path::new(path);
    let Some(kind) = model_type(dir) else { return Ok(None) };
    let Some((_, load)) = FAMILIES.iter().find(|(k, _)| *k == kind) else { return Ok(None) };
    let ctx = Arc::new(pollster::block_on(Context::new()).map_err(|e| format!("no graphics device: {e}"))?);
    // As for the chat server: what the device has not freed yet is bounded, a long input being recorded far
    // faster than it runs.
    let work = (2 << 30).min(crate::physical_memory().unwrap_or(u64::MAX) / 8).min(crate::fit::asked().map_or(u64::MAX, |n| n / 4));
    ferric_tensor::bound::limit_work(&ctx, work);
    ferric_tensor::filew::watch(&ctx);
    let m = load(&ctx, dir).map_err(|e| format!("{path}: {e}"))?;
    if let Some(n) = crate::fit::asked() { crate::fit::whole(path, n, ferric_tensor::filew::footprint(), work)?; }
    Ok(Some(m))
}

fn model_type(dir: &Path) -> Option<String> {
    let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    // Depth Pro 2's settings do not name it; they are known by what only they have. Caramel 2's say it in a field of their own.
    let unnamed = if ferric_llama::depthpro2::is_family(&c) { Some(crate::depth::KIND) } else { c["model"].as_str().filter(|m| *m == ferric_llama::caramel2::MODEL) };
    Some(c["model_type"].as_str().or(unnamed)?.to_string())
}

/// Serve `m` on `host:port` until the process ends.
pub(crate) fn serve(m: Box<dyn FolderModel>, host: &str, port: u16, name: String, api_key: Option<String>) {
    let listener = TcpListener::bind((host, port)).unwrap_or_else(|e| { eprintln!("ferric-serve: cannot listen on {host}:{port}: {e}"); std::process::exit(1) });
    eprintln!("ferric-serve: {name} {} at http://{host}:{port} ({})", m.what(), m.answers().iter().map(|a| a.0).collect::<Vec<_>>().join(", "));
    serve_on(listener, &*m, Served { name, energy: Energy::start() }, api_key);
}

fn serve_on(listener: TcpListener, m: &dyn FolderModel, at: Served, api_key: Option<String>) {
    let inbox = Arc::new(Inbox::new());
    let (ib, name) = (inbox.clone(), Arc::new(at.name.clone()));
    let key = Arc::new(api_key);
    std::thread::spawn(move || {
        for s in listener.incoming() {
            let Ok(mut s) = s else { continue };
            let (ib, name, key) = (ib.clone(), name.clone(), key.clone());
            // One reader per connection, as in the chat server: a slow upload holds up nobody.
            std::thread::spawn(move || {
                let Some((method, path, body, headers)) = read_request(&mut s) else { return };
                if shared(&name, key.as_deref(), &method, &path, &headers, &mut s) { return; }
                let span = crate::trace::Span::begin(&method, &path, &headers, &body);
                ib.push(Job { method, path, body, headers, stream: s, span });
            });
        }
        ib.close();
    });
    while let Some(jobs) = inbox.wait() {
        for mut j in jobs {
            crate::trace::enter(j.span.take());
            let _current = crate::trace::Current;
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.answer(&at, &j.method, &j.path, &j.body, &j.headers, &mut j.stream)));
            match r {
                Ok(true) => {}
                Ok(false) => refuse(m, &at.name, &j.method, &j.path, &mut j.stream),
                Err(_) => {
                    eprintln!("ferric-serve: {} {} failed (recovered)", j.method, j.path);
                    write_json(&mut j.stream, 500, &json!({"error": {"message": "this request failed inside the model; the server goes on", "type": "server_error"}}));
                }
            }
        }
    }
}

/// What does not need the model, answered on the connection's own thread. `false`: it does.
fn shared(name: &str, key: Option<&str>, method: &str, path: &str, headers: &[(String, String)], s: &mut TcpStream) -> bool {
    if method == "OPTIONS" { write_preflight(s); return true; }
    if let Some(key) = key && path != "/health" && !authorized(headers, key) {
        write_json(s, 401, &json!({"error": {"message": "missing or wrong API key: send Authorization: Bearer <key> or x-api-key", "type": "authentication_error"}}));
        return true;
    }
    match (method, path) {
        ("GET", "/health") => write_json(s, 200, &json!({"status": "ok"})),
        ("GET", "/v1/models") => write_json(s, 200, &json!({"object": "list", "data": [{"id": name, "object": "model", "created": now_unix(), "owned_by": "ferric", "loaded": true}]})),
        ("GET", "/") | ("HEAD", "/") => {
            let b = format!("ferric-serve is running ({name})");
            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", b.len()).as_bytes());
            if method == "GET" { let _ = s.write_all(b.as_bytes()); }
            let _ = s.flush();
        }
        _ => return false,
    }
    true
}

/// The requests that ask for a chat or a completion, in any of the dialects the chat server speaks.
fn is_chat(path: &str) -> bool {
    matches!(path, "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/messages" | "/api/chat" | "/api/generate")
}

fn refuse(m: &dyn FolderModel, name: &str, method: &str, path: &str, s: &mut TcpStream) {
    let does = m.answers().iter().map(|(r, with)| if with.is_empty() { r.to_string() } else { format!("{r} ({with})") }).collect::<Vec<_>>().join("; ");
    let (code, why) = if is_chat(path) { (400, format!("{name} {} and does not chat", m.what())) } else { (404, format!("{name} {} and does not answer {method} {path}", m.what())) };
    let message = format!("{why}. It answers {does}.");
    // Ollama's clients read `error` as a string.
    let v = if path.starts_with("/api/") { json!({"error": message}) } else { json!({"error": {"message": message, "type": "invalid_request_error"}}) };
    write_json(s, code, &v);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    struct Echo;
    impl FolderModel for Echo {
        fn what(&self) -> &'static str { "repeats what it is given" }
        fn answers(&self) -> &'static [(&'static str, &'static str)] { &[("POST /v1/echo", "any text")] }
        fn answer(&self, at: &Served, method: &str, path: &str, body: &[u8], _: &[(String, String)], stream: &mut TcpStream) -> bool {
            if (method, path) != ("POST", "/v1/echo") { return false; }
            if body == b"break" { panic!("asked to"); }
            if body == b"slow" { std::thread::sleep(std::time::Duration::from_millis(1500)); }
            write_json(stream, 200, &json!({"model": at.name, "text": String::from_utf8_lossy(body)}));
            true
        }
    }

    fn start(key: Option<&str>) -> std::net::SocketAddr {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let (addr, key) = (l.local_addr().unwrap(), key.map(String::from));
        // No meter: a test does not start one.
        std::thread::spawn(move || serve_on(l, &Echo, Served { name: "parrot".into(), energy: Energy::none() }, key));
        addr
    }
    fn ask(addr: std::net::SocketAddr, method: &str, path: &str, head: &str, body: &str) -> (u16, Value) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(format!("{method} {path} HTTP/1.1\r\nHost: x\r\n{head}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut r = String::new();
        s.read_to_string(&mut r).unwrap();
        let (h, b) = r.split_once("\r\n\r\n").unwrap();
        (h.split_whitespace().nth(1).unwrap().parse().unwrap(), serde_json::from_str(b).unwrap_or(Value::Null))
    }

    #[test]
    fn it_answers_its_own_request_and_says_plainly_what_it_does_not_do() {
        let a = start(None);
        assert_eq!(ask(a, "GET", "/health", "", ""), (200, json!({"status": "ok"})));
        assert_eq!(ask(a, "GET", "/v1/models", "", "").1["data"][0]["id"], "parrot");
        assert_eq!(ask(a, "POST", "/v1/echo?x=1", "", "hello"), (200, json!({"model": "parrot", "text": "hello"})));
        for p in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
            let (code, v) = ask(a, "POST", p, "", r#"{"messages":[]}"#);
            assert_eq!((code, v["error"]["message"].as_str().unwrap()), (400, "parrot repeats what it is given and does not chat. It answers POST /v1/echo (any text)."), "{p}");
        }
        assert!(ask(a, "POST", "/api/chat", "", "{}").1["error"].is_string(), "Ollama's clients read a string");
        let (code, v) = ask(a, "GET", "/v1/echo", "", "");
        assert_eq!((code, v["error"]["message"].as_str().unwrap()), (404, "parrot repeats what it is given and does not answer GET /v1/echo. It answers POST /v1/echo (any text)."));
    }

    #[test]
    fn a_sender_that_asks_first_is_told_to_go_on() {
        let mut s = TcpStream::connect(start(None)).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        s.write_all(b"POST /v1/echo HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\n").unwrap();
        let mut go = [0u8; 25];
        s.read_exact(&mut go).unwrap();
        assert_eq!(&go, b"HTTP/1.1 100 Continue\r\n\r\n", "before a byte of the body is sent");
        s.write_all(b"hello").unwrap();
        let mut r = String::new();
        s.read_to_string(&mut r).unwrap();
        assert!(r.starts_with("HTTP/1.1 200") && r.contains(r#""text":"hello""#), "{r}");
    }

    #[test]
    fn a_key_guards_everything_but_health() {
        let a = start(Some("k1"));
        assert_eq!(ask(a, "GET", "/health", "", "").0, 200);
        assert_eq!(ask(a, "GET", "/v1/models", "", "").0, 401);
        assert_eq!(ask(a, "POST", "/v1/echo", "Authorization: Bearer k2\r\n", "a").0, 401);
        assert_eq!(ask(a, "POST", "/v1/echo", "Authorization: Bearer k1\r\n", "a").0, 200);
        assert_eq!(ask(a, "POST", "/v1/echo", "x-api-key: k1\r\n", "a").0, 200);
    }

    #[test]
    fn health_does_not_wait_for_the_model_and_a_failure_does_not_end_the_server() {
        let a = start(None);
        let slow = std::thread::spawn(move || ask(a, "POST", "/v1/echo", "", "slow"));
        std::thread::sleep(std::time::Duration::from_millis(200));
        let t = std::time::Instant::now();
        assert_eq!(ask(a, "GET", "/health", "", "").0, 200);
        assert!(t.elapsed() < std::time::Duration::from_millis(900), "health waited for the model");
        assert_eq!(slow.join().unwrap().0, 200);
        assert_eq!(ask(a, "POST", "/v1/echo", "", "break").0, 500);
        assert_eq!(ask(a, "POST", "/v1/echo", "", "still here").0, 200);
    }

    #[test]
    fn a_folder_that_is_no_familys_is_left_to_the_chat_server() {
        let d = std::env::temp_dir().join(format!("ferric-folder-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        assert!(matches!(open(d.to_str().unwrap()), Ok(None)), "no config.json");
        std::fs::write(d.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        assert!(matches!(open(d.to_str().unwrap()), Ok(None)), "a chat model");
        assert!(matches!(open("/nowhere/at/all.gguf"), Ok(None)));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
