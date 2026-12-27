#!/usr/bin/env python3
"""ferric-serve held to N GB, against the same server with no bound: same text, and how much it is charged.

    scripts/fit_check.py <ferric-serve binary> <model.gguf> [N ...] [--short] [--tokens 48] [--times 1] [--at-once K] [--picture] [--arg X ...]

One server at a time: first with no bound (on macOS `--file-weights on`, elsewhere as it is), then `--fit-gb N` for each N. Each is asked
two things at temperature 0: a short prompt and one of about 500 tokens. Printed for each:

  charged     the most the system ever charged the process (macOS lifetime peak of phys_footprint, the
              figure Activity Monitor shows as Memory), when it was ready and after each answer.
              On Linux: its own memory and its device buffers, looked at from here every 20 ms: /proc/<pid>/status (RssAnon,
              RssShmem, VmSwap) and the driver's word for the buffers, /proc/<pid>/fdinfo (AMD) or nvidia-smi
              (twice a second). What is held is in it there.
  with held   the most that and the weights held as device buffers ever came to together, as the server
              itself counts it (/metrics, ferric_memory_peak_bytes). Weights read from the file are not charged to a
              process, so this is the larger and the stricter figure; N bounds this one.
  read        what was read from the drive

--times: the long prompt so many times over, to see a conversation's own state grow.
--at-once: then K different prompts together (say `--arg --max-batch --arg K` too, or they queue). --picture:
then a question about a picture (a model started with `--arg --mmproj --arg <file>`).
--short: after every forward pass, whatever was let go is pushed out of memory, so its next use reads the
drive again: a machine with no room for more than N. --arg passes an argument on to every server.

Exit 0 when every text is the unbounded one, none is empty, and every peak is within N. Run it under gpu-lock.
"""
import base64, ctypes, glob, http.client, json, os, signal, socket, struct, subprocess, sys, tempfile, threading, time, zlib

P2 = ("Water is made of two hydrogen atoms and one oxygen atom. When it freezes it expands, which is why ice floats. "
      "The boiling point at sea level is one hundred degrees Celsius, and it falls as you climb a mountain because")
P3 = "".join(f" {P2} A river starts as rain or melting snow, gathers in streams, and runs downhill to a lake or the sea. Number {i}."
             for i in range(1, 8))
AT_ONCE, PICTURE = 0, False
PROMPTS = [("short", "The capital of France is"), ("long", P3)]
GB = 1 << 30

def fields(path):
    with open(path) as f: return dict((k.strip(), v.split()) for k, _, v in (l.partition(":") for l in f))
class Watch(threading.Thread):
    """What a process of ours takes on Linux, looked at until it ends: `now`, and the most it was."""
    DRM = ("drm-memory-vram", "drm-memory-gtt", "drm-memory-cpu")
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.now, self.peak, self.asked, self.smi = pid, 0, 0, 0.0, 0
        self.start()
    def device(self):
        seen, total = set(), None
        for f in glob.glob(f"/proc/{self.pid}/fdinfo/*"):
            try: d = fields(f)
            except OSError: continue
            if "drm-client-id" not in d or self.DRM[0] not in d or d["drm-client-id"][0] in seen: continue
            seen.add(d["drm-client-id"][0])
            total = (total or 0) + 1024 * sum(int(d[k][0]) for k in self.DRM if k in d)
        if total is not None: return total
        if time.time() - self.asked > 0.5:
            try: out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            except OSError: return 0
            self.smi = sum(int(v) << 20 for p, _, v in (l.partition(",") for l in out.splitlines()) if p.strip() == str(self.pid) and v.strip().isdigit())
            self.asked = time.time()
        return self.smi
    def look(self):
        s = fields(f"/proc/{self.pid}/status")
        self.now = 1024 * sum(int(s[k][0]) for k in ("RssAnon", "RssShmem", "VmSwap")) + self.device()
        self.peak = max(self.peak, self.now)
    def run(self):
        while True:
            try: self.look()
            except (OSError, KeyError): return
            time.sleep(0.02)
WATCHED = {}

libc = ctypes.CDLL(None, use_errno=True)
def rusage(pid):
    """(charged now, the most it was, bytes read from storage) of a process of ours; macOS keeps the first two itself."""
    if sys.platform == "linux":
        w = WATCHED[pid]
        w.look()
        return w.now, w.peak, int(fields(f"/proc/{pid}/io")["read_bytes"][0])
    buf = (ctypes.c_uint64 * 64)()
    if libc.proc_pid_rusage(pid, 4, buf) != 0: raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    v = buf[2:]  # past the 16-byte uuid
    return v[7], v[28], v[16]

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, r.read().decode()

def metric(port, name):
    for line in get(port, "/metrics")[1].splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"): return float(line.split()[-1])
    return None

def ask(port, prompt, n):
    """One streamed completion: text, seconds to the first piece, pieces per second after it."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    t0 = time.time()
    c.request("POST", "/v1/completions", json.dumps({"model": "m", "prompt": prompt, "max_tokens": n, "temperature": 0,
              "seed": 1, "stream": True, "stream_options": {"include_usage": True}}), {"content-type": "application/json"})
    r = c.getresponse()
    if r.status != 200: raise SystemExit(f"the server answered {r.status}: {r.read()[:400]!r}")
    text, first, usage = "", None, {}
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        j = json.loads(line[6:])
        if j.get("usage"): usage = j["usage"]
        for ch in j.get("choices", []):
            t = ch.get("text") or ""
            if first is None: first = time.time() - t0
            text += t
    total, k = time.time() - t0, usage.get("completion_tokens", 0)
    return text, first or total, (k - 1) / (total - first) if first and k > 1 and total > first else 0.0, usage

def png():
    """A red square in the middle of a white picture."""
    side, rows = 224, b""
    for y in range(side): rows += b"\0" + b"".join(b"\xe0\x10\x10" if 56 <= x < 168 and 56 <= y < 168 else b"\xff\xff\xff" for x in range(side))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")

def look(port, n):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    url = "data:image/png;base64," + base64.b64encode(png()).decode()
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "max_tokens": n, "temperature": 0, "seed": 1, "messages": [{"role": "user", "content": [
              {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What shape is in the picture, and what colour is it?"}]}]}), {"content-type": "application/json"})
    j = json.loads(c.getresponse().read())
    if "choices" not in j: raise SystemExit(f"a picture was refused: {j}")
    m = j["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + (m.get("content") or "")

def run(binary, model, label, extra, n, env):
    port, log = free_port(), tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    p = subprocess.Popen([binary, model, "--name", "m", "--port", str(port)] + extra, stdout=log, stderr=log, env={**os.environ, **env})
    if sys.platform == "linux": WATCHED[p.pid] = Watch(p.pid)
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None: break
            try:
                if get(port, "/health")[0] == 200: break
            except OSError: pass
            if time.time() - t0 > 900: raise SystemExit(f"{label}: not ready after 900 s")
            time.sleep(0.05)
        if p.poll() is not None:
            log.seek(0); tail = log.read().strip().splitlines()[-1:]
            print(f"{label}: ended with status {p.returncode}: {' '.join(tail)}")
            return None
        ready = time.time() - t0
        now, peak, read = rusage(p.pid)
        out = {"texts": [], "peak": 0, "held": 0}
        log.seek(0); said = [l for l in log.read().splitlines() if "holding at most" in l or l.startswith("qwen4exp:")]
        print(f"{label}: ready in {ready:.1f} s; charged {now/GB:.2f} GB, peak {peak/GB:.2f}" + "".join(f"\n    {l}" for l in said))
        for name, prompt in PROMPTS:
            text, first, rate, usage = ask(port, prompt, n)
            now, peak, read2 = rusage(p.pid)
            both, held = metric(port, "ferric_memory_peak_bytes"), metric(port, "ferric_weights_held_bytes")
            print(f"    {name}: {usage.get('prompt_tokens')} tokens in, first out after {first:.2f} s, then {rate:.2f} tokens/s ({usage.get('completion_tokens')} tokens); "
                  f"charged {now/GB:.2f} GB, peak {peak/GB:.2f}" + (f", with held {both/GB:.2f} (weights held now {held/GB:.2f})" if both else "") + f"; read {(read2-read)/GB:.2f} GB")
            read = read2
            out["texts"].append(text)
            if not text:
                log.seek(0); print("      no text; the server's last words: " + " | ".join(log.read().strip().splitlines()[-3:])[-900:])
        def more(what, f):
            t = time.time()
            out["texts"] += f()
            print(f"    {what}: {time.time() - t:.1f} s")
        if AT_ONCE:
            def together():
                got = [""] * AT_ONCE
                def one(i): got[i] = ask(port, f"Story number {i + 1}. {P2 if i % 2 else P3}", n)[0]
                ts = [threading.Thread(target=one, args=(i,)) for i in range(AT_ONCE)]
                for t in ts: t.start()
                for t in ts: t.join()
                return got
            more(f"{AT_ONCE} at once", together)
        if PICTURE: more("a picture", lambda: [look(port, n)])
        now, out["peak"], _ = rusage(p.pid)
        out["held"] = metric(port, "ferric_memory_peak_bytes") or 0
        return out
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try: p.wait(20)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
        log.close(); os.unlink(log.name)

def main():
    global PROMPTS, AT_ONCE, PICTURE
    a, extra, ns, n, short = sys.argv[1:], [], [], 48, False
    pos = []
    while a:
        x = a.pop(0)
        if x == "--short": short = True
        elif x == "--tokens": n = int(a.pop(0))
        elif x == "--arg": extra.append(a.pop(0))
        elif x == "--at-once": AT_ONCE = int(a.pop(0))
        elif x == "--picture": PICTURE = True
        elif x == "--times": PROMPTS = PROMPTS[:1] + [("long", P3 * int(a.pop(0)))]
        else: pos.append(x)
    if len(pos) < 2: raise SystemExit(__doc__)
    binary, model, ns = pos[0], pos[1], [float(x) for x in pos[2:]]
    print(f"{os.path.basename(model)}, {os.path.getsize(model)/GB:.2f} GB")
    base = run(binary, model, "no bound", (["--file-weights", "on"] if sys.platform == "darwin" else []) + extra, n, {})
    if base is None: return 2
    for t in base["texts"]: print(f"    says: {t[:160]!r}")
    bad = 0
    for N in ns:
        r = run(binary, model, f"--fit-gb {N:g}" + (", short of memory" if short else ""), ["--fit-gb", f"{N:g}"] + extra, n, {"FERRIC_FILE_SHORT": "1"} if short else {})
        if r is None: bad += 1; continue
        # Two empty answers are equal and prove nothing: that fails too, by its own name.
        empty = not all(t.strip() for t in base["texts"])
        same = r["texts"] == base["texts"] and not empty
        worst = max(r["peak"], r["held"])
        within = worst <= N * GB
        bad += (not same) + (not within)
        if r["texts"] != base["texts"]:
            for t in r["texts"]: print(f"    says: {t[:160]!r}")
        print(f"    {'same text' if same else 'DIFFERENT TEXT' if r['texts'] != base['texts'] else 'NOTHING TO COMPARE, an answer is empty'}; {'within' if within else 'PAST'} {N:g} GB ({worst/GB:.2f})")
    print("PASS" if not bad else f"FAIL ({bad})")
    return 0 if not bad else 1

sys.exit(main())
