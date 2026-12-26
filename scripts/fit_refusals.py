#!/usr/bin/env python3
"""ferric-serve --fit-gb N on models it cannot hold within N: every one must end the server with status 3
before anything is loaded, with one sentence that says why and how much it would take.

    scripts/fit_refusals.py <ferric-serve binary> [--real <model.gguf> N <words of the reason>]...
                            [--copying <model.gguf> N]

The families whose loaders still pack their experts are tried on made-up files: a real header and tensor
table over a hole of the right size (a sparse file: some tens of GB on paper, a few KB on the disk). That is
all the question needs, since no weight is read to answer it. --copying runs the model with
FERRIC_FILE_COPY=1, which makes this machine behave as one whose driver cannot read file pages in place.
"""
import ctypes, os, struct, subprocess, sys, tempfile, time

GB = 1 << 30
F32, Q4_K, Q6_K = 0, 12, 14
BLOCK = {F32: (1, 4), Q4_K: (256, 144), Q6_K: (256, 210)}

def s(x): return struct.pack("<Q", len(x)) + x.encode()
def value(v):
    if isinstance(v, bool): return struct.pack("<IB", 7, v)
    if isinstance(v, int): return struct.pack("<II", 4, v)
    if isinstance(v, float): return struct.pack("<If", 6, v)
    if isinstance(v, str): return struct.pack("<I", 8) + s(v)
    inner = [value(x) for x in v]
    return struct.pack("<IIQ", 9, struct.unpack("<I", inner[0][:4])[0], len(v)) + b"".join(x[4:] for x in inner)

def write(path, meta, tensors):
    """`tensors`: (name, dims as GGUF stores them, type)."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items(): head += s(k) + value(v)
    off = 0
    for name, dims, ty in tensors:
        n = 1
        for d in dims: n *= d
        per, size = BLOCK[ty]
        assert dims[0] % per == 0, name
        head += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ty, off)
        off += (n // per * size + 31) // 32 * 32
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(len(head) + off)
    return off

def deepseek2():
    d, heads, layers, experts, eff, ff, kvl, vocab = 2048, 16, 40, 128, 1536, 10240, 512, 102400
    m = {"general.architecture": "deepseek2"}
    m.update({"deepseek2." + k: v for k, v in {
        "context_length": 163840, "block_count": layers, "embedding_length": d, "feed_forward_length": ff, "attention.head_count": heads,
        "attention.key_length": 192, "attention.value_length": 128, "attention.kv_lora_rank": kvl, "rope.dimension_count": 64,
        "attention.layer_norm_rms_epsilon": 1e-6, "vocab_size": vocab, "leading_dense_block_count": 1, "expert_count": experts,
        "expert_used_count": 6, "expert_shared_count": 2, "expert_feed_forward_length": eff}.items()})
    t = [("token_embd.weight", [d, vocab], Q4_K), ("output.weight", [d, vocab], Q6_K), ("output_norm.weight", [d], F32)]
    for i in range(layers):
        b = f"blk.{i}."
        t += [(b + "attn_norm.weight", [d], F32), (b + "ffn_norm.weight", [d], F32), (b + "attn_q.weight", [d, heads * 192], Q4_K),
              (b + "attn_kv_a_mqa.weight", [d, kvl + 64], Q4_K), (b + "attn_kv_a_norm.weight", [kvl], F32),
              (b + "attn_kv_b.weight", [kvl, heads * 256], Q4_K), (b + "attn_output.weight", [heads * 128, d], Q4_K)]
        if i == 0: t += [(b + "ffn_gate.weight", [d, ff], Q4_K), (b + "ffn_up.weight", [d, ff], Q4_K), (b + "ffn_down.weight", [ff, d], Q6_K)]
        else: t += [(b + "ffn_gate_inp.weight", [d, experts], F32), (b + "ffn_gate_exps.weight", [d, eff, experts], Q4_K),
                    (b + "ffn_up_exps.weight", [d, eff, experts], Q4_K), (b + "ffn_down_exps.weight", [eff, d, experts], Q6_K),
                    (b + "ffn_gate_shexp.weight", [d, 2 * eff], Q4_K), (b + "ffn_up_shexp.weight", [d, 2 * eff], Q4_K),
                    (b + "ffn_down_shexp.weight", [2 * eff, d], Q6_K)]
    return m, t

def hyv4():
    d, heads, layers, experts, eff, ff, ql, kvl, vocab, hc, rope, qk, vh = 2048, 32, 16, 64, 2048, 8192, 768, 512, 120832, 4, 64, 128, 128
    ih, idk = 32, 128
    m = {"general.architecture": "hyv4"}
    m.update({"hyv4." + k: v for k, v in {
        "context_length": 1048576, "block_count": layers, "embedding_length": d, "feed_forward_length": ff, "attention.head_count": heads, "vocab_size": vocab,
        "attention.layer_norm_rms_epsilon": 1e-5, "attention.key_length_mla": qk, "attention.value_length_mla": vh, "rope.dimension_count": rope,
        "attention.q_lora_rank": ql, "attention.kv_lora_rank": kvl, "leading_dense_block_count": 1, "expert_count": experts, "expert_used_count": 8,
        "expert_feed_forward_length": eff, "hyper_connection.count": hc, "attention.indexer.head_count": ih, "attention.indexer.key_length": idk,
        "attention.indexer.top_k": 2048, "attention.indexer.is_full": [i % 4 == 0 for i in range(layers)]}.items()})
    t = [("token_embd.weight", [d, vocab], Q4_K), ("output.weight", [d, vocab], Q6_K), ("output_norm.weight", [d], F32),
         ("output_hc_fn.weight", [hc * d, hc], F32), ("output_hc_base.weight", [hc], F32), ("output_hc_scale.weight", [1], F32)]
    for i in range(layers):
        b = f"blk.{i}."
        t += [(b + n, dims, F32) for n, dims in [("attn_norm.weight", [d]), ("ffn_norm.weight", [d]), ("attn_q_a.weight", [d, ql]), ("attn_q_a_norm.weight", [ql]),
              ("attn_q_b.weight", [ql, heads * qk]), ("attn_kv_a_mqa.weight", [d, kvl + rope]), ("attn_kv_a_norm.weight", [kvl]), ("attn_k_b.weight", [qk - rope, kvl, heads]),
              ("attn_v_b.weight", [kvl, vh, heads]), ("attn_sinks.weight", [heads]), ("hc_attn_fn.weight", [hc * d, 2 * hc]), ("hc_attn_base.weight", [2 * hc]),
              ("hc_attn_scale.weight", [2]), ("hc_ffn_fn.weight", [hc * d, 2 * hc]), ("hc_ffn_base.weight", [2 * hc]), ("hc_ffn_scale.weight", [2])]]
        t += [(b + "attn_gate.weight", [d, heads * vh], Q4_K), (b + "attn_output.weight", [heads * vh, d], Q4_K)]
        if i % 4 == 0: t += [(b + "indexer." + n, dims, F32) for n, dims in [("attn_q_b.weight", [ql, ih * idk]), ("attn_k.weight", [d, idk]), ("k_norm.weight", [idk]),
                             ("k_norm.bias", [idk]), ("proj.weight", [d, ih])]]
        if i == 0: t += [(b + "ffn_gate.weight", [d, ff], Q4_K), (b + "ffn_up.weight", [d, ff], Q4_K), (b + "ffn_down.weight", [ff, d], Q6_K)]
        else: t += [(b + "ffn_gate_inp.weight", [d, experts], F32), (b + "exp_probs_b.bias", [experts], F32)] + [
                    (b + f"ffn_{n}_exps.weight", [d, eff, experts], Q4_K) for n in ("gate", "up")] + [(b + "ffn_down_exps.weight", [eff, d, experts], Q6_K)] + [
                    (b + f"ffn_{n}_shexp.weight", [d, eff], Q4_K) for n in ("gate", "up")] + [(b + "ffn_down_shexp.weight", [eff, d], Q6_K)]
    return m, t

libc = ctypes.CDLL(None)
def peak(pid):
    b = (ctypes.c_uint64 * 64)()
    return b[2 + 28] if libc.proc_pid_rusage(pid, 4, b) == 0 else 0

def refused(binary, label, path, n, words, env={}):
    t0, most = time.time(), 0
    err = tempfile.TemporaryFile("w+")
    p = subprocess.Popen([binary, path, "--fit-gb", str(n), "--port", "1"], stdout=err, stderr=err, env={**os.environ, **env})
    while p.poll() is None and time.time() - t0 < 120:
        most = max(most, peak(p.pid))
        time.sleep(0.005)
    if p.poll() is None: p.kill(); p.wait()
    err.seek(0)
    said = [l for l in err.read().splitlines() if "cannot be held" in l]
    ok = p.returncode == 3 and len(said) == 1 and words in said[0] and "it needs about" in said[0] and most < n * GB
    print(f"{'ok  ' if ok else 'FAIL'} {label}: status {p.returncode} after {time.time() - t0:.1f} s, charged {most / GB:.2f} GB at most\n       {said[0] if said else '(no such sentence)'}")
    return ok

def main():
    a = sys.argv[1:]
    if not a: raise SystemExit(__doc__)
    binary, ok = a.pop(0), True
    with tempfile.TemporaryDirectory() as tmp:
        for name, make in (("deepseek2", deepseek2), ("hyv4", hyv4)):
            path = os.path.join(tmp, f"made-up-{name}.gguf")
            size = write(path, *make())
            ok &= refused(binary, f"{name}, made up, {size / GB:.1f} GB on paper", path, 8, "still packs")
        while a:
            what = a.pop(0)
            if what == "--real": path, n, words = a.pop(0), a.pop(0), a.pop(0); ok &= refused(binary, os.path.basename(path), path, float(n), words)
            elif what == "--copying": path, n = a.pop(0), a.pop(0); ok &= refused(binary, os.path.basename(path) + ", copied by the driver", path, float(n), "copies weights", {"FERRIC_FILE_COPY": "1"})
            else: raise SystemExit(__doc__)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1

sys.exit(main())
