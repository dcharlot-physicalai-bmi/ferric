#!/usr/bin/env python3
"""Qwen4's vision tower as its AUTHORS run it (`Qwen4ExpVisionModel`, transformers >= 5.19), on the
weights of a llama.cpp projector file, in float32 on the CPU.

  qwen4exp_vision_ref.py <mmproj.gguf> <picture.ppm> <prefix> [<picture.ppm> <prefix> ...]

For each picture writes `<prefix>.authors`: the merged rows, f32 [tokens][out_hidden], in the order the
language model reads them; and prints how the authors' image processor's pixels compare with the ones
the reference tool wrote to `<prefix>.px`. The pixel budget is not in the projector file, so the
processor is given the reference's (8 to 4,096 tokens).

This is the check llama.cpp cannot give: its graph takes the merger's GELU by the tanh formula, where
the authors' class is `nn.GELU()`, the exact one.
"""
import os, struct, sys
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = os.environ["ROCR_VISIBLE_DEVICES"] = ""
import numpy as np, torch
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def gguf(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    text = lambda: f.read(rd("<Q")).decode("utf8")
    def val(t):
        if t == 8: return text()
        if t == 9:
            et, n = rd("<I"), rd("<Q")
            return [val(et) for _ in range(n)]
        return rd(FMT[t])
    assert f.read(4) == b"GGUF"; rd("<I"); nt, nk = rd("<Q"), rd("<Q")
    md = {}
    for _ in range(nk):
        k = text(); md[k] = val(rd("<I"))
    info = {}
    for _ in range(nt):
        n = text(); dims = [rd("<Q") for _ in range(rd("<I"))]; info[n] = (dims, rd("<I"), rd("<Q"))
    al = md.get("general.alignment", 32); base = (f.tell() + al - 1) // al * al
    mm = np.memmap(path, mode="r")
    def get(n):
        dims, ty, off = info[n]; dt = {0: np.float32, 1: np.float16}[ty]; cnt = int(np.prod(dims))
        return torch.from_numpy(np.frombuffer(mm, dt, cnt, base + off).astype(np.float32).reshape(dims[::-1]).copy())
    return md, get

md, get = gguf(sys.argv[1])
v = lambda k: md["clip.vision." + k]
cfg = Qwen4ExpVisionConfig(depth=v("block_count"), hidden_size=v("embedding_length"), intermediate_size=v("feed_forward_length"),
    num_heads=v("attention.head_count"), patch_size=v("patch_size"), spatial_merge_size=v("spatial_merge_size"), temporal_patch_size=2,
    out_hidden_size=v("projection_dim"), num_position_embeddings=2304)
cfg._attn_implementation = "eager"
m = Qwen4ExpVisionModel(cfg).float().eval()
sd = {"patch_embed.proj.weight": torch.stack([get("v.patch_embd.weight"), get("v.patch_embd.weight.1")], 2), "patch_embed.proj.bias": get("v.patch_embd.bias"),
      "pos_embed.weight": get("v.position_embd.weight"), "merger.norm.weight": get("v.post_ln.weight"), "merger.norm.bias": get("v.post_ln.bias")}
for a, b in (("merger.linear_fc1", "mm.0"), ("merger.linear_fc2", "mm.2")):
    for s in ("weight", "bias"): sd[f"{a}.{s}"] = get(f"{b}.{s}")
for i in range(cfg.depth):
    for a, b in (("norm1", "ln1"), ("norm2", "ln2"), ("attn.qkv", "attn_qkv"), ("attn.proj", "attn_out"), ("mlp.linear_fc1", "ffn_up"), ("mlp.linear_fc2", "ffn_down")):
        for s in ("weight", "bias"): sd[f"blocks.{i}.{a}.{s}"] = get(f"v.blk.{i}.{b}.{s}")
left = m.load_state_dict(sd, strict=False)
assert not left.missing_keys and not left.unexpected_keys, left

from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
p, k = cfg.patch_size, cfg.patch_size * cfg.spatial_merge_size
proc = Qwen2VLImageProcessor(patch_size=p, merge_size=cfg.spatial_merge_size, temporal_patch_size=2, image_mean=v("image_mean"), image_std=v("image_std"),
                             size={"shortest_edge": 8 * k * k, "longest_edge": 4096 * k * k})
for pic, pre in zip(sys.argv[2::2], sys.argv[3::2]):
    out = proc(images=[Image.open(pic).convert("RGB")], return_tensors="pt")
    px, thw = out["pixel_values"], out["image_grid_thw"]
    gh, gw = int(thw[0, 1]), int(thw[0, 2])
    ref = torch.from_numpy(np.fromfile(pre + ".px", dtype=np.float32)).reshape(3, gh * p, gw * p)
    # the processor's rows, laid out from the reference's planar picture
    r = ref.reshape(3, gh // 2, 2, p, gw // 2, 2, p).permute(1, 4, 2, 5, 0, 3, 6).reshape(gh * gw, 3, 1, p, p).expand(-1, -1, 2, -1, -1).reshape(gh * gw, -1)
    lv = (px - r).abs() * 127.5
    with torch.no_grad(): rows = m(r.contiguous(), thw).pooler_output
    rows.numpy().astype(np.float32).tofile(pre + ".authors")
    print(f"{pre}: grid {gh}x{gw}; the processor's pixels vs the reference's: {int((lv > 0.01).sum())} of {lv.numel()} values differ, at most {lv.max():.2f} levels; rows {tuple(rows.shape)}")
