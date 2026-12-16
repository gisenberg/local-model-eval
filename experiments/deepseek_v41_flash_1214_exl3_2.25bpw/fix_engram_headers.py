"""Hide every tensor except engram.embed.* in the raw DeepSeek Engram shards.

The EXL3 quant ships its own engram.wkv/q_weight/k_weight. ExLlamaV3 maps each
tensor name to whichever file it scans last, so leaving DeepSeek's FP8 copies
visible could pair one file's weight with the other's scale. The header is
rewritten at its original length (JSON allows trailing spaces), so no tensor
data moves. The original headers are saved next to the shards.
"""
import json, os, struct, sys
from pathlib import Path

model = Path(sys.argv[1])
for name in ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"):
    p = model / name
    with open(p, "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
        h = json.loads(raw)
        keep = {k: v for k, v in h.items() if k == "__metadata__" or ".engram.embed." in k}
        drop = sorted(set(h) - set(keep))
        assert sum(".engram.embed." in k for k in keep) == 2, keep.keys()
        new = json.dumps(keep, separators=(",", ":")).encode()
        assert len(new) <= n
        if drop:
            (model / (name + ".orig-header.json")).write_bytes(raw)
            f.seek(8)
            f.write(new.ljust(n, b" "))
            f.flush()
            os.fsync(f.fileno())
    print(name, "kept", {k: (v["dtype"], v["shape"]) for k, v in keep.items() if k != "__metadata__"}, "dropped", drop)
