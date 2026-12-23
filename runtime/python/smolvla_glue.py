"""CPU glue of the SmolVLA pipeline (numpy only, no torch).  Used by the verification scripts and by the board
Python runtime.  `run(name, inputs)` is any callable that executes one exported part (onnxruntime or PyBSNN).

Static design: 3 camera slots (64 image tokens each), 48 prompt tokens, 1 state token = 241 prefix tokens;
50 action tokens, 10 Euler steps.  Missing cameras / padded prompt tokens are handled by additive -100 bias masks
and by the position-id table (cumsum of the valid mask), exactly like the LeRobot code does with its pad masks.
"""
import math
import numpy as np

S_ALL, NC, NTOK, CH, ADIM, STEPS = 241, 3, 64, 50, 32, 10
HID, EXPH = 960, 720
NEG = -100.0


def rope_tables(pos, hd=64, max_wavelength=10000.0):
    """pos: [n] float -> cos, sin of shape [1,1,n,64] in the 'duplicated halves' layout used by the NPU graph."""
    ts = max_wavelength ** ((2.0 / hd) * np.arange(hd // 2, dtype=np.float32))
    r = (pos.astype(np.float32)[:, None] / ts[None, :]).astype(np.float32)
    c, s = np.cos(r), np.sin(r)
    return (np.concatenate([c, c], -1)[None, None].astype(np.float32),
            np.concatenate([s, s], -1)[None, None].astype(np.float32))


def sinusoid_time(t, dim=EXPH, min_period=0.004, max_period=4.0):
    frac = np.linspace(0.0, 1.0, dim // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** frac
    x = (1.0 / period * 2 * math.pi) * float(np.float32(t))
    return np.concatenate([np.sin(x), np.cos(x)]).astype(np.float32)[None, None]  # [1,1,720]


def build_masks(cam_valid, lang_mask):
    """cam_valid: 3 bools, lang_mask: [48] 0/1.  Returns the per-sample tensors for prefix and expert parts."""
    valid = np.concatenate([np.repeat(np.asarray(cam_valid, bool), NTOK), np.asarray(lang_mask, bool), [True]])
    att = np.zeros(S_ALL, np.int32)
    att[-1] = 1                                     # state token: images/prompt cannot attend to it
    cum = np.cumsum(att)
    m2 = (cum[None, :] <= cum[:, None]) & (valid[:, None] & valid[None, :])
    pbias = np.where(m2, 0.0, NEG).astype(np.float32)               # [241,241]
    pbias = np.tile(pbias, (3, 1))[None, None]                       # rows r*S+s -> [1,1,723,241]
    pos = np.cumsum(valid) - 1
    cos, sin = rope_tables(pos.astype(np.float32))                   # [1,1,241,64]
    off = int(valid.sum())
    cosE, sinE = rope_tables((off + np.arange(CH)).astype(np.float32))
    vb = np.where(valid, 0.0, NEG).astype(np.float32)               # [241]
    causal = np.where(np.tril(np.ones((CH, CH), bool)), 0.0, NEG).astype(np.float32)
    ms = np.concatenate([np.tile(vb, (CH, 1)), causal], 1)           # [50,291]
    maskS = np.tile(ms, (3, 1))[None, None]                          # [1,1,150,291]
    maskC = np.tile(np.tile(vb, (CH, 1)), (3, 1))[None, None]       # [1,1,150,241]
    return dict(cos=cos, sin=sin, pbias=pbias, cosE=cosE, sinE=sinE, maskS=maskS.astype(np.float32),
                maskC=maskC.astype(np.float32))


def build_embs(img_embs, lang_ids, lang_table, state, state_w, state_b):
    """img_embs: list of 3 arrays [1,64,960] (vision output, already x sqrt(960)); lang_table [V,960] (fp16 ok)."""
    lang = lang_table[lang_ids].astype(np.float32) * math.sqrt(HID)   # [48,960]
    st = np.zeros(32, np.float32); st[:len(state)] = state
    se = st @ state_w.T + state_b                                      # state_proj
    e = np.concatenate([np.concatenate(img_embs, 1)[0], lang, se[None]], 0)
    return e[None].astype(np.float32)                                  # [1,241,960]


def sample_actions(run, cfg, imgs, cam_valid, lang_ids, lang_mask, state, noise, tables, steps=STEPS, vision=None):
    """imgs: list of 3 [1,3,512,512] float arrays in [-1,1] (invalid cameras: any array, e.g. all -1).
    cfg: dict(parts=..)  describes the parts: vision parts list, prefix parts, expert parts (see pipeline spec).
    vision: optional callable(cfg["vision"], patches, cam_valid) -> image embeddings (GPU + NPU schedule).
    Returns normalised padded actions [1,50,32]."""
    img_embs = [patchify(imgs[i]) if cam_valid[i] else np.zeros((1, NTOK, HID), np.float32)
                for i in range(NC)]
    if vision is not None:
        img_embs = vision(cfg["vision"], img_embs, cam_valid)
    else:
        # Keep a vision stage loaded for both cameras before switching weights.
        for part in cfg["vision"]:
            for i in range(NC):
                if cam_valid[i]:
                    out = run(part["name"], {part["in"]: img_embs[i]})
                    img_embs[i] = out[part["out"]].copy()
    embs = build_embs(img_embs, lang_ids, tables["embed"], state, tables["state_w"], tables["state_b"])
    mk = build_masks(cam_valid, lang_mask)
    # two residual streams: image tokens / prompt+state tokens (separate INT16 scales on the NPU)
    xi, xt = np.ascontiguousarray(embs[:, :NC * NTOK]), np.ascontiguousarray(embs[:, NC * NTOK:])
    cache = {}
    for p in cfg["prefix"]:
        feeds = {"xi": xi, "xt": xt, "cos": mk["cos"], "sin": mk["sin"], "bias": mk["pbias"],
                 "cosT": np.ascontiguousarray(mk["cos"].transpose(0, 1, 3, 2)), "sinT": np.ascontiguousarray(mk["sin"].transpose(0, 1, 3, 2))}
        o = run(p["name"], feeds)
        if p.get("hidden_out"):
            xi, xt = o["hid_img"], o["hid_txt"]
        for k in p["cache_out"]:
            cache[k] = o[k]
    x = noise.astype(np.float32)
    dt = -1.0 / steps
    for s in range(steps):
        t = 1.0 + s * dt
        temb = sinusoid_time(t)
        h = x
        for p in cfg["expert"]:
            feeds = {p["x"]: h, "temb": temb, "cosE": mk["cosE"], "sinE": mk["sinE"], "maskS": mk["maskS"],
                     "maskC": mk["maskC"]}
            for k in p["cache_in"]:
                feeds[k] = cache[k]
            h = run(p["name"], feeds)[p["out"]]
        x = x + np.float32(dt) * h
    return x


def preprocess_image(rgb, size=512):
    """rgb: HxWx3 uint8 (RGB).  LeRobot: resize_with_pad(size,size, pad_value=0) in [0,1] then *2-1 (SigLIP range).
    Returns [1,3,size,size] float32."""
    import cv2
    h, w = rgb.shape[:2]
    ratio = max(w / size, h / size)
    rh, rw = int(h / ratio), int(w / ratio)
    r = cv2.resize(rgb.astype(np.float32) / 255.0, (rw, rh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((size, size, 3), np.float32)
    out[size - rh:, size - rw:] = r          # pad on top and left
    return (out * 2.0 - 1.0).transpose(2, 0, 1)[None].astype(np.float32)


def patchify(img):
    """[1,3,512,512] -> [1,768,32,32], channel index = c*256 + i*16 + j (flattened 16x16x3 patch, conv-weight order)."""
    x = img.reshape(1, 3, 32, 16, 32, 16).transpose(0, 1, 3, 5, 2, 4)
    return np.ascontiguousarray(x.reshape(1, 768, 32, 32))


# static part table of the delivered split (must match smolvla_parts.SPLIT); no torch needed
SPLIT = dict(vision=[(0, 6), (6, 12)], prefix=[(0, 3), (3, 6), (6, 9), (9, 12), (12, 16)], expert=[(0, 6), (6, 12), (12, 16)])


def pipeline(split=SPLIT):
    """returns (cfg for sample_actions, io dict part -> {inputs, outputs, shapes})"""
    S, C = S_ALL, CH
    kv = lambda a, b: sum([["kt%d" % l, "v%d" % l] for l in range(a, b)], [])
    cfg, io = dict(vision=[], prefix=[], expert=[]), {}
    for i, (a, b) in enumerate(split["vision"]):
        nm = "smolvla_vision%d" % (i + 1)
        xin, xout = ("patches" if a == 0 else "hid"), ("img_emb" if b == 12 else "hid_out")
        cfg["vision"].append({"name": nm, "in": xin, "out": xout})
        io[nm] = dict(inputs=[xin], outputs=[xout], shapes={"patches": (1, 768, 32, 32), "hid": (1, 1024, 768),
                                                          "hid_out": (1, 1024, 768), "img_emb": (1, 64, 960)})
    for i, (a, b) in enumerate(split["prefix"]):
        nm = "smolvla_prefix%d" % (i + 1)
        outs = (["hid_img", "hid_txt"] if b < 16 else []) + kv(a, b)
        cfg["prefix"].append(dict(name=nm, hidden_out=b < 16, cache_out=kv(a, b)))
        SI, ST = NC * NTOK, S - NC * NTOK
        sh = {"xi": (1, SI, 960), "xt": (1, ST, 960), "hid_img": (1, SI, 960), "hid_txt": (1, ST, 960),
              "cos": (1, 1, S, 64), "sin": (1, 1, S, 64),
              "cosT": (1, 1, 64, S), "sinT": (1, 1, 64, S), "bias": (1, 1, 3 * S, S)}
        sh.update({n: ((1, 5, 64, S) if n.startswith("kt") else (1, 5, S, 64)) for n in kv(a, b)})
        io[nm] = dict(inputs=["xi", "xt", "cos", "sin", "bias", "cosT", "sinT"], outputs=outs, shapes=sh)
    for i, (a, b) in enumerate(split["expert"]):
        nm = "smolvla_expert%d" % (i + 1)
        xin, xout = ("x_t" if a == 0 else "hid"), ("v_t" if b == 16 else "hid_out")
        cfg["expert"].append(dict(name=nm, x=xin, cache_in=kv(a, b), out=xout))
        sh = {"x_t": (1, C, 32), "hid": (1, C, 720), "hid_out": (1, C, 720), "v_t": (1, C, 32), "temb": (1, 1, 720),
              "cosE": (1, 1, C, 64), "sinE": (1, 1, C, 64), "maskS": (1, 1, 3 * C, S + C), "maskC": (1, 1, 3 * C, S)}
        sh.update({n: ((1, 5, 64, S) if n.startswith("kt") else (1, 5, S, 64)) for n in kv(a, b)})
        io[nm] = dict(inputs=[xin, "temb", "cosE", "sinE", "maskS", "maskC"] + kv(a, b), outputs=[xout], shapes=sh)
    return cfg, io
