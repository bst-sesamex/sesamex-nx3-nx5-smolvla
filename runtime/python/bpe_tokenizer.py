"""Minimal pure-Python tokenizer for the SmolVLM2 / SmolLM2 tokenizer.json (byte-level BPE, individual digits,
no BOS/EOS, no normaliser).  Matches transformers' AutoTokenizer for plain-text prompts; special-token strings
inside the prompt are NOT parsed (not used by SmolVLA prompts).

    tk = BpeTokenizer("tokenizer.json"); ids, mask = tk.encode_padded("pick up the cube\n", 48, pad_id=2)
"""
import json
import re

# GPT-2 split pattern with \p{L} -> [^\W\d_] and \p{N} -> \d (Python `re` has no Unicode classes)
_PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+|_+| ?_+""", re.UNICODE)


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class BpeTokenizer:
    def __init__(self, path):
        t = json.load(open(path, "r", encoding="utf-8"))
        self.vocab = t["model"]["vocab"]
        merges = t["model"]["merges"]
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(merges)}
        self.b2u = _bytes_to_unicode()
        self.cache = {}

    def _bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                r = self.rank.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            parts = parts[:bi] + [parts[bi] + parts[bi + 1]] + parts[bi + 2:]
        self.cache[word] = parts
        return parts

    def encode(self, text):
        ids = []
        # Digits(individual_digits=True) runs first: every digit becomes its own pre-token
        for chunk in re.split(r"(\d)", text):
            if not chunk:
                continue
            for w in _PAT.findall(chunk):
                u = "".join(self.b2u[b] for b in w.encode("utf-8"))
                ids += [self.vocab[p] for p in self._bpe(u)]
        return ids

    def encode_padded(self, text, max_len=48, pad_id=2):
        ids = self.encode(text)[:max_len]
        mask = [1] * len(ids) + [0] * (max_len - len(ids))
        return ids + [pad_id] * (max_len - len(ids)), mask
