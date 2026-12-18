"""Tokenise a SmolVLA task prompt into the 48 ids + 48 mask values the C++ demo reads.
usage: python3 tokenize_prompt.py [--prompt "..."] [--tokenizer ../../model/cpu/tokenizer.json] [--out ../../test_data/prompt_ids.txt]
A trailing newline is added like LeRobot's smolvla_new_line_processor; padding right with id 2 to 48 tokens."""
import argparse
import os

from bpe_tokenizer import BpeTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="Pick up the cube and place it in the box.")
ap.add_argument("--tokenizer", default=os.path.join(HERE, "../../model/cpu/tokenizer.json"))
ap.add_argument("--out", default=os.path.join(HERE, "../../test_data/prompt_ids.txt"))
a = ap.parse_args()
text = a.prompt if a.prompt.endswith("\n") else a.prompt + "\n"
ids, mask = BpeTokenizer(a.tokenizer).encode_padded(text, 48, pad_id=2)
with open(a.out, "w") as f:
    f.write(" ".join(map(str, ids)) + "\n" + " ".join(map(str, mask)) + "\n")
print(sum(mask), "tokens ->", a.out)
