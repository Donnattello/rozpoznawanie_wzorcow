from pathlib import Path
import random

random.seed(42)
out = Path("data")
out.mkdir(exist_ok=True)

def split_file(source, train_name, test_name):
    lines = Path(source).read_text(encoding="latin-1").splitlines()
    random.shuffle(lines)
    cut = int(len(lines) * 0.8)
    (out / train_name).write_text("\n".join(lines[:cut]) + "\n", encoding="utf-8")
    (out / test_name).write_text("\n".join(lines[cut:]) + "\n", encoding="utf-8")

split_file("rt-polarity.pos", "train-pos.txt", "test-pos.txt")
split_file("rt-polarity.neg", "train-neg.txt", "test-neg.txt")

with open("train-neg.txt", "a", encoding="utf-8") as f1:
    with open("test-neg.txt", "r", encoding="utf-8") as f2:
        f1.write("\n")
        f1.write(f2.read())

with open("train-pos.txt", "a", encoding="utf-8") as f1:
    with open("test-pos.txt", "r", encoding="utf-8") as f2:
        f1.write("\n")
        f1.write(f2.read())

Path("train-pos.txt").rename("pos.txt")
Path("train-neg.txt").rename("neg.txt")
