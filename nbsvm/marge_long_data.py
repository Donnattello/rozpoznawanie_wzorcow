from pathlib import Path

source = Path("txt_sentoken")

for category in ["pos", "neg"]:
    folder = source / category
    output = Path(f"{category}.txt")

    with open(output, "w", encoding="latin-1") as outfile:
        for file in sorted(folder.glob("*.txt")):
            text = file.read_text(encoding="latin-1")
            text = " ".join(text.split())
            outfile.write(text + "\n")

print("Gotowe!")