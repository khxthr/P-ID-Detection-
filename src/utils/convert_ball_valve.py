from pathlib import Path

TRAIN = Path("dataset/labels/train")
VAL = Path("dataset/labels/val")

def convert(folder):
    for file in folder.glob("*.txt"):
        new_lines = []

        with open(file, "r") as f:
            for line in f:
                parts = line.strip().split()

                if not parts:
                    continue

                cls = int(parts[0])

                mapping = {
                    2: 0,    # Ball Valve
                    1: 1,    # Globe Valve
                    19: 2    # Reducer
                }

                if cls in mapping:
                    parts[0] = str(mapping[cls])
                    new_lines.append(" ".join(parts))

        with open(file, "w") as f:
            f.write("\n".join(new_lines))

print("Converting training labels...")
convert(TRAIN)

print("Converting validation labels...")
convert(VAL)    

print("Done!")