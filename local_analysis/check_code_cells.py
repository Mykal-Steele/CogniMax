import hashlib
import json
import sys

for path in sys.argv[1:]:
    with open(path) as f:
        nb = json.load(f)
    src = "".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )
    print(path, hashlib.md5(src.encode()).hexdigest())
