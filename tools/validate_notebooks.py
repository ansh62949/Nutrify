import json
import glob
import ast
import re
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
nbs = sorted(glob.glob(str(repo_root / "notebooks" / "*.ipynb")))
cell_id_pattern = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
for nb_path in nbs:
    with open(nb_path, encoding="utf-8") as f:
        data = json.load(f)
    print(f"Checking {nb_path} ({len(data['cells'])} cells)...")
    seen_cell_ids = set()
    for idx, cell in enumerate(data["cells"]):
        cell_id = cell.get("id")
        if not isinstance(cell_id, str) or not cell_id_pattern.fullmatch(cell_id):
            raise ValueError(f"{nb_path}: cell {idx} has a missing or invalid ID.")
        if cell_id in seen_cell_ids:
            raise ValueError(f"{nb_path}: duplicate cell ID {cell_id!r}.")
        seen_cell_ids.add(cell_id)
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            kept, skip = [], False
            for line in src.split("\n"):
                if skip or line.strip().startswith(("!", "%")):
                    skip = line.rstrip().endswith("\\")
                    continue
                kept.append(line)
            py_src = "\n".join(kept)
            try:
                ast.parse(py_src)
            except SyntaxError as e:
                print(f"  [SYNTAX ERROR] Cell {idx} in {nb_path}: {e}")
                raise

print(f"[SUCCESS] All {len(nbs)} notebooks have valid JSON and Python syntax!")

