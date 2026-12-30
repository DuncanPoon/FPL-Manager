import json
from pathlib import Path

nb = json.loads(Path("notebooks/02_match_score_prediction.ipynb").read_text(encoding="utf-8"))
print("cells", len(nb["cells"]))
errors = 0
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    print(f"\n=== cell {i} ===")
    source = "".join(cell.get("source", []))
    if "home_win = matrix.where" in source:
        print("WARNING: old messy calculation still present")
    for out in cell.get("outputs", []):
        if out.get("output_type") == "error":
            errors += 1
            print("ERROR", out.get("ename"), out.get("evalue"))
        elif out.get("output_type") == "stream":
            print("".join(out.get("text", []))[:900])
        elif out.get("output_type") in {"execute_result", "display_data"}:
            data = out.get("data", {})
            if "text/plain" in data:
                print("".join(data["text/plain"])[:900])
            if "image/png" in data:
                print("[image/png]")
print("\nerrors", errors)
