import json
from pathlib import Path

nb = json.loads(Path("notebooks/01_collected_fpl_data.ipynb").read_text(encoding="utf-8"))
print("cells", len(nb["cells"]))
errors = 0
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    outputs = cell.get("outputs", [])
    print(f"\n=== cell {i} outputs={len(outputs)} exec={cell.get('execution_count')} ===")
    for out in outputs:
        if out.get("output_type") == "error":
            errors += 1
            print("ERROR", out.get("ename"), out.get("evalue"))
            print("".join(out.get("traceback", [])[-8:]))
        elif out.get("output_type") == "stream":
            text = "".join(out.get("text", []))
            print(text[:800])
        elif out.get("output_type") in {"execute_result", "display_data"}:
            data = out.get("data", {})
            if "text/plain" in data:
                text = "".join(data["text/plain"])
                print(text[:800])
            if "image/png" in data:
                print("[image/png]")
print("\nerrors", errors)
