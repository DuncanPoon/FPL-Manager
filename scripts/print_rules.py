import json
from collections import Counter
from pathlib import Path

boot = json.loads(Path("data/raw/bootstrap-static.json").read_text(encoding="utf-8"))
print("STATUS", dict(Counter(p["status"] for p in boot["elements"])))
print("POSITIONS", dict(Counter(p["element_type"] for p in boot["elements"])))
print("CHIPS")
print(json.dumps(boot["chips"], indent=2))
print("ELEMENT TYPES")
print(json.dumps(boot["element_types"], indent=2))
print("SCORING")
print(json.dumps(boot["game_config"].get("scoring"), indent=2))
print("RULES KEYS", list(boot["game_config"].get("rules", {}).keys()))
print(json.dumps(boot["game_config"].get("rules"), indent=2)[:5000])
print("CONTESTS")
print(json.dumps(boot.get("contests"), indent=2)[:2000])
print("NEXT EVENT")
nxt = next(e for e in boot["events"] if e["is_next"])
print(nxt["id"], nxt["name"], nxt["deadline_time"])
print("TOP GW17", next(e for e in boot["events"] if e["id"] == 17)["top_element_info"])
print("most captained", next(e for e in boot["events"] if e["id"] == 17)["most_captained"])
