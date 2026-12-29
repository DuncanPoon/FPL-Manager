"""Summarize saved FPL snapshots into a field inventory."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "inventory" / "field_inventory.json"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def field_types(rows):
    types = {}
    nulls = Counter()
    for row in rows:
        for key, value in row.items():
            types.setdefault(key, set()).add(type(value).__name__)
            if value is None:
                nulls[key] += 1
    return {
        key: {"types": sorted(types[key]), "nulls": nulls[key]}
        for key in sorted(types)
    }


def main() -> None:
    boot = load(RAW / "bootstrap-static.json")
    fixtures = load(RAW / "fixtures.json")
    sample_player = next(RAW.glob("element-summary-*.json"))
    player = load(sample_player)
    live = load(RAW / "event-17-live.json")
    set_pieces = load(RAW / "team-set-piece-notes.json")

    events = boot["events"]
    current = next(e for e in events if e["is_current"])
    nxt = next(e for e in events if e["is_next"])

    inventory = {
        "bootstrap_static": {
            "top_level_keys": sorted(boot.keys()),
            "counts": {
                "elements": len(boot["elements"]),
                "teams": len(boot["teams"]),
                "events": len(boot["events"]),
                "element_types": len(boot["element_types"]),
                "chips": len(boot["chips"]),
                "phases": len(boot["phases"]),
                "element_stats": len(boot["element_stats"]),
                "total_players": boot["total_players"],
            },
            "element_fields": field_types(boot["elements"]),
            "team_fields": field_types(boot["teams"]),
            "event_fields": field_types(boot["events"]),
            "element_type_fields": field_types(boot["element_types"]),
            "chip_fields": field_types(boot["chips"]),
            "phase_fields": field_types(boot["phases"]),
            "element_stats": boot["element_stats"],
            "game_settings_keys": sorted(boot["game_settings"].keys()),
            "game_config_keys": sorted(boot.get("game_config", {}).keys()),
            "game_settings": boot["game_settings"],
            "game_config": boot.get("game_config"),
            "element_types": boot["element_types"],
            "chips": boot["chips"],
            "phases": boot["phases"],
            "current_event": {
                "id": current["id"],
                "name": current["name"],
                "deadline_time": current["deadline_time"],
                "finished": current["finished"],
                "average_entry_score": current.get("average_entry_score"),
                "most_captained": current.get("most_captained"),
                "top_element": current.get("top_element"),
            },
            "next_event": {
                "id": nxt["id"],
                "name": nxt["name"],
                "deadline_time": nxt["deadline_time"],
            },
            "sample_player": max(boot["elements"], key=lambda p: p["total_points"]),
            "status_counts": dict(Counter(p["status"] for p in boot["elements"])),
            "position_counts": dict(Counter(p["element_type"] for p in boot["elements"])),
        },
        "fixtures": {
            "count": len(fixtures),
            "fields": field_types(fixtures),
            "finished": sum(1 for f in fixtures if f.get("finished")),
            "unfinished": sum(1 for f in fixtures if not f.get("finished")),
            "sample": fixtures[0],
            "finished_sample": next(f for f in fixtures if f.get("finished")),
        },
        "element_summary": {
            "file": sample_player.name,
            "keys": sorted(player.keys()),
            "fixtures_count": len(player["fixtures"]),
            "history_count": len(player["history"]),
            "history_past_count": len(player["history_past"]),
            "fixture_fields": field_types(player["fixtures"]) if player["fixtures"] else {},
            "history_fields": field_types(player["history"]) if player["history"] else {},
            "history_past_fields": field_types(player["history_past"]) if player["history_past"] else {},
            "sample_history": player["history"][-1] if player["history"] else None,
            "history_past": player["history_past"],
        },
        "event_live": {
            "elements": len(live["elements"]),
            "element_keys": sorted(live["elements"][0].keys()),
            "stats_fields": field_types([row["stats"] for row in live["elements"]]),
            "sample": live["elements"][0],
        },
        "set_piece_notes": {
            "last_updated": set_pieces.get("last_updated"),
            "teams": len(set_pieces.get("teams", [])),
            "team_keys": sorted(set_pieces["teams"][0].keys()) if set_pieces.get("teams") else [],
            "sample": set_pieces["teams"][0] if set_pieces.get("teams") else None,
        },
    }
    OUT.write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT}")
    print("players", inventory["bootstrap_static"]["counts"]["elements"])
    print("player fields", len(inventory["bootstrap_static"]["element_fields"]))
    print("history fields", len(inventory["element_summary"]["history_fields"]))
    print("live stats", len(inventory["event_live"]["stats_fields"]))
    print("fixtures finished/unfinished", inventory["fixtures"]["finished"], inventory["fixtures"]["unfinished"])


if __name__ == "__main__":
    main()
