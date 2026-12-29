import json
from pathlib import Path

inv = json.loads(Path("data/inventory/field_inventory.json").read_text(encoding="utf-8"))

print("ELEMENT FIELDS")
for key, meta in inv["bootstrap_static"]["element_fields"].items():
    print(f"  {key}: {meta['types']} nulls={meta['nulls']}")

print("\nTEAM FIELDS")
for key, meta in inv["bootstrap_static"]["team_fields"].items():
    print(f"  {key}: {meta['types']} nulls={meta['nulls']}")

print("\nEVENT FIELDS")
print(list(inv["bootstrap_static"]["event_fields"]))

print("\nHISTORY FIELDS")
for key, meta in inv["element_summary"]["history_fields"].items():
    print(f"  {key}: {meta['types']} nulls={meta['nulls']}")

print("\nHISTORY PAST FIELDS")
print(list(inv["element_summary"]["history_past_fields"]))

print("\nPLAYER FIXTURE FIELDS")
print(list(inv["element_summary"]["fixture_fields"]))

print("\nLIVE STATS")
print(list(inv["event_live"]["stats_fields"]))

print("\nFIXTURE FIELDS")
print(list(inv["fixtures"]["fields"]))

print("\nGAME SETTINGS")
print(json.dumps(inv["bootstrap_static"]["game_settings"], indent=2)[:4000])

print("\nGAME CONFIG KEYS")
print(inv["bootstrap_static"]["game_config_keys"])
print(json.dumps(inv["bootstrap_static"]["game_config"], indent=2)[:4000])

print("\nSTATUS", inv["bootstrap_static"]["status_counts"])
print("POSITIONS", inv["bootstrap_static"]["position_counts"])
print("CURRENT", inv["bootstrap_static"]["current_event"])
print("NEXT", inv["bootstrap_static"]["next_event"])
print("CHIPS", json.dumps(inv["bootstrap_static"]["chips"], indent=2))
print("ELEMENT TYPES")
print(json.dumps(inv["bootstrap_static"]["element_types"], indent=2))
print("PHASES")
print(json.dumps(inv["bootstrap_static"]["phases"], indent=2))
print("ELEMENT STATS")
print(json.dumps(inv["bootstrap_static"]["element_stats"], indent=2))
print("SET PIECE KEYS", inv["set_piece_notes"]["team_keys"])
print("SET PIECE SAMPLE")
print(json.dumps(inv["set_piece_notes"]["sample"], indent=2)[:2500])

print("\nSAMPLE PLAYER")
player = inv["bootstrap_static"]["sample_player"]
for key in [
    "id",
    "web_name",
    "first_name",
    "second_name",
    "team",
    "element_type",
    "now_cost",
    "total_points",
    "form",
    "points_per_game",
    "selected_by_percent",
    "status",
    "chance_of_playing_next_round",
    "ep_next",
    "ep_this",
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
    "ict_index",
    "influence",
    "creativity",
    "threat",
    "defensive_contribution",
    "starts",
    "news",
    "tackles",
    "recoveries",
    "clearances_blocks_interceptions",
]:
    print(key, player.get(key))

print("\nTEAMS")
boot = json.loads(Path("data/raw/bootstrap-static.json").read_text(encoding="utf-8"))
for team in boot["teams"]:
    print(
        team["id"],
        team["short_name"],
        team["name"],
        "str",
        team.get("strength"),
        "H/A",
        team.get("strength_overall_home"),
        team.get("strength_overall_away"),
        "pts",
        team.get("points"),
        "pos",
        team.get("position"),
    )

print("\nFINISHED FIXTURE SAMPLE STAT KEYS")
fixture = inv["fixtures"]["finished_sample"]
print("fixture keys", sorted(fixture.keys()))
print("stats identifiers", [s.get("identifier") for s in fixture.get("stats", [])])

print("\nHISTORY SAMPLE")
print(json.dumps(inv["element_summary"]["sample_history"], indent=2))
print("HISTORY PAST")
print(json.dumps(inv["element_summary"]["history_past"], indent=2)[:3000])
print("LIVE SAMPLE STATS")
print(json.dumps(inv["event_live"]["sample"], indent=2)[:2500])
