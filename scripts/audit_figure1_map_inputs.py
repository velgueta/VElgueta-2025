#!/usr/bin/env python3
"""Audit Figure 1b inputs without GMT, redownloading catalogs, or changing selections.

The station epoch window is bookkeeping from the paper caption, not a new map
filter. The map notebook still passes all station records to its plotting call.
"""
import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path


def read_table(path, delimiter=","):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=delimiter))
    return rows, {"path": str(path), "bytes": path.stat().st_size,
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "rows": len(rows), "columns": list(rows[0]) if rows else []}


def coordinates(row, lon_key, lat_key):
    return float(row[lon_key]), float(row[lat_key])


def in_frame(row, lon_key, lat_key, region):
    lon, lat = coordinates(row, lon_key, lat_key)
    return region[0] <= lon <= region[1] and region[2] <= lat <= region[3]


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    notebook_path = root / "notebooks/Map_seisRainier.ipynb"
    notebook = json.loads(notebook_path.read_text())
    region = None
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "RR" for t in node.targets):
                region = ast.literal_eval(node.value)
    if region is None:
        raise ValueError("Map region RR not found in the notebook")
    inputs = {}
    tables = {}
    for role, name, delimiter in [
        ("main_catalog", "pnsn_event_export_20240613.csv", ","),
        ("swarm_overlay", "fig1b_swarm_events.csv", ","),
        ("template_overlay", "fig1b_template_event.csv", ","),
        ("station_inventory", "MtRainier_seis.txt", "|"),
        ("cable_locations", "Paradise2NisquallyEntrace_Channels.csv", ","),
    ]:
        rows, meta = read_table(root / "text-file" / name, delimiter)
        meta["path"] = str(Path("text-file") / name)
        inputs[role], tables[role] = meta, rows
    events = {}
    for role in ["main_catalog", "swarm_overlay", "template_overlay"]:
        rows = tables[role]
        dates = [dt.datetime.strptime(row["Time UTC"], "%Y/%m/%d %H:%M:%S") for row in rows]
        events[role] = {
            "rows": len(rows), "unique_event_ids": len({row["Evid"] for row in rows}),
            "observed_first_event_utc": min(dates).isoformat() + "Z",
            "observed_last_event_utc": max(dates).isoformat() + "Z",
            "event_centers_inside_region": sum(in_frame(row, "Lon", "Lat", region) for row in rows),
            "magnitude_range": [min(float(row["Magnitude"]) for row in rows), max(float(row["Magnitude"]) for row in rows)],
            "depth_km_range": [min(float(row["Depth Km"]) for row in rows), max(float(row["Depth Km"]) for row in rows)],
        }
    ids = {role: {row["Evid"] for row in tables[role]} for role in events}
    stations = tables["station_inventory"]
    begin, end = dt.datetime(2023, 8, 23), dt.datetime(2024, 6, 14)
    active = [row for row in stations if dt.datetime.fromisoformat(row["StartTime"]) < end
              and dt.datetime.fromisoformat(row["EndTime"]) >= begin]
    outside = [row for row in stations if row not in active]
    cable = tables["cable_locations"]
    info = {
        "panel": "Figure 1b", "panel_author": "Veronica Gaete-Elgueta (confirmed by author)",
        "notebook": "notebooks/Map_seisRainier.ipynb",
        "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        "inputs": inputs, "events": events,
        "layer_accounting": {
            "total_event_rows_passed_to_plot_calls": sum(len(tables[role]) for role in events),
            "unique_event_ids_across_layers": len(set.union(*ids.values())),
            "swarm_ids_also_in_main": len(ids["swarm_overlay"] & ids["main_catalog"]),
            "template_ids_also_in_main": len(ids["template_overlay"] & ids["main_catalog"]),
            "deduplication_applied_by_map_code": False,
            "note": "Overlays repeat plotting layers; row totals are not counts of additional earthquakes.",
        },
        "station_accounting": {
            "input_rows": len(stations),
            "unique_network_station_ids": len({row["#Network"] + "." + row["Station"] for row in stations}),
            "rows_passed_to_plot_call": len(stations),
            "station_centers_inside_region": sum(in_frame(row, "Longitude", "Latitude", region) for row in stations),
            "epoch_audit_window_start_utc": begin.isoformat() + "Z",
            "epoch_audit_window_end_exclusive_utc": end.isoformat() + "Z",
            "epochs_overlapping_paper_map_period": len(active),
            "epochs_outside_paper_map_period": len(outside),
            "outside_period_ids": [row["#Network"] + "." + row["Station"] for row in outside],
            "epoch_filter_applied_by_map_code": False,
            "short_station_list_used_for_plot": False,
        },
        "cable_accounting": {
            "input_channels": len(cable),
            "channels_with_finite_locations": sum(all(math.isfinite(v) for v in coordinates(row, "Longitude [\u00b0]", "Latitude [\u00b0]")) for row in cable),
        },
        "plot_settings": {
            "region_west_east_south_north": region, "projection": "M15c",
            "relief": {"provider_call": "pygmt.datasets.load_earth_relief", "resolution": "03s", "illumination_azimuth": 315, "transparency": 30},
            "depth_palette_as_coded": "roma.cpt", "event_symbol_size_formula_as_coded": "0.2 + 0.1 * Magnitude",
            "legend_symbol_sizes_as_coded": {"M1": 0.4, "M2": 0.5, "M3": 0.6},
            "event_date_filter_applied": False, "magnitude_filter_applied": False, "depth_filter_applied": False,
        },
        "assembly": {"figure_1_manually_assembled": True, "figure_1a_author_confirmed": False,
                     "final_assembly_not_a_separate_analysis_notebook_requirement": True},
        "validation": {"type": "input/source audit only", "native_GMT_render_executed_here": False},
    }
    text = json.dumps(info, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(args.output)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
