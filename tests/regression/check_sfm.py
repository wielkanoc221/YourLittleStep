"""Bramka jakości SfM na zestawie referencyjnym (Release 1).
python tests/regression/check_sfm.py <result.json> [--subset]"""
import json
import math
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

res = json.load(open(sys.argv[1], encoding="utf-8"))
subset = "--subset" in sys.argv
st, poses = res["stats"], res["poses"]
pos = {k[-3:]: v["position"] for k, v in poses.items()}
fails = []


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


check(st["registered"] == st["total"], f"zarejestrowane {st['registered']}/{st['total']}")
check(st["height_std_cm"] < 3.0, f"rozrzut wysokości kamer {st['height_std_cm']} cm < 3")
check(st["tilt_median_deg"] < 1.0, f"pion: mediana {st['tilt_median_deg']}° < 1")
check(st.get("pose_check_deg", 99) < 0.2, f"spójność orientacji {st.get('pose_check_deg')}° < 0.2")
check(st["reproj_error_px"] < 1.5, f"błąd reprojekcji {st['reproj_error_px']} px < 1.5")
if not subset:
    d = lambda a, b: math.dist(pos[a][:2], pos[b][:2])  # noqa: E731
    check(d("028", "029") < 0.05, f"duplikat 028/029: {d('028', '029'):.3f} m < 0.05")
    check(1.0 < d("024", "025") < 1.5, f"odległość 024→025: {d('024', '025'):.2f} m ∈ (1.0, 1.5)")
    check(0.6 < d("041", "042") < 1.2, f"odległość 041→042: {d('041', '042'):.2f} m ∈ (0.6, 1.2)")
t = res.get("tour")
check(t is not None, "spacer wygenerowany")
if t:
    check(t["components"] == 1, f"spacer spójny ({t['components']} składowa)")
    links = {k[-3:]: {l["to"][-3:] for l in v["links"]} for k, v in t["scenes"].items()}
    check(all(links.values()), "każda scena spaceru ma ≥1 przejście")
    if not subset:
        dups = {k[-3:]: v[-3:] for k, v in t["duplicates"].items()}
        check({frozenset(p) for p in dups.items()} == {frozenset(p) for p in [("028", "029"), ("030", "031"), ("042", "043")]},
              f"duplikaty {sorted(dups.items())}")
        check(30 <= len(t["edges"]) <= 50, f"liczba przejść {len(t['edges'])} ∈ [30, 50]")
        check("038" in links.get("039", set()), "łazienka 039 połączona z 038")
        check(not any("047" in links.get(a, set()) for a in ("024", "025", "026")), "brak przejść salon ↔ sypialnia")
print(f"czas: {st['duration_s']} s")
sys.exit(1 if fails else 0)
