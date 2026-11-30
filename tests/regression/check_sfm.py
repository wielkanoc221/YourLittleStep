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
L = res.get("layout")
check(L is not None, "rzut wygenerowany (model obrysu dostępny)")
if L:
    rooms = L["rooms"]
    for r in rooms:
        P = r["polygon"]
        check(len(P) >= 4 and len(P) % 2 == 0, f"{r['id']}: wielokąt prostokątny ({len(P)} wierzchołków)")
    big = [r for r in rooms if len(r["scenes"]) >= 3]
    if subset:  # sypialnia sama: skala poprawiona z obrysów → pole jak w pełnym przebiegu (7,8 m²)
        check(len(rooms) == 1 and 6.8 <= rooms[0]["area_m2"] <= 8.8, f"sypialnia (podzbiór) {rooms[0]['area_m2'] if rooms else '-'} m² ∈ [6,8; 8,8]")
    check(all(2.4 <= r["ceiling_m"] <= 2.9 for r in big), f"sufity {[r['ceiling_m'] for r in big]} ∈ [2,4; 2,9] m")
    if not subset:
        check(len(rooms) == 4, f"pomieszczenia: {len(rooms)} == 4")
        area = sum(r["area_m2"] for r in rooms)
        check(27 <= area <= 35, f"powierzchnia {area:.1f} m² ∈ [27, 35]")
        check(len(L["openings"]) == 3, f"drzwi: {len(L['openings'])} == 3")
        by = {tuple(sorted(x[-3:] for x in r["scenes"]))[0]: r for r in rooms}
        check(by.get("024") and set(s[-3:] for s in by["024"]["scenes"]) == {"024", "025", "026", "027"}, "salon = 024–027")
        check(by.get("041") and len(by["041"]["scenes"]) == 7, "sypialnia = 041–047")
F = res.get("furniture")
check(F is not None, "meble 3D wygenerowane")
if F and not subset:
    tot = sum(r["area_m2"] for r in F["rooms"].values())
    check(2.0 <= tot <= 6.5, f"powierzchnia mebli {tot:.2f} m² ∈ [2; 6,5]")
    bed = next((F["rooms"][rid] for rid in F["rooms"] if any(s.endswith("041") for s in next(r["scenes"] for r in L["rooms"] if r["id"] == rid))), None)
    check(bed is not None and bed["area_m2"] >= 0.8, f"sypialnia: meble (łóżko) {bed['area_m2'] if bed else 0} m² ≥ 0,8")
    check(len(F["depth"]) >= 10, f"mapy głębi kamer: {len(F['depth'])}")
print(f"czas: {st['duration_s']} s")
sys.exit(1 if fails else 0)
