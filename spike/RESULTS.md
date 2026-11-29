# Spike SfM: wyniki (2026-11-29, Release `1`, 24 panoramy X5)

## Najlepsza konfiguracja
`spike/sfm_sph.py <4096>/images out --max-size 4096 --feat 16384 --peak 0.004 --nadir 12 --mapper global`
- kamera natywna `EQUIRECTANGULAR` (bez renderowania widoków perspektywicznych)
- SIFT 16k cech, peak 0,004 (białe ściany), maska czapy nadiru 12°
- dopasowanie exhaustive, **mapper globalny**

## Wyniki
| Wariant | Zarejestrowane | Punkty 3D | Błąd reproj. | Czas (4 CPU) |
|---|---|---|---|---|
| sferyczny, domyślny, incremental | 23/24 (brak 039) | 2767 | 0,65 px | 49 s |
| perspektywiczny rig 12×, sequential | 3 rozłączne modele | 2363 | 0,4–0,7 px | 147 s |
| sferyczny 16k, nadir, incremental | 23/24 (brak 039) | 3332 | 0,68 px | 89 s |
| **sferyczny 16k, nadir, global** | **24/24** | 3302 | 0,76 px | **89 s** (mapowanie 3 s) |
| 6144 px, 24k cech | OOM (16 GB) | | | |

## Jakość (wariant global, wysokość kamery 1,29 m)
- pion: mediana 0,27°, max 1,73° (039)
- wysokość kamer nad podłogą: 1,28–1,34 m (std 1,1 cm), więc skala jest spójna w całym mieszkaniu
- zgodność z mapperem inkrementalnym: mediana 1,7 cm, max 4,3 cm
- trasa zgodna z mieszkaniem: salon → kuchnia → przedpokój → łazienka → przedpokój → sypialnia

## Skala z drzwi (wysokość 2,00 m, podana przez użytkownika)
h = 2 / (1 + tan α / tan β), gdzie α to kąt górnej krawędzi drzwi nad horyzontem, β to kąt styku z podłogą pod horyzontem.

| Zdjęcie | α | β | h | odległość |
|---|---|---|---|---|
| 036 | 56,6° | 70,0° | 1,29 m | 0,47 m |
| 035 | 23,5° | 38,9° | 1,30 m | 1,05 m |
| 040 | 13,8° | 23,7° | 1,28 m | 2,94 m |

Faktyczna wysokość kamery to **ok. 1,29 m** (nie domyślne 1,60 m). Kontrola: szerokość drzwi wejściowych z 040 wynosi 0,93 m (drzwi „90”).

## Wnioski do aplikacji
1. Tryb sferyczny + mapper globalny jako domyślny; incremental jako fallback lub kontrola.
2. **Auto-skala**: wykryć drzwi (detektor + krawędzie pionowe) → h z wielu drzwi, mediana. Użytkownik nie musi znać wysokości statywu; profil służy tylko do kontroli spójności (ostrzeżenie przy rozbieżności > 5%).
3. Duplikaty pozycji (028/029, 030/031, 042/043: 0,00 m), czyli scalanie w auto-spacerze (wybór ostrzejszego lub lepiej naświetlonego).
4. Chmura punktów jest rzadka (białe ściany), więc geometria pomieszczeń z modelu layoutu per panorama, a SfM tylko do póz i skali.
5. Wysokość sufitu z SfM jest niewiarygodna (mało punktów na suficie), więc liczona z layoutu.
6. Pamięć: 6144 px i 24k cech przekracza 16 GB, więc limit 4096 px / 16k cech albo przetwarzanie partiami.
7. Guided matching nie działa z kamerą sferyczną (ograniczenie COLMAP).
