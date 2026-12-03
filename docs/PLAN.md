# Pano360 Studio — snapshot planu

Status: **v3, 2026-12-02** (wersjonowanie aplikacji; gęste 3D odłożone do czasu GPU NVIDIA). Po każdej iteracji aktualizować sekcje „Decyzje” i „Status kroków”.

## 1. Cel
Aplikacja na Windows, która z panoram 360 JPEG robi:
- **dollhouse** (model 3D GLB),
- **wymiarowanie** (poglądowe),
- **wirtualny spacer**,
- **eksport web** (statyczna strona dla klienta).

## 2. Decyzje
| Temat | Decyzja |
|---|---|
| Kamera | Insta360 X5, JPEG equirect 2:1 eksportowany z Insta360 Studio (poziomowanie horyzontu ON); bez `.insp` i bez SDK |
| Zdjęcia | kilka, gęsto na pomieszczenie; stała wysokość statywu |
| Skala | **automatycznie z drzwi** (2,00 m; mediana z wielu drzwi); wysokość kamery z profilu tylko do kontroli spójności |
| Geometria | głównie prostokątne pomieszczenia, ale też **skosy** i **wiele kondygnacji** |
| Dokładność | poglądowa (±5–10%) |
| Język UI | PL; teksty przez Qt `.ts`, żeby później dodać EN |
| Licencje | tylko komercyjnie darmowe; **bez** SuperPoint, DA V2 Base/Large i OpenMVS (AGPL) |
| Build | GitHub Actions `windows-latest` → `.exe` + instalator |
| Zasada | **pełna automatyka**: dollhouse i spacer generują się same; ręcznie tylko adnotacje (opisy, punkty, wymiary) i opcjonalne korekty; edycja niedestrukcyjna |
| Priorytet | od 2026-11-29: najpierw SfM → auto-spacer → auto-layout → auto-dollhouse |
| Styl pracy | iteracyjnie, każdy krok testowalny; komunikacja zwięzła i techniczna |

## 2a. Standard jakości: premium (wymagania mierzalne)
Każdy krok przechodzi te bramki, zanim zostanie oznaczony ✅.

**Płynność**
- viewer i dollhouse: **60 fps** na zintegrowanym GPU (Intel Iris Xe / UHD 7xx) w 1080p, 30 fps na mobile; mierzone automatycznie w testach
- pierwsza klatka spaceru w web < 2 s na łączu 20 Mb/s (niska rozdzielczość od razu, potem doczytywanie kafli multires)
- przejście między scenami: przelot kamery 3D ok. 600–800 ms, ease-in-out, bez czarnej klatki i bez „mrugnięcia” tekstury (preload sąsiadów)
- UI nigdy nie blokuje się > 100 ms; każda ciężka praca w tle z postępem i możliwością anulowania

**Bez skaz w obrazie**
- ostrość: kafle multires do pełnych 11904 px przy zoomie; mipmapy, filtrowanie anizotropowe
- brak szwów na łączeniach kafli i na biegunach; nadir zawsze zamaskowany (logo lub inpaint)
- dollhouse: brak dziur, Z-fightingu i rozciągniętych tekstur; okna i lustra obsłużone; spójna ekspozycja między ścianami
- zarządzanie kolorem: sRGB end-to-end, bez przesunięć tonalnych między desktopem a web

**Niezawodność**
- pipeline wznawialny po przerwaniu (cache etapów), deterministyczny wynik
- automat zawsze ocenia własną pewność; przy niskiej pewności czytelny komunikat zamiast cichego złego wyniku
- zero crashy: każdy wyjątek przechwycony i zalogowany, czytelny komunikat PL; log do pliku dla wsparcia
- regresja jakości: zestaw referencyjny (Release `1` + kolejne mieszkania) z metrykami (błąd poz, błąd wymiarów, fps), uruchamiany w CI

**Wygląd i UX**
- spójny design system: ciemny motyw, jedna typografia, siatka 8 px, ikony SVG, animacje 150–250 ms
- viewer web: minimalistyczny, bez elementów „technicznych”; branding klienta; pełna obsługa dotyku, pinch-zoom, gyro na mobile
- dostępność: kontrast WCAG AA, obsługa klawiatury
- teksty PL bez anglicyzmów, spójna terminologia

**Wydanie**
- podpisany instalator, auto-update, ikona, ekran startowy
- testy na realnych GPU (NVIDIA, AMD, Intel) przed każdym wydaniem

## 3. Stack
- **Desktop:** Python 3.12, uv, PySide6, QtWebEngine; build przez PyInstaller (lub Nuitka) i Inno Setup
- **Obraz:** OpenCV, Pillow, exiftool/piexif (XMP GPano), py360convert
- **Maski:** Grounding DINO + SAM 2 (Apache); inpaint przez LaMa (Apache)
- **Pozy (SfM):** COLMAP / OpenMVG (kamera sferyczna); dopasowania LightGlue + ALIKED (zapasowo DISK)
- **Layout:** HorizonNet / LGT-Net uruchamiane przez ONNX Runtime + DirectML (fallback CPU)
- **Głębia:** Depth Anything V2 Small, COLMAP MVS; opcja do testu: MoGe (sprawdzić licencję)
- **Geometria:** NumPy, Shapely, trimesh, Open3D (TSDF/Poisson); mvs-texturing (BSD, opcja); eksport GLB
- **Viewer (desktop + web):** TypeScript, Vite, Three.js, tween.js/GSAP
- **Web assets:** pyvips (kafelki multires), tekstury WebP/KTX2
- **Dane:** plik projektu `*.ylsproj` (JSON) z `schema_version` i migracjami; cache podglądów w katalogu cache użytkownika
- **Testy:** pytest (pipeline), Playwright (viewer)

### Darmowe vs licencjonowane: brak realnej straty jakości
| Pomijamy | Zamiennik | Różnica |
|---|---|---|
| SuperPoint | ALIKED (+LightGlue) | porównywalne, często równe lub lepsze |
| DA V2 Large | DA V2 Small | słabsze detale głębi; głębia jest tylko pomocnicza (geometrię daje SfM i layout) |
| Qt commercial | PySide6 LGPL | brak różnicy |

## 4. Pipeline
```
JPEG 360 → import + walidacja + profil sprzętu
        → maski (statyw, lustra, okna, szyby, TV, ludzie)
        → SfM z maskami: pozy panoram + skala
        → layout pomieszczeń + edycja (ściany, otwory, skosy)
        → propagacja masek 3D (okno/lustro zaznaczone raz → wszystkie zdjęcia)
        → geometria z obrysów + projekcja tekstur z panoram → GLB
        → łączenie pomieszczeń i kondygnacji (schody / ręczny offset Z)
        → spacer (hotspoty z póz) + pomiary + retusz
        → eksport web (statyczny folder/ZIP)
```

## 5. Workflow użytkownika
| # | Etap | Automat | Użytkownik |
|---|---|---|---|
| 1 | Import | walidacja, grupowanie po czasie | folder, profil sprzętu (wysokość, statyw), przypisanie do pięter |
| 2 | Maski | statyw, lustra, okna, szyby, TV | poprawki klikiem (SAM 2) i pędzlem; wyjątki |
| 3 | Wyrównanie | pozy i rzut pozycji | poprawa/wykluczenie źle dopasowanego zdjęcia |
| 4 | Pomieszczenia | obrys ścian, podział na pokoje | narożniki, ściany, drzwi/okna, skosy, nazwy |
| 5 | Dollhouse | mesh i tekstury | źródło tekstury per ściana, artefakty, wysokość sufitu |
| 6 | Spacer | auto-hotspoty | dodawanie i usuwanie przejść, scena i kierunek startowy |
| 7 | Pomiary | powierzchnie | wymiary, opisy, info-punkty |
| 8 | Retusz | blur twarzy i tablic, łatka nadiru | ekspozycja, logo w nadirze |
| 9 | Eksport | kafle, kompresja, strona | branding, jakość, hasło, moduły, format |

### Wpływ użytkownika na wynik
- **Dollhouse:**
  - geometria: pełna edycja
  - tekstury: źródło, jasność
  - przezroczystość ścian, ukrywanie sufitów
  - styl: realistyczny lub makieta
  - rozsunięcie pięter
  - widok startowy, auto-obrót
- **Spacer:**
  - sceny i przejścia
  - start: scena i kierunek
  - hotspoty i info-punkty
  - typ przejścia: przelot 3D, fade lub cięcie
  - UI: logo, kolory, menu pokoi, minimapa, przełączniki modułów
- **Rzut 2D:** wymiary, nazwy, powierzchnie, styl, północ
- **Eksport:** rozdzielczość, kompresja, wersja mobilna, dostęp (publiczny / hasło / wygasający link na własnym serwerze)

## 6. Architektura rozszerzeń (ustalona teraz, kroki 0–2)
1. **Niedestrukcyjność:** oryginalne JPEG są nietykalne; każda scena ma stos operacji, a render = oryginał + stos.
2. **Wspólny interfejs operacji**, rejestrowanych przez entry points lub folder `plugins/`:
   ```python
   class Operation:
       id: str
       params_schema: dict          # UI generowane automatycznie
       def apply(self, img, params, ctx) -> img
   ```
3. **Pipeline z niezależnych etapów:** każdy etap ma wejście i wyjście w `project.json` oraz cache; etapy można wymieniać i dodawać.
4. **Wersjonowanie:** `schema_version` + migracje projektów.
5. **Viewer modułowy:** moduły TS włączane flagami w configu eksportu.
6. **Ciężkie obliczenia w tle:** kolejka zadań, UI nie blokuje się.

**Na później (bez przebudowy):**
- filtry: HDR, WB, denoise, LUT
- AI: inpainting, home staging, niebo w oknach
- dollhouse: style i oświetlenie
- spacer: audio i wideo
- eksport: DXF, OBJ, USDZ, wideo przelotu
- Gaussian Splatting (gsplat) jako dodatkowy tryb widoku

## 7. Dollhouse: podejście
Brak gotowej biblioteki „dollhouse z 360”. Ok. 70% to gotowe klocki z sekcji 3, ok. 30% to własny kod:
1. Geometria z obrysów: ściany z poligonu, cięcie skosami, otwory drzwi i okien (Shapely + trimesh).
2. Projekcja tekstur equirect → płaszczyzna: wybór najlepszego ujęcia per ściana + blending.
3. Widok dollhouse: cutaway ścian od strony kamery, zdejmowanie sufitu, rozsuwanie pięter.
4. Przejście panorama ↔ dollhouse: przelot kamery do pozy i podmiana na sferę.

Płaskie ściany z obrysu zamiast meshu z MVS, bo białe ściany dają w MVS dziury i falowanie. MVS i głębia służą tylko do skosów i mebli.

## 8. Maski
Lustra, szyby i okna psują SfM (fałszywe cechy), głębię (pomieszczenie „za ścianą”) i tekstury (odbicia, prześwietlenia).

| Etap | Użycie maski |
|---|---|
| SfM | wykluczenie pikseli z cech (natywne maski COLMAP) |
| Głębia / mesh | wykluczenie z fuzji |
| Tekstury | okno = otwór w ścianie; lustro = płaszczyzna z teksturą ściany (inpaint) lub materiał lustrzany |

**Źródło masek:**
- auto: Grounding DINO → SAM 2, liczone na ścianach cubemapy i rzutowane na equirect
- ręcznie: klik SAM 2 i pędzel
- propagacja 3D: jedno zaznaczenie obsługuje wszystkie zdjęcia oraz geometrię, tekstury i rzut 2D

Maski są niedestrukcyjne: `{"op":"mask","class":"mirror",...}` w stosie sceny.

**Statyw: automatycznie.** Po poziomowaniu statyw jest zawsze w nadirze.
- czapa nadiru (domyślnie 15–25°) ustawiana w profilu sprzętu
- SAM 2 z punktem w nadirze doprecyzowuje kształt (na widoku perspektywicznym w dół)
- wypełnienie do wyboru: inpaint (LaMa) / logo / blur / brak
- teksturę podłogi pod statywem biorą sąsiednie zdjęcia
- ręcznie tylko wyjątki: cień daleko od nadiru, zdjęcie z ręki lub inny statyw

## 9. Kroki pracy (iteracje)
Każdy krok ma kryterium akceptacji (DoD).

| # | Krok | DoD |
|---|---|---|
| 0 | Repo, struktura, uv, CI Windows (pusty `.exe`) | artefakt `.exe` z Actions uruchamia się |
| 1 | Okno PySide6 + Three.js w QWebEngine; 1 panorama | obracanie widoku na zdjęciu X5 |
| 2 | Import wielu JPEG, walidacja, profil sprzętu, `project.json` (schema), stos operacji, kolejka zadań | zapis i odczyt projektu; testowa operacja w stosie |
| 3 | **Spike SfM** (skrypty, bez UI): pozy 24 panoram + chmura punktów + skala z wysokości kamery; maska nadiru auto | rzut z góry pozycji kamer zgodny ze ścieżką po mieszkaniu |
| 4 | SfM w aplikacji (sferyczny + global, zadanie w tle, postęp, anulowanie, cache), pion, skala z profilu; wynik w projekcie | 1 klik „Przetwórz”, 24/24 pozy zapisane w `.ylsproj`; test regresji na Release `1` |
| 5 | **Auto-spacer**: graf sąsiedztwa z póz i widoczności → hotspoty, przejścia w viewerze | nawigacja po mieszkaniu bez ręcznej pracy; po kroku 6: odfiltrowanie przejść przez ściany |
| 6 | **Auto-layout** (+ auto-skala z drzwi, wysokość sufitu): obrys per panorama (HorizonNet/LGT-Net), grupowanie panoram w pomieszczenia, fuzja obrysów w układzie świata, drzwi i przejścia | rzut 2D mieszkania w metrach bez ręcznej pracy |
| 7 | **Auto-dollhouse**: geometria z obrysów + projekcja tekstur z panoram, cutaway, przejście dollhouse ↔ panorama | GLB całego mieszkania automatycznie |
| 8 | Maski luster i okien (Grounding DINO + SAM 2) wpięte w SfM i tekstury | odbicia i okna nie psują modelu |
| 9 | Adnotacje: opisy, info-punkty, wymiary, nazwy pokoi (jedyna praca ręczna) | punkty widoczne w spacerze i dollhouse |
| 10 | Korekty opcjonalne: edytor ścian i otworów, skosy, wiele kondygnacji | poprawa wyniku automatu bez utraty reszty |
| 11 | Retusz (inpaint nadiru, logo, blur twarzy i tablic) + eksport web (multires, branding, moduły) | działa z dowolnego hostingu |
| 12 | Instalator, podpis kodu, optymalizacja | instalacja na czystym Windows |

## 10. Koszty
- Biblioteki: **0 zł**.
- Opcjonalne:
  - podpis kodu: Azure Trusted Signing ok. 10 $/mies. lub certyfikat OV/EV ok. 200–600 $/rok
  - GitHub Actions dla repo prywatnego: 2000 min/mies. za darmo, minuty Windows liczone ×2
  - hosting spacerów: statyczny, na start darmowy

## 11. Otwarte kwestie
- [x] Repo GitHub: `YourLittleStep`, prywatne
- [ ] Przykładowe zdjęcia: 1 mieszkanie, ze skosem, lustrem i oknami; wysokość statywu; typ statywu lub kija
- [ ] Formaty rzutu 2D: PDF / PNG / DXF
- [ ] Hosting web: ZIP dla klienta czy własny serwer
- [ ] Prywatność: blur, hasło
- [ ] Minimalny sprzęt docelowy (GPU czy tylko CPU)
- [ ] Branding w viewerze
- [ ] Licencja wag: Grounding DINO, LaMa, MoGe (sprawdzić przed użyciem)
- [ ] **Model obrysu (HorizonNet) — licencja wag**: kod MIT, ale wagi trenowane na ZInD (Zillow), który dopuszcza użycie niekomercyjne. Przed sprzedażą: licencja komercyjna od Zillow ALBO własny model trenowany na własnych danych (mamy już pipeline do generowania etykiet z SfM + korekt) ALBO inny zbiór z licencją komercyjną
- [ ] **Auto-skala z drzwi** (krok 6b): wykrywanie drzwi na panoramach → wysokość kamery bez wpisywania; dziś: wysokość z profilu + kontrola skali z obrysów
- [ ] Dollhouse premium — **dwa tryby mebli 3D, wybór automatyczny wg sprzętu** (decyzja 2026-11-30):
  - uniwersalny (każdy komputer, np. Intel HD 530): mapa wysokości z głębi monokularnej (Depth Anything V2 Small) — czyste, uproszczone bryły (wersja na main)
  - gęsty (karta NVIDIA/CUDA) — **0.12.0, wybór przy „Przetwórz”**: oficjalny COLMAP 4.0.4 Windows CUDA 12.9 (BSD, ~210 MB, kernele sm_50–sm_120; 4.1+ ma CUDA 13 bez Maxwell/Pascal — odrzucone po teście na Quadro M1200) dołączony do .exe; 8 widoków perspektywicznych/panoramę (4 poziome + 4 w dół), jawne pary źródłowe (baza 0,25–5 m, ten sam/sąsiedni pokój), zakres głębi 0,15–12 m, punkty pomocnicze z rzutu (wybór sąsiadów w fuzji), maska statywu; fuzja + Poisson (pycolmap, CPU) per pokój, przycięcie do wnętrza (ściany/podłoga/sufit z rzutu) i do bliskości punktów; mapy głębi kamer z chmury. Błąd → automatycznie tryb uniwersalny. Krok CUDA testowany tylko u użytkownika (kontener/CI bez GPU); reszta testowana syntetycznie (analityczne mapy głębi) i na Release 1 (spójność póz widoków: NCC z maksimum przy przesunięciu 0)
  - eksperyment „objętość 3D z głębi monokularnej” (gałąź `eksperyment/meble-v2`) odrzucony: głębia z pojedynczych zdjęć za mało spójna między ujęciami → poszarpane bryły
  - viewer musi działać płynnie na zintegrowanej grafice (HD 530 = sprzęt referencyjny)
- [ ] Wypiekanie tekstur dollhouse do atlasu (wydajność web)
- [ ] Weryfikacja wymiarów rzeczywistych: 1–2 zmierzone taśmą wymiary pokoi z Release 1 (dokładność rzutu)

## 12. Dane testowe
**Release `1`**: 24 panoramy z X5, 11904×5952 (72 MP), ok. 16 MB/szt., 2026-11-28, godz. 14:12–14:39, ciągła ścieżka przez całe mieszkanie.
Pobieranie: `gh api repos/wielkanoc221/YourLittleStep/releases` → assets → `testdata/raw/` (poza Gitem).
- XMP: `ProjectionType=equirectangular`; **brak** PoseHeading/Pitch/Roll i GPS (0,0) → orientację liczymy w SfM.
- Pomieszczenia: salon 024–027 (drzwi balkonowe), kuchnia z jadalnią 028–034, przedpokój 035–037 i 040, łazienka 038–039 (lustro, kabina szklana, płytki), sypialnia 041–047.
- Prawie duplikaty (028/029, 030/031, 042/043) → test deduplikacji i redundancji w SfM.
- Łukowe przejścia i nadproża (024, 034, 036, 037) → test geometrii otworów.

### Sypialnia (wcześniejsze podglądy)
Obserwacje z podglądów 2000×1000:
- nadir: czarna rozmyta plama ok. 3–5% wysokości obrazu (niewidzialny kij), więc czapa nadiru może być mniejsza niż 15°;
- lustra w drzwiach szafy → test masek (krok 3.5);
- okna z matowymi roletami i matowe szyby w drzwiach → maska „glass/window”;
- białe, gładkie ściany → mało cech dla SfM; meble i podłoga powinny wystarczyć;
- obniżony sufit (podciąg) z łukowym przejściem w strefie wejścia → test sufitu wielopoziomowego (krok 9);
- głębokie wnęki okienne, łóżko zasłaniające linię ściany i podłogi → test layoutu;
- drzwi otwarte do korytarza → przyszłe połączenie pomieszczeń.
- Oryginały (pełna rozdzielczość, EXIF) trzymamy poza Gitem w `testdata/` (`.gitignore`).

## 13. Status kroków
| # | Status |
|---|---|
| 0 | ✅ CI Windows zielone, artefakt `YourLittleStep-win64` |
| 1 | ✅ viewer działa na zdjęciu X5 72 MP (podgląd 8192 px w ok. 2 s); CI zielone; test ręczny na Windows u użytkownika ✅ |
| 2 | 🟡 projekt `.ylsproj` (JSON, `schema_version`=1, migracje, ścieżki względne, zapis atomowy), import plików/folderu (sort po EXIF), profil sprzętu, stos operacji + `exposure`, kolejka zadań w tle; 24 zdjęcia: import 0,1 s, miniatury 3,4 s; CI zielone; test na Windows u użytkownika (opcjonalnie) |
| 3 | ✅ spike SfM: 24/24 panoram (sferyczny, global), pion 0,27°, skala spójna ±1 cm, 89 s na 4 CPU; wysokość kamery z drzwi 1,29 m; szczegóły: `spike/RESULTS.md` |
| 4 | 🟡 „Przetwórz” (F5) w aplikacji: SfM w procesie potomnym (anulowanie, odporność na crash/OOM), postęp per etap, cache rekonstrukcji (ponowne przeliczenie skali 0,2 s), pozy w `.ylsproj` (schemat v2), panel Rzut (kamery, kierunek widoku, klik → scena), kontrola spójności orientacji 0,04°; 24/24 w 140 s (4 CPU); CI: regresja na Release `1` + SfM w spakowanym .exe; CI zielone (Windows: 039 relokalizowane, przybliżone; .exe 7/7) |
| 5 | 🟡 auto-spacer: duplikaty scalane (ostrzejsze zostaje), przejścia z póz + dopasowań, przycinanie kątowe 30°, gwarancja spójności; hotspoty na podłodze, przejście 0,7 s z ciągłością kierunku świata, wczytywanie wstępne sąsiadów (4096) + podmiana bieżącej na 8192; synchronizacja lista/rzut; cache SfM po zawartości plików; bramki spaceru w regresji; CI zielone (15/15 + .exe); czeka na test na Windows; przejścia przerobione na ruch kamery 3D (obrót + marsz) |
| 6 | 🟡 auto-rzut: HorizonNet (ZInD) → ONNX (onnxruntime, bez PyTorch), obrys podłogi per panorama (znana wys. kamery), pokoje z wzajemnego zawierania, fuzja głosowaniem, ściany pod kątem prostym (kąt Manhattan, średnia kołowa), drzwi z przejść spaceru, usuwanie przejść przez ściany, sufit per pokój; kontrola skali SfM z obrysów (zgodność odległości do ścian; korekta gdy SfM się myli — podzbiór: ×0,49); viewer rzutuje panoramy na prawdziwe ściany; Release 1: 4 pomieszczenia, 30,3 m², 3 drzwi; model budowany powtarzalnie (tools/build_models.py, SHA-256); CI zielone (26 bramek + .exe z modelem: sypialnia 7,49 m² po korekcie skali); czeka na test na Windows |
| 5b | ✅ spacer: przejście bez obrotu (orientacja świata zachowana), hotspoty do wszystkich punktów w linii wzroku (ściany z rzutu), FOV 90° |
| 7 | 🟡 auto-dollhouse: geometria z rzutu (podłogi, ściany, nadproża nad drzwiami), tekstury liczone w shaderze z ≤4 panoram pokoju (waga ~1/r⁶, nadir wygaszony, szew bez mipmap-artefaktów), automatyczny cutaway (ściany od strony kamery niewidoczne), orbita (OrbitControls), etykiety pokoi z powierzchnią, punkty spaceru; lot panorama ↔ dollhouse po łuku (uniesienie/lądowanie) z przenikaniem; tekstury 2048 na żądanie; przełącznik Spacer/Dollhouse (+ klawisz D, menu Widok); ograniczenie: meble spłaszczone na podłodze/ścianach (brak geometrii mebli); CI zielone (41 testów, wszystkie bramki, .exe); czeka na test na Windows |
| 7b | 🟡 meble przestrzenne: Depth Anything V2 Small (Apache-2.0, ONNX) na 5 ściankach kostki, kalibracja per ścianka do rzutu (odwrotna głębia, odpornie), fuzja zajętości z wycinaniem wolnej przestrzeni (konsensus kamer), odrzucanie wiszących obiektów (wolna przestrzeń pod spodem), czyszczenie (statyw = wolne, otwarcie, mediana), mapa wysokości → siatka per pokój; teksturowanie z testem zasłonięcia (mapy głębi kamer); Release 1: 4,6 m² mebli (łóżko, szafa, sofa, biurko); cache głębi per zdjęcie; **spacer: klik w dowolne miejsce → najbliższy widoczny punkt** (wskaźnik na podłodze, podświetlenie celu); CI zielone (43 testy, 30 bramek, .exe z oboma modelami); czeka na test na Windows |
| 8 | 🟡 0.9.0 — automatyczny retusz: statyw z nadiru (LaMa) lub logo, rozmycie twarzy (YuNet); maski luster/okien przesunięte na później (mała wartość: SfM 24/24, głębia obcinana do ścian, okna na ścianach pożądane); CI zielone — 0.9.2 build 32 |
| 9 | 🟡 0.10.0 — adnotacje: nazwy pokoi (zachowywane przy ponownym przetworzeniu), punkty informacyjne w 3D (karta z opisem), pomiary dwoma kliknięciami (podgląd na żywo), długości ścian na rzucie; CI zielone — 0.10.0 build 34 |
| GPU | 🟡 0.11.0 — wybór NVIDIA/CPU (GPU wyszarzone bez karty), sieci na DirectML; 0.12.0 — gęste 3D na CUDA (opis w „Otwarte kwestie”), Pomoc → Diagnostyka GPU; czeka na test na maszynie z NVIDIA |
| GPU-2 | 🟡 0.14.0 — test na Quadro M1200 (Release 1, 24 zdjęcia, ~9,5 h): MVS działa, ale pokrycie tylko ~5% pikseli/widok (gładkie powierzchnie) → strzępy; hybryda „Depth Anything dopasowana do MVS + TSDF” (eksperyment poza aplikacją) nie lepsza. Decyzja: CPU = czyste bryły wzdłuż ścian (standard); test rozdzielczości 1024 vs 2048 px rozstrzygnie dalsze gęste 3D; alternatywa: Gaussian Splatting (wymaga RTX 20xx+) |
| 10–12 | ⏳ nie rozpoczęte |
