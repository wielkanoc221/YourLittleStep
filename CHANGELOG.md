# Historia zmian

Format: `MAJOR.MINOR.PATCH`. Nowy krok planu → MINOR, poprawka → PATCH. Każdy build `.exe` ma dodatkowo
numer buildu z CI i skrót commita (np. `0.8.0 (build 142, a1b2c3d)`), widoczne w *Pomoc → O programie*.
Wersje do 0.7.1 nadane wstecz (tagi w git wskazują odpowiednie commity).

## 0.14.2 — 2026-12-03
- Gęste 3D, próg *Szybka* (i *Standardowa*): naprawiona awaria COLMAP (kod 3221225477 / 0xC0000005).
  Źródłami mapy głębi są teraz tylko zdjęcia, dla których też liczymy mapę (wymaga tego przebieg geometryczny);
  w progu *Szybka* 4 zdjęcia referencyjne na pokój zamiast 3.
- Test rozdzielczości: tylko przebieg fotometryczny (z filtrowaniem) — wcześniej wywracał się z tego samego powodu.
- Czytelny komunikat dla awarii COLMAP z naruszeniem pamięci.

## 0.14.1 — 2026-12-03
- Testy: dłuższy limit pierwszego załadowania viewera (zimny start QWebEngine na runnerze Windows bywał > 20 s).

## 0.14.0 — 2026-12-03
- Meble w trybie uniwersalnym (CPU): **czyste bryły wzdłuż ścian** zamiast „falbanek” z mapy wysokości —
  prostopadłościany (lub wielokąty o kątach prostych), wysokość odporna na szum, dwa poziomy tam, gdzie mebel
  je ma (np. łóżko + zagłówek, biurko + nadstawka). Mapy zasłonięć liczone z tych samych brył.
- *Przetwarzanie → Test gęstego 3D: rozdzielczość…* (karta NVIDIA): 1 pokój, 4 widoki, patch match w 1024
  i 2048 px; wynik = odsetek pikseli z głębią na meblach i czas. Rozstrzyga, czy gęste 3D w wyższej
  rozdzielczości ma sens na danym sprzęcie i zdjęciach.

## 0.13.0 — 2026-12-03
- Gęste 3D: **progi jakości** w oknie *Przetwórz* — Automatycznie / Szybka / Standardowa / Wysoka.
  Automatycznie wg karty: ≤4 GB lub starsza architektura → Szybka, do 10 GB → Standardowa, więcej → Wysoka.
  - Szybka: widoki 768 px, 5 źródeł, 3 iteracje, mapy głębi dla 3 najlepszych zdjęć na pokój
    (pozostałe zdjęcia służą jako źródła) — ok. 12× szybciej niż 0.12 (Release 1 na Quadro M1200: ~1 h zamiast ~11 h).
  - Standardowa: jak 0.12 (1024 px, 8 źródeł), ale 5 zdjęć referencyjnych na pokój; wyniki 0.12 są ponownie używane.
  - Wysoka: 1536 px, 10 źródeł, wszystkie zdjęcia — dla mocnych kart.
- Pasek postępu gęstego 3D: numer widoku i **szacowany czas do końca**; po pierwszym przebiegu program zapamiętuje
  tempo karty i pokazuje przewidywany czas przy każdym progu.

## 0.12.1 — 2026-12-02
- Gęste 3D: COLMAP 4.0.4 (CUDA 12.9) zamiast 4.2.1 (CUDA 13). CUDA 13 nie obsługuje starszych kart
  (Maxwell/Pascal/Volta, np. Quadro M1200, GTX 9xx/10xx) — 4.0.4 ma kernele od compute 5.0 do 12.0.
- Okno wyboru wyszarza gęste 3D dla kart compute < 5.0 lub z pamięcią < 2 GB (z powodem).
- Czytelny komunikat błędu gęstego 3D: właściwa przyczyna (np. architektura, pamięć, sterownik) i ścieżka do logu,
  zamiast końcówki wypisu parametrów.

## 0.12.0 — 2026-12-02
- **Gęste 3D na karcie NVIDIA** (opcja *Karta graficzna NVIDIA* przy *Przetwórz*): meble i przedmioty
  odtwarzane przestrzennie z wielu zdjęć (COLMAP CUDA, dołączony do programu), zamiast uproszczonych brył.
  Tekstury jak dotąd z panoram. Gdy coś się nie uda → automatycznie tryb uniwersalny (z komunikatem).
- Okno wyboru pokazuje, czy gęste 3D jest dostępne; pasek postępu obejmuje etap „Gęste 3D (GPU)”.
- *Pomoc → Diagnostyka GPU…*: karta, sterownik, DirectML, COLMAP CUDA, próbna sesja (szczegóły do skopiowania).
- Poprawka: pasek postępu nie cofa się na końcu przetwarzania.

## 0.11.0 — 2026-12-02
- Wybór urządzenia przy *Przetwórz* (F5): **Karta graficzna NVIDIA** (z nazwą karty) albo **Procesor**;
  opcja GPU wyszarzona, gdy nie wykryto karty NVIDIA. Wybór zapamiętywany.
- GPU (DirectML, `onnxruntime-directml` na Windows) dla sieci: obrys pokoi (HorizonNet), głębia mebli
  (Depth Anything), retusz nadiru (LaMa). Błąd karty → automatycznie CPU. Wynik ten sam, zmienia się tylko czas.
- Pasek stanu po przetworzeniu pokazuje urządzenie; `result.json` zawiera czasy etapów i użytych dostawców.
- COLMAP (pozycje zdjęć) nadal na CPU; gęste 3D na CUDA — następny krok.

## 0.10.0 — 2026-12-02
- Adnotacje (krok 9 — jedyna praca ręczna):
  - nazwy pomieszczeń: pole *Pomieszczenie* w panelu sceny; widoczne na rzucie, w dollhouse i w etykietach;
    zachowywane przy ponownym przetworzeniu (dopasowanie po zdjęciach),
  - punkty informacyjne: *+ Punkt informacyjny* → klik w panoramie lub dollhouse → tytuł i opis; ikona ⓘ przypięta
    w 3D, widoczna z każdego punktu w linii wzroku; kliknięcie otwiera kartę z opisem,
  - pomiary: *+ Pomiar* → dwa kliknięcia, podgląd odległości na żywo; wymiar w metrach w panoramie i dollhouse,
  - lista adnotacji z usuwaniem; Esc anuluje narzędzie.
- Rzut: długości ścian (po przybliżeniu), mniej etykiet scen przy nazwach pokoi.
- Projekt: schemat v7 (`annotations`).

## 0.9.2 — 2026-12-02
- Testy: warunek ruchu przy przejściu niezależny od liczby klatek (programowy WebGL w CI rysuje ~4 kl./s).

## 0.9.1 — 2026-12-02
- Testy: sprawdzanie fazy ruchu przy przejściu niezależne od szybkości maszyny (zapis z każdej klatki),
  zamiast odpytywania w trakcie animacji — test był niestabilny na runnerze Windows.

## 0.9.0 — 2026-12-02
- Automatyczny retusz panoram (krok 8): statyw usuwany z nadiru (LaMa, Apache-2.0) albo zastępowany logo,
  automatyczne rozmycie twarzy (YuNet, MIT) — w spacerze, dollhouse i (w przyszłości) eksporcie web.
- *Projekt → Retusz…*: tryb statywu, zasięg od nadiru, logo, rozmycie twarzy; ustawienia zapisywane w projekcie.
- Retusz liczony raz na zdjęcie i trzymany w cache (rozgrzewany w tle po przetworzeniu).
- Oryginalne zdjęcia bez zmian (retusz niedestrukcyjny).
- Rozgrzewanie retuszu w osobnej kolejce tła — bieżąca scena wczytuje się od razu.
- Poprawka: menu *Pomoc* dublowało się po każdym przetworzeniu.

## 0.8.0 — 2026-12-02
- Wersjonowanie aplikacji: jedno źródło numeru (`src/yourlittlestep/__init__.py`), numer buildu i commit z CI,
  wersja w tytule okna, w *Pomoc → O programie*, we właściwościach pliku `.exe`, w nazwie artefaktu CI,
  w viewerze (`ylsViewer.version`) i w pliku projektu (`app_version`).
- Ten plik.

## 0.7.1 — 2026-11-30
- Poprawka: meble 3D nie docierały do viewera w aplikacji (brak zgody na `fetch()` dla schematu `yls://`).
- Test regresji wczytywania mebli w prawdziwym QWebEngine.

## 0.7.0 — 2026-11-30
- Meble 3D w dollhouse (tryb uniwersalny): głębia Depth Anything V2 Small skalibrowana do rzutu, fuzja zajętości
  z wycinaniem, mapa wysokości → siatka; teksturowanie z testem zasłonięcia.
- Spacer: klik w dowolne miejsce → najbliższy widoczny punkt, wskaźnik pod kursorem.

## 0.6.0 — 2026-11-30
- Automatyczny dollhouse: geometria z rzutu, tekstury z panoram w shaderze, odsłanianie ścian, lot kamery
  panorama ↔ dollhouse, przełącznik Spacer/Dollhouse.

## 0.5.1 — 2026-11-30
- Spacer: przejście bez obrotu, hotspoty do wszystkich widocznych punktów, startowe pole widzenia 90°.

## 0.5.0 — 2026-11-30
- Automatyczny rzut pomieszczeń (HorizonNet → ONNX): pokoje, ściany pod kątem prostym, drzwi, sufity,
  kontrola skali z obrysów; panoramy rzutowane na prawdziwe ściany.

## 0.4.1 — 2026-11-30
- Viewer jako świat 3D: przejścia z ruchem kamery zamiast przenikania.

## 0.4.0 — 2026-11-29
- Automatyczny spacer: graf przejść, scalanie duplikatów, hotspoty na podłodze, wczytywanie wstępne sąsiadów.

## 0.3.1 — 2026-11-29
- SfM: relokalizacja słabo połączonych zdjęć (np. łazienka), odrzucanie odstających pozycji.

## 0.3.0 — 2026-11-29
- Przetwarzanie SfM w aplikacji (F5): pozycje zdjęć w tle z postępem i anulowaniem, panel Rzut.

## 0.2.0 — 2026-11-29
- Projekty `.ylsproj`, import folderu, lista scen z miniaturami, profil sprzętu, niedestrukcyjny stos operacji.

## 0.1.0 — 2026-11-29
- Pierwsza wersja: okno aplikacji z viewerem panoram 360 (Three.js w QWebEngine), build `.exe` w CI.
