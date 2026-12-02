# YourLittleStep — zasady pracy

Aplikacja Windows: panoramy 360 (Insta360 X5) → spacer, rzut, dollhouse, meble 3D, eksport web.
Plan, decyzje i status kroków: `docs/PLAN.md`. Historia wersji: `CHANGELOG.md`.

## Komunikacja
- Po polsku, krótko i technicznie (chyba że użytkownik poprosi inaczej). Praca iteracyjna: krok → test → CI.

## Wersjonowanie (obowiązkowe przy każdej zmianie aplikacji)
- Jedyne źródło numeru: `src/yourlittlestep/__init__.py` (`__version__`). `pyproject.toml` czyta go dynamicznie;
  `viewer/package.json` musi mieć ten sam numer (pilnuje test `tests/test_version.py`).
- `MAJOR.MINOR.PATCH`: nowy krok planu / funkcja → MINOR, poprawka → PATCH, przełom (np. wydanie 1.0) → MAJOR.
- Każda zmiana trafiająca do `main`: podbij wersję, dopisz wpis na górze `CHANGELOG.md` (data, co się zmieniło
  z punktu widzenia użytkownika), po zielonym CI dodaj tag `vX.Y.Z` (jeśli sesja pozwala na push tagów; inaczej
  numer w CHANGELOG + nazwa artefaktu CI są źródłem prawdy, a tagi wypycha użytkownik).
- CI nadaje numer buildu i commit (`tools/write_build_info.py`); artefakt: `YourLittleStep-X.Y.Z-bN-win64`.
- To samo dotyczy innych aplikacji / makiet w tym repo: każda ma swój numer wersji i wpis w historii.

## Jakość
- Bramki „premium” z `docs/PLAN.md` (2a); regresja na danych referencyjnych (Release `1`) w CI.
- Funkcje viewera sprawdzać także w prawdziwym QWebEngine (nie tylko w Chromium) — patrz test mebli przez `yls://`.
- Viewer ma działać płynnie na zintegrowanej grafice (Intel HD 530 = sprzęt referencyjny).

## Dane i licencje
- Zdjęcia testowe tylko w `testdata/` (poza gitem); modele budowane przez `tools/build_models.py` (SHA-256).
- Tylko zależności dopuszczające użycie komercyjne; wyjątki opisane w `docs/PLAN.md` (licencja wag HorizonNet).
- Niczego nie publikować poza repozytorium bez wyraźnej prośby użytkownika (makiety pokazywać lokalnie).
