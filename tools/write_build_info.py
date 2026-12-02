"""CI: zapisuje build_info.json (numer buildu, commit, data) i plik wersji Windows dla PyInstallera.
python tools/write_build_info.py <numer_buildu> <sha> → wypisuje numer wersji (do nazwy artefaktu)."""
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ver = re.search(r'__version__ = "([^"]+)"', (ROOT / "src/yourlittlestep/__init__.py").read_text()).group(1)
build, sha = sys.argv[1], sys.argv[2][:7]
date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
(ROOT / "src/yourlittlestep/build_info.json").write_text(
    json.dumps({"version": ver, "build": build, "commit": sha, "date": date}, ensure_ascii=False), encoding="utf-8")
a, b, c = (int(x) for x in ver.split(".")[:3])
(ROOT / "version_info.txt").write_text(f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers=({a}, {b}, {c}, {int(build)}), prodvers=({a}, {b}, {c}, {int(build)}), mask=0x3f, flags=0x0,
                    OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[StringFileInfo([StringTable('041504E3', [
      StringStruct('CompanyName', 'YourLittleStep'),
      StringStruct('FileDescription', 'YourLittleStep — spacery 360, rzut i dollhouse'),
      StringStruct('FileVersion', '{ver}.{build}'),
      StringStruct('ProductName', 'YourLittleStep'),
      StringStruct('ProductVersion', '{ver} (build {build}, {sha})'),
      StringStruct('OriginalFilename', 'YourLittleStep.exe')])]),
    VarFileInfo([VarStruct('Translation', [0x0415, 1251])])])
""", encoding="utf-8")
print(ver)
