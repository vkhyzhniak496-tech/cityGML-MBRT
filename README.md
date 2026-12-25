# Warszawa Mokotów — Model 3D OGC CityGML 3.0 (BDOT10k + GUGiK + OSM)

Interaktywna wizualizacja 3D oraz model **OGC CityGML 3.0** dla całej dzielnicy **Mokotów** w Warszawie w dokładnych granicach administracyjnych z warstwy `OT_ADMS_A` (`35,39 km²`, `16` osiedli), zoptymalizowana pod **minimalne zużycie CPU (STR R-Tree + renderowanie na żądanie)** i hosting statyczny **GitHub Pages**.

- **Wizualizacja 3D (GitHub Pages):** https://vkhyzhniak496-tech.github.io/cityGML-MBRT/
- **Plik CityGML 3.0 (skompresowany `.gml.gz`, `7,38 MB`):** `viewer/data/warszawa_mokotow_citygml3.gml.gz`
- **Raport walidacji XSD OGC CityGML 3.0:** `output/validation_report.json` (`valid: true`, 0 błędów, `141 515` elementów sprawdzonych wobec oficjalnych XSD)

## Architektura danych i źródeł

- **Zakres przestrzenny:** poligon dzielnicy Mokotów z warstwy `BDOT10k OT_ADMS_A` (`35,39 km²`, `1 209` wierzchołków), wszystkie warstwy przycięte przez `ST_Intersection` (`shapely` / GEOS).
- **Hierarchia źródeł (BDOT10k jako Master Geometry):**
  - `100%` geometrii zabudowy i ciągów komunikacyjnych pochodzi z BDOT10k (`OT_BUBD_A`: `13 406` budynków, `OT_SKJZ_L`: `750` ulic / `6 167` przyciętych wstęg jezdni + `3 419` węzłów `tran:Intersection`, `OT_SKTR_L`: `304` odcinki torowisk, `OT_PTKM_A` + `OT_PTPL_A`: `528` poligonów z otworami wewnętrznymi, `OT_SKRP_L`: `8 463` ciągów pieszych/rowerowych, `OT_OIKM_P`: `502` przystanki, `OT_PTWP_A`: `62` akweny).
  - **OpenStreetMap (`out meta` ze znacznikami czasu):** wyłącznie słownik atrybutów (`lanes`, `bus:lanes`/`psv:lanes`, `oneway`, `maxspeed`, nazwy budynków, stacje Metra M1) — przypisywane tylko przy braku w BDOT10k lub gdy `osm_timestamp > wersja BDOT10k`.
  - **GUGiK NMT (PL-EVRF2007-NH):** pełna siatka wysokościowa dla `35,39 km²` (`77,2 – 117,4 m n.p.m.`, Skarpa Warszawska `Δ 40,2 m`) + kalibracja wysokości z 1 m **GUGiK NMPT** oraz **Ortofotomapa GUGiK**.

## Optymalizacja CPU i eliminacja Z-fighting

- **STR R-Tree (`36` kafli liściowych ≤ `1,10 MB`):** frustum culling, doczytywanie tylko widocznych kafli przy przybliżeniu, cache LRU (`max 18` kafli w RAM) i picking `O(log N)` po 3D AABB bez raycastingu trójkątów.
- **Renderowanie na żądanie (`0% CPU` w spoczynku)** + analityczna sonda NMT (`~0,01 ms`).
- **Sztywna hierarchia wysokościowa Z + `polygonOffset`:**
  - Teren NMT + ortofotomapa: `Z + 0,00 m`
  - Tereny komunikacyjne / place (`OT_PTKM_A`, `OT_PTPL_A`): `Z + 0,03 m` (`polygonOffsetFactor: -1`)
  - Ciągi piesze / rowerowe (`OT_SKRP_L`): `Z + 0,045 m` (`polygonOffsetFactor: -1.5`)
  - Jezdnie (`OT_SKJZ_L`) + węzły (`tran:Intersection`): `Z + 0,06 m` (`polygonOffsetFactor: -2`)
  - Torowiska (`OT_SKTR_L`): `Z + 0,09 m` (`polygonOffsetFactor: -3`), szyny `Z + 0,12 m`

## Uruchomienie lokalne

```bash
python -m http.server 8765
# Otwórz: http://127.0.0.1:8765/viewer/
```
