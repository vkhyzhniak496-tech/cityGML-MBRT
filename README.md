# Warszawa Mokotów — Model 3D OGC CityGML 3.0 (BDOT10k + Overture Maps + GUGiK + OSM)

Interaktywna wizualizacja 3D oraz pełny model **OGC CityGML 3.0** dla dzielnicy **Mokotów** w Warszawie w dokładnych granicach administracyjnych `OT_ADMS_A` (`35,39 km²`, `16` osiedli, `EPSG:2180` + `PL-EVRF2007-NH`), zoptymalizowana pod **0% CPU w spoczynku (STR R-Tree)**, urządzenia mobilne i hosting statyczny **GitHub Pages**.

- **Wizualizacja 3D (GitHub Pages):** https://vkhyzhniak496-tech.github.io/cityGML-MBRT/
- **Plik CityGML 3.0 (`.gml.gz`, `14,24 MB`):** `viewer/data/warszawa_mokotow_citygml3.gml.gz`
- **Raport walidacji XSD OGC CityGML 3.0:** `output/validation_report.json` (`valid: true`, **0 błędów**, `243 940` elementów sprawdzonych wobec oficjalnych XSD, `399 779` unikalnych `gml:id`, `2 224 289` wierzchołków 3D)
- **Audyt pokrycia źródeł lokalnych:** `scripts/audit_sources.py` → `output/source_audit_report.json`

## Modularna architektura potoku (`pipeline/`)

Kod rozdzielono według **źródeł danych** i **warstw tematycznych CityGML 3.0**:
- `pipeline/sources/` — niezależne loadery źródeł:
  - `bdot10k.py`: parser `BDOT10k` (`1465_GML.zip`) z przycinaniem `ST_Intersection` do poligonu `OT_ADMS_A` Mokotowa.
  - `gugik_dem.py`: siatka `GUGiK NMT` (`77,2 – 117,4 m n.p.m.`) + 1 m `NMT/NMPT` korytarza.
  - `osm_source.py`: parser `OSM` ze ścisłym filtrem `is_planned_or_construction()` odrzucającym obiekty `proposed=*` / `construction=*` / `disused` / `abandoned` / `razed` (odrzucono `18` planowanych obiektów, w tym fikcyjne stacje metra na osi Sobieskiego).
  - `overture_source.py`: lokalny loader **Overture Maps (`release 2026-12-16.0`, `theme=transportation`: `type=segment` + `type=connector`)** czytający z GeoParquet cache `data/cache/overture_mokotow_transport.parquet` (pobierany przez DuckDB + `httpfs`/`spatial` w `scripts/fetch_overture_transport.py`), z dopasowaniem kierunkowym `≤ 15°` i topologią węzłów.
- `pipeline/layers/` — generatory modułów OGC CityGML 3.0:
  - `relief.py` (`dem:TINRelief`): model terenu ze Skarpą Warszawską (`Δ 40,2 m`) i analityczną siatką wysokości.
  - `buildings.py` (`bldg:Building`): **Master BDOT10k `OT_BUBD_A` + GUGiK `NMPT/NMT` + POI OSM** — `13 406` budynków (FOBUD, kondygnacje, `148` budynków wzbogaconych o `bldg:usage` i parterowe POI `amenity`/`shop`/`office` z OSM).
  - `transportation.py` (`tran:Road`, `tran:Railway`, `tran:Square`, `tran:Intersection`):
    - **Jezdnie i pasy (`granularity="lane"`):** **Master osi BDOT10k `OT_SKJZ_L` + Master pasów/LRS Overture Maps (`2026-12-16.0`) & OSM** — `6 167` odcinków podzielonych przez LRS `between` (`534` podziały → `6 701` sekcji `tran:Section`, `11 690` pasów `tran:TrafficSpace`, `481` pasów skrętu `turnLane`), `40` czerwonych buspasów `3,25 m` (`Z + 0,062 m`) ze sprawdzoną zgodnością zwrotu osi (`dot < 0` → `shapely.reverse` dla `23` odcinków), płaskie zakończenia `cap_style=2`, `3 341` scalonych tarcz skrzyżowań `unary_union` (`Z + 0,058 m`) z `2 876` dopasowanymi węzłami Overture `connector` (`143` z zakazami skrętu).
    - **Czynne pojedyncze torowiska (`tran:Railway`):** **Master OSM** (`railway=tram|rail` bez `proposed`/`construction`/`disused`/`abandoned`/`razed`) — `3 208` segmentów `≤ 25 m` w R-Tree (w tym `25` nowych korytarzy `> 20 m` od BDOT10k, m.in. ul. Rakowiecka), z wycięciem korytarza `3,2 m` (`difference`) w jezdniach (`351` pasów + `79` tarcz), zagęszczeniem `≤ 2,0 m` i szynami 3D na `NMT + 0,12 m` (`polygonOffsetFactor: -4`).
    - **Pasy zieleni / wyspy (`tran:AuxiliaryTrafficArea`):** `256` wysp `OT_PTKM_A ∩ OT_PTTR_A` (`+0,036 m`) oraz `528` terenów `OT_PTKM_A`/`OT_PTPL_A`.
  - `vegetation.py` (`veg:SolitaryVegetationObject`, `veg:PlantCover`): **Master BDOT10k + NMPT** — `5 201` drzew (`65` pomników przyrody, `850` iglastych, `4 286` liściastych, 4 `InstancedMesh`) i `702` poligony pokrycia roślinnego (`+0,015 m`).
  - `water.py` (`wtr:WaterBody`): `62` akweny (`OT_PTWP_A`, Wisła, Jez. Czerniakowskie).
  - `city_furniture.py` (`frn:CityFurniture`): **Master OSM (przystanki ZTM)** — `532` sklastrowane (`≤ 8 m` po `name`/`ref`) przystanki ZTM (`127` tramwajowych wyrównanych frontem do najbliższego toru OSM + `405` autobusowych wyrównanych frontem do najbliższej jezdni; `518` z numerem słupka `ref`, `413` z wiatą LoD2, atrybuty `shelter`/`bench`/`bin`/`tactile_paving`/`lit`) + **5 czynnych stacji Metra M1**.
- `pipeline/writers/` — zapis streamingowy `gml_writer.py` (OGC CityGML 3.0) oraz `rtree_packager.py` (`36` kafli STR R-Tree + `overview.bin`).

## Hierarchia wysokościowa Z (eliminacja Z-fighting)

- Teren NMT (`dem:TINRelief`, cieniowany / hipsometria / jasny / siatka TIN — bez tekstury ortofotomapy): `Z + 0,00 m`
- Pokrycie roślinne (`veg:PlantCover`): `Z + 0,015 m` (`polygonOffsetFactor: -0.5`)
- Tereny komunikacyjne / place (`OT_PTKM_A`): `Z + 0,03 m` (`polygonOffsetFactor: -1`)
- Pasy zieleni i wyspy (`OT_PTKM_A ∩ OT_PTTR_A`): `Z + 0,036 m` (`polygonOffsetFactor: -1.2`)
- Drogi rowerowe i ciągi piesze (`OT_SKRP_L` + `cycleway`): `Z + 0,045 m` (`polygonOffsetFactor: -1.5`)
- Tarcze skrzyżowań (`tran:Intersection`, scalone przez `unary_union` + `buffer(0.2).buffer(-0.2)`): `Z + 0,058 m` (`polygonOffsetFactor: -1.8`)
- Jezdnie i pasy ruchu (`OT_SKJZ_L`, płaskie zakończenia `cap_style=2`): `Z + 0,06 m` (`polygonOffsetFactor: -2`), linie pasów `+0,072 m`
- Wydzielone buspasy (`3,25 m`, kolor czerwony, klikalne osobno): `Z + 0,062 m` (`polygonOffsetFactor: -2.4`)
- Pojedyncze torowiska (`3 208` segmentów `≤ 25 m` w R-Tree, densify `≤ 2,0 m`): podsypka `Z + 0,09 m` (`polygonOffsetFactor: -3`), podkłady `+0,105 m`, szyny 3D `Z + 0,12 m` (`polygonOffsetFactor: -4`)
- Perony przystankowe (`frn:CityFurniture`): `Z + 0,15 m`

## Przebudowa i uruchomienie lokalne

```bash
.venv\Scripts\python.exe -m pipeline.run_pipeline
.venv\Scripts\python.exe scripts\validate_citygml3.py
.venv\Scripts\python.exe scripts\verify_viewer.py
python -m http.server 8765
# Otwórz: http://127.0.0.1:8765/viewer/
```
