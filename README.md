# Warszawa Mokotów — Model 3D OGC CityGML 3.0 (BDOT10k + Overture Maps + GUGiK + OSM)

Interaktywna wizualizacja 3D oraz pełny model **OGC CityGML 3.0** dla dzielnicy **Mokotów** w Warszawie w dokładnych granicach administracyjnych `OT_ADMS_A` (`35,39 km²`, `16` osiedli, `EPSG:2180` + `PL-EVRF2007-NH`), zoptymalizowana pod **0% CPU w spoczynku (STR R-Tree)**, urządzenia mobilne i hosting statyczny **GitHub Pages**.

- **Wizualizacja 3D (GitHub Pages):** https://vkhyzhniak496-tech.github.io/cityGML-MBRT/
- **Plik CityGML 3.0 (`.gml.gz`, `14,22 MB`):** `viewer/data/warszawa_mokotow_citygml3.gml.gz`
- **Raport walidacji XSD OGC CityGML 3.0:** `output/validation_report.json` (`valid: true`, **0 błędów**, `240 308` elementów sprawdzonych wobec oficjalnych XSD, `399 640` unikalnych `gml:id`, `2 224 038` wierzchołków 3D)

## Modularna architektura potoku (`pipeline/`)

Kod rozdzielono według **źródeł danych** i **warstw tematycznych CityGML 3.0**:
- `pipeline/sources/` — niezależne loadery źródeł:
  - `bdot10k.py`: parser `BDOT10k` (`1465_GML.zip`) z przycinaniem `ST_Intersection` do poligonu `OT_ADMS_A` Mokotowa.
  - `gugik_dem.py`: siatka `GUGiK NMT` (`77,2 – 117,4 m n.p.m.`) + 1 m `NMT/NMPT` korytarza.
  - `osm_source.py`: parser `OSM` ze ścisłym filtrem `is_planned_or_construction()` odrzucającym obiekty `proposed=*` / `construction=*` / `disused` / `abandoned` / `razed` (odrzucono `18` planowanych obiektów, w tym fikcyjne stacje metra na osi Sobieskiego).
  - `overture_source.py`: lokalny loader **Overture Maps (`release 2026-12-16.0`, `theme=transportation`: `type=segment` + `type=connector`)** czytający z GeoParquet cache `data/cache/overture_mokotow_transport.parquet` (pobierany przez DuckDB + `httpfs`/`spatial` w `scripts/fetch_overture_transport.py`), z dopasowaniem kierunkowym `≤ 15°` i topologią węzłów.
- `pipeline/layers/` — generatory modułów OGC CityGML 3.0:
  - `relief.py` (`dem:TINRelief`): model terenu ze Skarpą Warszawską (`Δ 40,2 m`) i analityczną siatką wysokości.
  - `buildings.py` (`bldg:Building`): `13 406` budynków `OT_BUBD_A` (Master Geometry) + wysokości `NMPT`/kondygnacje.
  - `transportation.py` (`tran:Road`, `tran:Railway`, `tran:Square`, `tran:Intersection`):
    - **Pasy ruchu (`granularity="lane"`) + Overture LRS:** `6 167` odcinków `OT_SKJZ_L` (zagęszczonych co `≤ 2,0 m`) dopasowanych w `5 533` przypadkach do Overture Maps (`≤ 15°`) i podzielonych podłużnie według zakresów `between: [start, end]` (`534` podziały LRS → **`6 701` sekcji `tran:Section`** i **`11 682` pasów `tran:TrafficSpace`** z `tran:usage`, `speed_limits`, `road_surface`, `access_restrictions`), z geometrycznym wycięciem (`difference`) korytarza `3,2 m` wokół torów OSM (`351` pasów + `85` węzłów) + `2 420` dróg rowerowych (`6 980` wzbogaconych ciągów `OT_SKRP_L`).
    - **Węzły topologiczne (`tran:Intersection` + Overture `connector`):** `2 919` przyciętych skrzyżowań powiązanych z `type=connector` (promień `≤ 5 m`), z atrybutami `overture_id` i dozwolonymi relacjami ruchu (`148` węzłów z zakazami skrętu `prohibited_transitions`).
    - **Czynne pojedyncze torowiska (`tran:Railway`):** `367` czynnych torów OSM (`railway=tram|rail` bez `proposed`/`construction`/`disused`/`abandoned`/`razed`) w granicach `OT_ADMS_A` bez przyciągania do `OT_SKTR_L` (`25` nowych/niezależnych nitek `> 20 m` od BDOT10k, w tym ul. Rakowiecka), zagęszczonych co `≤ 2,0 m`, z podsypką `+0,09 m`, podkładami `+0,105 m` i szynami 3D `NMT + 0,12 m` (`polygonOffsetFactor: -4`).
    - **Pasy zieleni / wyspy (`tran:AuxiliaryTrafficArea`):** `249` wysp `OT_PTKM_A ∩ OT_PTTR_A` (`+0,036 m`) oraz `528` terenów `OT_PTKM_A`/`OT_PTPL_A`.
  - `vegetation.py` (`veg:SolitaryVegetationObject`, `veg:PlantCover`):
    - `5 201` rzeczywistych drzew i pomników przyrody z `BDOT10k OT_OIPR_P` (`65` pomników przyrody, `850` iglastych, `4 286` liściastych; wysokości `NMPT - NMT` w zakresie `4–22 m`, renderowane w 4 `InstancedMesh`).
    - `702` poligony pokrycia roślinnego (`OT_PTLZ_A`, `OT_PTTR_A`, `OT_PTUT_A`, `OT_KUSK_A`) drapowane na `+0,015 m` jako scalone `BufferGeometry`.
  - `water.py` (`wtr:WaterBody`): `62` akweny (`OT_PTWP_A`, Wisła, Jez. Czerniakowskie).
  - `city_furniture.py` (`frn:CityFurniture`): `502` przystanki (`426` z wielobryłowymi wiatami LoD2: peron `+0,15 m`, stalowe zadaszenie, półprzezroczyste ściany szklane, ławka, słupek rozkładowy — obrócone zgodnie z azymutem najbliższego `OT_SKJZ_L`/`OT_SKTR_L`, w 5 `InstancedMesh`) + **5 czynnych stacji Metra M1**.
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
