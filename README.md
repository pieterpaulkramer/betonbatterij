# BetonBatterij — Slimme Vloerverwarming & Warmtepomp Regeling (Home Assistant)

**BetonBatterij** is een zelflerende Digital Twin en
EPEX/kWh-verwarmingsregelaar voor multizone vloerverwarming en warmtapwater
(SWW) in Home Assistant. De integratie draait volledig op de pure Python
standaardbibliotheek (`"requirements": []`, geen `numpy` of `scipy`) en is
ontworpen voor een **Raspberry Pi 4**. Het actuele versienummer en de minimale
Home Assistant-versie staan in
[`manifest.json`](custom_components/betonbatterij/manifest.json) en
[`hacs.json`](hacs.json).

BetonBatterij is gebouwd en live getest op één specifieke referentie-installatie
(warmtepomp via **HeishaMon**, parallel CV-buffervat, SWW-boiler met extern
legionella-element, multizone vloerverwarming en een hybride werkkamer met
split-airco). Zie [`REFERENCE_SETUP.md`](REFERENCE_SETUP.md) voor de exacte
hardware, hydrauliek en huidige installatie-specifieke aannames. De regelaar
omvat vier hoofdonderdelen:

- **Warmtepompsturing (Direct-mode):** Stuurt een lucht-water warmtepomp met
  soft-standby (zodat de vorstbeveiliging actief blijft), gescheiden
  CV-/SWW-modus, directe aanvoertemperatuur, **Start-Kick**, **Safe Step-Down**
  en een rollend 24-uurs EEPROM-schrijfbudget.
- **Hydrauliek & Vaten:** Combineert een parallel CV-buffervat (met
  drukgeregelde EC-pomp en automatische **Buffer-Harvesting**) en een SWW-boiler
  met temperatuursensoren. Het externe legionella-element draait onder een harde
  zekering-mutex met het interne verwarmingselement.
- **Multizone Vloerverwarming & Hybride Werkkamer:** Verdeelt warmte over
  meerdere woonlagen met betonvloeren via langzame waskleppen met
  aanloopoverlap. Een optionele hybride werkkamer verwarmt snel bij met een
  split-airco (**MHI**), inclusief echo-grace, IR-override detectie en
  defrost-bescherming.
- **Energie & Sturing:** Benut PV-productie, een P1-meter en weer- en
  zonvoorspellingen (`weather` + `forecast_solar`). Daarmee plant de regelaar
  elke 15 minuten op **kale EPEX-prijzen** (`energyzero`, optioneel aangevuld
  met `jeroen.nl`, doel `epex`) of op het pure **elektrische kWh/COP-optimum**
  (doel `kwh`).

______________________________________________________________________

## Architectuur in Vogelvlucht

BetonBatterij scheidt de pure fysica strikt van Home Assistant. Onder de UI
werken daarom drie gescheiden lagen samen: een zuiver-Python fysicakern
(`domain/`), een zelfstandige 5-minuten telemetrie- en SQLite-laag
(`telemetry/`) en een asynchrone Home Assistant-runtime (`runtime/`).
Functioneel verdelen die lagen zich over drie onderdelen:

1. **Thermische Digital Twin (`domain/twin/` & `domain/calibration/`):** Schat
   continu de thermische toestand van het huis en kalibreert de modelparameters
   zelf bij in een strikt gescheiden offline-laag.
   - `domain/twin/` (6 online modules) draait een exact 3×3 **ZOH
     Kalman**-filter voor woonkamer (`wk`) en zolderkantoor (`kantoor`), 10
     hydraulische groepen via een **epsilon-NTU**-model en live 6u-hindcasts,
     zonder `calibration`- of `SeasonalEpisodeBank`-koppeling.
   - `domain/calibration/` (9 offline modules) bevat de `0 Hz` buffer-offsets,
     batch-ETL, snelle Kalman-tape, 365-dagen `SeasonalEpisodeBank`, Carnot
     CV/SWW **COP**-fits en 14-daagse holdout-validatie. Die
     `SeasonalEpisodeBank` wordt alleen lui geladen tijdens kalibratie of
     snapshots, en nooit bij opstart.
   - Alle metingen landen in een 90-dagen SQLite-telemetriedatabase
     (`/config/betonbatterij.db`, stdlib `sqlite3`) als enige bron van waarheid
     op schijf, zonder dubbele RAM-kopie.
   - Een wekelijkse (of handmatige) single-flight 3-fase MAP-kalibratie toetst
     elke update tegen een 14-daagse out-of-sample holdout-poort en bewaart een
     8-diepe 1-klik Rollback.
1. **15-minuten Receding-Horizon Planner (`domain/planner/`):** Berekent het
   optimale stook- en laadplan op een 15-minuten UTC-grid (tot 36 uur vooruit).
   - De planner combineert gekoppelde CV-blokken, de dagelijkse SWW-lading
     (12–28 u venster met anti-uitstelregel bij negatieve EPEX-prijzen) en
     wekelijkse **Sonoff**-legionellacycli (`60 °C` sterilisatie, met een
     configureerbare afschakelgrens van standaard `62 °C`).
   - Harde lexicografische beveiliging geeft PVC-vloertemperatuur en
     comfortgrenzen altijd voorrang op prijsvoordeel.
1. **1-minuten Uitvoeringslaag & Beveiliging (`domain/control/`,
   `runtime/ha_actuator.py`):** Vertaalt het plan elke minuut naar veilige
   klep-, pomp- en warmtepompacties.
   - Een 9-zone klep-arbiter voorkomt pendelen met een 3-staps **Sink-Gate**
     (plus `< 15 °C` vorst-bypass) en werkt samen met een 4-standen hybride
     kantoorregelaar.
   - De 3-laags doel- en toestandsgestuurde warmtepomp-executor (`HpExecutor`)
     scheidt `PrimaryActivity` en `SecondaryActivity`, stuurt de universele
     hydraulische sequencer en verzorgt koudstart- en post-CV
     **Buffer-Harvesting**. Daarnaast vullen een **MHI** airco-bewaker en een
     **Sonoff**-veiligheidswacht deze aansturing aan.
   - Alle fysieke service-calls lopen via één `active_control`-poort
     (`Actieve sturing`) met 4 harde uitvoerbarrières. Bij eerste start,
     corrupte opslag of een versieverschil valt deze poort fail-safe terug op
     `False`.

### Home Assistant Entiteiten

Alle entiteiten zijn gegroepeerd onder 1 hoofd-Hub (**BetonBatterij**), 1
sub-device **BetonBatterij Warmtapwater** en per-zone sub-devices:

| Platform        | Rol & belangrijkste entiteiten                                                                                                                                                                                        |
| :-------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `climate`       | Verwarmingszones met eigen weekschema, tijdelijke override/boost/uit tot lokaal 23:00 en uitlegbare status (incl. `BUFFER_HARVEST`-weergave).                                                                         |
| `sensor`        | Zone-telemetrie (vloer, PVC, warmtelast, afgifte, 6u hindcast), fit- en COP-diagnose, lading (`SoC%`), autonomie, status, dagplan, KPI's, SWW-/legionellastatus en een heartbeat (1-min tick, 5-min sensor-throttle). |
| `binary_sensor` | `probleem`, `override_actief`, `sww_actief`, `legionella_actief`.                                                                                                                                                     |
| `button`        | `herbereken_parameters`, `rollback_parameters`, `reset_parameters`, `exporteer_csv`, `terug_op_slim`.                                                                                                                 |
| `switch`        | `auto_kalibratie` (`CONFIG`), `actieve_sturing` (fail-safe uit), `logees`.                                                                                                                                            |
| `datetime`      | `logees_tot`, `vakantie_terugkeer`.                                                                                                                                                                                   |
| `select`        | `systeem_modus` (`slim`, `afwezig`, `zomer`).                                                                                                                                                                         |
| `number`        | `comfort_waarde` (`ct/(°C²·u)` afweging tussen comfort en EPEX-kosten).                                                                                                                                               |

Daarnaast biedt de integratie een **Diagnostics**-export zonder privégegevens en
de admin-only, read-only actie **`betonbatterij.get_telemetry_snapshot`**
(`SupportsResponse.ONLY`). Die actie levert PII-vrije snapshots in gecomprimeerd
(gzip+base64) columnair formaat van de 90-dagen SQLite-telemetrie, de
engine-state en de episodebank.

______________________________________________________________________

## Installatie (HACS + `/config/betonbatterij_local.json`)

1. **Toevoegen via HACS:** Voeg deze repository
   (`https://github.com/pieterpaulkramer/betonbatterij`) toe als *Custom
   Repository* (categorie **Integration**) en installeer **BetonBatterij**.
1. **Lokale sensor- en klepmapping aanmaken:** Kopieer
   [`betonbatterij_local.example.json`](betonbatterij_local.example.json) naar
   `/config/betonbatterij_local.json` (op HA OS:
   `/homeassistant/betonbatterij_local.json`). Omdat dit bestand buiten
   `custom_components/` staat, overschrijven HACS-updates je mapping nooit. Vul
   daarna jouw eigen HeishaMon-, 1-Wire-, ZHA-, ESPHome-, Sonoff- en
   airco-entiteiten in onder `"entities"` en `"room_sensors"`. Ontbreekt dit
   bestand, dan gebruikt de integratie neutrale placeholder-entiteiten en
   plaatst zij een melding in het HA-logboek.
1. **Activeren & configureren:** Herstart Home Assistant en voeg
   **BetonBatterij** toe via **Instellingen → Apparaten & diensten → Integratie
   toevoegen** (1-click `ConfigFlow`). Stel daarna via **Configureren** (4-menu
   `OptionsFlow`) je **zoneprofielen** (`zone_profiles`), **rotameter-debieten
   (`L/min`)**, **comfort-/seizoensgrenzen** en **hardwarelimieten** in.
1. **Shadow Mode → Actieve sturing:** Laat
   `switch.betonbatterij_actieve_sturing` (`active_control`) eerst uit staan. Zo
   controleer je de Digital Twin en het dagplan passief zonder fysieke
   schakelingen. Zet de schakelaar pas aan zodra sensoren, planning en watchdog
   groen staan.

______________________________________________________________________

## Opbouw van deze Repository

| Map / Bestand                                                                                       | Doel & Inhoud                                                                                                                                                                                                                                        |
| :-------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`custom_components/betonbatterij/`](custom_components/betonbatterij/README.md)                     | HA Custom Integration: platforms, Hub-/device-indeling, 4-menu `OptionsFlow`, admin-only service en diagnostics.                                                                                                                                     |
| [`custom_components/betonbatterij/domain/`](custom_components/betonbatterij/domain/README.md)       | Pure-Python kern zonder HA- of externe imports: gedeelde fysica (`physics/`), voorspellingen (`forecast/`), 1-minuten regeling (`control/`), 15-minuten planning (`planner/`), online Digital Twin (`twin/`) en offline kalibratie (`calibration/`). |
| [`custom_components/betonbatterij/runtime/`](custom_components/betonbatterij/runtime/README.md)     | Asynchrone HA-runtime: coördinator, uitvoer- en planningsrunners, HA-reader en -actuator (met 4 uitvoerbarrières), forecast-fetcher, persistentie en watchdog.                                                                                       |
| [`custom_components/betonbatterij/telemetry/`](custom_components/betonbatterij/telemetry/README.md) | Zelfstandige telemetrie- en opslaglaag: 5-minuten accumulatie, Recorder/LTS-backfill, 90-dagen SQLite-opslag (`telemetry_db.py`) en CSV/JSON/snapshot-export.                                                                                        |
| [`REFERENCE_SETUP.md`](REFERENCE_SETUP.md)                                                          | Hardware, hydrauliek en installatie-specifieke aannames van de huidige referentie-installatie.                                                                                                                                                       |
| [`betonbatterij_local.example.json`](betonbatterij_local.example.json)                              | Sjabloon voor `/config/betonbatterij_local.json` met neutrale placeholder `entity_id`'s voor alle sensoren, kleppen en schakelaars.                                                                                                                  |
| [`tests/`](tests/)                                                                                  | Offline `pytest`-unit- en simulatiesuite plus architectuur-/PII-bewakers (`test_architectural_boundaries.py`) en Docker E2E (`tests/e2e/`).                                                                                                          |
| [`local_ha_test/`](local_ha_test/README.md)                                                         | Lokale Docker Home Assistant Core testomgeving (`docker-compose.yml`, virtueel huis en productie-DB import).                                                                                                                                         |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml)                                              | CI: Ruff format/lint, `flake8-async`, Mypy (hele repo), `mdformat --check`, offline unit tests (ondersteunde Python-versies uit `ci.yml`), Hassfest, HACS en Docker HA E2E.                                                                          |
| [`.github/workflows/release.yml`](.github/workflows/release.yml)                                    | Automatische git-tag (`v<version>`) en GitHub Release zodra een `CI`-run op `main` slaagt met een nieuwe `"version"` in `manifest.json`.                                                                                                             |

______________________________________________________________________

## Lokaal Ontwikkelen & Testen

Installeer de gepinde ontwikkeltools uit `pyproject.toml`:

```bash
python -m pip install --group dev
```

Draai daarna de volledige offline controle-set (zonder Docker of Home
Assistant):

```bash
python -m ruff format --check custom_components tests local_ha_test/scripts
python -m ruff check custom_components tests local_ha_test/scripts
python tests/check_flake8_async.py
python -m mypy custom_components/betonbatterij tests local_ha_test/scripts
python -m mdformat --check --wrap 80 README.md REFERENCE_SETUP.md local_ha_test/README.md custom_components/betonbatterij/README.md custom_components/betonbatterij/domain/README.md custom_components/betonbatterij/domain/calibration/README.md custom_components/betonbatterij/domain/control/README.md custom_components/betonbatterij/domain/forecast/README.md custom_components/betonbatterij/domain/physics/README.md custom_components/betonbatterij/domain/planner/README.md custom_components/betonbatterij/domain/twin/README.md custom_components/betonbatterij/runtime/README.md custom_components/betonbatterij/telemetry/README.md
python -m pytest -q
```

Verifieer de integratie daarna in Docker met Hassfest en Home Assistant Core
E2E:

```bash
# Officiële Home Assistant Hassfest-validatie in Docker (~10–15 s)
python -m pytest tests/e2e -m hassfest -v

# Snelle E2E smoke-test tegen lokale Docker Home Assistant (incl. Hassfest)
docker compose -f local_ha_test/docker-compose.yml up -d homeassistant
python -m pytest tests/e2e -m e2e -v

# Uitgebreide E2E (incl. local JSON override, echte 5-min tick & herstart)
python -m pytest tests/e2e -m "e2e or e2e_full" -v
```

Zie [`local_ha_test/README.md`](local_ha_test/README.md) voor alle
Docker-profielen, scenario's en PowerShell-commando's.

### Uitbrengen van een Release

De release-workflow leest het versienummer uit
[`custom_components/betonbatterij/manifest.json`](custom_components/betonbatterij/manifest.json),
en unit tests bewaken dat `const.VERSION` en `pyproject.toml` daaraan gelijk
blijven:

1. Verhoog het versienummer in `manifest.json`, `const.py` en `pyproject.toml`.
1. Commit en push naar `main`.
1. [`.github/workflows/release.yml`](.github/workflows/release.yml) wacht tot
   alle `CI`-jobs op `main` groen zijn en maakt daarna automatisch tag
   `v<version>` en de GitHub Release aan (versies met `-` krijgen het label
   pre-release).
