# BetonBatterij — Slimme Vloerverwarming & Warmtepomp Regeling (Home Assistant)

**BetonBatterij `v0.3.14`** is een zelflerende Digital Twin en
EPEX/kWh-verwarmingsregelaar voor multizone vloerverwarming en warmtapwater in
Home Assistant (**minimum HA `2026.11.0`**). De volledige integratie draait op
100% pure Python standaardbibliotheek (`"requirements": []`, geen `numpy` of
`scipy`) en is ontworpen voor een **Raspberry Pi 4**.

- **Warmtepomp (Direct-mode):** Panasonic Aquarea 9 kW T-CAP (`WH-SXC09H3E5` /
  `WH-UX09HE5`) via **HeishaMon** met directe 2-register sturing
  (`heatpump_state` soft-standby met actieve Bi-bloc vorstbeveiliging +
  `operating_mode_state` op `Heat only` / `DHW only`, nooit `Heat+DHW`), directe
  aanvoertemperatuur (`[24, 34] °C`), Start-Kick (`ceil(inlet + 3,5)`), Safe
  Step-Down (`1 °C / 5 min`) en een rollend 24-uurs EEPROM-schrijfbudget.
- **Hydrauliek & Vaten:** 200 L parallel CV-buffervat (`Tiki Buffer 200`) met
  drukgeregelde EC-huispomp en automatische buffer-harvesting, plus een 300 L
  SWW-boiler (`OSO Delta Geocoil 300`) met 1-Wire sensoren en een extern 2,8 kW
  Sonoff legionella-element onder harde fase-2 zekering-mutex met het interne 3
  kW warmtepomp-element.
- **9 Zones (10 hydraulische groepen):** 3 woonlagen met betonvloeren (`wk` +
  `gang` op één begane-grondrelais, 1e en 2e verdieping via ESPHome waskleppen
  met `228 s` aanloopoverlap) en een hybride zolderkantoor met **Mitsubishi
  Heavy Industries split-airco** (15 s echo-grace, IR-override detectie tot
  23:00 en defrost-bescherming).
- **Energie & Sturing:** 14 zuid-gerichte zonnepanelen (`5,74 kWp`, `30°`
  helling / `175°` azimut; via `betonbatterij_local.json` aanpasbaar), P1-meter,
  weer-/zonvoorspelling (`weather` + `forecast_solar`) en 15-minuten planning op
  **kale EPEX-prijzen** (`energyzero`, doel `epex`) of puur **elektrisch
  kWh/COP-optimum** (doel `kwh`).

______________________________________________________________________

## Architectuur in Vogelvlucht

BetonBatterij combineert een zuiver-Python fysicakern (`domain/`), een
zelfstandige 5-minuten telemetrie- en SQLite-laag (`telemetry/`) en een
asynchrone Home Assistant-runtime (`runtime/`) onder een volledige UI-laag:

1. **Thermische Digital Twin (`domain/twin/`):** Exacte 3×3 ZOH Kalman-filter
   voor woonkamer (`wk`) en zolderkantoor (`kantoor`), 10-groeps epsilon-NTU
   hydrauliek met dynamisch gekalibreerde 1-Wire buffer-offsets (`0 Hz`
   sniffing), Carnot CV/SWW COP-modellen en een 90-dagen
   SQLite-telemetriedatabase (`/config/betonbatterij.db`, tabel `telemetry`,
   `60` kolommen via stdlib `sqlite3`, één bron van waarheid op schijf zonder
   dubbele RAM-kopie). Een wekelijkse (of handmatige) 3-fase lock-free
   MAP-kalibratie valideert elke update tegen een 14-daagse out-of-sample
   holdout-poort met 8-diepe 1-klik Rollback.
1. **15-minuten Receding-Horizon Planner (`domain/planner/`):** Optimaliseert op
   een 15-minuten UTC-grid (tot 36 uur / 144 slots) gekoppelde CV-blokken,
   dagelijkse SWW-lading (12–28 u venster met anti-uitstelregel bij negatieve
   EPEX-prijzen) en wekelijkse 60–62 °C Sonoff-legionellacycli. Harde
   lexicografische beveiliging houdt PVC-vloertemperatuur en comfortgrenzen
   strikt boven prijsvoordeel.
1. **1-minuten Uitvoeringslaag & Beveiliging (`domain/control/`,
   `runtime/ha_actuator.py`):** 9-zone klep-arbiter met 3-staps Sink-Gate tegen
   pendelen (plus `< 15 °C` vorst-bypass), 4-standen hybride kantoorregelaar,
   3-laags doel- en toestandsgestuurde warmtepomp-executor (`HpExecutor` met
   gescheiden `PrimaryActivity`/`SecondaryActivity`, universele hydraulische
   sequencer en koudstart-/post-CV buffer-harvesting), MHI airco-bewaker en
   Sonoff-veiligheidswacht. Alle fysieke service-calls gaan door één
   `active_control`-poort (fail-safe `False` bij eerste start of corrupte
   opslag) met 4 harde uitvoerbarrières.

### Home Assistant Entiteiten (8 Platforms · 11 Devices · 49 Entiteiten)

Alle entiteiten zijn gegroepeerd onder 1 hoofd-Hub (**BetonBatterij**), 1
sub-device **BetonBatterij Warmtapwater** en 9 zone-sub-devices:

| Platform        | Aantal | Belangrijkste entiteiten                                                                                                                                                                                           |
| :-------------- | -----: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `climate`       |      9 | Alle 9 verwarmingszones met eigen weekschema, tijdelijke override/boost/uit tot 23:00 en uitlegbare status (incl. `BUFFER_HARVEST`-weergave).                                                                      |
| `sensor`        |     24 | 10 zone-telemetriesensoren (vloer, PVC, warmtelast, afgifte, 6u hindcast), 2 fit- en 1 COP-diagnosesensor, lading (`SoC%`), autonomie, status, dagplan, 3 KPI's, 3 SWW/legionella-sensoren en 5-minuten heartbeat. |
| `binary_sensor` |      4 | `probleem`, `override_actief`, `sww_actief`, `legionella_actief`.                                                                                                                                                  |
| `button`        |      5 | `herbereken_parameters`, `rollback_parameters`, `reset_parameters`, `exporteer_csv`, `terug_op_slim`.                                                                                                              |
| `switch`        |      3 | `auto_kalibratie` (`CONFIG`), `actieve_sturing` (fail-safe uit), `logees`.                                                                                                                                         |
| `datetime`      |      2 | `logees_tot`, `vakantie_terugkeer`.                                                                                                                                                                                |
| `select`        |      1 | `systeem_modus` (`slim`, `afwezig`, `zomer`).                                                                                                                                                                      |
| `number`        |      1 | `comfort_waarde` (`ct/(°C²·u)` afweging tussen comfort en EPEX-kosten).                                                                                                                                            |

Daarnaast biedt de integratie een geredacteerde **Diagnostics**-export en de
read-only actie **`betonbatterij.get_telemetry_snapshot`**
(`SupportsResponse.ONLY`) voor gecomprimeerde (gzip+base64 columnaire),
PII-vrije snapshots van 90-dagen SQLite-telemetrie, engine-state en episodebank.

______________________________________________________________________

## Installatie (HACS + `/config/betonbatterij_local.json`)

1. **Toevoegen via HACS:** Voeg deze repository
   (`https://github.com/pieterpaulkramer/betonbatterij`) toe als *Custom
   Repository* (categorie **Integration**) en installeer **BetonBatterij**.
1. **Lokale sensor- en klepmapping aanmaken:** Kopieer
   [`betonbatterij_local.example.json`](betonbatterij_local.example.json) naar
   `/config/betonbatterij_local.json` (buiten `custom_components/`, zodat
   HACS-updates je mapping nooit overschrijven) en vul onder `"entities"` en
   `"room_sensors"` jouw eigen HeishaMon-, 1-Wire-, ZHA-, ESPHome-, Sonoff- en
   airco-entiteiten in. Zonder dit bestand gebruikt de integratie neutrale
   placeholder-entiteiten met een melding in het HA-logboek.
1. **Activeren & configureren:** Herstart Home Assistant, ga naar **Instellingen
   → Apparaten & diensten → Integratie toevoegen → BetonBatterij** (1-click
   `ConfigFlow`). Stel daarna via **Configureren** (4-menu `OptionsFlow`) je
   **zoneprofielen** (`zone_profiles`), **rotameter-debieten (`L/min`)**,
   **comfort-/seizoensgrenzen** en **hardwarelimieten** in.
1. **Shadow Mode → Actieve sturing:** Laat
   `switch.betonbatterij_actieve_sturing` eerst uit staan om de Digital Twin en
   het dagplan passief te controleren; zet de schakelaar pas aan zodra sensoren,
   planning en watchdog groen staan.

______________________________________________________________________

## Opbouw van deze Repository

| Map / Bestand                                                                                       | Doel & Inhoud                                                                                                                                                                                                                                                        |
| :-------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`custom_components/betonbatterij/`](custom_components/betonbatterij/README.md)                     | HA Custom Integration (`v0.3.14`): 16 root-/platformmodules, 8 platforms, 11 devices, 49 entiteiten, 4-menu `OptionsFlow` en diagnostics.                                                                                                                            |
| [`custom_components/betonbatterij/domain/`](custom_components/betonbatterij/domain/README.md)       | 100% pure-Python kern (42 modules: 6 leafs, `physics/` 4, `forecast/` 4, `control/` 8, `planner/` 9, `twin/` 11) zonder HA- of externe imports; gedeelde stateless fysica in `physics/` houdt `forecast/`, `planner/`, `control/` en de HA-UI-laag `twin/`-vrij.     |
| [`custom_components/betonbatterij/runtime/`](custom_components/betonbatterij/runtime/README.md)     | Asynchrone HA-runtime (13 modules): `coordinator`, `twin_runtime`, `execution_runner`, `planning_runner`, `clock`, `ha_reader`, `ha_actuator` (4 uitvoerbarrières), `persistence`, `watchdog`, `maintenance`, `forecast_fetcher`, `snapshot` en `status_formatting`. |
| [`custom_components/betonbatterij/telemetry/`](custom_components/betonbatterij/telemetry/README.md) | Zelfstandige telemetrie- en opslaglaag (6 modules): 5-minuten accumulatie (`accumulator*`, `row_utils`), Recorder/LTS-backfill, 90d SQLite (`telemetry_db.py` met `TelemetryStorageError`) en CSV/JSON/snapshot-export.                                              |
| [`betonbatterij_local.example.json`](betonbatterij_local.example.json)                              | Sjabloon voor `/config/betonbatterij_local.json` met neutrale placeholder `entity_id`'s voor alle sensoren, kleppen en schakelaars.                                                                                                                                  |
| [`tests/`](tests/)                                                                                  | Offline `pytest`-unit- en simulatiesuite plus architectuur-/PII-bewakers (`test_architectural_boundaries.py`) en Docker E2E (`tests/e2e/`).                                                                                                                          |
| [`local_ha_test/`](local_ha_test/README.md)                                                         | Lokale Docker Home Assistant Core testomgeving (`docker-compose.yml`, virtueel huis en productie-DB import).                                                                                                                                                         |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml)                                              | CI: Ruff format/lint, Mypy (hele repo), `mdformat --check`, offline unit tests (Python 3.12 & 3.13), Hassfest, HACS en Docker HA E2E.                                                                                                                                |
| [`.github/workflows/release.yml`](.github/workflows/release.yml)                                    | Automatische git-tag (`v<version>`) en GitHub Release na een geslaagde `CI`-run op `main` bij een nieuwe `"version"` in `manifest.json`.                                                                                                                             |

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
python -m mypy custom_components/betonbatterij tests local_ha_test/scripts
python -m mdformat --check --wrap 80 README.md local_ha_test/README.md custom_components/betonbatterij/README.md custom_components/betonbatterij/domain/README.md custom_components/betonbatterij/domain/control/README.md custom_components/betonbatterij/domain/forecast/README.md custom_components/betonbatterij/domain/physics/README.md custom_components/betonbatterij/domain/planner/README.md custom_components/betonbatterij/domain/twin/README.md custom_components/betonbatterij/runtime/README.md custom_components/betonbatterij/telemetry/README.md
python -m pytest -q
```

Docker-verificatie (Hassfest & echte Home Assistant Core E2E):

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

[`custom_components/betonbatterij/manifest.json`](custom_components/betonbatterij/manifest.json)
(`const.VERSION` en `pyproject.toml` blijven gelijkgetrokken via unit tests)
stuurt de release-workflow:

1. Verhoog het versienummer in `manifest.json`, `const.py` en `pyproject.toml`.
1. Commit en push naar `main`.
1. [`.github/workflows/release.yml`](.github/workflows/release.yml) wacht tot
   alle `CI`-jobs op `main` groen zijn en maakt automatisch tag `v<version>` en
   de GitHub Release aan (versies met `-` worden als pre-release gemarkeerd).
