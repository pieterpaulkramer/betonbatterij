# Docker Home Assistant E2E Testomgeving (BetonBatterij)

Deze map bevat een volledig geïsoleerde Home Assistant Core testopstelling in
Docker. Dezelfde opstelling draait zowel **lokaal op Docker Desktop** (Windows,
macOS, Linux) als geautomatiseerd op **GitHub Actions CI** (`ubuntu-latest`).

De configuratie en hulpscripts staan in versiecontrole. Runtime-data — zoals
`.storage/`, SQLite-databases, tokens, logs, exports en
`betonbatterij_local.json` — blijven via `.gitignore` buiten Git.

> **Native Pytest & CI-integratie:** Alle E2E- en Hassfest-tests draaien
> rechtstreeks als native `pytest`-tests in
> [`tests/e2e/test_ha_docker.py`](../tests/e2e/test_ha_docker.py) onder de
> markers `@pytest.mark.e2e`, `@pytest.mark.e2e_full` en
> `@pytest.mark.hassfest`. Standaard voert `python -m pytest` alleen de snelle
> offline unit tests uit (zonder Docker).

______________________________________________________________________

## 1. Architectuur & Belangrijkste Onderdelen

De testopstelling draait om vier onderdelen:

- **`docker-compose.yml`** (en optioneel `.env` op basis van `.env.example`):
  definieert Home Assistant Core (`homeassistant`), een optioneel RPi 4-profiel
  (`rpi4`) en een offline Hassfest-container (`lint`).
- **`run_test.ps1`**: PowerShell-wrapper voor starten, testen, seeden, logs
  volgen en resetten.
- **`config/` en `share/`**: minimale HA-configuratie met debug-logging op
  `betonbatterij`, neutrale fallback-coördinaten (`51.4, 5.5`), 14 dagen
  Recorder-retentie en de `/share`-doelmap voor CSV/JSON-exports.
- **`scripts/`**:
  - `ha_client.py` — zero-dependency HA REST-client met automatische onboarding
    en OAuth 401-refresh.
  - `mock_house.py` — virtueel huis dat fysieke scenario's in de HA
    state-machine injecteert of live laat fluctueren.
  - `import_prod_snapshot.py` — veilige import van een gekopieerde productie
    Recorder-DB.

Belangrijke ontwerpkeuzes:

- **Directe live-mount (read-only):** `../custom_components/betonbatterij` wordt
  als `/config/custom_components/betonbatterij:ro` gemount met
  `PYTHONDONTWRITEBYTECODE=1`. Codewijzigingen worden daardoor direct actief na
  een integratie-reload of container-herstart, zonder dat `.pyc`-bestanden in de
  workspace achterblijven.
- **Lokale REST-communicatie:** Alle tests praten uitsluitend tegen
  `http://127.0.0.1:8123` via `ha_client.py` en lezen rechtstreeks uit de
  gemounte `config/`- en `share/`-mappen.
- **Automatische onboarding:** Op een verse container maakt `ha_client.py`
  automatisch het lokale dev-account aan (`dev` / `betonbatterij-dev-123`) via
  `/api/onboarding/*` en bewaart het OAuth refresh-token in `.ha_auth.json`. Je
  kunt dit optioneel overschrijven met `HA_TOKEN` of `local_ha_test/.ha_token`.

______________________________________________________________________

## 2. Lokaal Docker vs. GitHub Actions CI

Dezelfde `docker-compose.yml` en `tests/e2e/test_ha_docker.py` draaien zowel
lokaal als in CI:

| Aspect                    | Lokaal op Docker Desktop                                                                                                                                                                                                                                                                 | GitHub Actions CI (`e2e-docker-ha`)                                                                                                                                                               |
| :------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Runner / OS**           | Windows (`run_test.ps1` / `pytest`), macOS of Linux                                                                                                                                                                                                                                      | `ubuntu-latest` ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))                                                                                                                       |
| **Container-levensduur**  | **Persistent** — `.storage/`, SQLite-DB en `.ha_auth.json` blijven bewaard tussen runs (`run_test.ps1 reset` voor een schone start)                                                                                                                                                      | **Ephemeral** — elke push, PR en maandag-cron (`04:00 UTC`) start een schone container en ruimt die na afloop op (`docker compose down`)                                                          |
| **Bind-mount permissies** | Docker Desktop regelt toegang automatisch                                                                                                                                                                                                                                                | Linux-runner maakt vooraf `local_ha_test/share/betonbatterij_export` aan met `chmod -R 0777 local_ha_test/share`                                                                                  |
| **Testsets**              | Hassfest: `python -m pytest tests/e2e -m hassfest -v` (~10–15 s). Smoke: `python -m pytest tests/e2e -m e2e -v` (incl. Hassfest). Volledig: `python -m pytest tests/e2e -m "e2e or e2e_full" -v` (incl. 5m UTC-tick, `betonbatterij_local.json` en `/config/betonbatterij.db`-herstart). | Draait `python -m pytest tests/e2e -m e2e -v` met `HA_SKIP_HASSFEST=1`, omdat Hassfest parallel in de eigen `hassfest`-job draait. `e2e_full` draait niet in CI wegens de 5-minuten klokwachttijd |
| **Hassfest-validatie**    | Draait mee in `-m e2e` en los via `-m hassfest` (`ghcr.io/home-assistant/hassfest:latest`, `network_mode: none`); faalt hard op `[ERROR]` én `[WARNING]`                                                                                                                                 | Parallelle CI-job `hassfest` (`home-assistant/actions/hassfest@master`)                                                                                                                           |
| **HA Core image**         | Standaard `stable`, optioneel vast te pinnen via `local_ha_test/.env` (`HA_IMAGE=...`)                                                                                                                                                                                                   | Altijd `ghcr.io/home-assistant/home-assistant:stable`                                                                                                                                             |
| **EnergyZero live test**  | Onderdeel van `-m e2e_full` (niet van `-m e2e`). Gebruikt de ingebouwde HA Core `energyzero`-integratie zonder API-key en skipt netjes als de host offline is. Zet `HA_REQUIRE_ENERGYZERO_E2E=1` voor hard falen of `HA_SKIP_ENERGYZERO_E2E=1` om over te slaan                          | Draait **niet** in CI (`e2e-docker-ha` draait alleen `-m e2e`, terwijl de EnergyZero-test `@pytest.mark.e2e_full` is)                                                                             |
| **Cold-boot race test**   | Herstart de container via `docker compose restart` met `betonbatterij` + `energyzero` in `.storage`. Verifieert daarna dat planning wacht op `EVENT_HOMEASSISTANT_STARTED` zonder `"is not loaded"`-warnings                                                                             | Identiek (`docker compose -f local_ha_test/docker-compose.yml restart homeassistant`)                                                                                                             |

### Omgevingsvariabelen voor `pytest -m e2e`

| Variabele                   | Standaard               | Doel                                                                                     |
| :-------------------------- | :---------------------- | :--------------------------------------------------------------------------------------- |
| `HA_BASE_URL`               | `http://127.0.0.1:8123` | URL van de doel-HA container (bijv. `:8124` bij `-Rpi4`)                                 |
| `HA_CONFIG_DIR`             | `local_ha_test/config`  | Pad naar de gemounte HA `/config`-map                                                    |
| `HA_SHARE_DIR`              | `local_ha_test/share`   | Pad naar de gemounte HA `/share`-map                                                     |
| `HA_COMPOSE_SERVICE`        | `homeassistant`         | Docker Compose servicenaam voor restart-tests (`homeassistant` of `homeassistant-rpi4`)  |
| `HA_SKIP_RESTART`           | `0`                     | Zet op `1` om Docker container-herstarts over te slaan                                   |
| `HA_SKIP_ENERGYZERO_E2E`    | `0`                     | Zet op `1` om de live EnergyZero-test over te slaan                                      |
| `HA_REQUIRE_ENERGYZERO_E2E` | `0`                     | Zet op `1` om de EnergyZero-test hard te laten falen i.p.v. skippen bij onbereikbare API |
| `HA_SKIP_HASSFEST`          | `0`                     | Zet op `1` om de Docker Hassfest-check binnen `-m e2e` over te slaan                     |
| `HA_TOKEN`                  | *(leeg)*                | Optioneel Long-Lived Access Token (overschrijft `.ha_token` en `.ha_auth.json`)          |

______________________________________________________________________

## 3. Quickstart & Native Pytest-Workflow

Start Docker Desktop en draai de tests rechtstreeks via `pytest` of via de
PowerShell-wrapper:

```bash
# Alleen Hassfest-validatie (geen draaiende HA-container nodig)
python -m pytest tests/e2e -m hassfest -v

# HA-container starten + E2E smoke-suite (incl. Hassfest)
docker compose -f local_ha_test/docker-compose.yml up -d homeassistant
python -m pytest tests/e2e -m e2e -v

# Volledige E2E-suite (incl. echte 5-minuten UTC-tick & SQLite-telemetrie-herstart)
python -m pytest tests/e2e -m "e2e or e2e_full" -v
```

Of in één PowerShell-commando vanaf de projectroot:

```powershell
.\local_ha_test\run_test.ps1 test
```

`tests/e2e/test_ha_docker.py` controleert het volgende, opgesplitst in de snelle
smoke-suite (`-m e2e`, ook in CI) en de uitgebreide lokale suite
(`-m e2e_full`):

**Smoke-suite (`-m e2e`):**

1. **Hassfest (`--profile lint`):** faalt bij elke `[ERROR]` en `[WARNING]`
   (tenzij `HA_SKIP_HASSFEST=1`).
1. **Onboarding & virtueel huis:** voert automatische onboarding uit via
   `ha_client.py` en injecteert het `cv_heating`-scenario via `mock_house.py`.
1. **ConfigFlow & entiteiten:** doorloopt de 1-click setup, wijst een tweede
   entry af (`single_config_entry`) en controleert de registratie van alle
   verwachte BetonBatterij-entiteiten over de platforms en devices (incl.
   defaults, eenheden en attributen).
1. **4-menu OptionsFlow:** test een niet-destructieve merge tussen `zones`,
   `hydraulics`, `comfort_and_seasons` en `hardware_limits`, inclusief validatie
   op out-of-range waarden.
1. **Twin- en regelaaracties:** controleert `auto_kalibratie`, `exporteer_csv`
   (`telemetry_5m.csv` + `fit_report.json` in `local_ha_test/share/`),
   `rollback_parameters`, `reset_parameters`, `actieve_sturing` (fail-safe
   `off -> on -> off`), kamer-override + `terug_op_slim`, `systeem_modus` en
   `comfort_waarde`.
1. **Diagnostics & `get_telemetry_snapshot`:** controleert de geredacteerde
   Diagnostics JSON en de live actie `betonbatterij.get_telemetry_snapshot`
   (`SupportsResponse.ONLY`), inclusief foutvalidatie en schema-decode.
1. **Persistentie & Cold-boot:** test een integratie-reload op atomaire
   `.storage/betonbatterij.state`, `.storage/betonbatterij.runtime_state` en
   SQLite `/config/betonbatterij.db`, gevolgd door een koude Docker-herstart
   zonder `"is not loaded"`-warnings en een volledige log-scan op `ERROR`,
   `Traceback`, `Detected blocking call` en deprecations.

**Alleen in volledige suite (`-m e2e_full`, lokaal):**

1. **Alle virtuele huisscenario's:** past alle scenario's uit `mock_house.py`
   toe op de HA state-machine zonder BetonBatterij-fouten.
1. **Live EnergyZero EPEX-check:** controleert dat de ingebouwde
   `energyzero`-integratie geldige toekomstige EPEX-prijzen in de
   `forecast_cache` zet (skipt netjes als de upstream API onbereikbaar is).
1. **Volledige 5-minuten tick & herstart:** laadt tijdelijk
   `betonbatterij_local.json`, wacht op een echte 5-minuten UTC-tick, exporteert
   de nieuwe CSV-rij en verifieert SQLite-persistentie na een
   container-herstart.

### UI in je browser openen

Ga naar `http://127.0.0.1:8123` en log in met `dev` / `betonbatterij-dev-123`.

______________________________________________________________________

## 4. Dagelijkse Commando's & Virtuele Scenario's

| Commando                                               | Doel                                                                                              |
| :----------------------------------------------------- | :------------------------------------------------------------------------------------------------ |
| `.\local_ha_test\run_test.ps1 start`                   | Start de Docker HA container (`-Rpi4` voor 2 CPU / 2 GB RAM op poort `8124`)                      |
| `.\local_ha_test\run_test.ps1 test`                    | Start HA (indien nodig) en draai `python -m pytest tests/e2e -m e2e -v`                           |
| `.\local_ha_test\run_test.ps1 test -Full`              | Draai `python -m pytest tests/e2e -m "e2e or e2e_full" -v` (~5 min)                               |
| `.\local_ha_test\run_test.ps1 hassfest`                | Draai alleen `python -m pytest tests/e2e -m hassfest -v` (~10–15 s)                               |
| `.\local_ha_test\run_test.ps1 seed -Scenario dhw_tank` | Injecteer een specifiek scenario uit `mock_house.py`                                              |
| `.\local_ha_test\run_test.ps1 simulate -Seconds 600`   | Laat kamers en buffer live fluctueren in de HA UI                                                 |
| `.\local_ha_test\run_test.ps1 logs -Follow`            | Volg `docker logs` live (incl. debug-logging)                                                     |
| `.\local_ha_test\run_test.ps1 restart`                 | Herstart de HA container na Python-wijzigingen                                                    |
| `.\local_ha_test\run_test.ps1 stop`                    | Stop en verwijder de container (state blijft bewaard)                                             |
| `.\local_ha_test\run_test.ps1 reset`                   | Wis `.storage/`, DB, exports en auth-cache (`configuration.yaml` en `packages/` blijven behouden) |

### Scenario's in `scripts/mock_house.py`

- `idle` — Winter-ruststand (WP uit, kleppen dicht, `threeway_valve == Room`).
- `cv_heating` — Stabiele CV-run (`24 Hz`, `15 L/min`, BG-klep + EC-pomp aan).
- `dhw_tank` — SWW-boilerlading (`threeway_valve == Tank`, `58 °C` aanvoer,
  `z1_temp` blijft expres `heat` zoals op echte Panasonic-hardware).
- `defrost` — Ontdooicyclus (`wp_defrosting == on`, `1,0 °C` buiten).
- `buffer_harvest` — Buffer-Harvesting (`z1_temp == off`, EC-pomp + BG-klep
  aan).
- `ac_kantoor_heat` — Hybride zolderkantoor via **MHI** split-airco (`480 W`,
  radar + groeilampen aan).
- `solar_day` — Zonnige dag (`3600 W` PV, P1-teruglevering in `kW`, wind in
  `km/h` voor eenhedenconversie).
- `summer_cooling` — Zomerstand + vloer-/aircokoeling + gesloten screens.
- `sensor_stale` — Woonkamer-thermometer, weer en EPEX worden `unavailable`.

______________________________________________________________________

## 5. Testen met Echte Productie-Historie (`import_prod_snapshot.py`)

Wil je `backfill.py`, de 14-daagse hindcast en de MAP-kalibratie lokaal testen
op een kopie van je productie `home-assistant_v2.db`? Voer dan deze stappen uit:

```powershell
.\local_ha_test\run_test.ps1 stop
python local_ha_test\scripts\import_prod_snapshot.py C:\pad\naar\home-assistant_v2.db --fresh-backfill
.\local_ha_test\run_test.ps1 start
.\local_ha_test\run_test.ps1 logs -Follow
```

Daarnaast kopieert `import_prod_snapshot.py` automatisch een aanwezige
`betonbatterij_local.json` naar `local_ha_test/config/`, zodat alle lokale
`entity_id`'s matchen.

## 6. Optionele Docker-Profielen (`lint` & `rpi4`)

- **HA- of Hassfest-versie pinnen:** Kopieer `local_ha_test/.env.example` naar
  `local_ha_test/.env` en zet bijv.
  `HA_IMAGE=ghcr.io/home-assistant/home-assistant:<versie>` (zie `hacs.json`
  voor de minimale Home Assistant-versie).
- **Hassfest offline (`--profile lint`):**
  `docker compose -f local_ha_test/docker-compose.yml --profile lint run --rm -T hassfest`
  (of `python -m pytest tests/e2e -m hassfest -v`).
- **RPi 4-simulatie (`--profile rpi4`, 2 CPU / 2 GB RAM op poort `8124`):**
  `.\local_ha_test\run_test.ps1 start -Rpi4 -Url http://127.0.0.1:8124`.
