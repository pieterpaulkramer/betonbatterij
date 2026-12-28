# Docker Home Assistant E2E Testomgeving (BetonBatterij)

Deze map bevat een volledig geïsoleerde Home Assistant Core testopstelling in
Docker die in **twee omgevingen** draait: **lokaal op Docker Desktop** (Windows
/ macOS / Linux) en geautomatiseerd op **GitHub Actions CI** (`ubuntu-latest`).
De configuratie en hulpscripts staan in versiecontrole, terwijl runtime-data
(`.storage/`, SQLite-databases, tokens, logs, exports en
`betonbatterij_local.json`) via `.gitignore` buiten Git blijven.

> **Native Pytest & CI-integratie:** Alle E2E- en Hassfest-tests draaien direct
> als native `pytest`-tests in
> [`tests/e2e/test_ha_docker.py`](../tests/e2e/test_ha_docker.py) met de markers
> `@pytest.mark.e2e`, `@pytest.mark.e2e_full` en `@pytest.mark.hassfest`.
> Standaard draait `python -m pytest` alleen de snelle offline unit tests
> (zonder Docker).

______________________________________________________________________

## 1. Architectuur & Bestanden

```text
local_ha_test/
├── docker-compose.yml              # HA Core (`homeassistant`), RPi 4-profiel (`rpi4`) en Hassfest (`lint`)
├── .env.example                    # Optioneel kopiëren naar .env om HA-/Hassfest-versie of poort te pinnen
├── run_test.ps1                    # 1-commando PowerShell wrapper (start/test/hassfest/seed/simulate/logs/reset)
├── config/
│   ├── configuration.yaml          # Minimale HA-config met debug-logging op betonbatterij
│   └── packages/
│       └── kantoor_schedule.yaml   # Voorbeeld-helper (`schedule.kantoor_werktijden`)
├── share/                          # Gemount als `/share` (CSV/JSON-export doelmap)
└── scripts/
    ├── ha_client.py                # Zero-dependency HA REST client + automatische onboarding & 401-refresh
    ├── mock_house.py               # Virtueel huis (entiteiten & 9 fysieke scenario's)
    └── import_prod_snapshot.py     # Veilige import van een gekopieerde productie Recorder-DB
```

Belangrijke ontwerpkeuzes:

- **Directe live-mount (read-only):** `../custom_components/betonbatterij` wordt
  als `/config/custom_components/betonbatterij:ro` gemount met
  `PYTHONDONTWRITEBYTECODE=1`. Codewijzigingen zijn direct actief na een
  integratie-reload of container-herstart zonder `.pyc`-bestanden in de
  workspace.
- **Lokale REST-communicatie:** Alle tests praten uitsluitend tegen
  `http://127.0.0.1:8123` via `ha_client.py` en lezen rechtstreeks uit de
  gemounte `config/`- en `share/`-mappen.
- **Automatische onboarding:** Op een verse container maakt `ha_client.py`
  automatisch het lokale dev-account aan (`dev` / `betonbatterij-dev-123`) via
  `/api/onboarding/*` en bewaart het OAuth refresh-token in `.ha_auth.json`
  (optioneel te overschrijven met `HA_TOKEN` of `local_ha_test/.ha_token`).

______________________________________________________________________

## 2. Lokaal Docker vs. GitHub Actions CI

Dezelfde `docker-compose.yml` en `tests/e2e/test_ha_docker.py` draaien zowel
lokaal als in CI:

| Aspect                    | Lokaal op Docker Desktop                                                                                                                                                                                                                                             | GitHub Actions CI (`e2e-docker-ha`)                                                                                                                                                   |
| :------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Runner / OS**           | Windows (`run_test.ps1` / `pytest`), macOS of Linux                                                                                                                                                                                                                  | `ubuntu-latest` ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))                                                                                                           |
| **Container-levensduur**  | **Persistent** — `.storage/`, SQLite-DB en `.ha_auth.json` blijven bewaard tussen runs (`run_test.ps1 reset` voor een schone start)                                                                                                                                  | **Ephemeral** — elke push, PR en maandag-cron (`04:00 UTC`) start een schone container en ruimt die na afloop op (`docker compose down`)                                              |
| **Bind-mount permissies** | Docker Desktop regelt toegang automatisch                                                                                                                                                                                                                            | Linux-runner maakt vooraf `local_ha_test/share/betonbatterij_export` aan met `chmod -R 0777 local_ha_test/share`                                                                      |
| **Testsets**              | `python -m pytest tests/e2e -m hassfest -v` (~10–15 s), `python -m pytest tests/e2e -m e2e -v` (smoke incl. Hassfest) of `python -m pytest tests/e2e -m "e2e or e2e_full" -v` (incl. 5m UTC-tick, `betonbatterij_local.json` en `/config/betonbatterij.db`-herstart) | `python -m pytest tests/e2e -m e2e -v` met `HA_SKIP_HASSFEST=1` (Hassfest draait parallel in de eigen `hassfest`-job); `e2e_full` draait niet in CI wegens de 5-minuten klokwachttijd |
| **Hassfest-validatie**    | Draait mee in `-m e2e` en los via `-m hassfest` (`ghcr.io/home-assistant/hassfest:latest`, `network_mode: none`); faalt hard op `[ERROR]` én `[WARNING]`                                                                                                             | Parallelle CI-job `hassfest` (`home-assistant/actions/hassfest@master`)                                                                                                               |
| **HA Core image**         | Standaard `stable`, optioneel vast te pinnen via `local_ha_test/.env` (`HA_IMAGE=...`)                                                                                                                                                                               | Altijd `ghcr.io/home-assistant/home-assistant:stable`                                                                                                                                 |
| **EnergyZero live test**  | Gebruikt de ingebouwde HA Core `energyzero`-integratie (geen API-key). Skipt netjes als de host offline is (`HA_REQUIRE_ENERGYZERO_E2E=1` voor hard falen, `HA_SKIP_ENERGYZERO_E2E=1` om over te slaan)                                                              | Draait standaard mee; faalt hard als `energyzero` geladen is maar BetonBatterij geen geldige EPEX-prijzen ophaalt of warnings logt; skipt netjes bij onbereikbare upstream API        |
| **Cold-boot race test**   | Herstart de container via `docker compose restart` met `betonbatterij` + `energyzero` in `.storage` en verifieert dat planning wacht op `EVENT_HOMEASSISTANT_STARTED` zonder `"is not loaded"`-warnings                                                              | Identiek (`docker compose -f local_ha_test/docker-compose.yml restart homeassistant`)                                                                                                 |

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

`tests/e2e/test_ha_docker.py` controleert automatisch:

1. **Hassfest (`--profile lint`):** faalt bij elke `[ERROR]` en `[WARNING]`
   (tenzij `HA_SKIP_HASSFEST=1`).
1. **Onboarding & virtueel huis:** automatische onboarding via `ha_client.py` en
   injectie van het `cv_heating`-scenario via `mock_house.py`.
1. **ConfigFlow & 49 entiteiten:** 1-click setup, afwijzing van een tweede entry
   (`single_config_entry`), en verificatie van alle **49 entiteiten over 8
   platforms en 11 devices** (incl. defaults, eenheden en attributen).
1. **4-menu OptionsFlow:** niet-destructieve merge tussen `zones`, `hydraulics`,
   `comfort_and_seasons` en `hardware_limits` inclusief validatie op
   out-of-range waarden.
1. **Twin- en regelaaracties:** `auto_kalibratie`, `exporteer_csv`
   (`telemetry_5m.csv` + `fit_report.json` in `local_ha_test/share/`),
   `rollback_parameters`, `reset_parameters`, `actieve_sturing` (fail-safe
   `off -> on -> off`), kamer-override + `terug_op_slim`, `systeem_modus` en
   `comfort_waarde`.
1. **Diagnostics & `get_telemetry_snapshot`:** geredacteerde Diagnostics JSON,
   live `betonbatterij.get_telemetry_snapshot` (`SupportsResponse.ONLY`) incl.
   foutvalidatie en 60-koloms decode, plus alle 9 scenario's door de HA
   event-bus.
1. **Persistentie, EnergyZero & Cold-boot:** integratie-reload op atomaire
   `.storage/betonbatterij.state`, `.storage/betonbatterij.runtime_state` en
   SQLite `/config/betonbatterij.db`, live EnergyZero EPEX-ophaaltest, koude
   Docker-herstart zonder `"is not loaded"`-warnings en volledige log-scan op
   `ERROR`, `Traceback`, `Detected blocking call` en deprecations.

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
- `buffer_harvest` — Buffer-harvesting (`z1_temp == off`, EC-pomp + BG-klep
  aan).
- `ac_kantoor_heat` — Hybride zolderkantoor via split-airco (`480 W`, radar +
  groeilampen aan).
- `solar_day` — Zonnige dag (`3600 W` PV, P1-teruglevering in `kW`, wind in
  `km/h` voor eenhedenconversie).
- `summer_cooling` — Zomerstand + vloer-/aircokoeling + gesloten screens.
- `sensor_stale` — Woonkamer-thermometer, weer en EPEX worden `unavailable`.

______________________________________________________________________

## 5. Testen met Echte Productie-Historie (`import_prod_snapshot.py`)

Om `backfill.py`, de 14-daagse hindcast en MAP-kalibratie lokaal te testen op
een kopie van je productie `home-assistant_v2.db`:

```powershell
.\local_ha_test\run_test.ps1 stop
python local_ha_test\scripts\import_prod_snapshot.py C:\pad\naar\home-assistant_v2.db --fresh-backfill
.\local_ha_test\run_test.ps1 start
.\local_ha_test\run_test.ps1 logs -Follow
```

`import_prod_snapshot.py` kopieert automatisch ook een aanwezige
`betonbatterij_local.json` naar `local_ha_test/config/` zodat alle lokale
`entity_id`'s matchen.

## 6. Optionele Docker-Profielen (`lint` & `rpi4`)

- **HA- of Hassfest-versie pinnen:** Kopieer `local_ha_test/.env.example` naar
  `local_ha_test/.env` en zet bijv.
  `HA_IMAGE=ghcr.io/home-assistant/home-assistant:2026.11.0`.
- **Hassfest offline (`--profile lint`):**
  `docker compose -f local_ha_test/docker-compose.yml --profile lint run --rm -T hassfest`
  (of `python -m pytest tests/e2e -m hassfest -v`).
- **RPi 4-simulatie (`--profile rpi4`, 2 CPU / 2 GB RAM op poort `8124`):**
  `.\local_ha_test\run_test.ps1 start -Rpi4 -Url http://127.0.0.1:8124`.
