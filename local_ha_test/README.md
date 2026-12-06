# Docker Home Assistant E2E Testomgeving (BetonBatterij)

Deze map bevat een volledig geïsoleerde Home Assistant Core testopstelling in
Docker die in **twee omgevingen** draait: **lokaal op Docker Desktop** (Windows
/ macOS / Linux) en geautomatiseerd op **GitHub Actions CI** (`ubuntu-latest`).
De generieke configuratie en scripts staan in versiecontrole, terwijl alle
gegenereerde runtime-bestanden (`.storage/`, SQLite-databases, tokens, logs,
exports en `betonbatterij_local.json`) via `.gitignore` buiten Git blijven.

> **Pytest & CI-integratie:** De E2E- en Hassfest-tests staan als
> `@pytest.mark.e2e`, `@pytest.mark.e2e_full` en `@pytest.mark.hassfest` in
> [`tests/e2e/test_ha_docker.py`](../tests/e2e/test_ha_docker.py).
> `python -m pytest` draait standaard alleen de snelle offline unit tests
> (zonder Docker); gebruik `python -m pytest -m hassfest -v` voor alleen
> Hassfest (~10–15 s, geen draaiende HA-container nodig),
> `python -m pytest -m e2e -v` voor de Docker smoke-suite (incl. Hassfest) of
> `python -m pytest -m "e2e or e2e_full" -v` voor de volledige suite incl. echte
> 5-minuten UTC-tick.

______________________________________________________________________

## 1. Architectuur & Bestanden

```text
local_ha_test/
├── docker-compose.yml              # HA Core container + optionele rpi4-, laag2- en lint-profielen (Hassfest)
├── .env.example                    # Optioneel kopiëren naar .env om HA-/Hassfest-versie of poort te pinnen
├── run_test.ps1                    # 1-commando PowerShell wrapper (start/test/hassfest/seed/logs/reset)
├── config/
│   ├── configuration.yaml          # Minimale HA-config met debug-logging op betonbatterij
│   └── packages/
│       └── kantoor_schedule.yaml   # Voorbeeld-helper (`schedule.kantoor_werktijden`)
├── share/                          # Gemount als `/share` (CSV/JSON-export doelmap)
├── mosquitto/
│   └── mosquitto.conf              # Lokale MQTT-broker voor Laag 2 actuator-tests
└── scripts/
    ├── ha_client.py                # Zero-dependency HA REST client + automatische onboarding
    ├── mock_house.py               # Virtueel huis (62+ entiteiten & 9 fysieke scenario's)
    ├── e2e_smoke_test.py           # Volledige E2E smoke- & integratietest tegen echte HA Core
    └── import_prod_snapshot.py     # Veilige import van een gekopieerde productie Recorder-DB
```

Belangrijke ontwerpkeuzes:

- **Directe live-mount (read-only):** `../custom_components/betonbatterij` wordt
  als `/config/custom_components/betonbatterij:ro` gemount met
  `PYTHONDONTWRITEBYTECODE=1`. Codewijzigingen in de workspace zijn direct
  beschikbaar na een integratie-reload of container-restart, zonder dat de
  Linux-container `.pyc`-bestanden in de werkmap achterlaat.
- **Geen tweede MCP-server nodig:** Alle geautomatiseerde tests praten lokaal
  tegen `http://127.0.0.1:8123` via de HA REST API en lezen direct de gemounte
  `/config` en `/share` mappen uit. Daardoor is er nul risico op verwarring met
  de productie-HA MCP-server.
- **Automatische eerste onboarding:** Op een verse container maakt
  `ha_client.py` automatisch een lokaal dev-account aan (`dev` /
  `betonbatterij-dev-123`) via `/api/onboarding/*` en slaat het OAuth
  refresh-token op in `.ha_auth.json`. Je hoeft dus niet handmatig door de
  HA-wizard te klikken (al mag dat wel: zet in dat geval een Long-Lived Access
  Token in `local_ha_test/.ha_token`).

______________________________________________________________________

## 2. De Twee Testomgevingen: Lokaal Docker vs. GitHub Actions CI

Dezelfde `docker-compose.yml` en `tests/e2e/test_ha_docker.py` draaien in twee
omgevingen met een paar belangrijke operationele verschillen:

| Aspect                    | Lokaal op Docker Desktop                                                                                                                                                                                                                            | GitHub Actions CI (`e2e-docker-ha`)                                                                                                                                                                                                                                       |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Runner / OS**           | Windows (PowerShell `run_test.ps1`), macOS of Linux                                                                                                                                                                                                 | `ubuntu-latest` ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))                                                                                                                                                                                               |
| **Container-levensduur**  | **Persistent** — `.storage/`, SQLite-DB en `.ha_auth.json` blijven bewaard tussen runs (gebruik `run_test.ps1 reset` voor een schone start)                                                                                                         | **Ephemeral** — elke push, PR en wekelijkse maandag-cron (`04:00 UTC`) start een volledig schone container en ruimt die na afloop op (`docker compose down`)                                                                                                              |
| **Bind-mount permissies** | Docker Desktop regelt Windows/macOS bestandstoegang automatisch                                                                                                                                                                                     | Linux-runner voert vooraf `mkdir -p local_ha_test/share/betonbatterij_export && chmod -R 0777 local_ha_test/share` uit zodat zowel de container als pytest `/share` kunnen schrijven/lezen                                                                                |
| **Welke tests draaien**   | Alleen Hassfest (`-m hassfest`, ~10–15 s), smoke (`-m e2e`, ~45–90 s, incl. Hassfest) óf volledig (`-m "e2e or e2e_full"`, ~5 min incl. echte 5m UTC-tick + `betonbatterij_local.json` + ringbuffer-herstart)                                       | Alleen HA-runtime smoke (`python -m pytest -m e2e -v` met `HA_SKIP_HASSFEST=1`, incl. `get_telemetry_snapshot`, live EnergyZero-check en koude boot-race herstart); `e2e_full` draait bewust niet in CI wegens de 5m klokwachttijd                                        |
| **Hassfest-validatie**    | Draait standaard mee in `-m e2e` en los via `-m hassfest` / `run_test.ps1 hassfest` (`ghcr.io/home-assistant/hassfest:latest`, `network_mode: none`). Faalt hard op zowel `[ERROR]` als `[WARNING]` zodat problemen vóór het pushen worden gevangen | Draait in de eigen parallelle CI-job `hassfest` (`home-assistant/actions/hassfest@master`). In `e2e-docker-ha` staat `HA_SKIP_HASSFEST=1` zodat Hassfest in CI niet dubbel draait                                                                                         |
| **HA Core image**         | Standaard `stable`, optioneel vast te pinnen via `local_ha_test/.env` (`HA_IMAGE=...`)                                                                                                                                                              | Altijd `ghcr.io/home-assistant/home-assistant:stable` (vangt HA-deprecations direct op via de wekelijkse cron)                                                                                                                                                            |
| **EnergyZero live test**  | Draait standaard mee tegen de ingebouwde HA Core `energyzero`-integratie (geen API-key nodig). Skipt netjes als de host offline is; zet `HA_REQUIRE_ENERGYZERO_E2E=1` voor hard falen of `HA_SKIP_ENERGYZERO_E2E=1` om over te slaan                | Draait standaard mee; faalt hard als `energyzero` geladen is maar BetonBatterij geen geldige EPEX-prijzen ophaalt of `No price data available`-warnings logt. Skipt netjes als upstream `api.energyzero.nl` tijdelijk onbereikbaar is zodat releases niet flaky blokkeren |
| **Cold-boot race test**   | Herstart de container via `docker compose restart` met zowel `betonbatterij` als `energyzero` in `.storage`, en verifieert dat initiële planning wacht op `EVENT_HOMEASSISTANT_STARTED` zonder `"is not loaded"`-warnings                           | Identiek (`docker compose -f local_ha_test/docker-compose.yml restart homeassistant` binnen de CI-job)                                                                                                                                                                    |
| **Release-impact**        | Alleen lokale verificatie                                                                                                                                                                                                                           | **Release-gate:** `.github/workflows/release.yml` publiceert pas een GitHub Release als alle CI-jobs (incl. `e2e-docker-ha`) op `main` slagen                                                                                                                             |

### Omgevingsvariabelen voor `pytest -m e2e`

| Variabele                   | Standaard               | Doel                                                                                                                                |
| --------------------------- | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `HA_BASE_URL`               | `http://127.0.0.1:8123` | URL van de doel-HA container (bijv. `:8124` bij `-Rpi4`)                                                                            |
| `HA_CONFIG_DIR`             | `local_ha_test/config`  | Pad naar de gemounte HA `/config`-map                                                                                               |
| `HA_SHARE_DIR`              | `local_ha_test/share`   | Pad naar de gemounte HA `/share`-map                                                                                                |
| `HA_COMPOSE_SERVICE`        | `homeassistant`         | Docker Compose servicenaam voor restart-tests (`homeassistant` of `homeassistant-rpi4`)                                             |
| `HA_SKIP_RESTART`           | `0`                     | Zet op `1` om Docker container-herstarts over te slaan (zowel cold-boot als `e2e_full`)                                             |
| `HA_SKIP_ENERGYZERO_E2E`    | `0`                     | Zet op `1` om de live EnergyZero-test over te slaan (bijv. volledig offline ontwikkelen)                                            |
| `HA_REQUIRE_ENERGYZERO_E2E` | `0`                     | Zet op `1` om de EnergyZero-test hard te laten falen i.p.v. skippen bij onbereikbare upstream API                                   |
| `HA_SKIP_HASSFEST`          | `0`                     | Zet op `1` om de Docker Hassfest-validatie over te slaan (staat in CI `e2e-docker-ha` aan omdat de aparte `hassfest`-job al draait) |
| `HA_TOKEN`                  | *(leeg)*                | Optioneel Long-Lived Access Token (overschrijft `.ha_token` en `.ha_auth.json`)                                                     |

______________________________________________________________________

## 3. Quickstart (Lokaal op Docker)

Zorg dat **Docker Desktop** draait en voer vanuit de projectroot één commando
uit:

```powershell
.\local_ha_test\run_test.ps1 test
```

Dit doet volledig automatisch:

1. Start de container `betonbatterij-ha-test` op `http://127.0.0.1:8123` (eerste
   keer wordt de HA Core image gedownload).
1. Draait de officiële **Home Assistant Hassfest**-validator
   (`ghcr.io/home-assistant/hassfest`, `--profile lint`) op de gemounte
   workspace en faalt bij elke `[ERROR]` én `[WARNING]` (tenzij
   `HA_SKIP_HASSFEST=1`).
1. Wacht tot Home Assistant reageert en voert automatische onboarding uit.
1. Injecteert alle virtuele huis-entiteiten (`cv_heating`-scenario).
1. Doorloopt de 1-click **ConfigFlow** voor `betonbatterij` en controleert dat
   een tweede ConfigFlow netjes afbreekt (`single_config_entry`).
1. Controleert dat alle **49 entiteiten over 8 platforms en 11 devices** (18
   Laag 1 + 31 Laag 2a) geregistreerd zijn met kloppende defaults, eenheden en
   attributen.
1. Test het **4-menu OptionsFlow** (inclusief validatie op out-of-range waarden
   en niet-destructieve merge tussen submenu's).
1. Schakelt `switch.betonbatterij_auto_kalibratie` (`off -> on`), drukt op
   `exporteer_csv`, `rollback_parameters` en `reset_parameters`, en controleert
   `telemetry_5m.csv` + `fit_report.json` in `local_ha_test/share/`.
1. Test Laag 2a bediening: `actieve_sturing` (fail-safe `off -> on -> off`),
   kamer-override + `terug_op_slim`, `systeem_modus` en `comfort_waarde`.
1. Haalt de geredacteerde **Diagnostics** JSON op, roept de read-only actie
   **`betonbatterij.get_telemetry_snapshot`** (`SupportsResponse.ONLY`) live aan
   (incl. validatie op ontbrekende `return_response`, ongeldige `days` en
   volledige 60-koloms/gefilterde round-trip decode), en draait alle 9
   scenario's door de echte HA event-bus.
1. Herlaadt de integratie en verifieert dat `.storage/betonbatterij.state` en
   `.storage/betonbatterij.runtime_state` atomaire persistentie schrijven.
1. Configureert de ingebouwde HA Core **`energyzero`**-integratie (zonder
   API-key) en verifieert dat BetonBatterij geldige toekomstige EPEX-prijzen
   ophaalt en opslaat in `forecast_cache` zonder `No price data available`-
   waarschuwingen.
1. Herstart de Docker-container koud (`docker compose restart`) en verifieert
   dat initiële planning netjes wacht op `EVENT_HOMEASSISTANT_STARTED` zonder
   `"is not loaded"`-warnings.
1. Scant de Home Assistant logs en faalt bij elke `ERROR`, `Traceback`,
   `Detected blocking call`, deprecation of regressie-`WARNING`
   (`is not loaded`, `no price data available`) rond `betonbatterij`.

### UI in je browser openen

Ga naar `http://127.0.0.1:8123` en log in met:

- **Gebruikersnaam:** `dev`
- **Wachtwoord:** `betonbatterij-dev-123`

______________________________________________________________________

## 4. Handige Dagelijkse Commando's

| Commando                                               | Doel                                                                                                                                            |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `.\local_ha_test\run_test.ps1 start`                   | Start de Docker HA container                                                                                                                    |
| `.\local_ha_test\run_test.ps1 test`                    | Start HA (indien nodig) en draai de E2E smoke-suite (`-m e2e`, incl. Hassfest)                                                                  |
| `.\local_ha_test\run_test.ps1 test -Full`              | Uitgebreide E2E (`e2e or e2e_full`): ook `betonbatterij_local.json`, 1 echte 5m-tick + gevulde CSV-check & ringbuffer-herstart (~5 min)         |
| `.\local_ha_test\run_test.ps1 hassfest`                | Draai alleen officiële Home Assistant Hassfest (`python -m pytest -m hassfest -v`, ~10–15 s, geen HA-container nodig; faalt ook op `[WARNING]`) |
| `.\local_ha_test\run_test.ps1 seed -Scenario dhw_tank` | Zet het virtuele huis in een specifiek scenario                                                                                                 |
| `.\local_ha_test\run_test.ps1 simulate -Seconds 600`   | Laat kamers en buffer live fluctueren (mooi in de UI)                                                                                           |
| `.\local_ha_test\run_test.ps1 logs -Follow`            | Volg `docker logs` live (incl. debug-logging)                                                                                                   |
| `.\local_ha_test\run_test.ps1 restart`                 | Herstart HA na Python-wijzigingen                                                                                                               |
| `.\local_ha_test\run_test.ps1 stop`                    | Stop en verwijder de container (state blijft bewaard)                                                                                           |
| `.\local_ha_test\run_test.ps1 reset`                   | Schoon `.storage/`, DB, exports en auth-cache op voor een schone start                                                                          |

### Beschikbare virtuele huis-scenario's (`mock_house.py`)

- `idle` — Winter ruststand (WP uit, kleppen dicht, `threeway_valve == Room`).
- `cv_heating` — Stabiele CV-run (`24 Hz`, `15 L/min`, `28.5 / 24.5 °C`,
  `800 W`, BG-klep + secundaire pomp aan).
- `dhw_tank` — SWW-boilerlading (`threeway_valve == Tank`, `58 °C` aanvoer,
  `z1_temp` blijft expres `heat` om de Panasonic-quirk na te bootsen).
- `defrost` — Ontdooicyclus (`wp_defrosting == on`, `1.0 °C` buiten).
- `buffer_harvest` — Laag 2 buffer-harvesting (`z1_temp == off`, secundaire pomp
  - BG-klep aan).
- `ac_kantoor_heat` — Hybride zolderkantoor verwarming via airco (`480 W`,
  occupancy aan, groeilampen aan).
- `solar_day` — Zonnige dag (`3600 W` PV, P1 teruglevering in `kW`, windsnelheid
  in `km/h` voor eenhedenconversie).
- `summer_cooling` — Zomerstand + vloer- en aircokoeling + dichte screens.
- `sensor_stale` — Woonkamer-thermometer, weer en EPEX gaan `unavailable`.

______________________________________________________________________

## 5. Testen met Echte Productie-Historie (Cold-Start Backfill & Kalibratie)

Wil je `backfill.py`, 14-daagse hindcast en MAP-kalibratie lokaal testen op je
echte huisdata?

1. Stop eerst de testcontainer:

   ```powershell
   .\local_ha_test\run_test.ps1 stop
   ```

1. Kopieer een backup van `home-assistant_v2.db` van je RPi 4 naar een
   tijdelijke plek op je PC en importeer hem (met `--fresh-backfill` zodat
   BetonBatterij opnieuw vanaf 0 de 90d LTS + 10d raw historie inleest):

   ```powershell
   python local_ha_test\scripts\import_prod_snapshot.py C:\pad\naar\home-assistant_v2.db --fresh-backfill
   ```

   *(Dit kopieert automatisch ook `betonbatterij_local.json` naar
   `local_ha_test/config/` zodat alle echte `entity_id`s matchen.)*

1. Start de container weer en volg de backfill in de logs:

   ```powershell
   .\local_ha_test\run_test.ps1 start
   .\local_ha_test\run_test.ps1 logs -Follow
   ```

______________________________________________________________________

## 6. Optionele Profielen: Hassfest, RPi 4-Begrenzing & Laag 2 MQTT

- **HA- of Hassfest-versie pinnen:** Kopieer `local_ha_test/.env.example` naar
  `local_ha_test/.env` en zet bijv.
  `HA_IMAGE=ghcr.io/home-assistant/home-assistant:2026.11.0` of
  `HASSFEST_IMAGE=ghcr.io/home-assistant/hassfest:latest`.

- **Losse Hassfest-validatie (`--profile lint`, zonder HA-container):** Draait
  volledig offline (`network_mode: none`) op de gemounte workspace en faalt bij
  elke `[ERROR]` én `[WARNING]`:

  ```powershell
  .\local_ha_test\run_test.ps1 hassfest
  # of rechtstreeks via pytest:
  python -m pytest -m hassfest -v
  ```

- **RPi 4 CPU/RAM-simulatie (2 CPU, 2 GB RAM op poort 8124):**

  ```powershell
  .\local_ha_test\run_test.ps1 start -Rpi4 -Url http://127.0.0.1:8124
  ```

- **Laag 2 virtuele actuatoren (Mosquitto MQTT):** Zodra Laag 2 echt kleppen,
  pomp, warmtepomp en airco gaat schakelen, kun je de lokale MQTT-broker
  meestarten
  (`docker compose -f local_ha_test/docker-compose.yml --profile laag2 up -d`)
  of een extra YAML-package in `local_ha_test/config/packages/` plaatsen met
  bestuurbare `template` switches en virtuele `climate`-entiteiten.
