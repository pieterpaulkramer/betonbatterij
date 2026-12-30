# Referentie-installatie (BetonBatterij)

BetonBatterij is ontwikkeld en live getest op één specifieke woninginstallatie.
[`README.md`](README.md) beschrijft het systeem op productniveau; dit bestand
legt de concrete hardware, hydrauliek en aannames vast waarop de huidige code
nog steunt.

Dit overzicht is bedoeld als context bij het lezen van de code en als startpunt
om de integratie later verder te generaliseren. De bijbehorende lokale
entity-mapping staat buiten versiebeheer in `/config/betonbatterij_local.json`
(sjabloon:
[`betonbatterij_local.example.json`](betonbatterij_local.example.json)).

## Hardware van de referentie-installatie

- **Warmtepomp (Direct-mode):** Panasonic Aquarea 9 kW T-CAP (`WH-SXC09H3E5` /
  `WH-UX09HE5`), aangestuurd via **HeishaMon** met directe 2-register sturing:
  - `heatpump_state` (`SetHeatpump`) schakelt soft-standby zonder de Bi-bloc
    vorstbeveiliging uit te zetten.
  - `operating_mode_state` schakelt strikt tussen `Heat only` en `DHW only`
    (nooit `Heat+DHW`).
  - De regelaar stuurt de aanvoertemperatuur direct binnen `[24, 34] °C`, met
    **Start-Kick** (`ceil(inlet + 3,5)`), **Safe Step-Down** (`1 °C / 5 min`) en
    een rollend 24-uurs EEPROM-schrijfbudget.
- **CV-buffervat:** 200 L parallel buffervat (`Tiki Buffer 200`) met
  drukgeregelde EC-huispomp en automatische **Buffer-Harvesting** die na CV- of
  SWW-bedrijf restwarmte uit het vat opneemt in veilige vloergroepen.
- **SWW-boiler & legionella:** 300 L SWW-boiler (`OSO Delta Geocoil 300`) met
  1-Wire temperatuursensoren (boven en onder) en een extern `2,8 kW` **Sonoff**
  legionella-element. Dat element deelt fase 2 met het interne `3 kW`
  warmtepomp-element en staat daarom onder een harde fase-2 zekering-mutex.
- **Vloerverwarming (9 zones, 10 hydraulische groepen):** Drie woonlagen met
  betonvloeren. Op de begane grond delen `wk` en `gang` één relais; de 1e en 2e
  verdieping draaien op ESPHome waskleppen met `228 s` aanloopoverlap.
- **Hybride zolderkantoor:** Betonvloer gecombineerd met een **MHI** (Mitsubishi
  Heavy Industries) split-airco via ESPHome, met `15 s` echo-grace, `3 uur`
  IR-override detectie en defrost-bescherming.
- **PV-installatie & energiedata:** 14 zuid-gerichte zonnepanelen (`5,74 kWp`,
  `30°` helling, `175°` azimut — overschrijfbaar via
  `betonbatterij_local.json`), een P1-meter, `weather`, `forecast_solar` en
  `energyzero` (optioneel aangevuld met `jeroen.nl`).

## Wat nu nog installatie-specifiek is

Wie BetonBatterij wil inzetten op een andere woning of met andere hardware, moet
rekening houden met deze vaste aannames in de code:

- **Warmtepomp-protocol:** De directe 2-register sturing, de `[24, 34] °C`
  aanvoergrenzen, de **Start-Kick** en de minimale T-CAP afgifte-curve zijn
  afgestemd op een Panasonic Aquarea T-CAP via HeishaMon.
- **Hydraulische topologie:** Het model en de **Sink-Gate** gaan uit van één
  parallel CV-buffervat met losse secundaire EC-pomp en drie verdelers met
  bekende kleptopologie (incl. gedeeld `wk` + `gang`-relais).
- **SWW & legionella-hardware:** De `Room XOR Tank` 3-wegklep, de twee 1-Wire
  vatsensoren en de fase-2 mutex met een extern **Sonoff**-element zijn vast
  gemodelleerd.
- **Hybride kantoor & vaste defaults:** Alleen het zolderkantoor combineert
  vloerverwarming met een split-airco. Geometrie-defaults (zoals PV-oriëntatie
  en raamoriëntatie) staan als fallback in `domain/physics/`.
- **Nederlandse energiebronnen:** De prijsintegratie is gericht op Nederlandse
  kale EPEX-prijzen (`energyzero`, optioneel `jeroen.nl`).
