# Kleurenjacht: MechDog zoekt het blauwe blokje

Opdracht 2 van de projectweek robothonden. De hond zoekt in een arena van 2 × 2 m een blauw
blokje dat achter een obstakel kan liggen, en brengt verslag uit. OpenCV en een kaart doen het
snelle werk, een VLM denkt mee als er een tijd niets blauws te zien is.

## Hoe het werkt

```text
camera ──wifi──► hunt.py ──► OpenCV: blauw? dozen?  ──┐
                    │        kaart: waar al gekeken?  ├─► make_safe() ─► LavinMQ ─► bridge ─UDP─► hond
                    └──────► VLM: welke kant op?  ────┘                     ▲                      │
                                                                            └── status + sensoren ─┘
stop.py ─────────────────────────────► aparte stop-queue ─► eigen thread in de bridge ──────► hond
```

De lus is **stop, kijk, (denk), stap**:

1. **Kijken.** De hond staat stil. We lezen de sensoren en nemen een beeld van ná het stoppen.
2. **Blauw in beeld?** Erheen, rond de obstakels op de kaart. Geen VLM nodig.
3. **Geen blauw?** Naar het grootste ongeziene gebied. Na elke 3 lege beelden kiest het VLM 1 tot 5 stappen.
4. **Veiligheid.** Elke stap, ook die van het VLM, gaat door `make_safe()`.
5. **Gevonden.** Het blokje staat recht vooruit en onderaan in beeld: groen licht, drie pieptonen, verslag.

| Bestand | Taak |
|---|---|
| `hunt.py` | Startpunt: pogingen, bevestiging, verslag |
| `hunter.py` | De beslissingslus |
| `vision.py` | Camerastream, blauw blokje, gekleurde dozen |
| `search_map.py` | Kaart van wat gezien is, en de route eromheen |
| `vlm.py` | VLM-aanroep, prompt en schema |
| `report.py` | Log, beelden en verslag per poging |
| `robot_bridge.py` / `mock_robot.py` | Echte hond **of** simulatie, nooit samen |
| `robot_consumer.py`, `messaging.py`, `models.py` | Queues, stop-thread, datacontracten |
| `stop.py` | Noodstop |
| `calibration.py` | Kleur en gang kalibreren |
| `esp32/main.py` | Programma op de hond |

## Installeren (eenmalig)

Nodig: Python 3.12 of nieuwer, Docker Desktop en Ollama.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull gemma4:e2b
docker compose up -d
```

## Testen zonder hond

Terminal 1:

```powershell
.\.venv\Scripts\python.exe mock_robot.py
```

Terminal 2:

```powershell
.\.venv\Scripts\python.exe hunt.py --mock
```

De MockRobot simuleert de arena, de ultrasone sensor en de camerastream. Opties:
`--scenario open|obstacle|multi`, `--runs 5`, `--seed 10` (andere arena's) en `--mode hybrid|vlm|cv`.

Automatische tests (zonder broker of model). Ze draaien ook de echte `esp32/main.py`, met nephardware:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Met de echte hond

### 1. Netwerk

Maak een gsm-hotspot op **2,4 GHz** met naam `HiwonderESP` en wachtwoord `hiwonder`. Volgens de
documentatie van Hiwonder verbindt de cameramodule in STA-modus alleen met precies die naam. Zo
hoeft de camera niet geflasht te worden. Verbind ook de laptop met die hotspot.

Het IP-adres van de camera staat in de lijst met verbonden toestellen op je gsm. Open ter controle
`http://<camera-ip>` in de browser.

### 2. Programma op de hond

Gebruik de [Hiwonder Python Editor](https://wiki.hiwonder.com/projects/MechDog/en/latest/docs/resources_download.html).
**Nooit flashen via Arduino**: dat wist de firmware en de servokalibratie.

1. Verbind de hond met USB en klik op *Connect*.
2. **Maak eerst een back-up**: kopieer de bestaande `main.py` van *Devices* naar *Local Projects*.
3. Kopieer `esp32/wifi_config.example.py` naar `esp32/wifi_config.py`.
4. Download `wifi_config.py` en daarna `main.py` naar de hond.
5. Herstart de hond. De terminal toont `Robot IP: ...`.

### 3. Instellen

Zet in `.env` het `ROBOT_IP`, en `CAMERA_URL=http://<camera-ip>/capture`. Meet ook
`CAMERA_HEIGHT_CM` (lens boven de vloer). Start de bridge en laat ze open:

```powershell
.\.venv\Scripts\python.exe robot_bridge.py
```

### 4. Kalibreren, telkens in het lokaal zelf

```powershell
.\.venv\Scripts\python.exe calibration.py hsv
```

Rechts mag alleen het blokje wit zijn. Schuif `dozen S` tot de groene streepjes bovenaan alleen
boven dozen staan. Leg het blokje recht voor de hond op 30 cm en druk `f`. Bewaar met `s`.

```powershell
.\.venv\Scripts\python.exe calibration.py gait
```

De hond stapt en draait drie keer. Jij meet de centimeters, de hond meet zelf de graden.

### 5. Jagen

Open in een aparte terminal de noodstop. **Enter** stopt de hond:

```powershell
.\.venv\Scripts\python.exe stop.py
```

Zet de hond in het midden van één zijde, 25 cm van de rand, met de neus naar binnen. De kaart
rekent op die startplaats.

```powershell
.\.venv\Scripts\python.exe hunt.py --runs 5
```

Na elke poging bevestig je zelf of de hond echt bij het blokje staat. Alleen dat telt mee voor het
slaagpercentage. Beelden, log, kaart en `verslag.md` komen in `runs/`.

## Veiligheid

| Laag | Wat |
|---|---|
| Hond (`esp32/main.py`) | Breekt elke voorwaartse beweging af onder 15 cm, **ook bochten vooruit**. Geen geldige meting telt als obstakel. Eén uitzondering (`APPROACH`): ziet de camera het blokje recht vooruit op de vloer zonder iets ertussen, dan mag de sonar stil blijven. Een echte echo onder 15 cm stopt de hond ook dan. Een beweging duurt hooguit 2 s. |
| Noodstop | Eigen queue en eigen thread. Breekt de beweging af, zet de hond in standaardhouding en blijft gelden tot een nieuwe `hunt.py`. Zonder werkende stop-thread weigert de bridge elke beweging. |
| Laptop (`make_safe`) | Onder 22 cm gaat de hond nooit vooruit, wat het VLM ook zegt: hij draait weg en begint die draai achteruit. |
| VLM | Strikt schema (`VlmDecision`): alleen bestaande stappen, nooit een afstand of duur. Bij een ongeldig antwoord: één herkansing, daarna beslist de kaart. |
| Slechte wifi | De bridge herhaalt een bericht elke 0,1 s tot het antwoord er is. De hond herkent het nummer en voert elke beweging hooguit één keer uit. Komt er na 5 s nog geen antwoord, dan geeft `hunt.py` geen nieuwe opdracht voor die stap, maar kijkt het opnieuw. |

**Draaien.** Deze hond kan alleen draaien terwijl hij stapt, en haalt hooguit 10 tot 13° per seconde.
Daarom wisselt hij bochten vooruit en achteruit af. De gyro meet de hoek en beëindigt de bocht.

**Beperkingen.** Achteraan zit geen sensor: houd 20 cm vrij achter de hond. De ultrasone bundel is
smal, dus een flank kan een doos raken. De hond merkt dan dat hij niet vooruitkomt en maakt zich los.

## Model en prompt

Standaard `gemma4:e2b` via Ollama. Elke OpenAI-compatibele server met beeldinvoer en JSON-schema
werkt: pas `VLM_BASE_URL`, `VLM_MODEL` en `VLM_API_KEY` aan in `.env`. Vul ook `VLM_PRICE_INPUT`
en `VLM_PRICE_OUTPUT` in voor de kostenschatting. Maak `VLM_REASONING_EFFORT` leeg als de server
dat veld niet kent.

De systeemprompt staat in `vlm.py` (`SYSTEM_PROMPT`). Bij elk beeld krijgt het model ook de
gemeten afstand, of de weg vrij is, hoeveel er per richting nog ongezien is, en de vorige stap.

## Meten en vergelijken

```powershell
.\.venv\Scripts\python.exe hunt.py --runs 5 --mode vlm
```

| Modus | Wie beslist |
|---|---|
| `hybrid` | OpenCV en kaart, het VLM als er niets blauws te zien is |
| `vlm` | Het VLM bij elke stap (de veiligheid blijft) |
| `cv` | OpenCV en kaart, zonder VLM |

### Resultaten in de simulatie

Scenario `obstacle`, 5 pogingen per modus op dezelfde arena's, 17-12-2026. **Nog niet gemeten met
de echte hond.** Snelheden en ruis in de simulatie waren toen nog
schattingen: de echte hond draait bijna drie keer trager. Deze tabel moet dus opnieuw gemeten worden.

| Modus | Gevonden | Gemiddelde duur | VLM-calls | Latentie (mediaan / max) | Kost |
|---|---|---|---|---|---|
| `hybrid` (gemma4:e2b, lokaal) | 5/5 | 21 s | 18, alle geldig | 1,0 s / 2,0 s | $0 |
| `cv` | 5/5 | 22 s | geen | geen | $0 |
| `vlm` (gemma4:e2b, lokaal) | 1/5 | 80 s | 208, alle geldig | 0,7 s / 1,1 s | $0 |

- In deze simulatie maakt het VLM in de hybride modus geen meetbaar verschil met `cv`.
- Alleen het VLM werkt slecht. Het antwoord is altijd geldig, maar het model onthoudt niet waar het
  al keek en loopt vaak heen en weer. Dit is een klein lokaal model: een groter model kan beter zijn.
- In arena 4 raakte een flank een doos, in alle drie de modi.
- Vijf pogingen per modus is weinig: kleine verschillen zeggen niets.

## Problemen

| Probleem | Oplossing |
|---|---|
| `Hond niet bereikbaar` | Draait precies één van `robot_bridge.py` of `mock_robot.py`? Klopt `ROBOT_IP`? |
| `No camera image` | Open `CAMERA_URL` in de browser. Sluit andere kijkers: de camera kan er vaak maar één aan. |
| Hond weigert vooruit te gaan in een lege ruimte | De sonar geeft geen echo. Kijk naar de afstand in de bridge: `None` betekent geen geldige meting. Zet een wand rond de arena. |
| Blokje wordt niet gezien | `calibration.py hsv` opnieuw, in het licht van het moment. |
| Hond stopt te vroeg of te laat bij het blokje | Toets `f` opnieuw, met het blokje op 30 cm. |
| VLM werkt niet | Draait Ollama? Een jacht zonder VLM kan met `--mode cv`. |
