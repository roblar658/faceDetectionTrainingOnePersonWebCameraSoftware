# Ansikts- og Delsdetektor (1 Person -> Generalisering) – v8 (Menneskelig anatomigaranti 2 øyne / 1 nese / 2 ører + trent på dine egne opptak)

En ryddig og brukervennlig Python 3-applikasjon i Tkinter som bruker webkamera til å lære gjenkjenning av **fjes**, **øyne**, **nese** og **øre** fra **kun én person** – **helt uten manuell annotering**, med innebygd forhåndskunnskap om anatomiske egenskaper, sanntids hode-veiledning, kontrastoptimalisering og 4 medfølgende AI-genererte verifiseringsbilder fra Gemini (teknisk låst mot trening).

NB! litt ustabil.

---

## Bilder

<img width="892" height="552" alt="image" src="https://github.com/user-attachments/assets/b32b1e4d-fa59-4e4d-a022-0fa8dcc59c20" />

<img width="889" height="518" alt="image" src="https://github.com/user-attachments/assets/f9cd4531-c615-49a4-b3ae-34a2c049d78f" />
<img width="883" height="528" alt="image" src="https://github.com/user-attachments/assets/a71e484a-6641-47d6-97fa-49c1625db3b6" />
<img width="884" height="553" alt="image" src="https://github.com/user-attachments/assets/bf3d12b9-f8b7-468c-a34c-b7bb4602d0d2" />

<img width="893" height="551" alt="image" src="https://github.com/user-attachments/assets/10376f81-d012-4526-87e0-2fec828e842d" />

## Installasjon og oppstart

```bash
pip install -r requirements.txt
python main.py
```

På Windows kan du også dobbeltklikke på `run_windows.bat`.

---

## Nytt i v8: Hard menneskelig anatomigaranti (maks 2 øyne, 1 nese, 2 ører) & kalibrert på dine ekte opptak

- **Garanterte menneskelige antallsgrenser per ansikt (`enforce_human_anatomy_limits`)**: Auto-detektering og live-deteksjon filtrerer alltid fjes først (null del-lekkasje mellom overlappende fjes-bokser) og håndhever alltid **maks 2 øyne (1 venstre + 1 høyre)**, **maks 1 nese** (under øyelinjen) og **maks 2 ører (1 venstre + 1 høyre)** per fjes – selv når streng anatomisjekk er slått av.
- **Forbedret Auto-Anatomi på skrå vinkler & sidelys**: Kalibrert mot dine 62 ekte webkamerabilder (økt auto-oppdaging fra 66 % til ~94 % samtidig som hender fortsatt avvises hardt).
- **Optimalisert HOG-regularisering (`l2_reg = 0.008`) & ferdig trent modell inkludert**: `data/train_person/` inneholder dine 62 bilder ferdig auto-annotert og `models/enperson_hog_modell.npz` er ferdig trent (0 AI-bilder brukt i trening) – klar til bruk rett ut av boksen!

## Flytte og justere auto-annoteringer i etterkant

I **Fane 2 (Auto-Anatomi & Trening)** kan du nå finjustere alle auto-oppdagede firkanter direkte på bildet:
- **Flytt boks**: Klikk og dra direkte inni hvilken som helst boks (`Øye`, `Nese`, `Øre` prioriteres automatisk over den større `Fjes`-boksen). Endringer lagres umiddelbart.
- **Endre størrelse**: Dra i ett av de **8 håndtakene** (hjørner og kanter) på valgt boks.
- **Finjuster med tastaturet**: `Piltaster` flytter valgt boks `2 px` (`Shift + Piltast`: `10 px`), `Delete`/`Høyreklikk` sletter en boks, og `Ctrl+Z` angrer siste flytting/skalering/sletting.
- **Legg til manglende boks**: Bytt til `Tegn ny:` hvis du vil tegne f.eks. et manglende øre.
- **Bevares under trening**: Flyttede/justerte bokser merkes med `*` og overskrives aldri når du klikker **Start trening**.

## Full kontroll på sletting av annoteringer og bilder

I **Fane 2 (Auto-Anatomi & Trening)** under **Sletting & Nullstilling** kan du nå:
- **Slett annoteringer (valgt bilde)**: Fjerner alle lagrede bokser fra ett enkelt bilde (beholder bildet).
- **Slett ALLE annoteringer**: Nullstiller alle bokser fra alle treningsbildene på én gang (beholder bildene).
- **Slett bilde**: Sletter ett enkelt opptak.
- **Slett ALLE bilder**: Sletter alle treningsbilder og nullstiller opptaksguide og kalibrering til Pose 1 (uten å røre AI-verifiseringsbildene i Fane 4).
- I **Fane 4 (Verifisering)** kan du tilsvarende slette fasit fra valgt bilde, slette **all fasit**, slette valgt bilde eller slette alle verifiseringsbilder.

## Automatisk fjerning av gamle firkanter & korrigering (`src/box_cleaner.py`)

Hvis et bilde eller skjermbilde **allerede har annoteringsfirkanter og tekst-etiketter** (både brent inn i pikslene eller lagret som gamle bokser i `annotations.json`), vil appen:
1. **Detektere brente firkanter og etiketter per fargetone (`AnnotationBoxCleaner`)** – uten å røre rene foto (0 % endring på portretter med varme lamper/treverk).
2. **Fjerne firkantrammer, etikett-piller og svarte dobbeltkonturer** med OpenCV Telea-inpainting slik at hud, øyne, nese og ører under gjenoppbygges.
3. **Korrigere og re-detektere på nytt** med `AnatomicalPriorEngine` og din trente HOG-modell (avviser falske hånd-/bakgrunnsbokser).
- Tilgjengelig både automatisk ved import/trening, med knappen **«Fjern firkanter & korriger alle»** i Fane 2, og med **«Fjern firkanter & korriger (Auto-Anatomi)»** + **«Auto-fjern eksisterende firkanter før deteksjon»** i Fane 4.

## Null manuell annotering & Anti-kaos Anatomisjekk (`src/anatomy_priors.py`)

I stedet for å tegne bokser manuelt (og få kaotiske falske funn på hender eller bakgrunn), har appen nå eksplisitt forhåndskunnskap om de fysiske og fotometriske egenskapene til **Fjes**, **Øyne**, **Nese** og **Øre** (0 ferdigtrente modeller):

1. **Automatisk oppdaging på treningsbildene (`AnatomicalPriorEngine.discover_in_image`)**:
   - **Fjes**: Flernivå hudkrominans + LAB-forgrunn, belysningsinvariant bilateral kant-symmetri, parvis øyekontrast mot kinn-hud og T-sone-kadens.
   - **Øyne (parvis)**: Mørk iris/vippekjerne + horisontal kantenergi (`|gy| > |gx|`), jevn høyde, anatomisk øyeavstand og speilkorrelasjon mellom venstre og høyre øye.
   - **Nese**: Sentrert mellom øyeparet rett under øyelinjen med vertikal neserygg (`|gx|`) og mørkere nesebor-/tippskygge nederst.
   - **Ører**: Forankret langs hodets venstre/høyre ytterkant i øye-til-nese-høyde med hudtone-kontinuitet mot kinnet (avviser sofa/vegg) og C-formet indre øre-kontrast.
2. **Kryss-sjekk i Live Deteksjon & Verifisering (`verify_detections`)**:
   - Hver HOG-deteksjon kryss-sjekkes mot anatomikravene. Hender, armer og bakgrunnsflater som mangler ansiktets øyepar- og T-sone-egenskaper avvises før de kan skape kaotiske del-deteksjoner.
3. **Kollisjonsfri, ryddig visning (`src/ui/theme.py`)**:
   - Etiketter plasseres etter faste anatomiske ankerpunkter (`Fjes` over, `Øye` over øynene, `Nese` under nesen, `Øre V/H` til siden) med automatisk kollisjonsunngåelse så etiketter ikke overlapper hverandre.

---

## 4-faners arbeidsflyt (ingen manuell tegning)

1. **1. Kamera & Opptak**: Følg den visuelle ovalen og pilene for å ta 12–18 varierte bilder av deg selv (Auto-opptak tar bildet når posen er verifisert, og Auto-Anatomi finner delene umiddelbart).
2. **2. Auto-Anatomi & Trening**: Se over de automatisk oppdagede boksene (du kan hake bort eventuelle dårlige opptak med ett klikk) og trykk **Start trening (0 manuell merking!)**.
3. **3. Live Deteksjon**: Test modellen i sanntid med **Streng anatomisjekk** (avviser hender/bakgrunn), **Maks antall fjes** (`1` som standard) og kollisjonsfrie etiketter.
4. **4. Verifisering (AI-bilder)**: Test generaliseringen og kjør **Kontrast- og Lys-stresstest** på de 4 medfølgende Gemini-portrettene i `data/verification_ai/` (SHA-256-låst mot trening av `DatasetGuard`).

---

## Kjøre automatiske tester

```bash
python -m unittest discover -s tests -v
```
