# Ansikts- og Delsdetektor (1 Person -> Generalisering) – v12 (Rotasjons-stratifisert trening 0°/20°/45°/75°/opp/ned, nærmeste-fallback & 95,5 % generaliserings-F1)

En ryddig og brukervennlig Python 3-applikasjon i Tkinter som bruker webkamera til å lære gjenkjenning av **fjes**, **øyne**, **nese** og **øre** fra **kun én person** – **helt uten manuell annotering**, med innebygd forhåndskunnskap om anatomiske egenskaper, sanntids hode-veiledning, rotasjons-stratifisert flervinkel-trening med automatisk nærmeste-stratum fallback, kontrastoptimalisering og 4 medfølgende AI-genererte verifiseringsbilder fra Gemini (teknisk låst mot trening).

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

## Nytt i v12: Rotasjons-stratifisert trening (0° / ±20° / ±45° / ±75° / opp / ned), nærmeste-fallback & profilsikker Auto-Anatomi

- **Rotasjons-stratifisering i 9 nivåer med nærmeste-fallback (`src/pose_strata.py`, `src/detector.py`)**:
  - Deler treningsbilder og sanntidsprediksjoner inn etter faktisk rotasjonsgrad: **Rett frem (`0–15°`)**, **Venstre/Høyre lett (`15–35°`)**, **Venstre/Høyre halvprofil (`35–60°`)**, **Venstre/Høyre full profil (`60–90°`)**, samt **Ser opp (`+pitch`)** og **Ser ned (`−pitch`)**.
  - **Eksakt horisontal speil-utveksling per rotasjonsgrad**: `V20° <-> H20°`, `V45° <-> H45°` og `V75° <-> H75°` dobler treningsgrunnlaget uten å blande ulike vinkelgrader.
  - **Automatisk nærmeste-stratum fallback (`find_nearest_stratum`)**: Hvis et rotasjonsstratum har **0 treningsbilder** (f.eks. mangler 75°-profil eller opp/ned), arver modellen automatisk vektene og de romlige priorene fra det **nærmeste trente rotasjonsnivået** målt i grader (f.eks. `V75° -> V45° -> V20° -> 0°`, eller eksakt speilet partner).
  - Stratifisert bilde-gruppert kryssvalidering (0 datalekkasje), balansert vekting for sjeldne vinkler, hierarkiske pose-eksperter regularisert mot global basismodell (`||w_s - w_base||²`), og live visning av rotasjonsgrad + estimert `yaw`-vinkel i grader.
- **Profilsikker Auto-Anatomi & 1-øyes Pictorial Structure (`src/anatomy_priors.py`, `src/detector.py`)**:
  - Krominansbasert profilretning (skiller mørkt akromatisk bakhodehår fra varm skyggelagt hud i sidelys) forhindrer at øre/bakhode merkes som øye, at glatt kinn merkes som nese, eller at utstikkende profilnese merkes som øre.
  - På sterke 60–90° sideprofiler ankrer det synlige øyet både profilnesen (strengt foran øyet) og det eksponerte øret (bak i hodeboksen) – **16/16** testede sideprofiler treffer rent på alle synlige deler.
- **62-kanals Dual Scharr-FHOG + naturlige proporsjoner (`src/features.py`, `src/config.py`)**: Utvider signert 12-bins Scharr-HOG med 6 usignerte orienteringskanaler (0–180°), 4 celle-energikanaler og 4 lokale luminanskanaler – med naturlig `64×80` Fjes-ratio og `30×48` Øre-ratio.
- **Vektet boks-fusjon (WBF-NMS) & felles 6×6-pyramide (`src/detector.py`)**: Sub-celle boks-fusjon, lokal multi-aspekt ansiktsraffinering, Platt-kalibrering i ren `float32`-BLAS og felles 6×6 FHOG-pyramide på tvers av alle ansiktsdeler.
- **Verifisert generalisering (0 AI-bilder i trening, 13/13 enhetstester OK)**: Løfter prediksjons-F1 på de 4 usette Gemini-portrettene fra **30,4 % til 95,5 %** (`Fjes` 100 %, `Øye` 100 %, `Nese` 100 %, `Øre` 83,3 %) og fra **30,4 % til 90,3 % F1** på tvers av 20 lys-/kontrast-stresstester (`Fjes` 100 %, `Øye` 96,2 %, `Nese` 95,0 %, `Øre` 72,4 %).

## Tidligere i v10: Auto-Anatomi og Gemini-verifisering

- **Signert Scharr-HOG (12 bins, 0–360°) + 4 lokale luminans-kontrastkanaler (`src/features.py`)**: Erstatter grov usignert 9-bins HOG (36 dim/blokk) med polaritetsbevarende 52-kanals blokker som skiller øvre vs. nedre øyelokk, venstre vs. høyre neserygg og C-formen på ører.
- **Finere 6×6-celler for ansiktsdeler (`src/config.py`)**: Øker detaljoppløsningen for `Øye` (48×30), `Nese` (36×42) og `Øre` (36×48) fra ~432–540 til ~1 456–1 820 trekk per del med eksakt horisontal vektspeiling for venstre/høyre øre.
- **Adaptivt øyebånd i Auto-Anatomi (`src/anatomy_priors.py`)**: Skanner tre vertikale øyebånd (`18–43 %`, `25–50 %`, `33–58 %`) med CLAHE-støtte i dempet lys – løfter automatisk oppdaging til **95,2 % (59/62 bilder)** samtidig som hender fortsatt avvises hardt.
- **Renere Hard Negative Mining (`IoU < 0.10`) + kosinus-LR-avtrapping (`src/detector.py`)**: Hindrer at halve øyne/neser feilmerkes som negative og løfter balansert nøyaktighet over **90 % på samtlige 4 klasser** (`Fjes`, `Øye`, `Nese`, `Øre`) – fremdeles med **0 AI-bilder i trening**.

## Støyfjerning (NLM/EPF), Scharr + Otsu-Canny & Eksplisitt Form-matching (`src/shape_edge_engine.py`)

- **Støyfjerning bedre enn Rudin–Osher–Fatemi (ROF TV)**: Erstatter enkel utglatting / TV-trappetrinnseffekt (staircasing) med **Non-Local Means (NLM)** på luminans (patch-basert selvlikhet som bevarer buede øyelokk, iris og nesebor skarpt) og **Edge-Preserving Domain Transform Recursive Filter** på fargebilder.
- **Kantdeteksjon bedre enn ren Otsu**: Beregner rotasjonsinvariante **Scharr-gradienter** med eksakte kantnormaler `(nx, ny)`, kalibrerer hysteresetersklene automatisk med **Otsu på Scharr-magnituden**, og kjører **L2-Canny** + euklidsk distansetransform.
- **Eksplisitt geometrisk form-sjekk (Oriented Chamfer + polaritet)**:
  - **Antatt hodeform**: Menneskelig egg-/oval-kontur (bredere ved tinning, 13 % smalere mot hake) som raffinerer hodeboksen og avviser bokhyller, vegger og hender.
  - **Antatt øyeform**: Mandelformet åpning (øvre + nedre øyelokkbue med riktig gradientpolaritet) + sirkulær mørk iris/pupill mot lysere øyehjørner og kinn (skiller ekte øyne fra øyenbryn).
  - **Antatt neseform**: Konvergerende neserygg-kanter + lys sentral rygg + buet nesetipp + to symmetriske nesebor rett under øyelinjen.
  - **Antatt øreform**: C-formet ytterbue (helix) + concha-kontrast + hudkontinuitet langs hodeovalen.
- **Ny diagnostikkvisning i Fane 2**: Huk av **Kant/Form (NLM + Scharr/Otsu)** for å se de støyfrie Scharr/Otsu-Canny-kantene og den tilpassede egg-ovalen direkte på bildene dine.

## Hard menneskelig anatomigaranti (maks 2 øyne, 1 nese, 2 ører) & kalibrert på dine ekte opptak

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
