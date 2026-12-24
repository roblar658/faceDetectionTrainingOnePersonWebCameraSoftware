VERIFISERINGSMAPPE (KUN TESTING - ALDRI TRENING)
================================================
Denne mappen inneholder 4 AI-genererte ansiktsbilder fra Gemini (ulike personer,
hudtoner, vinkler og lysforhold) for å verifisere om modellen som er trent på 1 person
generaliserer til nye ansikter.

SIKKERHETSSPERRING:
DatasetGuard i src/dataset_guard.py forhindrer teknisk at filer i denne mappen
(eller kopier med identisk SHA-256-hash) noen gang kan inkluderes i treningssettet.
