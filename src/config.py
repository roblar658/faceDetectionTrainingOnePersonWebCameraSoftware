"""Konfigurasjon, klassedefinisjoner, opptaksguide og kontrasttemaer."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train_person"
VERIFY_DIR = DATA_DIR / "verification_ai"
MODELS_DIR = BASE_DIR / "models"

TRAIN_ANNOTATIONS_FILE = TRAIN_DIR / "annotations.json"
VERIFY_ANNOTATIONS_FILE = VERIFY_DIR / "verification_ground_truth.json"
VERIFY_MANIFEST_FILE = VERIFY_DIR / "manifest.json"
DEFAULT_MODEL_PATH = MODELS_DIR / "enperson_hog_modell.npz"

# Klasser (interne nøkler -> visningsnavn på norsk)
CLASSES = ["fjes", "oye", "nese", "ore"]

CLASS_META = {
    "fjes": {
        "label": "Fjes",
        "shortcut": "1",
        "canonical_size": (64, 80),   # (width, height) i piksler – naturlig hodeproporsjon 1:1.25 (7x9 blokker)
        "cell_size": 8,
        "min_size": (44, 54),
        "default_threshold": 0.55,
        "max_per_face": 1,
        "symmetric_flip": True,
        "description": "Hele ansiktet fra panne til hake og kinn til kinn",
    },
    "oye": {
        "label": "Øye",
        "shortcut": "2",
        "canonical_size": (48, 30),   # bredere enn høyt (7x4 blokker ved 6x6 celler)
        "cell_size": 6,
        "min_size": (18, 12),
        "default_threshold": 0.52,
        "max_per_face": 2,
        "symmetric_flip": True,
        "description": "Ett øye inkludert øyelokk og litt av øyebryn/øyevipper",
    },
    "nese": {
        "label": "Nese",
        "shortcut": "3",
        "canonical_size": (36, 42),   # litt høyere enn bred (5x6 blokker ved 6x6 celler)
        "cell_size": 6,
        "min_size": (16, 18),
        "default_threshold": 0.52,
        "max_per_face": 1,
        "symmetric_flip": True,
        "description": "Neserygg, nesetipp og nesebor",
    },
    "ore": {
        "label": "Øre",
        "shortcut": "4",
        "canonical_size": (30, 48),   # slankere øreproporsjon 1:1.60 (4x7 blokker ved 6x6 celler)
        "cell_size": 6,
        "min_size": (12, 20),
        "default_threshold": 0.50,
        "max_per_face": 2,
        "symmetric_flip": False,      # Venstre og høyre øre speiles kanonisk!
        "description": "Ett synlig øre (hold håret unna for best resultat)",
    },
}

# Anbefalte poseringer for 1 person (gir variasjon nok til å generalisere til andre)
CAPTURE_POSES = [
    ("1. Rett frem – nøytralt", "Se rett i kamera med jevnt lys. Sørg for at øyne, nese og ører synes."),
    ("2. Rett frem – lite smil", "Smil lett for å variere øye- og kinnkonturer."),
    ("3. Lett sving til venstre (15°)", "Snu hodet litt mot venstre så høyre øre kommer tydelig frem."),
    ("4. Mer sving til venstre (30°)", "Snu hodet litt mer mot venstre for tydelig profil på høyre øre."),
    ("5. Lett sving til høyre (15°)", "Snu hodet litt mot høyre så venstre øre kommer tydelig frem."),
    ("6. Mer sving til høyre (30°)", "Snu hodet litt mer mot høyre for tydelig profil på venstre øre."),
    ("7. Hodet lett opp", "Vipp haken litt oppover – fremhever nesebor og øyenbryn."),
    ("8. Hodet lett ned", "Vipp haken litt nedover – varierer skygger rundt øyne og nese."),
    ("9. Nærmere kamera", "Len deg 15–20 cm nærmere for større skala i treningsdataene."),
    ("10. Lenger unna kamera", "Len deg 20–30 cm bakover for mindre skala."),
    ("11. Skrå vinkel mot venstre + smil", "Kombiner litt hodevinkel og uttrykk."),
    ("12. Skrå vinkel mot høyre + alvorlig", "Kombiner motsatt hodevinkel og nøytralt uttrykk."),
    ("13. Annet lys (snudd mot vindu/lampe)", "Endre lysretning for sidelys og naturlig skygge."),
    ("14. Dempet lys / skygge", "Test litt mørkere omgivelser – Auto-CLAHE utjevner kontrasten."),
    ("15. Hodet på skakke (venstre)", "Vipp hodet svakt mot venstre skulder (~10°)."),
    ("16. Hodet på skakke (høyre)", "Vipp hodet svakt mot høyre skulder (~10°)."),
    ("17. Øyne halvlukket / mysing", "Gjør øyedetektoren robust mot ulike øyeformer."),
    ("18. Valgfri bakgrunn / avstand", "Flytt deg litt til siden i kamerabildet så bakgrunnen varierer."),
]

# Fargeblind-sikre Okabe-Ito-inspirerte farger med høy kontrast i både mørk og lys modus
THEMES = {
    "Høy kontrast (Mørk)": {
        "bg": "#0B0F14",
        "panel": "#141B24",
        "panel_alt": "#1C2532",
        "fg": "#FFFFFF",
        "fg_muted": "#CBD5E1",
        "border": "#475569",
        "accent": "#38BDF8",
        "accent_fg": "#04111D",
        "success": "#4ADE80",
        "warning": "#FACC15",
        "danger": "#FB7185",
        "canvas_bg": "#05070A",
        "class_colors": {
            "fjes": "#38BDF8",   # Sterk cyan
            "oye": "#FACC15",    # Sterk gul
            "nese": "#F472B6",   # Sterk rosa/magenta
            "ore": "#4ADE80",    # Sterk grønn
        },
        "class_text_fg": {
            "fjes": "#04111D",
            "oye": "#1A1200",
            "nese": "#1F0514",
            "ore": "#031A0B",
        },
    },
    "Høy kontrast (Lys)": {
        "bg": "#FFFFFF",
        "panel": "#F1F5F9",
        "panel_alt": "#E2E8F0",
        "fg": "#0A0A0A",
        "fg_muted": "#334155",
        "border": "#334155",
        "accent": "#0050B3",
        "accent_fg": "#FFFFFF",
        "success": "#15803D",
        "warning": "#A16207",
        "danger": "#B91C1C",
        "canvas_bg": "#CBD5E1",
        "class_colors": {
            "fjes": "#0050B3",   # Dyp blå
            "oye": "#B45309",    # Dyp rav/oransje
            "nese": "#9D174D",   # Dyp magenta
            "ore": "#15803D",    # Dyp grønn
        },
        "class_text_fg": {
            "fjes": "#FFFFFF",
            "oye": "#FFFFFF",
            "nese": "#FFFFFF",
            "ore": "#FFFFFF",
        },
    },
    "Komfort Mørk": {
        "bg": "#181C24",
        "panel": "#212733",
        "panel_alt": "#2A3242",
        "fg": "#EEF2F7",
        "fg_muted": "#9AA7B8",
        "border": "#3A4559",
        "accent": "#60A5FA",
        "accent_fg": "#0B1220",
        "success": "#34D399",
        "warning": "#FBBF24",
        "danger": "#F87171",
        "canvas_bg": "#101319",
        "class_colors": {
            "fjes": "#60A5FA",
            "oye": "#FBBF24",
            "nese": "#F472B6",
            "ore": "#34D399",
        },
        "class_text_fg": {
            "fjes": "#0B1220",
            "oye": "#1E1400",
            "nese": "#240617",
            "ore": "#052014",
        },
    },
}

DEFAULT_THEME = "Høy kontrast (Mørk)"
