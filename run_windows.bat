@echo off
title Ansikts- og Delsdetektor (1 Person -> Generalisering)
python --version >nul 2>&1
if errorlevel 1 (
    echo Finner ikke Python 3 i PATH. Prover py -3 ...
    py -3 main.py
) else (
    python main.py
)
pause
