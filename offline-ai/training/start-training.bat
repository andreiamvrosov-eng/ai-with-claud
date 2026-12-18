@echo off
rem One-click start: creates .venv and installs PyTorch on the first run, then opens the training page.
cd /d "%~dp0"

set PY=python
where py >nul 2>nul && set PY=py -3

if not exist ".venv\Scripts\python.exe" (
    echo First run: creating the .venv environment...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Could not create the environment. Python 3.9+ is required.
        pause
        exit /b 1
    )
)

.venv\Scripts\python.exe -c "import torch" >nul 2>nul
if errorlevel 1 (
    echo Installing PyTorch. This can take several minutes...
    .venv\Scripts\python.exe -m pip install -r requirements-train.txt
    if errorlevel 1 (
        echo Could not install PyTorch. See README.md in this folder.
        pause
        exit /b 1
    )
)

.venv\Scripts\python.exe launcher.py
if errorlevel 1 pause
