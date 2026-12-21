@echo off
setlocal
set "STUDIO_PYTHON=%~dp0runtimes\studio\Scripts\pythonw.exe"
if not exist "%STUDIO_PYTHON%" (
    echo Run scripts\setup-windows.ps1 in PowerShell to install RVC Dataset Studio.
    exit /b 1
)
start "" "%STUDIO_PYTHON%" -c "from rvcstudio.gui.main import main; raise SystemExit(main())" %*
