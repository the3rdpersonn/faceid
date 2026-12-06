@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist "python\python.exe" goto bundled
if exist "python\" goto incomplete
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto system_launcher
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1
if not errorlevel 1 goto system_python
echo Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/
echo Include Tcl/Tk, pip and the Python launcher in the installation.
echo Then double-click START.bat again.
goto failed

:incomplete
echo The bundled Python is missing. Extract all files from the ZIP and try again.
goto failed

:bundled
"python\python.exe" -X utf8 run.py %*
if errorlevel 1 goto failed
exit /b 0

:system_launcher
py -3.12 run.py %*
if errorlevel 1 goto failed
exit /b 0

:system_python
python run.py %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Send back the error message or logs\latest.log if it exists.
pause
exit /b 1
