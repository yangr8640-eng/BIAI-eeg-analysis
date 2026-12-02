@echo off
setlocal EnableExtensions
rem Temporary-firmware serial EEG log. Drag a log onto this file, or:
rem   analyze.bat path\to\log.txt

if "%~1"=="" (
  echo Drag a serial-assistant log onto analyze.bat, or run:
  echo   analyze.bat path\to\log.txt
  echo.
  pause
  exit /b 1
)

set "LOG=%~f1"
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

set "PYEXE="
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PYEXE=py -3"
)
if not defined PYEXE (
  where python >nul 2>&1
  if not errorlevel 1 set "PYEXE=python"
)
if not defined PYEXE (
  echo Python was not found.
  echo Install Python 3 from https://www.python.org/downloads/windows/
  echo and check "Add python.exe to PATH".
  echo Then run: pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

%PYEXE% "%~dp0analyze.py" "%LOG%"
set "ERR=%ERRORLEVEL%"
echo.
if not "%ERR%"=="0" (
  echo Analysis failed with exit code %ERR%.
  echo If a module is missing, run:
  echo   %PYEXE% -m pip install -r requirements.txt
)
pause
exit /b %ERR%
