@echo off
setlocal
title NCI image encryption
cd /d "%~dp0"

rem Find Python 3: the "py" launcher first, then "python".
set "PY="
set "PYW="
where py >nul 2>nul
if %errorlevel%==0 (
    set "PY=py -3"
    set "PYW=pyw -3"
) else (
    where python >nul 2>nul
    if not errorlevel 1 (
        set "PY=python"
        set "PYW=pythonw"
    )
)
if not defined PY goto nopython
%PY% -c "import sys" >nul 2>nul
if errorlevel 1 goto nopython

rem First run only: install numpy and Pillow.
%PY% -c "import tkinter, numpy, PIL" >nul 2>nul
if errorlevel 1 (
    echo First run: installing numpy and Pillow. This takes about a minute...
    %PY% -m pip install --user --disable-pip-version-check numpy pillow
    %PY% -c "import tkinter, numpy, PIL" >nul 2>nul
    if errorlevel 1 goto failed
)

start "" %PYW% "%~dp0nci_app.pyw"
exit /b 0

:nopython
echo Python 3 was not found on this computer.
echo Install it from https://www.python.org/downloads/
echo During setup, tick "Add python.exe to PATH", then double-click this file again.
pause
exit /b 1

:failed
echo The packages could not be installed. Check the internet connection and try again,
echo or open a terminal here and run:  python -m pip install numpy pillow
pause
exit /b 1
