@echo off
setlocal

echo ============================================================
echo  FROGScan v1.1 - EXE Builder
echo  MD-Photonic / Behnam Azizi
echo ============================================================
echo.

REM ---- Use the project Python environment ----
set PYTHON=C:\Users\azizi\python_environment\behnam_env\Scripts\python.exe
set PIP=C:\Users\azizi\python_environment\behnam_env\Scripts\pip.exe

echo [1/3] Installing / updating PyInstaller...
%PIP% install --quiet --upgrade pyinstaller
if errorlevel 1 (
    echo ERROR: pip failed. Check that the environment path is correct.
    pause
    exit /b 1
)

echo.
echo [2/3] Building FROGScan_v1.1...
echo       This takes 1-3 minutes on first run.
echo.

%PYTHON% -m PyInstaller ^
    --name "FROGScan_v1.1" ^
    --onedir ^
    --console ^
    --noconfirm ^
    --collect-all customtkinter ^
    --hidden-import clr ^
    --hidden-import clr._clr_implementation ^
    --hidden-import pythonnet ^
    --hidden-import matplotlib ^
    --hidden-import matplotlib.backends.backend_tkagg ^
    --hidden-import matplotlib.figure ^
    --hidden-import numpy ^
    --hidden-import PIL._tkinter_finder ^
    --add-data "spectrometer_backends.py;." ^
    --add-data "icons;icons" ^
    frog_scan_v1.0.py

if errorlevel 1 (
    echo.
    echo ERROR: PyInstaller failed. See output above.
    pause
    exit /b 1
)

echo.
echo [3/3] Done!
echo.
echo  Output folder:  dist\FROGScan_v1.1\
echo  Executable:     dist\FROGScan_v1.1\FROGScan_v1.1.exe
echo.
echo  IMPORTANT - Hardware prerequisites (not bundled, must be installed on target PC):
echo    Thorlabs Kinesis SDK  -^>  C:\Program Files\Thorlabs\Kinesis\
echo    Avantes AvaSoft SDK   -^>  C:\Program Files (x86)\AvaSoft8\avaspecx64.dll
echo    .NET Framework 4.x   -^>  usually already present on Windows
echo    Ocean Optics driver  -^>  installed with OceanView or seabreeze
echo.
echo  To run:  double-click dist\FROGScan_v1.1\FROGScan_v1.1.exe
echo           OR copy the entire dist\FROGScan_v1.1\ folder to any Windows PC
echo           that has the hardware SDKs installed.
echo.
pause
