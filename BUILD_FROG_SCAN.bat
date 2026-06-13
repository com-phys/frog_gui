@echo off
cd /d "%~dp0"
echo ============================================================
echo  FROG Scan - EXE Builder
echo ============================================================
echo.

echo [1/4] Installing packages...
pip install --upgrade customtkinter matplotlib numpy msl-equipment pythonnet pyinstaller Pillow pyzmq
if %ERRORLEVEL% NEQ 0 ( echo ERROR: pip failed. & pause & exit /b 1 )
echo.

echo [2/4] Building EXE...
pyinstaller frog_scan.spec --noconfirm --clean
if %ERRORLEVEL% NEQ 0 ( echo ERROR: Build failed. & pause & exit /b 1 )
echo.

echo [3/4] Copying DLLs and config files...
set DEST=%~dp0dist\FROGScan

for %%F in (
    "C:\Program Files (x86)\AvaSoft8"
    "C:\Users\azizi\python_environment\dll"
) do (
    if exist "%%~F" (
        xcopy "%%~F\*.dll" "%DEST%\" /Y /Q 2>nul
        xcopy "%%~F\*.ini" "%DEST%\" /Y /Q 2>nul
        echo   Copied from: %%~F
    )
)

if exist "C:\Program Files\Thorlabs\Kinesis" (
    xcopy "C:\Program Files\Thorlabs\Kinesis\*.dll" "%DEST%\" /Y /Q 2>nul
    xcopy "C:\Program Files\Thorlabs\Kinesis\*.ini" "%DEST%\" /Y /Q 2>nul
    echo   Copied from: C:\Program Files\Thorlabs\Kinesis
)
echo.

echo [4/4] Done!
echo ============================================================
echo  Run:   %DEST%\FROGScan.exe
echo  Copy the entire FROGScan\ folder to install on another PC.
echo ============================================================
pause
