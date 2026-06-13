# Frog GUI

Python GUI for spatial spectral scanning with:

- Avantes spectrometers through AvaSpec/AvaSoft
- Ocean Optics/NIRQuest spectrometers through SeaBreeze or OmniDriver fallback
- Thorlabs Kinesis motor controller

The main app is `frog_scan_v1.py`.

## Run

```powershell
cd "C:\Users\azizi\Desktop\projects\frog_gui"
& "C:\Users\azizi\python_environment\behnam_env\Scripts\python.exe" "frog_scan_v1.py"
```

## Notes

- Install Thorlabs Kinesis, AvaSoft, and Ocean Optics software before using real hardware.
- Measurement files, scan exports, build folders, and packaged binaries are intentionally ignored by Git.
- The GUI can still start without hardware for development paths where simulated or unavailable adapters are used.
