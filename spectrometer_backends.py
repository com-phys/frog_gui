"""Spectrometer adapters and scan-matrix helpers for the FROG scanner.

The GUI keeps hardware orchestration in ``frog_scan_v1.py`` while this module
owns the device-specific details and the data layout used for saving scans.
On macOS the hardware adapters fall back to deterministic simulated spectra so
the processing path can be exercised without the Windows-only drivers.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np


def resolve_project_root() -> Path:
    """Find the source or bundled root that contains the hardware assets."""

    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass).resolve())
    candidates.append(Path(__file__).resolve().parent)
    candidates.extend(
        [
            Path(r"C:\Program Files\Ocean Optics"),
            Path(r"C:\Program Files (x86)\Ocean Optics"),
        ]
    )

    for candidate in candidates:
        if (candidate / "Ocean Optics").exists() or (
            candidate / "SpectraSuite" / "spectrasuite" / "modules" / "ext" / "OmniDriver.jar"
        ).exists():
            return candidate
    return candidates[0]


DEFAULT_PROJECT_ROOT = resolve_project_root()


def simulation_enabled() -> bool:
    """Return True only when an explicit development simulation flag is set."""

    return os.environ.get("FROG_SIMULATION", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def motor_um_to_device(
    position_um: float,
    conv_factor: float = 1.0,
    position_offset: float = 0.0,
) -> float:
    """Convert UI micrometers to the controller target unit."""

    return float(position_um) * float(conv_factor) + float(position_offset)


def device_to_motor_um(
    device_position: float,
    conv_factor: float = 1.0,
    position_offset: float = 0.0,
) -> float:
    """Convert the controller readback into UI micrometers."""

    conv = float(conv_factor)
    if conv == 0:
        raise ValueError("conv_factor must be non-zero")
    return (float(device_position) - float(position_offset)) / conv


def matrix_from_scan(
    positions_um: Sequence[float],
    wavelengths_nm: Sequence[float],
    intensity: Sequence[Sequence[float]],
) -> np.ndarray:
    """Build the requested matrix CSV layout.

    ``matrix[0,0] = 0``, first column is position, first row is wavelength,
    and the remaining block is intensity.
    """

    positions = np.asarray(positions_um, dtype=float).reshape(-1)
    wavelengths = np.asarray(wavelengths_nm, dtype=float).reshape(-1)
    values = np.asarray(intensity, dtype=float)

    if values.ndim == 1 and positions.size == 1:
        values = values.reshape(1, -1)
    if values.shape != (positions.size, wavelengths.size):
        raise ValueError(
            "intensity shape must be "
            f"({positions.size}, {wavelengths.size}); got {values.shape}"
        )

    matrix = np.empty((positions.size + 1, wavelengths.size + 1), dtype=float)
    matrix[0, 0] = 0.0
    matrix[1:, 0] = positions
    matrix[0, 1:] = wavelengths
    matrix[1:, 1:] = values
    return matrix


def save_matrix_txt(
    path: os.PathLike[str] | str,
    positions_um: Sequence[float],
    wavelengths_nm: Sequence[float],
    intensity: Sequence[Sequence[float]],
) -> None:
    """Save a matrix TXT in the exact layout requested by the experiment."""

    matrix = matrix_from_scan(positions_um, wavelengths_nm, intensity)
    np.savetxt(path, matrix, delimiter="\t", fmt="%.10f")


def save_matrix_csv(
    path: os.PathLike[str] | str,
    positions_um: Sequence[float],
    wavelengths_nm: Sequence[float],
    intensity: Sequence[Sequence[float]],
) -> None:
    """Backward-compatible alias for old callers."""

    save_matrix_txt(path, positions_um, wavelengths_nm, intensity)


def _as_sorted_arrays(
    wavelengths_nm: Sequence[float],
    intensity: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    wl = np.asarray(wavelengths_nm, dtype=float).reshape(-1)
    values = np.asarray(intensity, dtype=float).reshape(-1)
    if wl.size != values.size:
        raise ValueError("wavelength and intensity arrays must have the same length")
    finite_wl = np.isfinite(wl)
    wl = wl[finite_wl]
    values = values[finite_wl]
    order = np.argsort(wl)
    return wl[order], values[order]


def _interp_with_nan(
    target_wavelengths: np.ndarray,
    wavelengths_nm: np.ndarray,
    intensity: np.ndarray,
) -> np.ndarray:
    if wavelengths_nm.size == 0:
        return np.full(target_wavelengths.shape, np.nan, dtype=float)

    finite = np.isfinite(intensity)
    if finite.sum() == 0:
        return np.full(target_wavelengths.shape, np.nan, dtype=float)

    wl = wavelengths_nm[finite]
    values = intensity[finite]
    if wl.size == 1:
        out = np.full(target_wavelengths.shape, np.nan, dtype=float)
        nearest = np.argmin(np.abs(target_wavelengths - wl[0]))
        if math.isclose(float(target_wavelengths[nearest]), float(wl[0])):
            out[nearest] = values[0]
        return out

    out = np.interp(target_wavelengths, wl, values)
    out[(target_wavelengths < wl[0]) | (target_wavelengths > wl[-1])] = np.nan
    return out


def combine_scaled_spectra(
    readings: Mapping[str, Tuple[Sequence[float], Sequence[float]]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine a set of spectra at one motor position."""

    cleaned: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key, (wavelengths_nm, intensity) in readings.items():
        wl, values = _as_sorted_arrays(wavelengths_nm, intensity)
        if wl.size:
            cleaned[key] = (wl, values)

    if not cleaned:
        return np.array([], dtype=float), np.array([], dtype=float)

    common_wavelengths = np.unique(
        np.concatenate([wavelengths for wavelengths, _ in cleaned.values()])
    )
    interpolated: Dict[str, np.ndarray] = {
        key: _interp_with_nan(common_wavelengths, wl, values)
        for key, (wl, values) in cleaned.items()
    }

    medians: Dict[str, float] = {}
    for key, values in interpolated.items():
        finite_positive = values[np.isfinite(values) & (values > 0)]
        medians[key] = float(np.nanmedian(finite_positive)) if finite_positive.size else 0.0

    reference_key = max(medians, key=medians.get)
    reference = interpolated[reference_key]
    scaled_values = []

    for key, values in interpolated.items():
        scaled = values.astype(float, copy=True)
        if key != reference_key:
            overlap = np.isfinite(reference) & np.isfinite(values)
            ref_overlap = reference[overlap]
            cur_overlap = values[overlap]
            ref_positive = ref_overlap[ref_overlap > 0]
            cur_positive = cur_overlap[cur_overlap > 0]

            if ref_positive.size and cur_positive.size:
                ref_level = float(np.nanmedian(ref_positive))
                cur_level = float(np.nanmedian(cur_positive))
                if cur_level > 0 and ref_level > cur_level:
                    scaled *= ref_level / cur_level

        scaled_values.append(scaled)

    stack = np.vstack(scaled_values)
    with np.errstate(invalid="ignore"):
        combined = np.nanmean(stack, axis=0)
    return common_wavelengths, combined


@dataclass
class SpectrometerInfo:
    key: str
    label: str
    name: str = ""
    serial: str = ""


class BaseSpectrometer:
    """Small shared interface used by the GUI."""

    def __init__(
        self,
        key: str,
        label: str,
        simulated_wavelengths_nm: Sequence[float],
        simulation_scale: float = 1.0,
    ) -> None:
        self.key = key
        self.label = label
        self.connected = False
        self.status = "Disconnected"
        self.serial = ""
        self.name = label
        self.integration_ms = 100.0
        self.averages = 1
        self.wavelengths_nm = np.asarray(simulated_wavelengths_nm, dtype=float)
        self._simulation_scale = float(simulation_scale)
        self._simulation_enabled = False

    def connect(self, preferred_serial: str = "") -> None:
        raise NotImplementedError

    def disconnect(self) -> None:
        self.connected = False
        self.status = "Disconnected"

    def configure(self, integration_ms: float, averages: int) -> None:
        self.integration_ms = max(1.0, float(integration_ms))
        self.averages = max(1, int(averages))

    def acquire(self, position_um: Optional[float] = None) -> np.ndarray:
        raise NotImplementedError

    def _connect_simulated(self, reason: str) -> None:
        self.connected = True
        self._simulation_enabled = True
        self.status = f"Simulated ({reason})"
        if not self.serial:
            self.serial = f"SIM-{self.key.upper()}"

    def _simulated_spectrum(self, position_um: Optional[float]) -> np.ndarray:
        wl = self.wavelengths_nm
        pos = 0.0 if position_um is None else float(position_um)
        center = wl.min() + 0.52 * (wl.max() - wl.min()) + 0.03 * pos
        width = max((wl.max() - wl.min()) / 12.0, 1.0)
        main = np.exp(-0.5 * ((wl - center) / width) ** 2)
        shoulder = 0.35 * np.exp(-0.5 * ((wl - (center + width * 1.35)) / (width * 1.7)) ** 2)
        ripple = 0.02 * (1.0 + np.sin(wl / 12.0 + pos / 8.0))
        return self._simulation_scale * 60000.0 * (main + shoulder + ripple)


class AvantesSpectrometer(BaseSpectrometer):
    """Avantes spectrometer using MSL on Windows, simulated elsewhere."""

    def __init__(self, dll_folder: Optional[os.PathLike[str] | str] = None) -> None:
        super().__init__(
            key="avantes",
            label="AVANTES",
            simulated_wavelengths_nm=np.linspace(350.0, 950.0, 2048),
            simulation_scale=1.0,
        )
        self.dll_folder = Path(
            dll_folder
            or os.environ.get("AVANTES_DLL_FOLDER", r"C:\Program Files (x86)\AvaSoft8")
        )
        self._device = None
        self._meas_config = None

    @staticmethod
    def _field(device, name: str) -> str:
        if isinstance(device, dict):
            value = device.get(name, "")
        else:
            value = getattr(device, name, "")
        if isinstance(value, bytes):
            return value.decode(errors="ignore").strip()
        return str(value).strip()

    def connect(self, preferred_serial: str = "") -> None:
        if simulation_enabled():
            self._connect_simulated("FROG_SIMULATION=1")
            return
        if sys.platform != "win32":
            raise RuntimeError("AVANTES requires the Windows Avantes/MSL hardware stack")

        dll_path = self.dll_folder / "avaspecx64.dll"
        dll_folder_str = str(self.dll_folder)
        if dll_folder_str not in sys.path:
            sys.path.insert(0, dll_folder_str)
        os.environ["PATH"] = dll_folder_str + os.pathsep + os.environ.get("PATH", "")

        try:
            from msl.equipment import Backend, ConnectionRecord, EquipmentRecord
            from msl.equipment.resources.avantes import Avantes
        except Exception as exc:
            raise RuntimeError(
                "MSL/Avantes packages are required for AVANTES on Windows"
            ) from exc

        # find() and connect() must happen together — find() calls AVS_Init()
        # which opens the USB handle; record.connect() activates it immediately.
        devices = Avantes.find(path=str(dll_path))
        if not devices:
            raise RuntimeError(f"No AVANTES spectrometers found via {dll_path}")

        selected = None
        wanted = preferred_serial.strip().lower()
        for device in devices:
            serial = self._field(device, "SerialNumber")
            if not wanted or serial.lower() == wanted:
                selected = device
                break

        if selected is None:
            available = ", ".join(self._field(device, "SerialNumber") for device in devices)
            raise RuntimeError(f"AVANTES serial {preferred_serial!r} not found; found {available}")

        selected_serial = self._field(selected, "SerialNumber")
        record = EquipmentRecord(
            manufacturer="Avantes",
            model="AvaSpec",
            serial=selected_serial,
            connection=ConnectionRecord(
                address=f"SDK::{dll_path}",
                backend=Backend.MSL,
            ),
        )
        self._device = record.connect()
        self.serial = selected_serial
        self.name = "AvaSpec"
        if hasattr(self._device, "get_lambda"):
            wavelengths = self._device.get_lambda()
        else:
            wavelengths = self._device.get_wavelengths()
        self.wavelengths_nm = np.asarray(wavelengths, dtype=float)
        self.connected = True
        self._simulation_enabled = False
        self.status = f"Connected ({self.serial})"

    def disconnect(self) -> None:
        if self._device is not None:
            try:
                self._device.stop_measure()
            except Exception:
                pass
            try:
                self._device.disconnect()
            except Exception:
                pass
        self._device = None
        super().disconnect()

    def configure(self, integration_ms: float, averages: int) -> None:
        super().configure(integration_ms, averages)
        if self._simulation_enabled or self._device is None:
            return

        self._meas_config = self._device.MeasConfigType()
        pixel_count = (
            self._device.get_num_pixels()
            if hasattr(self._device, "get_num_pixels")
            else len(self.wavelengths_nm)
        )
        for name, value in {
            "m_StartPixel": 0,
            "m_StopPixel": pixel_count - 1,
            "m_IntegrationTime": float(self.integration_ms),
            "m_IntegrationDelay": 0,
            "m_NrAverages": int(self.averages),
            "m_CorDynDark_m_Enable": 0,
            "m_CorDynDark_m_ForgetPercentage": 100,
            "m_Smoothing_m_SmoothPix": 0,
            "m_Smoothing_m_SmoothModel": 0,
            "m_SaturationDetection": 1,
            "m_Trigger_m_Mode": 0,
            "m_Trigger_m_Source": 0,
            "m_Trigger_m_SourceType": 0,
            "m_Control_m_StrobeControl": 0,
            "m_Control_m_LaserDelay": 0,
            "m_Control_m_LaserWidth": 0,
            "m_Control_m_LaserWaveLength": 0.0,
            "m_Control_m_StoreToRam": 0,
        }.items():
            try:
                setattr(self._meas_config, name, value)
            except Exception:
                pass
        self._device.prepare_measure(self._meas_config)

    def acquire(self, position_um: Optional[float] = None) -> np.ndarray:
        if not self.connected:
            raise RuntimeError("AVANTES is not connected")
        if self._simulation_enabled:
            time.sleep(self.integration_ms / 1000.0)
            return self._simulated_spectrum(position_um)
        if self._device is None:
            raise RuntimeError("AVANTES device handle is missing")
        if self._meas_config is None:
            self.configure(self.integration_ms, self.averages)

        self._device.measure(1)
        t0 = time.time()
        timeout_s = max(10.0, self.integration_ms / 1000.0 * self.averages * 5.0)
        while True:
            if hasattr(self._device, "poll_scan"):
                ready = bool(self._device.poll_scan())
            else:
                ready = bool(self._device.measurement_ready())
            if ready:
                break
            if time.time() - t0 > timeout_s:
                raise TimeoutError("AVANTES measurement timed out")
            time.sleep(0.005)
        _timestamp, spectrum = self._device.get_data()
        return np.asarray(spectrum, dtype=float)


class _OceanOpticsSession:
    """Shared OmniDriver JVM wrapper for all Ocean Optics devices."""

    _instance: Optional["_OceanOpticsSession"] = None
    _guard = threading.Lock()

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.wrapper = None
        self.jpype = None
        self.assigned_indices: set[int] = set()

    @classmethod
    def instance(cls, project_root: Path) -> "_OceanOpticsSession":
        with cls._guard:
            if cls._instance is None:
                cls._instance = cls(project_root)
            return cls._instance

    @property
    def spectra_suite_root(self) -> Path:
        candidates = [
            self.project_root / "Ocean Optics" / "SpectraSuite" / "spectrasuite",
            self.project_root / "SpectraSuite" / "spectrasuite",
            Path(r"C:\Program Files\Ocean Optics\SpectraSuite\spectrasuite"),
            Path(r"C:\Program Files (x86)\Ocean Optics\SpectraSuite\spectrasuite"),
        ]
        for candidate in candidates:
            if (candidate / "modules" / "ext" / "OmniDriver.jar").exists():
                return candidate
        return candidates[0]

    def start(self) -> None:
        if self.wrapper is not None:
            return
        try:
            import jpype
        except Exception as exc:
            raise RuntimeError("JPype is required to use Ocean Optics OmniDriver") from exc

        ext_dir = self.spectra_suite_root / "modules" / "ext"
        lib_dir = self.spectra_suite_root / "lib"
        jars = sorted(str(path) for path in ext_dir.glob("*.jar"))
        omnidriver = ext_dir / "OmniDriver.jar"
        if not omnidriver.exists():
            raise RuntimeError(f"OmniDriver.jar not found at {omnidriver}")
        if str(omnidriver) not in jars:
            jars.append(str(omnidriver))

        if hasattr(os, "add_dll_directory") and lib_dir.exists():
            os.add_dll_directory(str(lib_dir))
        os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")

        if not jpype.isJVMStarted():
            jpype.startJVM(
                f"-Djava.library.path={lib_dir}",
                classpath=jars,
                convertStrings=True,
            )

        wrapper_cls = jpype.JClass("com.oceanoptics.omnidriver.api.wrapper.Wrapper")
        self.wrapper = wrapper_cls()
        self.wrapper.openAllSpectrometers()
        self.jpype = jpype

    def devices(self) -> list[SpectrometerInfo]:
        self.start()
        count = int(self.wrapper.getNumberOfSpectrometersFound())
        found: list[SpectrometerInfo] = []
        for index in range(count):
            try:
                name = str(self.wrapper.getName(index))
            except Exception:
                name = f"Ocean Optics {index}"
            try:
                serial = str(self.wrapper.getSerialNumber(index))
            except Exception:
                serial = ""
            found.append(SpectrometerInfo(key=str(index), label=name, name=name, serial=serial))
        return found

    def reserve_index(self, role: str, preferred_serial: str = "") -> int:
        devices = self.devices()
        if not devices:
            raise RuntimeError("No Ocean Optics spectrometers found")

        wanted = preferred_serial.strip().lower()
        if wanted:
            for index, info in enumerate(devices):
                if index not in self.assigned_indices and info.serial.lower() == wanted:
                    self.assigned_indices.add(index)
                    return index
            available = ", ".join(info.serial for info in devices)
            raise RuntimeError(f"Ocean Optics serial {preferred_serial!r} not found; found {available}")

        def role_match(info: SpectrometerInfo) -> bool:
            text = f"{info.name} {info.serial}".lower()
            if role == "nirquest":
                return "nirquest" in text or "nir" in text
            if role == "uv":
                return "uv" in text
            return False

        for index, info in enumerate(devices):
            if index not in self.assigned_indices and role_match(info):
                self.assigned_indices.add(index)
                return index

        for index, info in enumerate(devices):
            if index not in self.assigned_indices:
                self.assigned_indices.add(index)
                return index

        raise RuntimeError("All detected Ocean Optics devices are already assigned")

    def release_index(self, index: Optional[int]) -> None:
        if index is not None:
            self.assigned_indices.discard(index)


class OceanOpticsSpectrometer(BaseSpectrometer):
    """Ocean Optics spectrometer via OmniDriver, used for NIRQuest and UV."""

    _seabreeze_assigned: set[str] = set()

    def __init__(
        self,
        key: str,
        label: str,
        role: str,
        project_root: Optional[os.PathLike[str] | str] = None,
        simulated_wavelengths_nm: Optional[Sequence[float]] = None,
        simulation_scale: float = 1.0,
    ) -> None:
        if simulated_wavelengths_nm is None:
            simulated_wavelengths_nm = np.linspace(900.0, 1700.0, 512)
        super().__init__(key, label, simulated_wavelengths_nm, simulation_scale)
        self.role = role
        self.project_root = Path(project_root or DEFAULT_PROJECT_ROOT)
        self._session: Optional[_OceanOpticsSession] = None
        self._index: Optional[int] = None
        self._sb_spec = None
        self._sb_device_id = ""

    @staticmethod
    def _sb_device_text(device) -> str:
        parts = [str(device)]
        for name in ("serial_number", "model"):
            try:
                value = getattr(device, name)
                if callable(value):
                    value = value()
                parts.append(str(value))
            except Exception:
                pass
        return " ".join(parts)

    def _connect_seabreeze(self, preferred_serial: str = "") -> bool:
        try:
            import seabreeze.spectrometers as sb
        except Exception:
            return False

        devices = list(sb.list_devices())
        if not devices:
            return False

        wanted = preferred_serial.strip().lower()

        def matches(device) -> bool:
            text = self._sb_device_text(device).lower()
            if wanted:
                return wanted in text
            if self.role == "nirquest":
                return "nirquest" in text or "nir" in text
            if self.role == "uv":
                return "uv" in text
            return True

        selected = None
        for device in devices:
            device_id = self._sb_device_text(device)
            if device_id in self._seabreeze_assigned:
                continue
            if matches(device):
                selected = device
                self._sb_device_id = device_id
                break

        if selected is None and not wanted:
            for device in devices:
                device_id = self._sb_device_text(device)
                if device_id not in self._seabreeze_assigned:
                    selected = device
                    self._sb_device_id = device_id
                    break

        if selected is None:
            if wanted:
                available = ", ".join(self._sb_device_text(device) for device in devices)
                raise RuntimeError(f"Ocean Optics serial {preferred_serial!r} not found; found {available}")
            return False

        spec = sb.Spectrometer(selected)
        self._sb_spec = spec
        self._seabreeze_assigned.add(self._sb_device_id)
        self.name = str(getattr(selected, "model", self.label))
        serial = getattr(selected, "serial_number", "")
        self.serial = str(serial() if callable(serial) else serial)
        self.wavelengths_nm = np.asarray(spec.wavelengths(), dtype=float)
        self.connected = True
        self._simulation_enabled = False
        self.status = f"Connected SeaBreeze ({self.serial or self._sb_device_id})"
        return True

    def connect(self, preferred_serial: str = "") -> None:
        if simulation_enabled():
            self._connect_simulated("FROG_SIMULATION=1")
            return
        if sys.platform != "win32":
            raise RuntimeError("Ocean Optics OmniDriver requires the Windows hardware stack")

        if self._connect_seabreeze(preferred_serial):
            return

        self._session = _OceanOpticsSession.instance(self.project_root)
        self._index = self._session.reserve_index(self.role, preferred_serial)
        wrapper = self._session.wrapper
        assert wrapper is not None

        self.name = str(wrapper.getName(self._index))
        self.serial = str(wrapper.getSerialNumber(self._index))
        self.wavelengths_nm = np.asarray(list(wrapper.getWavelengths(self._index)), dtype=float)
        self.connected = True
        self._simulation_enabled = False
        self.status = f"Connected ({self.serial})"

    def disconnect(self) -> None:
        if self._sb_spec is not None:
            try:
                self._sb_spec.close()
            except Exception:
                pass
            self._sb_spec = None
            self._seabreeze_assigned.discard(self._sb_device_id)
            self._sb_device_id = ""
        if self._session is not None and self._index is not None:
            try:
                self._session.wrapper.closeSpectrometer(self._index)
            except Exception:
                pass
            self._session.release_index(self._index)
        self._index = None
        super().disconnect()

    def configure(self, integration_ms: float, averages: int) -> None:
        super().configure(integration_ms, averages)
        if self._simulation_enabled:
            return
        if self._sb_spec is not None:
            self._sb_spec.integration_time_micros(int(round(self.integration_ms * 1000.0)))
            return
        if not self.connected or self._session is None or self._index is None:
            return
        wrapper = self._session.wrapper
        wrapper.setIntegrationTime(self._index, int(round(self.integration_ms * 1000.0)))
        wrapper.setScansToAverage(self._index, int(self.averages))

    def acquire(self, position_um: Optional[float] = None) -> np.ndarray:
        if not self.connected:
            raise RuntimeError(f"{self.label} is not connected")
        if self._simulation_enabled:
            time.sleep(self.integration_ms / 1000.0)
            return self._simulated_spectrum(position_um)
        if self._sb_spec is not None:
            spectrum = self._sb_spec.intensities(correct_dark_counts=False)
            return np.asarray(spectrum, dtype=float)
        if self._session is None or self._index is None:
            raise RuntimeError(f"{self.label} OmniDriver handle is missing")
        spectrum = self._session.wrapper.getSpectrum(self._index)
        return np.asarray(list(spectrum), dtype=float)


def create_default_spectrometers(
    project_root: Optional[os.PathLike[str] | str] = None,
) -> Dict[str, BaseSpectrometer]:
    root = Path(project_root or DEFAULT_PROJECT_ROOT)
    return {
        "avantes": AvantesSpectrometer(),
        "nirquest": OceanOpticsSpectrometer(
            key="nirquest",
            label="IR NIRQuest",
            role="nirquest",
            project_root=root,
            simulated_wavelengths_nm=np.linspace(900.0, 1700.0, 512),
            simulation_scale=0.42,
        ),
        "uv": OceanOpticsSpectrometer(
            key="uv",
            label="UV",
            role="uv",
            project_root=root,
            simulated_wavelengths_nm=np.linspace(200.0, 450.0, 1024),
            simulation_scale=0.64,
        ),
    }
