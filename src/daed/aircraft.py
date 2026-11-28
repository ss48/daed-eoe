"""AIR8 battery, energy and operating-envelope parameters.

Energy model from Sadeghi Esfahlani et al., Drones 2025, 9, 664, Eqs (31)-(34);
operating envelope from the AIR6 Systems AIR8 datasheet (March 2025).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["BatterySpec", "PowerModel", "FlightEnvelope", "AIR8_BATTERY", "AIR8_POWER", "AIR8_ENVELOPE"]


@dataclass(frozen=True)
class BatterySpec:
    """Pack energy and temperature derating (Eqs 31-33). 12S Li-ion, 3.7 V, 30 Ah."""

    series_cells: int = 12
    nominal_cell_voltage_v: float = 3.7
    capacity_ah: float = 30.0
    usable_dod: float = 0.8
    reference_temp_c: float = 25.0
    temp_slope_per_c: float = 0.004
    temp_factor_min: float = 0.70
    temp_factor_max: float = 1.02

    @property
    def nominal_energy_wh(self) -> float:
        """E_nom = Ns * V_nom * C (1,332 Wh)."""
        return self.series_cells * self.nominal_cell_voltage_v * self.capacity_ah

    def temperature_factor(self, temp_c: float, envelope: "FlightEnvelope | None" = None) -> float:
        """f_T(T) = clip(1 - k_T (T_ref - T), f_min, f_max), with T clamped to the envelope if given."""
        t = temp_c
        if envelope is not None:
            t = min(max(t, envelope.min_temp_c), envelope.max_temp_c)
        raw = 1.0 - self.temp_slope_per_c * (self.reference_temp_c - t)
        return min(max(raw, self.temp_factor_min), self.temp_factor_max)

    def usable_energy_wh(self, temp_c: float, envelope: "FlightEnvelope | None" = None) -> float:
        """E_use(T) = DoD * E_nom * f_T(T)."""
        return self.usable_dod * self.nominal_energy_wh * self.temperature_factor(temp_c, envelope)


@dataclass(frozen=True)
class PowerModel:
    """Energy per km, affine in payload mass: E_km(m) = E0 + k_m * m (Eq 34)."""

    base_wh_per_km: float = 20.0
    payload_wh_per_km_per_kg: float = 2.0

    def energy_per_km(self, payload_kg: float) -> float:
        if payload_kg < 0:
            raise ValueError(f"payload_kg must be >= 0, got {payload_kg}")
        return self.base_wh_per_km + self.payload_wh_per_km_per_kg * payload_kg


@dataclass(frozen=True)
class FlightEnvelope:
    """Manufacturer operating limits (AIR8 datasheet)."""

    min_temp_c: float = -10.0
    max_temp_c: float = 50.0
    max_wind_kmh: float = 60.0
    max_speed_kmh: float = 90.0
    max_altitude_m_asl: float = 4000.0
    max_payload_kg: float = 10.0


AIR8_BATTERY = BatterySpec()
AIR8_POWER = PowerModel()
AIR8_ENVELOPE = FlightEnvelope()
