"""
AeroTwin 3D domain and thermal configuration.

Spatial bounds and material constants are intentionally unset until the
actual turbine-blade CAD model and material are confirmed.

Units: coordinates m, time s, temperature K, k W/(m K),
rho kg/m^3, cp J/(kg K), alpha m^2/s.
"""

from typing import Dict, Optional, TypedDict


class AxisBounds(TypedDict):
    min: Optional[float]
    max: Optional[float]


# Fill from the axis-aligned bounding box of the actual CAD model.
# Convert CAD dimensions to metres. None means not yet measured.
DOMAIN_BOUNDS_M: Dict[str, AxisBounds] = {
    "x": {"min": None, "max": None},
    "y": {"min": None, "max": None},
    "z": {"min": None, "max": None},
}

COORDINATE_FRAME = "CAD global Cartesian frame"
LENGTH_UNIT = "m"
DOMAIN_GEOMETRY_SOURCE: Optional[str] = None  # e.g. "geometry/turbine_blade.step"

# Required time horizon
TIME_START_S = 0.0
TIME_END_S = 10.0
TIME_UNIT = "s"

# Fill only from verified material data for the selected alloy/temperature range.
MATERIAL_NAME: Optional[str] = None
THERMAL_CONDUCTIVITY_W_MK: Optional[float] = None
DENSITY_KG_M3: Optional[float] = None
SPECIFIC_HEAT_J_KG_K: Optional[float] = None

# Derived from k / (rho * cp); remains None until material data are supplied.
THERMAL_DIFFUSIVITY_M2_S: Optional[float] = None

# Dataset v0.3 Inconel 718-like temperature-dependent material & scaling constants
# k(T) = V03_K0 + V03_K1 * (T - 300) W/(m K)
# cp(T) = V03_CP0 + V03_CP1 * (T - 300) J/(kg K)
V03_MATERIAL_NAME = "Inconel 718-like (Dataset v0.3)"
V03_K0 = 11.4
V03_K1 = 0.016
V03_CP0 = 435.0
V03_CP1 = 0.20
V03_RHO = 8190.0
V03_L_REF_M = 0.01
V03_T_REF_S = 10.0
V03_T_BASE_K = 300.0
V03_T_SCALE_K = 1000.0


def k_of_T(temp_k: float) -> float:
    """Dataset v0.3 temperature-dependent thermal conductivity k(T) in W/(m K)."""
    return V03_K0 + V03_K1 * (temp_k - V03_T_BASE_K)


def cp_of_T(temp_k: float) -> float:
    """Dataset v0.3 temperature-dependent specific heat cp(T) in J/(kg K)."""
    return V03_CP0 + V03_CP1 * (temp_k - V03_T_BASE_K)


def calculate_thermal_diffusivity(
    conductivity_w_mk: float,
    density_kg_m3: float,
    specific_heat_j_kg_k: float,
) -> float:
    """Calculate alpha = k / (rho * cp), in m^2/s."""
    if conductivity_w_mk <= 0 or density_kg_m3 <= 0 or specific_heat_j_kg_k <= 0:
        raise ValueError("k, rho and cp must all be positive.")
    return conductivity_w_mk / (density_kg_m3 * specific_heat_j_kg_k)


def get_thermal_diffusivity() -> float:
    """Return configured alpha, or calculate it from k, rho and cp."""
    if THERMAL_DIFFUSIVITY_M2_S is not None:
        if THERMAL_DIFFUSIVITY_M2_S <= 0:
            raise ValueError("THERMAL_DIFFUSIVITY_M2_S must be positive.")
        return THERMAL_DIFFUSIVITY_M2_S

    values = (
        THERMAL_CONDUCTIVITY_W_MK,
        DENSITY_KG_M3,
        SPECIFIC_HEAT_J_KG_K,
    )
    if any(value is None for value in values):
        raise ValueError(
            "Material data missing: set k, rho and cp from the confirmed "
            "blade material source before calculating alpha."
        )

    return calculate_thermal_diffusivity(
        THERMAL_CONDUCTIVITY_W_MK,  # type: ignore[arg-type]
        DENSITY_KG_M3,  # type: ignore[arg-type]
        SPECIFIC_HEAT_J_KG_K,  # type: ignore[arg-type]
    )


def validate_spatial_bounds() -> None:
    """Validate all six bounds after entering the CAD bounding box."""
    missing = [
        f"{axis}.{side}"
        for axis, bounds in DOMAIN_BOUNDS_M.items()
        for side in ("min", "max")
        if bounds[side] is None
    ]
    if missing:
        raise ValueError(
            "CAD bounds are not finalized. Set these values in metres: "
            + ", ".join(missing)
        )

    for axis, bounds in DOMAIN_BOUNDS_M.items():
        lower, upper = bounds["min"], bounds["max"]
        if lower is not None and upper is not None and upper <= lower:
            raise ValueError(f"Invalid {axis} bounds: max must be greater than min.")


def validate_time_domain() -> None:
    """Validate the configured simulation time interval."""
    if TIME_START_S < 0 or TIME_END_S <= TIME_START_S:
        raise ValueError("Invalid time interval: require 0 <= start < end.")


def validate_configuration(require_physical_values: bool = True) -> None:
    """Validate time settings and, optionally, CAD/material settings."""
    validate_time_domain()
    if require_physical_values:
        validate_spatial_bounds()
        get_thermal_diffusivity()


if __name__ == "__main__":
    print("AeroTwin domain configuration")
    print(f"Time interval: [{TIME_START_S}, {TIME_END_S}] {TIME_UNIT}")
    print(f"Coordinate frame: {COORDINATE_FRAME}")
    print(f"Spatial bounds (m): {DOMAIN_BOUNDS_M}")
    try:
        validate_configuration()
    except ValueError as exc:
        print(f"Not finalized yet: {exc}")
    else:
        print(f"Thermal diffusivity: {get_thermal_diffusivity():.6e} m^2/s")
