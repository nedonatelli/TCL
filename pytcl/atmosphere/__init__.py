"""
Atmospheric models for tracking applications.

This module provides standard atmosphere models used for computing
temperature, pressure, density, and other properties at various altitudes.

Submodules
----------
models : Standard atmosphere models (US76, ISA)
ionosphere : Ionospheric models for GPS/GNSS corrections
humidity : Humidity conversions and dew-point calculations
refraction : Atmospheric refractivity helpers
"""

from pytcl.atmosphere.humidity import (
    H2O_MOLAR_MASS,
    abs_humid_to_number_density,
    abs_humid_to_rel_humid,
    abs_humid_to_spec_humid,
    dew_point_pressure,
    dew_point_temperature,
    number_density_to_abs_humid,
    rel_humid_to_abs_humid,
    rel_humid_to_spec_humid,
    spec_humid_to_abs_humid,
    spec_humid_to_rel_humid,
)
from pytcl.atmosphere.ionosphere import (
    DEFAULT_KLOBUCHAR,
    F_L1,
    F_L2,
    IonosphereState,
    KlobucharCoefficients,
    dual_frequency_tec,
    ionospheric_delay_from_tec,
    klobuchar_delay,
    magnetic_latitude,
    scintillation_index,
    simple_iri,
)
from pytcl.atmosphere.jacchia import (
    JacchiaState,
    jacchia_atmos_param,
)
from pytcl.atmosphere.models import (
    G0,  # Constants
    GAMMA,
    P0,
    RHO0,
    STANDARD_SPEED_OF_SOUND,
    T0,
    AtmosphereState,
    R,
    altitude_from_pressure,
    isa_atmosphere,
    mach_number,
    speed_of_sound_cramer,
    speed_of_sound_gas_table,
    speed_of_sound_ideal_gas,
    true_airspeed_from_mach,
    us_standard_atmosphere_1976,
)
from pytcl.atmosphere.nrlmsise00 import (
    NRLMSISEOutput,
    nrlmsise00,
    nrlmsise00_alt_for_pressure,
    nrlmsise00_gas_temp,
    nrlmsise00_pressure_altitude,
    uses_compiled_backend,
)
from pytcl.atmosphere.pyiri import (
    ELayer,
    EsLayer,
    F1Layer,
    F2Layer,
    PyIRIParameters,
    pyiri_parameters,
)
from pytcl.atmosphere.refraction import (
    AstroRefParams,
    AstroRefractionResult,
    CubatureConversionResult,
    ExpDecayConstResult,
    RuvStdRefracResult,
    SinclairAtmosResult,
    StdRefracBiasResult,
    add_astro_refraction,
    approx_refractivity,
    atmos_exp_decay_const,
    cart2ruv_std_refrac,
    cart2ruv_std_refrac_cubature,
    reduce_std_refrac_to_sphere,
    remove_astro_refraction,
    ruv2cart_std_refrac,
    ruv2cart_std_refrac_cubature,
    simple_astro_ref_params,
    sinclair_atmosphere,
    std_refrac_bias_approx,
)
from pytcl.atmosphere.thermosphere import (
    F107Index,
    SimplifiedThermosphere,
    ThermosphereState,
    simplified_thermosphere,
)

__all__ = [
    "NRLMSISEOutput",
    "nrlmsise00",
    "nrlmsise00_alt_for_pressure",
    "nrlmsise00_gas_temp",
    "nrlmsise00_pressure_altitude",
    "uses_compiled_backend",
    # Atmosphere state and models
    "AtmosphereState",
    "us_standard_atmosphere_1976",
    "isa_atmosphere",
    "altitude_from_pressure",
    "mach_number",
    "true_airspeed_from_mach",
    "STANDARD_SPEED_OF_SOUND",
    "speed_of_sound_cramer",
    "speed_of_sound_gas_table",
    "speed_of_sound_ideal_gas",
    # Simplified thermosphere model (see gh-79 for its accuracy envelope)
    "SimplifiedThermosphere",
    "ThermosphereState",
    "F107Index",
    "JacchiaState",
    "jacchia_atmos_param",
    "simplified_thermosphere",
    # Atmosphere constants
    "T0",
    "P0",
    "RHO0",
    "G0",
    "R",
    "GAMMA",
    # Ionosphere
    "IonosphereState",
    "KlobucharCoefficients",
    "DEFAULT_KLOBUCHAR",
    "klobuchar_delay",
    "dual_frequency_tec",
    "ionospheric_delay_from_tec",
    "simple_iri",
    "PyIRIParameters",
    "F2Layer",
    "F1Layer",
    "ELayer",
    "EsLayer",
    "pyiri_parameters",
    "magnetic_latitude",
    "scintillation_index",
    "F_L1",
    "F_L2",
    # Humidity and dew point
    "H2O_MOLAR_MASS",
    "abs_humid_to_number_density",
    "abs_humid_to_rel_humid",
    "abs_humid_to_spec_humid",
    "dew_point_pressure",
    "dew_point_temperature",
    "number_density_to_abs_humid",
    "rel_humid_to_abs_humid",
    "rel_humid_to_spec_humid",
    "spec_humid_to_abs_humid",
    "spec_humid_to_rel_humid",
    # Refractivity and astronomical refraction
    "ExpDecayConstResult",
    "approx_refractivity",
    "atmos_exp_decay_const",
    "AstroRefParams",
    "AstroRefractionResult",
    "SinclairAtmosResult",
    "add_astro_refraction",
    "remove_astro_refraction",
    "simple_astro_ref_params",
    "sinclair_atmosphere",
    # Standard exponential model (radar refraction)
    "CubatureConversionResult",
    "RuvStdRefracResult",
    "StdRefracBiasResult",
    "cart2ruv_std_refrac",
    "cart2ruv_std_refrac_cubature",
    "reduce_std_refrac_to_sphere",
    "ruv2cart_std_refrac",
    "ruv2cart_std_refrac_cubature",
    "std_refrac_bias_approx",
]
