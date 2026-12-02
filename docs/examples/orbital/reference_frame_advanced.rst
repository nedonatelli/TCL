Advanced Reference Frames
=========================

This example demonstrates advanced reference frame transformations including PEF (Pseudo-Earth Fixed) and SEZ (South-East-Zenith) frames for satellite tracking and Earth observation.

.. raw:: html

   <div class="plotly-container aspect-square">
       <iframe class="plotly-iframe" src="../../_static/images/examples/coord_viz_earth.html"></iframe>
   </div>

Overview
--------

Reference frame transformations are essential for:

- **Satellite tracking**: Ground station to satellite geometry
- **Radar observations**: Azimuth and elevation calculations
- **Navigation**: Inertial to Earth-fixed conversions
- **Astrometry**: Precise position measurements

Transformation Chain
--------------------

The complete transformation from inertial to Earth-fixed coordinates::

    GCRF (inertial)
        |
        v (precession)
    MOD (Mean of Date)
        |
        v (nutation)
    TOD (True of Date)
        |
        v (Earth rotation)
    PEF (Pseudo-Earth Fixed)
        |
        v (polar motion)
    ITRF (International Terrestrial Reference Frame)

**GCRF**: Geocentric Celestial Reference Frame (inertial)

**PEF**: Excludes polar motion, useful for intermediate calculations

**ITRF**: Standard Earth-fixed frame for geodetic coordinates

.. raw:: html

   <div class="plotly-container aspect-square">
       <iframe class="plotly-iframe" src="../../_static/images/examples/coord_viz_rotation_axes.html"></iframe>
   </div>

**Rotation Axes**: Each step in the transformation chain involves rotations about specific axes.

SEZ Frame
---------

The South-East-Zenith frame is horizon-relative:

**South (S)**: Points toward geographic south
**East (E)**: Points toward geographic east
**Zenith (Z)**: Points away from Earth center (up)

Applications:

- Radar and antenna azimuth/elevation
- Line-of-sight observations
- Ground station to satellite geometry
- Horizon crossing calculations

.. raw:: html

   <div class="plotly-container aspect-square">
       <iframe class="plotly-iframe" src="../../_static/images/examples/coord_viz_spherical.html"></iframe>
   </div>

**Spherical Coordinates**: The SEZ frame uses spherical coordinates (range, azimuth, elevation) for tracking applications.

Examples Demonstrated
---------------------

**PEF Intermediate Frame**
   - GCRF to PEF transformation
   - Polar motion effects (PEF vs ITRF)
   - Roundtrip verification

**SEZ Radar Observations**
   - Ground station coordinates
   - Satellite position in SEZ
   - Range, azimuth, elevation computation
   - Visibility determination

**LEO Satellite Tracking**
   - Circular 408 km, 51.6 deg orbit propagated for one day with
     ``kepler_propagate_state()`` (two-body, no perturbations)
   - GCRF to ITRF with ``gcrf_to_itrf()``, then ECEF to SEZ with ``ecef2sez()``
   - The highest pass over the station, sampled from rise to set
   - Elevation, azimuth (from north) and slant range against time, and a sky plot

**Earth Observation Geometry**
   - Multiple ground stations
   - Satellite visibility analysis
   - Observation feasibility

Code Highlights
---------------

The example demonstrates:

- GCRF to ITRF with ``gcrf_to_itrf()``
- GCRF to PEF with ``gcrf_to_pef()``
- Geodetic to SEZ with ``geodetic2sez()``, ECEF to SEZ with ``ecef2sez()``
- Two-body propagation with ``kepler_propagate_state()``
- Julian dates with ``cal_to_jd()`` and ``utc_to_tt()``
- Polar motion corrections

Source Code
-----------

.. literalinclude:: ../../../examples/reference_frame_advanced.py
   :language: python
   :linenos:

Running the Example
-------------------

.. code-block:: bash

   python examples/reference_frame_advanced.py

See Also
--------

- :doc:`../coordinates/coordinate_systems` - Basic coordinate transformations
- :doc:`../coordinates/coordinate_visualization` - 3D frame visualizations
- :doc:`ephemeris_demo` - Planetary positions
