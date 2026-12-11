Geophysical Models
==================

This example demonstrates gravity and magnetic field models essential for high-precision navigation, geodesy, and aerospace applications.

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/geophysical_gravity_latitude.html"></iframe>
   </div>

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/geophysical_gravity_altitude.html"></iframe>
   </div>

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/geophysical_tides.html"></iframe>
   </div>

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/geophysical_magnetic_field.html"></iframe>
   </div>

Overview
--------

Geophysical models are critical for:

- **Inertial navigation**: Gravity compensation in INS
- **Geodesy**: Height reference and surveying
- **Aerospace**: Satellite orbit determination
- **Geophysics**: Subsurface exploration

Gravity Models
--------------

**Normal Gravity (Somigliana)**
   - Gravity variation with latitude on the WGS84 ellipsoid
   - The example computes the equator-to-pole difference (about 5186 mGal)
   - Height dependence of the exact (closed-form) normal gravity in
     ``normal_gravity()``, including the surface free-air gradient

**WGS84 Normal Gravity and the J2 Model**
   - ``gravity_wgs84()`` returns the WGS84 normal gravity vector: along the
     ellipsoid normal on the surface, with a small north component above
     it where the normal plumb line curves
   - ``gravity_j2()`` uses only the J2 oblateness term
   - The example compares the two at the surface and with altitude

**Geoid Height**
   - ``geoid_height_j2()`` returns the J2 level surface relative to a sphere
     of radius *a*, not the geoid height above the ellipsoid
   - ``geoid_height()`` gives the geoid height above the WGS84 ellipsoid from
     EGM96 or EGM2008; the example uses EGM96 when its coefficient file is
     installed in the data directory and skips it otherwise

**Gravity Anomalies**
   - ``free_air_anomaly()`` usage: an example reading minus WGS84 normal
     gravity at the station height, for several heights

**Tidal Effects**
   - Solid Earth tide displacement (radial, north, east) and the tidal
     gravity correction over 24 hours, from a Modified Julian Date input

Magnetic Field Models
---------------------

**World Magnetic Model (WMM2025)**
   - ``wmm()`` defaults to WMM2025, valid 2025.0-2030.0
   - WMM2020 is used for the 2020-2024 secular-variation entries

**IGRF-14**
   - International Geomagnetic Reference Field
   - Default model for ``igrf()``, ``magnetic_north_pole()`` and
     ``dipole_moment()``

**Key Parameters**
   - Declination: angle between true and magnetic north
   - Inclination: dip angle of field lines
   - Total intensity: field strength in nT

**Computed Features**
   - The magnetic north pole, located with ``magnetic_north_pole()``
   - A point on the dip equator, found by root-finding the inclination
   - The weakest sea-level field on a 5-degree grid (the South Atlantic
     Anomaly region)
   - Secular variation of declination from 2020 to 2025

Code Highlights
---------------

The example demonstrates:

- Normal gravity with ``normal_gravity_somigliana()``
- WGS84 gravity with ``gravity_wgs84()``
- The J2 level surface with ``geoid_height_j2()`` and EGM96 geoid height
  with ``geoid_height()``
- Free-air anomaly with ``free_air_anomaly()``
- Solid Earth tides with ``solid_earth_tide_displacement()``
- Magnetic field with ``wmm()`` and ``igrf()``
- Magnetic declination with ``magnetic_declination()``
- Dipole moment with ``dipole_moment()``

Source Code
-----------

.. literalinclude:: ../../../examples/geophysical_models.py
   :language: python
   :linenos:

Running the Example
-------------------

.. code-block:: bash

   python examples/geophysical_models.py

See Also
--------

- :doc:`../coordinates/ins_gnss_navigation` - INS/GNSS integration
- :doc:`../coordinates/navigation_geodesy` - Geodetic calculations
- :doc:`magnetism_demo` - Magnetic field details
