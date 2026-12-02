High-Precision Ephemeris
========================

This example demonstrates using the JPL Development Ephemeris (DE) to compute high-precision positions of the Sun, Moon, and planets.

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/ephemeris_demo.html"></iframe>
   </div>

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/ephemeris_demo_sun_distance.html"></iframe>
   </div>

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/ephemeris_demo_moon_distance.html"></iframe>
   </div>

Overview
--------

Planetary ephemerides provide high-accuracy positions essential for:

- **Deep space navigation**: Spacecraft trajectory planning
- **Astronomy**: Telescope pointing and observation scheduling
- **Satellite operations**: Eclipse and conjunction predictions
- **Time systems**: Planetary aberration corrections

Units and Frames
----------------

``sun_position``, ``moon_position`` and ``planet_position`` return positions
in AU and velocities in AU/day in the ICRF, relative to the solar system
barycenter. The example forms geocentric vectors either as differences of
barycentric ones (``planet_position("earth", jd)``) or with the Moon's
``"earth_centered"`` frame.

The default kernel is DE440; ``DEEphemeris(version=...)`` also accepts
DE405, DE430 and DE432s. The example reads the DE440 coverage span from the
loaded kernel.

Examples Covered
----------------

**Sun Position**
   - The Sun's position and velocity relative to the barycenter
   - Earth-Sun distance over a year, with its minimum and maximum

**Moon Position**
   - Geocentric position and velocity
   - Earth-Moon distance over a month and over a year

**Planetary Positions**
   - All major planets: Mercury through Neptune
   - Heliocentric distance, ecliptic longitude and latitude

**Solar System Barycenter**
   - The Sun's offset from the barycenter
   - Jupiter's distance from the barycenter and from the Sun

**Reference Frames**
   - ICRF (default) and ecliptic frames for the geocentric Sun vector

**Time Scales**
   - TDB - TT and TCG - TT, and Greenwich mean sidereal time

Code Highlights
---------------

The example demonstrates:

- Sun position queries with ``sun_position()``
- Moon position queries with ``moon_position()``
- Planet positions with ``planet_position()``
- Barycenter calculations with ``barycenter_position()``
- Julian date conversions with ``jd_to_cal()``
- Kernel access with ``DEEphemeris()``

Source Code
-----------

.. literalinclude:: ../../../examples/ephemeris_demo.py
   :language: python
   :linenos:

Running the Example
-------------------

.. code-block:: bash

   python examples/ephemeris_demo.py

See Also
--------

- :doc:`orbital_mechanics` - Orbital propagation
- :doc:`relativity_demo` - Relativistic corrections
- :doc:`../coordinates/coordinate_systems` - Coordinate transformations
