Relativistic Effects
====================

This example demonstrates relativistic corrections for precision applications.

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/relativity_demo.html"></iframe>
   </div>

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/relativity_time_dilation.html"></iframe>
   </div>

Overview
--------

Relativistic effects are significant for:

- **GNSS timing**: Satellite clock corrections
- **Deep space navigation**: Signal propagation delays
- **Precision timing**: Gravitational time dilation
- **Ranging**: Shapiro range corrections

Effects Covered
---------------

**Satellite Clock Rates**
   - A clock in a higher orbit sits in a weaker gravitational potential and
     runs fast relative to a ground clock
   - Its orbital speed makes it run slow
   - The script computes both terms, and their net, for a GPS orbit relative
     to a clock on the equator, and plots them against altitude

**Perihelion Precession**
   - General-relativistic advance of Mercury's perihelion, converted to
     arcseconds per century with the Keplerian orbital period

**Shapiro Delay**
   - Extra light time for a signal passing close to the Sun
   - Computed at superior conjunction for a ray grazing the solar limb, and
     for larger closest-approach distances

**Geodetic and Lense-Thirring Precession**
   - Geodetic (de Sitter) precession of the spin axis of a gyroscope in
     several Earth orbits, and of the Earth-Moon orbit in the Sun's field
   - Lense-Thirring (frame-dragging) nodal precession of a LAGEOS-like orbit

Code Highlights
---------------

The example demonstrates:

- Clock rates with ``proper_time_rate()`` and ``gravitational_time_dilation()``
- Perihelion advance with ``schwarzschild_precession_per_orbit()``
- Shapiro delay with ``shapiro_delay()`` and ``relativistic_range_correction()``
- Geodetic precession with ``geodetic_precession()``
- Frame dragging with ``lense_thirring_precession()``

Source Code
-----------

.. literalinclude:: ../../../examples/relativity_demo.py
   :language: python
   :linenos:

Running the Example
-------------------

.. code-block:: bash

   python examples/relativity_demo.py

See Also
--------

- :doc:`orbital_mechanics` - Orbital propagation
- :doc:`ephemeris_demo` - Planetary positions
- :doc:`../coordinates/ins_gnss_navigation` - GNSS applications
