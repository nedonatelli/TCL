Atmospheric Modeling
====================

This example evaluates the NRLMSISE-00 atmosphere model across altitude and under different solar and geomagnetic activity levels.

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/nrlmsise00_profiles.html"></iframe>
   </div>

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/thermosphere_density.html"></iframe>
   </div>

Overview
--------

Atmospheric density models are essential for:

- **LEO satellite operations**: Drag and orbit-decay prediction
- **Reentry analysis**: Vehicle heating and trajectory
- **Space weather effects**: Solar and geomagnetic activity impacts

Key Scenarios
-------------

**Quiet vs Storm**
   Total mass density and temperature profiles for quiet and
   geomagnetic-storm conditions, with the computed storm/quiet density
   ratio near 400 km.

**Density vs Altitude**
   Total mass density from the ground to 1000 km for quiet and active solar
   conditions, with the US Standard Atmosphere 1976 below 85 km.

**ISS Altitude**
   Density and temperature at 408 km as the solar flux (F10.7) varies.

**Temperature Profiles**
   Temperature against altitude for several solar activity levels.

**Composition**
   Species number densities against altitude, and the transition from
   molecular (N2, O2) to atomic species with increasing altitude.

Models Covered
--------------

**NRLMSISE-00**
   - Empirical per-species model with solar-activity (F10.7) and
     geomagnetic (Ap) inputs
   - The reference C implementation, compiled into pytcl (v2.10.0)

**US Standard Atmosphere 1976**
   - Reference atmosphere up to 85 km
   - Useful for comparison and validation

Code Highlights
---------------

The example demonstrates:

- Density profiles across altitude with ``nrlmsise00``
- Species composition (N2, O2, O, He, H, Ar, N) vs altitude
- Temperature profiles under various solar activity levels
- Solar flux (F10.7) effects on ISS-altitude conditions
- Comparison with US Standard Atmosphere 1976

Source Code
-----------

.. literalinclude:: ../../../examples/atmospheric_modeling.py
   :language: python
   :linenos:

Running the Example
-------------------

.. code-block:: bash

   python examples/atmospheric_modeling.py

See Also
--------

- :doc:`../orbital/orbital_mechanics` - Orbital propagation
- :doc:`../orbital/relativity_demo` - Relativistic corrections
- :doc:`../orbital/ephemeris_demo` - Planetary positions
