INS/GNSS Navigation
===================

This example demonstrates Inertial Navigation System (INS) and GNSS integration.

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/navigation_trajectory.html"></iframe>
   </div>

Overview
--------

INS/GNSS integration combines:

- **INS**: High-rate, smooth navigation with drift
- **GNSS**: Accurate but noisy absolute position
- **Integration**: Best of both systems

Key Concepts
------------

- **Strapdown mechanization**: Integrating IMU measurements
- **Error state**: Modeling INS drift
- **Loosely coupled**: GNSS position and velocity updates (demonstrated here)
- **Tightly coupled**: GNSS pseudorange updates (not demonstrated in this script)

INS Mechanization
-----------------

Strapdown INS integrates:

1. **Accelerometers**: Specific force measurements
2. **Gyroscopes**: Angular rate measurements
3. **Attitude update**: Quaternion integration
4. **Velocity update**: Transform and integrate acceleration
5. **Position update**: Integrate velocity

Error Sources
-------------

- **Gyro bias**: Causes heading drift
- **Accelerometer bias**: Causes position drift
- **Scale factor errors**: Proportional errors
- **Coning/sculling**: Integration errors

Code Highlights
---------------

The example demonstrates:

- INS state initialization with ``initialize_ins_state()`` and
  ``initialize_ins_gnss()``
- Strapdown mechanization with ``mechanize_ins_ned()``
- Loosely-coupled integration with ``loose_coupled_predict()`` and
  ``loose_coupled_update()`` over 60 s of a simulated constant-velocity
  flight: the IMU readings are generated from the truth motion plus noise,
  and each GNSS fix is truth plus noise
- GNSS position covariance supplied in the error-state units
  ``[rad^2, rad^2, m^2]`` via ``position_std_to_error_state_units()``, and the
  filter's position std converted back to meters for reporting
- A plot of the truth track, GNSS fixes and INS/GNSS estimate, alongside the
  filter's horizontal error against its horizontal DRMS and its vertical
  error against its vertical 1-sigma

Source Code
-----------

.. literalinclude:: ../../../examples/ins_gnss_navigation.py
   :language: python
   :linenos:

Running the Example
-------------------

.. code-block:: bash

   python examples/ins_gnss_navigation.py

See Also
--------

- :doc:`navigation_geodesy` - Geodetic calculations
- :doc:`coordinate_systems` - Coordinate transformations
- :doc:`../filtering/kalman_filter_comparison` - Filter for integration
