Coordinate Systems & Navigation
===============================

Examples demonstrating coordinate systems, navigation, and geodesy.

.. toctree::
   :maxdepth: 1

   coordinate_systems
   coordinate_visualization
   ins_gnss_navigation
   navigation_geodesy

.. raw:: html

   <div class="plotly-container aspect-wide">
       <iframe class="plotly-iframe" src="../../_static/images/examples/coordinate_systems.html"></iframe>
   </div>

**Coordinate Conversions**: spherical coordinates converted to Cartesian.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`coordinate_systems.py <../../../examples/coordinate_systems.py>`
     - Coordinate conversions, rotations, and quaternions
   * - :download:`coordinate_visualization.py <../../../examples/coordinate_visualization.py>`
     - Interactive 3D visualizations of coordinate transforms

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/ins_gnss_navigation.html"></iframe>
   </div>

**INS/GNSS Navigation**: loosely coupled INS/GNSS estimate against truth and the GNSS fixes, with the filter's error bounds.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`ins_gnss_navigation.py <../../../examples/ins_gnss_navigation.py>`
     - INS/GNSS integration for navigation
   * - :download:`navigation_geodesy.py <../../../examples/navigation_geodesy.py>`
     - Geodetic calculations, frame conversions, waypoint navigation
