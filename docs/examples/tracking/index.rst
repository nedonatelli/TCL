Multi-Target Tracking
=====================

Examples demonstrating multi-target tracking, data association, and performance evaluation.

.. toctree::
   :maxdepth: 1

   multi_target_tracking
   tracking_3d
   tracking_containers
   assignment_algorithms
   performance_evaluation

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/multi_target_tracking.html"></iframe>
   </div>

**Multi-Target Tracking**: GNN multi-target tracker output against truth and measurements.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`multi_target_tracking.py <../../../examples/multi_target_tracking.py>`
     - GNN-based multi-target tracker with track management

.. raw:: html

   <div class="plotly-container aspect-square">
       <iframe class="plotly-iframe" src="../../_static/images/examples/tracking_3d_kalman.html"></iframe>
   </div>

**3D Target Tracking**: a 3D Kalman filter's estimate, position error and top view.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`tracking_3d.py <../../../examples/tracking_3d.py>`
     - Advanced 3D target tracking with range-azimuth-elevation measurements

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/tracking_containers.html"></iframe>
   </div>

**Track Spatial Distribution**: the sample track positions stored in the example's track containers.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`tracking_containers.py <../../../examples/tracking_containers.py>`
     - Track and measurement container data structures

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/assignment_algorithms.html"></iframe>
   </div>

**Assignment Algorithms**: a 2D assignment cost matrix with its optimal assignment.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`assignment_algorithms.py <../../../examples/assignment_algorithms.py>`
     - Hungarian, auction, GNN, JPDA, and Murty's k-best algorithms

.. raw:: html

   <div class="plotly-container aspect-wide">
       <iframe class="plotly-iframe" src="../../_static/images/examples/performance_evaluation.html"></iframe>
   </div>

**Performance Evaluation**: Monte Carlo RMSE, NEES and NIS, and the GNN tracker's OSPA over time.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`performance_evaluation.py <../../../examples/performance_evaluation.py>`
     - OSPA metric, NEES/NIS consistency, Monte Carlo evaluation
