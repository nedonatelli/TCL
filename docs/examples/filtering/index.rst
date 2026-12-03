Filtering & Estimation
======================

Examples demonstrating Kalman filters, particle filters, smoothers, and static estimation.

.. toctree::
   :maxdepth: 1

   kalman_filter_comparison
   filter_uncertainty_visualization
   advanced_filters_comparison
   smoothers_information_filters
   particle_filters
   static_estimation

.. raw:: html

   <div class="plotly-container aspect-wide">
       <iframe class="plotly-iframe" src="../../_static/images/examples/kalman_filter_comparison.html"></iframe>
   </div>

**Kalman Filter Comparison**: KF, EKF and UKF trajectories, position errors and NEES on the same scenario.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`kalman_filter_comparison.py <../../../examples/kalman_filter_comparison.py>`
     - Compare Linear Kalman Filter, EKF, and UKF performance

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/filter_viz_tracking_ellipses.html"></iframe>
   </div>

**Filter Uncertainty Visualization**: Kalman filter estimates with their 2-sigma covariance ellipses.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`filter_uncertainty_visualization.py <../../../examples/filter_uncertainty_visualization.py>`
     - Visualize filter covariance ellipses and uncertainty propagation

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/advanced_filters_comparison.html"></iframe>
   </div>

**Advanced Filters**: constrained EKF, Gaussian sum filter and Rao-Blackwellized particle filter: trajectories, errors and estimated uncertainty.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`advanced_filters_comparison.py <../../../examples/advanced_filters_comparison.py>`
     - Constrained EKF, Gaussian Sum Filter, and Rao-Blackwellized Particle Filter

.. raw:: html

   <div class="plotly-container aspect-wide">
       <iframe class="plotly-iframe" src="../../_static/images/examples/smoothers_information_filters.html"></iframe>
   </div>

**RTS Smoother vs Kalman Filter**: the forward Kalman filter and the RTS smoother on the same 2D constant-velocity run.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`smoothers_information_filters.py <../../../examples/smoothers_information_filters.py>`
     - RTS smoother and information filter demonstrations

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/particle_resampling_comparison.html"></iframe>
   </div>

**Particle Resampling**: one particle set before and after multinomial, systematic and residual resampling.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`particle_filters.py <../../../examples/particle_filters.py>`
     - Bootstrap particle filter with different resampling methods

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/particle_nonlinear_tracking.html"></iframe>
   </div>

**Particle Filtering for Nonlinear Tracking**: a bootstrap particle filter tracking circular motion from range-bearing measurements, with its error and effective sample size.

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/static_ols.html"></iframe>
   </div>

**Static Estimation**: an ordinary least-squares line fit and its residuals.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`static_estimation.py <../../../examples/static_estimation.py>`
     - Weighted least squares, RANSAC, batch estimation
