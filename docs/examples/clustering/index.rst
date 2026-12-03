Clustering & Data Structures
============================

Examples demonstrating Gaussian mixtures, clustering algorithms, and spatial data structures.

.. toctree::
   :maxdepth: 1

   gaussian_mixtures
   spatial_data_structures

.. raw:: html

   <div class="plotly-container aspect-wide">
       <iframe class="plotly-iframe" src="../../_static/images/examples/gaussian_kmeans.html"></iframe>
   </div>

**K-Means Clustering**: k-means clusters against the ground-truth clusters they were drawn from.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`gaussian_mixtures.py <../../../examples/gaussian_mixtures.py>`
     - Gaussian mixture operations, K-means, DBSCAN, hierarchical clustering

.. raw:: html

   <div class="plotly-container">
       <iframe class="plotly-iframe" src="../../_static/images/examples/spatial_kdtree.html"></iframe>
   </div>

**K-D Tree Queries**: k-nearest-neighbor query on a k-d tree, with the neighbors it returns.

.. list-table::
   :widths: 30 70
   :header-rows: 0

   * - :download:`spatial_data_structures.py <../../../examples/spatial_data_structures.py>`
     - KD-trees and R-trees for efficient spatial queries
