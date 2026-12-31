Atmosphere
==========

Standard-atmosphere, thermosphere and ionosphere models for propagation
work, plus humidity conversions and the refraction suite: astronomical
refraction (Sinclair atmosphere, add/remove), the standard-exponential-model
radar refraction conversions (bistatic r-u-v ray tracing, bias
approximation, cubature variants), speed of sound, and (since v2.10.0)
NRLMSISE-00 itself, shipped as the vendored public-domain reference C
implementation compiled into ``pytcl.atmosphere._nrlmsise00_c`` with a
validated pure-Python fallback. v2.11.0 adds the Jacchia 1971 model
(``pytcl.atmosphere.jacchia``), completing the port of MATLAB's
``Atmosphere_and_Refraction`` models tracked in
:doc:`../matlab_parity_inventory`.

.. automodule:: pytcl.atmosphere
   :no-members:
   :no-undoc-members:

Atmospheric Models
------------------

US Standard Atmosphere 1976 and ISA density/temperature/pressure models, plus
the pressure-altitude, Mach and true-airspeed conversions built on them.

.. automodule:: pytcl.atmosphere.models
   :members:
   :undoc-members:
   :show-inheritance:

.. _thermosphere-model:

Thermosphere Model
------------------

Simplified barometric thermosphere density, temperature and composition
model with solar-activity and geomagnetic inputs. Not NRLMSISE-00: usable
above ~200 km (within ~2x of published NRLMSISE-00 values), up to 50x wrong
below ~86 km where ``us_standard_atmosphere_1976`` should be used. Limits
are documented in the module and pinned by validation tests (gh-79). For
the real model at any altitude, use :mod:`pytcl.atmosphere.nrlmsise00`.

.. automodule:: pytcl.atmosphere.thermosphere
   :members:
   :undoc-members:
   :show-inheritance:

Jacchia 1971
------------

The Jacchia 1971 reference atmosphere (90 km to 2500 km): exospheric
temperature from solar and geomagnetic activity, the empirical
temperature profile, and bi-polynomial densities with the semiannual,
geomagnetic, and seasonal-latitude corrections.

.. automodule:: pytcl.atmosphere.jacchia
   :members:
   :undoc-members:
   :show-inheritance:

NRLMSISE-00
-----------

The NRLMSISE-00 empirical atmosphere model: the vendored reference C
implementation (compiled at build time) with a machine-precision
pure-Python fallback.

.. automodule:: pytcl.atmosphere.nrlmsise00
   :members:
   :undoc-members:
   :show-inheritance:

Humidity and Dew Point
----------------------

.. automodule:: pytcl.atmosphere.humidity
   :members:
   :undoc-members:
   :show-inheritance:

Refractivity
------------

.. automodule:: pytcl.atmosphere.refraction
   :members:
   :undoc-members:
   :show-inheritance:

Ionosphere
----------

.. automodule:: pytcl.atmosphere.ionosphere
   :members:
   :undoc-members:
   :show-inheritance:

PyIRI legacy ionosphere model
-----------------------------

A port of PyIRI 0.1.7's legacy CCIR/URSI path, distributed under PyIRI's
MIT License rather than pytcl's public-domain dedication.

.. automodule:: pytcl.atmosphere.pyiri
   :members:
   :undoc-members:
   :show-inheritance:
