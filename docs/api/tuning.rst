Tuning
======

.. module:: multilift.uplift.tuner

Randomized hyperparameter search scored on uplift. ``SLearnerTuner``, ``TLearnerTuner`` and
``TunerResult`` can also be imported from ``multilift.uplift``. See :doc:`/guide/tuning`.

Tuners
------

.. autoclass:: multilift.uplift.SLearnerTuner
   :members:
   :show-inheritance:

.. autoclass:: multilift.uplift.TLearnerTuner
   :members:
   :show-inheritance:

Results
-------

.. autoclass:: multilift.uplift.TunerResult
   :members:

Scorers
-------

.. autofunction:: multilift.uplift.tuner.qini_scorer

.. autofunction:: multilift.uplift.tuner.top_decile_scorer
