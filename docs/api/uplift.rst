Uplift Module
=============

The uplift module provides tools for uplift modeling, including model training,
evaluation, and policy recommendation.

UpliftRegressorPipeline
-----------------------

.. autoclass:: multilift.uplift.UpliftRegressorPipeline
   :members:
   :show-inheritance:

UpliftClassifierPipeline
------------------------

.. autoclass:: multilift.uplift.UpliftClassifierPipeline
   :members:
   :show-inheritance:

Meta-Learners (Regression)
--------------------------

.. autoclass:: multilift.uplift.meta.SLearnerRegressor
   :members:
   :show-inheritance:

.. autoclass:: multilift.uplift.meta.TLearnerRegressor
   :members:
   :show-inheritance:

Meta-Learners (Classification)
------------------------------

.. autoclass:: multilift.uplift.meta.SLearnerClassifier
   :members:
   :show-inheritance:

.. autoclass:: multilift.uplift.meta.TLearnerClassifier
   :members:
   :show-inheritance:

TLearnerTuner
-------------

.. autoclass:: multilift.uplift.TLearnerTuner
   :members:
   :show-inheritance:

SLearnerTuner
-------------

.. autoclass:: multilift.uplift.tuner.SLearnerTuner
   :members:
   :show-inheritance:

TunerResult
-----------

.. autoclass:: multilift.uplift.TunerResult
   :members:
   :show-inheritance:

Evaluation Functions
--------------------

.. autofunction:: multilift.uplift.eval.compute_qini

.. autofunction:: multilift.uplift.eval.compute_qini_auc

.. autofunction:: multilift.uplift.eval.compute_best_uplift

.. autofunction:: multilift.uplift.eval.compute_best_uplift_among_treatments

.. autofunction:: multilift.uplift.eval.compute_binned_uplift

.. autofunction:: multilift.uplift.eval.plot_qini_curve

.. autofunction:: multilift.uplift.eval.plot_uplift_bins

Evaluator Classes
-----------------

.. autoclass:: multilift.uplift.eval.UpliftExploreEvaluator
   :members:
   :show-inheritance:

.. autoclass:: multilift.uplift.eval.UpliftExploitEvaluator
   :members:
   :show-inheritance:
