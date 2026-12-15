Meta-learners
=============

.. module:: multilift.uplift.meta

The S- and T-learners that the pipelines fit. Use them directly to plug in another
scikit-learn-style base model; they take numeric arrays. See :doc:`/guide/concepts`.

Regression
----------

.. autoclass:: multilift.uplift.meta.SLearnerRegressor
   :members:
   :show-inheritance:

.. autoclass:: multilift.uplift.meta.TLearnerRegressor
   :members:
   :show-inheritance:

Classification
--------------

.. autoclass:: multilift.uplift.meta.SLearnerClassifier
   :members:
   :show-inheritance:

.. autoclass:: multilift.uplift.meta.TLearnerClassifier
   :members:
   :show-inheritance:
