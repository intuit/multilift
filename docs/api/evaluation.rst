Evaluation
==========

.. module:: multilift.uplift.eval

Qini curves, uplift by bin, business value and significance tests. ``compute_qini``,
``compute_qini_auc`` and ``compute_best_uplift`` can also be imported from
``multilift.uplift``. See :doc:`/guide/evaluation`.

Explore evaluator
-----------------

For randomized tests of the treatment arms.

.. autoclass:: multilift.uplift.eval.UpliftExploreEvaluator
   :members:
   :show-inheritance:

Exploit evaluator
-----------------

For randomized tests of a deployed policy against a control recipe.

.. autoclass:: multilift.uplift.eval.UpliftExploitEvaluator
   :members:
   :show-inheritance:

Functions
---------

.. autofunction:: multilift.uplift.eval.compute_qini

.. autofunction:: multilift.uplift.eval.compute_qini_auc

.. autofunction:: multilift.uplift.eval.compute_best_uplift

.. autofunction:: multilift.uplift.eval.compute_best_uplift_among_treatments

.. autofunction:: multilift.uplift.eval.compute_binned_uplift

.. autofunction:: multilift.uplift.eval.compute_ipw

.. autofunction:: multilift.uplift.eval.compute_pop_frac

.. autofunction:: multilift.uplift.eval.plot_qini_curve

.. autofunction:: multilift.uplift.eval.plot_uplift_bins
