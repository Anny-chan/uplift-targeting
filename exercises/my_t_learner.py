"""Exercise 2: the two-model method (the "T-learner"), written by you.

Write the function `t_learner_scores` below.

Inputs:

    x_train          the features of the training users: an array with one row per user
    treated_train    1 if that user could be shown the ad, 0 for the control group
    outcome_train    1 if that user visited, 0 if not
    x_new            the features of the users you want scores for

What to return: one number per row of `x_new`, equal to

    (chance of a visit if the user can see the ad) - (chance of a visit if they cannot)

How:

    * Train one model only on the training users who could see the ad, and a second model only on
      the control users. The first predicts a visit from the features; so does the second.
    * Use scikit-learn's HistGradientBoostingClassifier(max_iter=50, random_state=0) for both
      (a new, separate one for each).
    * For every row of x_new, ask both models for the chance of a visit (predict_proba, second
      column) and subtract: ad model minus no-ad model.

Run the tests with:   pytest exercises -q
"""

from __future__ import annotations


def t_learner_scores(x_train, treated_train, outcome_train, x_new):
    raise NotImplementedError("Write this function (see the instructions at the top of this file).")
