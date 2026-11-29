"""Exercise 1: the gain curve and the Qini score, written by you.

Write the function `gain_and_qini` below. Use only NumPy.

Inputs, all arrays with one entry per user (at least 1,000 users, and no two users have the same
score):

    score    a number for each user. Bigger means "show this person the ad first".
    treated  1 if the user could be shown the ad, 0 if they were kept aside as the control group.
    outcome  1 if the user visited the website, 0 if not.

What to return: a pair `(gain, qini)`.

`gain` is 101 numbers, one for each k = 0, 1, 2, ..., 100 (percent).

    gain[k] = "the extra visits the ad causes among the top k% of users"
            = (visit rate of the treated users there - visit rate of the control users there)
              * (number of users there)

    * Sort the users by score, biggest first. "The top k%" is the first cuts[k] users, where
      cuts = np.round(np.linspace(0, n, 101)).astype(int)    (n is the number of users).
    * gain[0] is 0.
    * If the top k% contains no treated users, or no control users, count that group's visit rate
      as 0.

`qini` is one number: the area between the gain curve and the straight line from (0, 0) to
(1, gain[100]), divided by gain[100]. The x axis runs from 0 to 1 in 101 equal steps. Use the
trapezoid rule.

Run the tests with:   pytest exercises -q
"""

from __future__ import annotations


def gain_and_qini(score, treated, outcome):
    raise NotImplementedError("Write this function (see the instructions at the top of this file).")
