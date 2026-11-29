# How it works, in plain words

This is the long version of the five lines in the README. You can read it top to bottom in ten minutes.

## The problem: four kinds of people

Say a shop sends a discount ad. For any one person, one of four things is true:

| Kind of person | Visits if they see the ad | Visits if they do not | Is the ad worth showing? |
|---|---|---|---|
| **Persuadable** | yes | no | Yes. This is the person the ad changes. |
| **Sure thing** | yes | yes | No. They come anyway, so the ad is wasted. |
| **Lost cause** | no | no | No. Nothing changes. |
| **Sleeping dog** | no | yes | No, and it hurts: the ad puts them off. |

The usual plan ("show it to the people most likely to visit") picks the sure things first, because they are the most likely to visit. That is exactly the wrong group.

The catch: for one person we only ever see one of the two columns. A person either sees the ad or does not. So nobody can be labelled "persuadable" directly. The labels have to be estimated.

## The experiment makes it possible

In the Criteo data, a random group of users could be shown the ads (the "treatment" group, about 85%) and a random group could not (the "control" group, about 15%). Because the groups were chosen by chance, they are alike in every way except the ad. So **any difference in what the two groups do was caused by the ad**.

That works for groups, not for single people. The trick is to put people into groups that are alike on their features, and compare treatment and control inside each group.

## Uplift

For a person with a given set of features, **uplift** is:

> (chance they visit if they can see the ad) − (chance they visit if they cannot)

A persuadable has a big uplift. A sure thing has about zero. A sleeping dog has a negative one. The job of every method here is to give each person an uplift score so the people can be put in order, biggest first.

## The four methods

All four use the same building block: a gradient-boosted tree model (`HistGradientBoosting` from scikit-learn) with settings fixed in advance. They differ only in how they use it.

1. **Likely visitors (the shortcut).** Train one model on the people who could see the ad, to predict who visits. Rank people by that. It never looks at the control group, so it cannot tell "visits because of the ad" from "would have visited anyway".
2. **Two models (the T-learner).** Train one model on the treatment group and one on the control group. For a person, ask both: "what is your chance of visiting?" The uplift score is the first answer minus the second.
3. **One model (the S-learner).** Train a single model on everyone, and give it "could see the ad: yes/no" as one more input. The uplift score is its answer with the flag set to yes minus its answer with the flag set to no.
4. **Cross models (the X-learner).** Starts like two models. Then it works out, for every real person, a rough estimate of their personal gain, and trains two more models to predict those gains. The final score blends the two, weighted by how big the treatment group is. It was made for tests like this one, where one group is much bigger than the other.

### A worked example for the two-model method

Two people, Asha and Ben. The model trained on the treatment group says:

- Asha would visit with probability **0.30** if she could see the ad. Ben: **0.60**.

The model trained on the control group says:

- Asha would visit with probability **0.10** without the ad. Ben: **0.58**.

| | With ad | Without ad | Uplift |
|---|---|---|---|
| Asha | 0.30 | 0.10 | **+0.20** |
| Ben | 0.60 | 0.58 | **+0.02** |

The shortcut ranks Ben first (0.60 is bigger than 0.30). The two-model method ranks Asha first, and that is right: the ad barely changes Ben.

## How good is a ranking? The gain curve and the Qini score

Put the test users in a line, the method's top pick first. Now walk down the line. After the first 10% of people, ask: **if only those people had been shown the ad, how many extra visits would that have caused?**

We can answer it from the experiment. Among those 10%, compare the visit rate of the ones who could see the ad with the visit rate of the ones who could not, and multiply the difference by the number of people. Do that for 1%, 2%, ... 100% and draw it: that is the **gain curve**.

Here is a tiny example, three steps of 20 people each (10 who could see the ad and 10 who could not, in each step):

| After | Visit rate with ad | Visit rate without | Extra visits |
|---|---|---|---|
| First 20 people | 5 of 10 = 0.50 | 1 of 10 = 0.10 | (0.50 − 0.10) × 20 = **8** |
| First 40 | 8 of 20 = 0.40 | 3 of 20 = 0.15 | (0.40 − 0.15) × 40 = **10** |
| All 60 | 9 of 30 = 0.300 | 4 of 30 = 0.133 | (0.300 − 0.133) × 60 = **10** |

Showing the ad to everyone gives 10 extra visits in total. The ranking found 8 of those 10 in the first third of the people. Picking at random would find a third of them (about 3.3). That gap is the whole point.

- A ranking that knows nothing follows the **straight line** from 0 to the total.
- A good ranking bends **above** the line, because it finds the people with the big effects first.
- The **Qini score** is the area between the curve and the straight line, divided by the total effect. It is 0 for no skill and higher for better. In the example above it is 0.27.

Why divide by the total? So scores can be compared across outcomes and datasets. (A fair warning: if the ad has no overall effect at all, the total is near zero and the ratio is meaningless. That is why the page shows 95% ranges and the shuffled-flag check.)

## Where the 95% ranges come from

If a different random set of users had ended up in the test group, the numbers would be a little different. To see how much, the code does a **bootstrap**: it redraws the test users many times (each user is counted 0, 1, 2, ... times, at random), recomputes everything each time, and takes the range that holds 95% of the answers. It does this 500 times. All four methods are scored on the *same* redraws, so when the page says one method is better than another, the comparison is fair.

What the ranges do **not** cover: the randomness inside the model training, and the luck of which users went into train, valid or test. For that, the whole experiment is repeated with three different random cuts (the seeds), and the table "Seed 2026 / 2027 / 2028" on the page shows how much the answer moves.

## The shuffled-flag check

To check that the scoring itself is not fooled, the ad flags are shuffled among the test users, 20 times. After shuffling, the ad did nothing to anyone, by construction. A fair scoring must then find a Qini score of about 0, even for a ranking that is excellent on the real flags. If the scoring found "skill" in shuffled noise, none of its other results could be believed.

## Are the two groups really alike? The weighted re-check

The whole method rests on one thing: apart from the ad, the two groups are the same kind of people. So before any model is trained, the project checks this in two ways. For each of the 12 features it compares the average of the two groups (in units of the feature's spread). And it asks a model to guess, from the features alone, who was in the ad group. In a perfect experiment the averages match and the guess is no better than a coin flip (a score of 0.5).

In the real file the groups are *almost* alike, not perfectly: a few features differ a little, and the model guesses slightly better than a coin flip. The page shows exactly how much. A small gap like this probably changes little, but "probably" is not a result, so everything is scored a second time with **weights**.

How the weights work: the model's guess says how likely each user was to land in the group they actually landed in. A user in the control group who looks like the typical ad-group user is unusual, so they stand for more people like them, and they count a bit more. A user whose group was the likely one counts a bit less. If the groups were perfectly alike, every weight would be about 1 and nothing would change. A made-up experiment that *is* unfair shows the idea: there the plain comparison nearly doubles the ad's effect, and the weights bring it back to the truth (this is one of the tests).

The weighted scores are a check, not the result. The page says whether the order of the methods and the winner's lead over the shortcut survive the weights. The rule for "survive" was written down before the full run (`docs/DECISIONS.md`, section 14). Weights can only correct for differences the 12 features show, nothing else.

## Three ways this kind of project goes wrong, and what stops each one

1. **Peeking at the test users.** Models learn on 60% of the users; the winning method is chosen on a separate 20%; the last 20% is scored once. A test fails if any test user reaches a model, and another test proves the alarm works by leaking test users on purpose.
2. **Using something that is only known after the ad.** The data has an `exposure` column: did the user really see the ad. It depends on who was persuaded, so a model that uses it looks brilliant and is useless. It is never used. A test replaces it with random noise and checks that every number stays exactly the same.
3. **An experiment that was not random.** Everything above rests on the two groups being alike before the ad. So before any model is trained, the two groups are compared on every feature. If they differ a lot, nothing runs. If they differ a little, the page says so and the scores are re-checked with weights (see the section above).

## Reading the page

- The **ranked audience strip** shows the people in ten equal groups, in the order of the winning method. Each box says how many extra visits the ad caused, per 1,000 people, in that group. A good ranking has big numbers on the left and small ones on the right.
- The **slider** chooses what share of the audience gets the ad. The two big numbers compare the method with picking at random.
- **"What is it worth?"** lets you set what an extra visit is worth, in units of what one ad costs, and shows how much you would gain for each share of the audience. At a price where showing everyone just breaks even, random picking earns nothing, and a good ranking still earns something. That is the business case for uplift.
