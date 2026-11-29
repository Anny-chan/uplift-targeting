Run on 13,979,592 users. Test group: 2,795,918 users the models never saw. Settings 96eeba1cde32. Ranges are 95% bootstrap ranges.

### Website visit

Showing the ad changed the visits rate from 3.820% (control, 2,096,937 users) to 4.854% (could see the ad, 11,882,655 users): **+10.34 visits per 1,000 users** (95% range +10.06 to +10.63).

Winner on the validation users: **One model**.

Winner minus the shortcut (Likely visitors), Qini score on the test users: +0.022 (+0.012 to +0.035).

Re-check with weights that even out small gaps between the ad group and the control group (test users): average effect +7.80 (+7.16 to +8.51) visits per 1,000 users, against +10.34 without weights; winner minus the shortcut, Qini score +0.023 (+0.010 to +0.040); methods in the same order: no; conclusions hold: no.

| Method | Qini score | Share of all extra visits found in the top 0.2 | Extra visits per 1,000 shown the ad, top 10% | Extra visits per 1,000 shown the ad, top 20% | Extra visits per 1,000 shown the ad, top 30% |
|---|---|---|---|---|---|
| Random order | 0 | 20% | 10.3 | 10.3 | 10.3 |
| Likely visitors | 0.346 (0.334 to 0.356) | 73 (70 to 76)% | 49.9 (45.2 to 54.8) | 37.9 (35.1 to 41.0) | 29.3 (27.5 to 31.6) |
| One model (winner) | 0.368 (0.355 to 0.384) | 76 (73 to 79)% | 67.1 (63.1 to 71.3) | 39.3 (36.7 to 42.3) | 29.1 (27.4 to 31.3) |
| Two models | 0.372 (0.351 to 0.401) | 78 (75 to 81)% | 60.6 (56.5 to 65.2) | 40.2 (37.8 to 42.8) | 30.2 (28.6 to 32.1) |
| Cross models | 0.364 (0.350 to 0.380) | 76 (73 to 79)% | 66.8 (63.1 to 71.5) | 39.5 (37.0 to 42.5) | 29.2 (27.4 to 31.3) |

Shuffled-flag check (Qini score with the ad flags shuffled; should be near 0):

- Likely visitors: shuffled +0.003 (largest 0.028) vs real 0.346
- One model: shuffled +0.005 (largest 0.022) vs real 0.368
- Two models: shuffled +0.003 (largest 0.019) vs real 0.372
- Cross models: shuffled +0.003 (largest 0.027) vs real 0.364

Repeated with 3 different random cuts (seeds 2026, 2027, 2028); winners: One model, One model, One model.

### Purchase

Showing the ad changed the purchases rate from 0.194% (control, 2,096,937 users) to 0.309% (could see the ad, 11,882,655 users): **+1.15 purchases per 1,000 users** (95% range +1.08 to +1.22).

Winner on the validation users: **Likely buyers**.

Re-check with weights that even out small gaps between the ad group and the control group (test users): average effect +1.00 (+0.81 to +1.16) purchases per 1,000 users, against +1.15 without weights; methods in the same order: yes; conclusions hold: yes.

| Method | Qini score | Share of all extra purchases found in the top 0.2 | Extra purchases per 1,000 shown the ad, top 10% | Extra purchases per 1,000 shown the ad, top 20% | Extra purchases per 1,000 shown the ad, top 30% |
|---|---|---|---|---|---|
| Random order | 0 | 20% | 1.2 | 1.2 | 1.2 |
| Likely buyers (winner) | 0.377 (0.341 to 0.414) | 83 (79 to 88)% | 7.9 (6.3 to 9.3) | 4.8 (4.0 to 5.5) | 3.5 (2.9 to 3.9) |
| One model | 0.258 (0.218 to 0.308) | 61 (54 to 68)% | 6.0 (5.1 to 7.0) | 3.5 (3.0 to 4.0) | 2.6 (2.3 to 3.0) |
| Two models | 0.139 (0.079 to 0.196) | 62 (55 to 68)% | 6.3 (5.0 to 7.5) | 3.6 (2.9 to 4.1) | 2.4 (2.0 to 2.8) |
| Cross models | 0.196 (0.146 to 0.251) | 65 (59 to 71)% | 6.2 (4.7 to 7.5) | 3.7 (3.0 to 4.4) | 2.7 (2.2 to 3.1) |

Shuffled-flag check (Qini score with the ad flags shuffled; should be near 0):

- Likely buyers: shuffled +0.009 (largest 0.107) vs real 0.377
- One model: shuffled -0.004 (largest 0.064) vs real 0.258
- Two models: shuffled +0.000 (largest 0.077) vs real 0.139
- Cross models: shuffled -0.001 (largest 0.095) vs real 0.196

Repeated with 3 different random cuts (seeds 2026, 2027, 2028); winners: Likely buyers, Likely buyers, Likely buyers.
