# Improvements

One improvement at a time. `AGENTS.md` explains the steps.

## Right now

Updated 29 December 2026, 11:05 AM.

- **On the camera:** detector version 4 with a 50% cutoff, and the old name model from 20 December. No sitting model yet.
- **Being worked on:** `detector-4.1`. It has been training on the server since 10:45 AM and needs the graphics card for about 1 to 2 hours.
  Don't start anything else on the card. After that: the three detector tests at 50% against version 4, then the owner decides.
- **The only goal after that:** sitting, lying down or moving, and good labels for it. No more photos of moving cats are needed.
- **Waiting for the graphics card:** a test of Qwen with the final label rules, on the cats of 28 December. It decides if `sitting-4` can
  label new cats without the owner. Until then `ALONE = False` in `sit/auto_labels.py`, and `/data/cat_data/sit/qwen_wait` pauses Qwen's
  old question.

## Next, to pick from

### detector-4.1: does it find more moving cats?

- **Why:** version 4 misses 42 of 136 moving cats, mostly small ones half hidden at the bar chairs and dark ones on the sofa.
- **Changes:** only the labels. About 500 hard frames got a label, and the moving cats were checked again. 5,915 training photos instead of 3,086.
- **Pass mark:** better than version 4 = worth using. The owner's goals = finished.

  | | Version 4 | Goal |
  |---|---|---|
  | Runs with a box within 1 second | 9 of 11 | 11 of 11 |
  | Moving cats found | 94 of 136 | 123 of 136 |
  | Photos with a wrong box | 5 of 218 | 10 of 218 or fewer |
  | Other cats found | 102 of 109 | 98 of 109 or more |
  | One look on the Pi | 0.52 seconds | Faster than the version before |

- **Known problem:** a few training labels are still boxes on just a tail, against our own rule. Nobody has counted them yet.
- **Status:** training since 29 December, 10:45 AM, on the labels saved as `detector-4.1-labels`. The owner said yes.

### sitting-4: does it know when a cat is sitting?

- **Why:** version 3 found 49 of 62 sitting cats on 28 December and said "sitting" for 12 of 358 cats that weren't. It mostly misses cats
  that are small, half hidden or cut off, often on the sofa.
- **Changes:** more sitting and lying down cats from new days. There are plenty of photos, but on 26 to 28 December there were only about 110 to
  120 different sitting and lying down poses a day. The label page now takes every new pose, not one photo every 5 minutes.
- **Who labels a new cat:**
  1. The detector finds the cat.
  2. The sitting model and Qwen both say what it does. If they agree, that's the label. **Off until Qwen passes its test.**
  3. The owner only gets the cats where the two disagree, and the names.
- **Not part of it:** relabeling old cats, or a group for crouching.
- **Pass mark:** the cat has to stay seated for 2 seconds, so sitting down and jumping up again doesn't count. 27 of 30 real sits in front of
  the camera, and never "sitting" for a cat that lies down or moves. The 2 seconds are from the owner, the other numbers are a proposal.
- **Labels of version 3, checked on 29 December:** no photo is in both training and test, and the closest two are 34 minutes apart. The owner
  labeled every sitting and lying down cat. Most moving cats (432 of 500) were labeled by Claude by eye.

### repo-structure: can someone find the right file without asking?

- **Changes:** `edge/` for the Pi, `server/` with one folder per step of the training, `docs/` for the reports, `old/` for the first name
  model. The server then runs this repo instead of copies, and `server.sh train`, which trains on the test photos, gets fixed or removed.
- **Pass mark:** one command updates the server, and `git status` there shows no changes.
- **Status:** being prepared on the branch `repo-structure`. The owner said yes in the detector chat. It goes live after the detector-4.1 test.
  Until then, don't move or rename code files.

## Later

The owner parked the first two on 29 December. Sitting comes first.

- **Events:** moments instead of single photos, like "Miso sat down at 6:02 PM". The full plan is in Git, in commit `2f3e188`.
- **Test scores in Grafana,** with the label version next to each training.
- **Disk space:** the server has 143 GB free. Until 28 December it got 11 to 13 GB of photos a day. Since 29 December the camera saves one
  quiet photo every 20 seconds instead of every 5, and smaller files. The first 11 hours were 1.2 GB. With busy evenings that's probably 3 to
  4 GB a day, so enough for about a month. Measure it again after a full day.
- Food: only after a cat sat for 2 seconds.
- A new name model on the camera. Version 1 named 154 of 163 sitting cats right on saved photos and needs about 0.4 seconds per cat on the Pi.
- A test on a completely new day, with labels checked by a person.

## Done

| Improvement | Result | Decision |
|---|---|---|
| Detector version 4, 28 December | Moving cats found: 94 of 136 (version 3: 77). A box within 1 second: 9 of 11 runs (version 3: 7) | On the camera since 28 December. Story in `blurry_cat_report.md` |
| Sitting version 3, 29 December | 375 of 420 cats right on a day it never saw | Not on the camera |

## Copy this for a new one

    ### name-of-the-improvement: the question it answers?

    - **Why:** what goes wrong now, with a number
    - **Changes:** which code and which labels
    - **Not part of it:**
    - **Pass mark:** set before the test
    - **Status:**
    - **Result:** the good and the bad
    - **Decision:** by the owner
