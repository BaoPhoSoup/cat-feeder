# Improvements

One improvement at a time. `AGENTS.md` explains the steps.

## Right now

Updated 29 December 2026, 1:55 PM.

- **On the camera:** detector version 4.1 with a 50% cutoff since 29 December, 1:41 PM, and the old name model from 20 December. No sitting model yet.
- **On the server:** picking frames, automatic boxes and following the cat use 4.1 too, since 1:42 PM. The setting is `MODEL` in
  `pick_frames.py`.
- **Being worked on:** labels for `sitting-4`. Sitting and moving cats get their label from the sitting model and Qwen since 29 December, 1:40 PM.
  Lying down cats, and cats where the two disagree, wait for the owner on the label page.
- **The only goal now:** sitting, lying down or moving, and good labels for it. No more photos of moving cats are needed.

## Next, to pick from

### sitting-4: does it know when a cat is sitting?

- **Why:** version 3 found 49 of 62 sitting cats on 28 December and said "sitting" for 12 of 358 cats that weren't. It mostly misses cats
  that are small, half hidden or cut off, often on the sofa.
- **Changes:** more sitting and lying down cats from new days. There are plenty of photos, but on 26 to 28 December there were only about 110 to
  120 different sitting and lying down poses a day. The label page now takes every new pose, not one photo every 5 minutes.
- **Who labels a new cat:**
  1. The detector finds the cat.
  2. The sitting model and Qwen both say what it does. If both say sitting or both say moving, that's the label.
  3. The owner gets the lying down cats, the cats where the two disagree, and the names.
- **Test of step 2,** on the 426 cats of 28 December, with the sitting model at least 80% sure:

  | Both say | Right |
  |---|---|
  | Moving | 271 of 271 |
  | Sitting | 34 of 36 |
  | Lying down | 28 of 36, so the owner labels these |

  Qwen counts crouching as lying down. A new question with crouching as its own answer made Qwen worse: 275 of 426 right instead of 377. So it
  keeps the old question. Two weak points: there was no pass mark before this test, and Claude labeled most of the moving cats in it by eye.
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
- **Disk space:** fine for now, 143 GB free. The owner turns the camera off if it ever gets full.
- Food: only after a cat sat for 2 seconds.
- A new name model on the camera. Version 1 named 154 of 163 sitting cats right on saved photos and needs about 0.4 seconds per cat on the Pi.
- A test on a completely new day, with labels checked by a person.

## Done

| Improvement | Result | Decision |
|---|---|---|
| Detector version 4, 28 December | Moving cats found: 94 of 136 (version 3: 77). A box within 1 second: 9 of 11 runs (version 3: 7) | On the camera since 28 December. Story in `blurry_cat_report.md` |
| Detector 4.1, 29 December | Moving cats found: 109 of 136 (version 4: 94, goal: 123). A box within 1 second: 10 of 11 runs (version 4: 9, goal: 11). Other cats: 102 of 109, the same. Photos with a wrong box: 6 of 218 (version 4: 5). One look on the Pi: 0.61 seconds, the same as version 4 side by side | On the camera and the server since 29 December. Two goals are not met, but the owner wants to work on sitting now. **Known problem:** it calls the slippers under the bench by the door a cat (10 validation photos, 67 to 75% sure). Version 4 did that with a slipper on the rug, about 40 times in 1,675 photos of 29 December, and 4.1 doesn't. A few training labels are still boxes on just a tail, and 10 validation photos say "no cat" while a cat's back shows on the rack |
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
