# Improvements

One improvement at a time. `AGENTS.md` explains the steps.

## Right now

Updated 29 December 2026, 3:04 PM.

- **On the camera:** detector version 4.1 with a 50% cutoff, and the old name model from 20 December. No sitting model yet.
- **On the server:** everything runs from `~/cat-feeder`, with detector 4.1. The label service also starts the label page and the Grafana numbers,
  and starts them again when they stop.
- **Order the owner said yes to on 29 December:** automatic labels, then `sitting-4` and `name-2`, then the camera, then `events-1`. Food comes later.
- **Waiting for the owner:** the decision on `sitting-4` and `name-2`. Both are trained and tested, see their results below.
- **Needs a new yes:** restarting the camera, and new models on it.
- **The owner doesn't label anymore** (29 December). Claude looks at the cats that the models can't work out, right before a training.

## Next, to pick from

### sitting-4: does it know when a cat is sitting?

- **Why:** version 3 found 49 of 62 sitting cats on 28 December and said "sitting" for 12 of 358 cats that weren't. It mostly misses cats
  that are small, half hidden or cut off, often on the sofa.
- **Changes:** more sitting and lying down cats from new days. There are plenty of photos, but on 26 to 28 December there were only about 110 to
  120 different sitting and lying down poses a day. The label page now takes every new pose, not one photo every 5 minutes.
- **Who labels a new cat:**
  1. The detector finds the cat.
  2. The sitting model and Qwen both say what it does. If both say sitting or both say moving, that's the label.
  3. Claude looks at the lying down cats and the cats where the two disagree, marked `"by": "claude"`. The owner's answers always win.
     How: mix in about 60 cats that the owner labeled, without looking at those answers, and count how many match. Use only the groups that
     are right about 9 out of 10 times. A cat that's hard to tell is set aside, never guessed.
- **Test of step 2,** on the 426 cats of 28 December, with the sitting model at least 80% sure:

  | Both say | Right |
  |---|---|
  | Moving | 271 of 271 |
  | Sitting | 34 of 36 |
  | Lying down | 28 of 36, so the owner labels these |

  Qwen counts crouching as lying down. A new question with crouching as its own answer made Qwen worse: 275 of 426 right instead of 377. So it
  keeps the old question. Two weak points: there was no pass mark before this test, and Claude labeled most of the moving cats in it by eye.
- **Not part of it:** relabeling old cats, or a group for crouching.
- **Goals,** on the same 420 cats of 28 December. The owner said yes on 29 December. Better than version 3 = worth using, all goals met = finished:

  | Question | Version 3 | Goal |
  |---|---|---|
  | Does it find the sitting cats? | 49 of 62 | 56 of 62 |
  | Does it say "sitting" when the cat isn't? | 12 of 358 | 4 of 358 at most |
  | Does it find the lying down cats? | 39 of 56 | 50 of 56 |
  | Does it find the moving cats? | 287 of 302 | Not worse |

  Worth using = more sitting cats found, and not more than 12 wrong.
- **Claude's labels, checked on 118 cats of the owner:** lying down 16 of 18 right, moving 5 of 5, sitting 25 of 32. Sitting is only used when Qwen
  says sitting too: 21 of 24. That rule was chosen after seeing the numbers. From 422 new cats: 16 sitting, 17 lying down, 85 moving, 304 set aside.
- **Learned from:** 241 sitting, 137 lying down and 791 moving cats. Version 3 had none from 29 December.
- **Result,** 393 of 420 right, version 3 had 375:

  | Question | Version 3 | Version 4 | Goal | Met? |
  |---|---|---|---|---|
  | Does it find the sitting cats? | 49 of 62 | 56 of 62 | 56 of 62 | Yes |
  | Does it say "sitting" when the cat isn't? | 12 of 358 | 10 of 358 | 4 at most | No |
  | Does it find the lying down cats? | 39 of 56 | 39 of 56 | 50 of 56 | No |
  | Does it find the moving cats? | 287 of 302 | 298 of 302 | Not worse | Yes |

  Better than version 3, but not finished. 7 of the 10 wrong ones are lying down cats, mostly seen from behind. It also says "sitting" for 44 of the
  288 cats that are left out of the test, like crouching ones. A test on single photos doesn't show what the 2 seconds rule filters out.
- **Automatic labels tested again with version 4:** moving 284 of 284, sitting 44 of 48, lying down 29 of 32. So lying down doesn't become automatic.
- **Decision:** by the owner
- **Labels of version 3, checked on 29 December:** no photo is in both training and test, and the closest two are 34 minutes apart. The owner
  labeled every sitting and lying down cat. Most moving cats (432 of 500) were labeled by Claude by eye.

### name-2: is it Belly or Miso?

- **Why:** the camera still uses the model of 20 December. On 28 December it named only 35 of 46 sitting cats right.
- **Changes:** names from 29 December, and 28 December becomes the test day, like for the sitting model. The model doesn't name cats for its own
  training, because it would learn its own mistakes. Claude named 82 stays of 29 December by eye, in `claude_names.json`. On stays that the owner
  had named, 33 of 34 matched. The owner's names always win, and Claude never names cats on the test day.
- **Goals,** on 28 December. A stay counts with 3 pictures or more, and gets a name when the average is at least 80% sure. "Now" is version 1's
  way of training without 28 December, because the real version 1 learned from that day:

  | Question | 20 December model | Now | Goal |
  |---|---|---|---|
  | Right name for a sitting cat, one picture? | 35 of 46 | 40 of 46 | 44 of 46 |
  | How many stays get a name? | 100 of 195 | 115 of 195 | 140 of 195 |
  | Is that name right? | 86 of 100 | 113 of 115 | 98 of 100 |

- **Result:**

  | Question | 20 December model | Now | Version 2 | Goal | Met? |
  |---|---|---|---|---|---|
  | Right name for a sitting cat, one picture? | 35 of 46 | 40 of 46 | 41 of 46 | 44 of 46 | No |
  | How many stays get a name? | 100 of 195 | 115 of 195 | 109 of 195 | 140 of 195 | No |
  | Is that name right? | 86 of 100 | 113 of 115 | 107 of 109 | 98 of 100 | Yes |

  Clearly better than the model on the camera, but not better than "Now". One more day of names hardly helped.
- **Decision:** by the owner
- **On the Pi:** about 0.4 seconds per cat, so it only runs on a cat that sits. A cat that isn't sitting shows as "cat", without a name.

### events-1: can it say "Miso sat down"?

- **Why:** the models look at single photos. The feeder needs moments. Food and Grafana later only read the events and never ask the models.
- **Changes:** `edge/helpers/find_events.py`, without a model in it. Events: arrived, sat down, lay down, got up, left.
- **Rules:** sat down = sitting for 2 seconds and at least 3 looks. A look that says lying down or moving starts the 2 seconds again. A look that
  isn't sure changes nothing. Arrived = seen in 2 looks, left = not seen for 1 minute. Not sure who it is = "a cat sat down".
- **Not part of it:** food.
- **Goals,** on the live camera with 30 real sits, on days no model trained on. The owner confirms them:

  | Question | Goal |
  |---|---|
  | Does it notice the sit? | 27 of 30 |
  | Is the name right, when it gives one? | 9 of 10 |
  | Does it say "sat down" when no cat sat? | Never |

- The recording of 28 December is only for building it, not for the score.

## Later

- **Test scores in Grafana,** with the label version next to each training.
- **Disk space:** fine for now, 143 GB free. The owner turns the camera off if it ever gets full.
- Food: only after a cat sat for 2 seconds.
- A test on a completely new day, with labels checked by a person.

## Done

| Improvement | Result | Decision |
|---|---|---|
| Detector version 4, 28 December | Moving cats found: 94 of 136 (version 3: 77). A box within 1 second: 9 of 11 runs (version 3: 7) | On the camera since 28 December. Story in `blurry_cat_report.md` |
| Detector 4.1, 29 December | Moving cats found: 109 of 136 (version 4: 94, goal: 123). A box within 1 second: 10 of 11 runs (version 4: 9, goal: 11). Other cats: 102 of 109, the same. Photos with a wrong box: 6 of 218 (version 4: 5). One look on the Pi: 0.61 seconds, the same as version 4 side by side | On the camera and the server since 29 December. Two goals are not met, but the owner wants to work on sitting now. **Known problem:** it calls the slippers under the bench by the door a cat (10 validation photos, 67 to 75% sure). Version 4 did that with a slipper on the rug, about 40 times in 1,675 photos of 29 December, and 4.1 doesn't. A few training labels are still boxes on just a tail, and 10 validation photos say "no cat" while a cat's back shows on the rack |
| Sitting version 3, 29 December | 375 of 420 cats right on a day it never saw | Not on the camera. It helps to label new cats on the server |
| New folders, 29 December | `edge/` for the Pi, `server/` with one folder per step, and the server runs this repo. The camera saw no difference: 30 frames a second | Live since 29 December, 2:29 PM |

## Copy this for a new one

    ### name-of-the-improvement: the question it answers?

    - **Why:** what goes wrong now, with a number
    - **Changes:** which code and which labels
    - **Not part of it:**
    - **Pass mark:** set before the test
    - **Status:**
    - **Result:** the good and the bad
    - **Decision:** by the owner
