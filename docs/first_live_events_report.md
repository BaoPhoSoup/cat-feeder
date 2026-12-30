# Sitting version 4, name version 2 and the first events

The story of `sitting-4`, `name-2` and `events-1`, all on the camera since 29 December 2026. **The owner closed them that day: accepted, not all goals
are met.** The test with 30 real sits didn't happen. It waits until the camera is on its new mount, see `camera-move` in `IMPROVEMENTS.md`.

## sitting-4: does it know when a cat is sitting?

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
- **Learned from:** 241 sitting, 137 lying down and 791 moving cats. 700 of them are from 29 December.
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
- **Decision:** on the camera since 29 December, 3:33 PM. The owner said yes to that, to see how well it works. On the Pi: 8 ms per cat.
- **Labels of version 3, checked on 29 December:** no photo is in both training and test, and the closest two are 34 minutes apart. The owner
  labeled every sitting and lying down cat. Most moving cats (432 of 500) were labeled by Claude by eye.

## name-2: is it Belly or Miso?

- **Why:** the camera still used the model of 20 December. On 28 December it named only 35 of 46 sitting cats right.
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
- **Decision:** on the camera since 29 December, 3:33 PM, instead of the 20 December model.
- **On the Pi:** about 0.4 seconds per cat, so it only runs on a cat that sits. A cat that isn't sitting shows as "cat", without a name.

## events-1: can it say "Miso sat down"?

- **Why:** the models look at single photos. The feeder needs moments. Food and Grafana later only read the events and never ask the models.
- **Changes:** `edge/helpers/find_events.py`, without a model in it. Events: arrived, sat down, lay down, got up, left.
- **Rules:** sat down = sitting for 2 seconds and at least 3 looks. A look that says lying down or moving starts the 2 seconds again. A look that
  isn't sure changes nothing. Arrived = seen in 2 looks, left = not seen for 1 minute. Not sure who it is = "a cat sat down".
- **Not part of it:** food.
- **Goals,** on the live camera with 30 real sits, on days no model trained on. Claude checks them by eye:

  | Question | Goal |
  |---|---|
  | Does it notice the sit? | 27 of 30 |
  | Is the name right, when it gives one? | 9 of 10 |
  | Does it say "sat down" when no cat sat? | Never |

- The recording of 28 December is only for building it, not for the score.
- **First try, live on 29 December, 3:33 to 4:08 PM.** Not the score, because the models learned from cats of the same day. Claude checked by eye,
  after 3:46 PM with one photo per event:

  | "Sat down" | Right | Wrong | Can't tell |
  |---|---|---|---|
  | On the floor or sofa, until 3:46 PM | 9 | 0 | 1, no photo of that moment |
  | On the floor or sofa, 3:54 to 4:08 PM | 10 | 0 | 4 |
  | On the window perch, behind the blanket | 1 | 3 | 5 |

  - No missed sit in the 5 minutes that were recorded, with one look every 3 seconds checked. One sit was counted twice, because somebody walked past.
  - Wrong on the perch: one box around two playing cats, or only the back of a cat. The model is 86 to 100% sure there, so a higher cutoff doesn't help.
  - 14 of the 19 right ones came with a name, 10 times Belly and 4 times Miso. They look right, but one is too dark to tell. The other 5 came too
    fast for 3 pictures.
  - On the perch Miso was called Belly twice. Belly was on the floor in the same photos.
- **The window perch doesn't count anymore,** the owner decided on 29 December. `PERCH` in `find_events.py`: no events and no names from there. The
  camera uses it since 4:08 PM.
- **Speed on the camera:** one look takes 0.24 seconds, the slowest of 891 looks 0.60. It was 0.42 on 28 December. Still 30 frames a second.
- **Solved:** printing an event waited for the SD card, once for 5.7 seconds. Events now only go through the queue in `queue_frames.py`.
