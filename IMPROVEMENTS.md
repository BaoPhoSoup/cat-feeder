# Improvements

One improvement at a time. `AGENTS.md` explains the steps.

## Right now

Updated 29 December 2026, 10:50 AM.

- **On the camera:** detector version 4 with a 50% cutoff, and the old name model from 20 December. No sitting model yet.
- **Being worked on:** `detector-4.1`. It has been training on the server since 10:45 AM and needs the graphics card for about 1 to 2 hours.
  Don't start anything else on the card. After that: the three detector tests at 50% against version 4, then the owner decides.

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

- **Why:** version 3 found 49 of 62 sitting cats on 28 December and said "sitting" for 12 of 358 cats that weren't.
- **Changes:** more sitting and lying down cats from new days. The old photos are used up: they hold only about 32 more. The label page
  takes a new pose right away instead of one photo every 5 minutes, and skips cats that version 3 is sure are moving.
- **Not part of it:** relabeling old cats, or a group for crouching.
- **Pass mark (proposal):** 27 of 30 real sits in front of the camera, and never "sitting" for a cat that lies down or moves.

### events-1: what did each cat do, and when?

- **Why:** the models look at single photos. The feeder needs moments, like "Miso sat down at 6:02 PM".
- **Events:** arrived, sat down, lay down, got up, left. Each has the time, the cat's name if we know it, and how sure the models are.
- **Rules:** only a change makes an event. A new state has to hold for a few looks, so one wrong photo does nothing. If the models aren't
  sure, like with a crouching cat, nothing changes.
- **Changes:** one small program, first on saved recordings and then on the Pi. The Pi keeps the events, so it works without the server.
  The server gets a copy for Grafana.
- **Not part of it:** food, and new models. "Arrived" and "left" only need the detector. "Sat down" uses sitting version 3 until 4 is ready.
- **Pass mark (proposal):** on a recording it never saw, 9 of 10 events are right, and there is no "sat down" when no cat sat down.
- **Open question for the owner:** how long does a cat have to sit before it counts?

### scores-in-grafana: can we see in one place if a new version is better?

- **Why:** Grafana shows the training, but not the test scores or which labels a run used.
- **Changes:** `sit/run_numbers.py` also provides the test scores of each version and the name of its label version. Then one new Grafana page.
- **Pass mark:** for every version from now on, Grafana shows its test scores and its label version, without copying numbers by hand.

### server-from-git: does the server always run the code that is in Git?

- **Why:** files are copied by hand now, so the server and this repo drift apart. `~/feeder` on the server is still a Git copy from
  20 December with an old `detect_test.py`, and `server.sh train` trains on the test photos.
- **Changes:** the server gets its code from this repo instead of from copies. `server.sh train` gets fixed or removed.
- **Pass mark:** one command updates the server, and `git status` there shows no changes.

## Later

- Food: the feeder listens for one event, "sat down".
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
