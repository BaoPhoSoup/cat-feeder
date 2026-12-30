# Improvements

One improvement at a time. `AGENTS.md` explains the steps.

## Right now

Updated 29 December 2026, 7:15 PM.

- **On the camera** since 5:12 PM: `events-2`, with detector 4.1, sitting version 4 and name version 2. Every event goes to the server, and a pretend
  feeder decides about food. No motor.
- **On the server:** the same version, from `~/cat-feeder`. The database, the numbers for Grafana and the phone messages run with the label service.
- **To look at:** Grafana, page "Belly and Miso". The owner's phone gets the messages through ntfy.
- **Don't trust the cat charts yet.** From the new camera spot, 6 of 23 "sat down" events had no cat at all. See `events-2`.
- **Photos stop after 29 December,** until the camera is on its 3D printed mount. Then `camera-move` is next.
- **Needs a new yes:** the next camera restart, a training, and real food.
- **The owner doesn't label anymore** (29 December). Claude looks at the cats that the models can't work out, right before a training.

## Next, to pick from

### events-2: can other things react to a cat?

- **Why:** the camera wrote "Miso sat down" in a file, and nothing read that file. Only 1 of 10 "left" events had a name, so "when was Miso last seen?"
  couldn't be answered.
- **Changes:** see the drawing in `README.md`. A pretend feeder on the Pi, and on the server a database, Grafana and phone messages. New events:
  `named`, `camera started`, and `still on` every 5 minutes. A `visit` number holds everything about one cat together.
- **Not part of it:** a motor, real food, meal times, weighing, new training.
- **Rules of the pretend feeder:** 10 minutes between two portions, 10 portions a day per cat, no name within 10 seconds = no food.
- **Goals,** the owner said yes on 29 December:

  | Question | Goal | Result | Met? |
  |---|---|---|---|
  | Does every event reach the database, also after 10 minutes without a broker? | All, none twice | 865 of 865 in the test, 180 of 180 live | Yes |
  | How fast is an event in the database? | Within 1 second, 95 of 100 | Test: 552 of 552 that didn't have to wait. Live: 180 of 180, slowest 0.61 seconds | Yes |
  | Does the camera stay fast? | 30 frames a second, no look over 1 second | 30, and the slowest of 935 looks took 0.58 seconds | Yes |
  | How many visits longer than 1 minute get a name? | Measure first | 10 of 14 live. A few of those weren't cats, so set the goal after `camera-move` | - |
  | Does the pretend feeder break its own rules? | Never | Never. But see below | Yes |
  | Do both phone messages arrive? | Once each | ntfy has both. The owner saw the first test message, and still has to say if these two arrived | Not known yet |

- **The test:** the recording of 28 December, played 21 times through everything, on another topic and database. The line to the server was cut for
  10 minutes: 288 events waited, and all were there 2.3 seconds after it came back. A restart while events were waiting lost none.
- **Solved during the test:** events took up to 12 seconds, because the sender read them from the SD card. Now they go from memory.
- **The bad part: wrong cats, live from 5:12 to 7:00 PM.** Claude checked one photo per "sat down":

  | Right | No cat at all | A cat, but standing | Can't tell |
  |---|---|---|---|
  | 7 | 6 | 1 | 9, half behind the sofa or between sitting and crouching |

  - No cat: the armrest next to a laptop, a round thing behind the sofa (3 times), long hair, a dark pillow. 2 of the 6 pretend portions came from
    those. "Arrived" was wrong for at least 10 of 24 visits, also from pans and a plaid shirt.
  - Before the camera moved it was 0 wrong of 24 on the floor and sofa. So it is most likely the new spot.
- **Also know this:** the phone messages come from the server. When the server is off, there's no message at all.
- **Decision:** live since 29 December, as the owner approved in the plan. Whether it stays like this is up to the owner.

### camera-move: do the models still work from above?

- **Why:** the camera goes on a 3D printed mount, a little above the cats. All three models only learned from the old spot. The owner already moved the
  camera a bit on 29 December, and from there it calls the bag on the chair a cat.
- **No new photos until then:** the camera stopped saving photos after 29 December (`COLLECT_UNTIL` in `edge/collect_frames.py`). Take that out first.
- **First measure, then train:** test the current models on photos from the new spot. That shows which of the three needs new photos.
- **Not part of it:** food. New groups for what a cat is doing.
- **Pass mark:** the goals of `events-1`, from the new spot. The owner still has to say yes to this. On the live camera with 30 real sits, on days no
  model trained on: 27 of 30 sits noticed, 9 of 10 names right, and never "sat down" when no cat sat.
- **Status:** waiting for the mount.

## Later

- **Test scores in Grafana,** with the label version next to each training.
- **Disk space:** fine for now, 143 GB free. The owner turns the camera off if it ever gets full.
- Food: a real motor in place of the pretend one. Then also meal times, weighing and a "feed now" button, from the owner's design doc.
- **Name training doesn't skip `held_back.txt` yet,** only 28 December. Fix that before a `name-3`, or it learns from the live test.
- A test on a completely new day, with labels checked by a person.

## Done

| Improvement | Result | Decision |
|---|---|---|
| Detector version 4, 28 December | Moving cats found: 94 of 136 (version 3: 77). A box within 1 second: 9 of 11 runs (version 3: 7) | On the camera since 28 December. Story in `docs/blurry_cat_report.md` |
| Detector 4.1, 29 December | Moving cats found: 109 of 136 (version 4: 94, goal: 123). A box within 1 second: 10 of 11 runs (version 4: 9, goal: 11). Other cats: 102 of 109, the same. Photos with a wrong box: 6 of 218 (version 4: 5). One look on the Pi: 0.61 seconds, the same as version 4 side by side | On the camera and the server since 29 December. Two goals are not met, but the owner wants to work on sitting now. **Known problem:** it calls the slippers under the bench by the door a cat (10 validation photos, 67 to 75% sure). Version 4 did that with a slipper on the rug, about 40 times in 1,675 photos of 29 December, and 4.1 doesn't. A few training labels are still boxes on just a tail, and 10 validation photos say "no cat" while a cat's back shows on the rack |
| Sitting version 3, 29 December | 375 of 420 cats right on a day it never saw | Not on the camera. It helps to label new cats on the server |
| Sitting version 4 and name version 2, 29 December | Sitting: 393 of 420 cats right (version 3: 375). Names on sitting cats: 41 of 46 (20 December model: 35) | On the camera since 29 December. Accepted, not all goals are met. Story in `docs/first_live_events_report.md` |
| First events, 29 December | "Sat down" on the floor or sofa: 19 of 24 right, 0 wrong, 5 can't tell. Slowest look: 0.60 seconds | Accepted without the test of 30 sits. That one waits for `camera-move` |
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
