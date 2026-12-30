# Working on the cat feeder

Read this first, whichever agent you are. Then read `IMPROVEMENTS.md`: it says what is going on right now and what comes next.
Together, these two files replace the chat history. If something matters for the next agent, write it there.

## The goal

A feeder that drops food only when a cat is sitting, so the cats learn to sit for food. Three models run one after the other:

1. **Detector:** is there a cat, and where? A cat must get its box within 1 second of showing up.
2. **Sitting model:** is it sitting, lying down or moving?
3. **Name model:** is it Belly or Miso?

## How we improve something

One improvement at a time, from question to decision.

1. **Question.** The owner notices something, often on a whiteboard or by dictating it. Turn it into one question that a test can answer.
2. **Scope.** Add it to `IMPROVEMENTS.md`: which code changes, which labels, the pass mark, and what stays out. Set the pass mark before
   the test. The owner says yes before you build it.
3. **Branch.** Name it after the improvement, like `detector-4.1` or `sitting-4`. Use the same name for the label version and the training
   run, so a number in Grafana leads back to the exact code and labels.
4. **Labels.** Finish and check them, then save that exact version (see "Saving labels"). Never train on labels that aren't saved.
5. **Train and test.** Compare with the version that is live now, on the same test photos.
6. **Decide.** Show the result, the bad parts too. The owner decides: use it, change it or drop it. Write the result and the decision in
   `IMPROVEMENTS.md`, then merge.

Before you stop working, update "Right now" in `IMPROVEMENTS.md`.

## Where things are

| What | Where |
|---|---|
| What we're changing, why, and how it went | `IMPROVEMENTS.md` |
| Code | This repo. The folders are explained in `README.md` |
| Which model versions are in use | `versions.toml`, for the camera and the server together |
| Training numbers | Grafana. `server/grafana/report_model_runs.py` on the server provides them |
| Detector test scores | `/data/cat_data/tests/scores.csv` on the server, written by `server/validate/validate_cat_detector.py` |
| Plans, drawings, and versions compared side by side | Two whiteboards on claude.ai: "Cat detector metrics" and "Cat system whiteboard" |
| Labels and photos each detector learned from | `/data/cat_versions` on the server. A private Git folder with one tag per version. Its README explains it |
| Labels each sitting and name model learned from | `/data/cat_data/sit/label_versions` on the server |
| All photos and current labels | `/data/cat_data` on the server |
| What the camera saw: arrived, sat down, named, food | `~/Pictures/cat_data/events` on the Pi, and `/data/cat_data/events.db` on the server |
| Logins for the broker | `~/cat_events/mqtt.json` on the Pi, `~/broker.env` on the server (also the phone channel). Never in Git |
| Finished stories | `docs/` |
| Home addresses, pages to open and daily commands | `SERVER.md` in the project folder on the Pi. Not in Git, because this repo is public |

## Saving labels

The server adds and changes labels all day, so never train from `/data/cat_data/boxes` directly.

- **Detector:** make a frozen copy, like `/data/cat_data_v4_1`, and train from that. `~/feeder/train_v4_1.sh` on the server is the example, with the file names from before the new folders.
  When the training starts, save the copy with `save_version.py` in `/data/cat_versions` and tag it `detector-4.1-labels`. After the
  training, the model and its scores get the tag `detector-4.1`.
- **Sitting model:** `server/train/train_sitting_classifier.py` saves its labels in `label_versions` by itself. Set `VERSION` first.

## Which test gives which number

The camera uses a 50% cutoff, so test every version with that one. Start the tests from `~/cat-feeder`, like
`~/venv/bin/python -m server.validate.validate_cat_detector_moving 4 4_1`.

| Number | Program, on the server | Cutoff |
|---|---|---|
| Other cats (of 109) and photos with a wrong box (of 218) | `server.validate.validate_cat_detector`. The only one that writes to `scores.csv` | Add `--conf 0.5`, because it uses 0.4 by itself |
| Moving cats (of 136) | `server.validate.validate_cat_detector_moving` | 0.5 by itself |
| Runs with a box within 1 second (of 11) | `server.validate.validate_cat_detector_runs` | 0.5 by itself |
| Sitting, lying down, moving (28 December) | `server.validate.validate_sitting_classifier`, right after the training | None |
| Belly or Miso (28 December) | `server.validate.validate_name_classifier`, right after the training | None |

## The two computers

- **Raspberry Pi:** runs the camera and all live models, from `~/Feeder Program` (this repo). It has to work without the server.
- **Server** (`ssh cat-server` from the Pi): only labels and trains. It runs this same repo, in `~/cat-feeder`.
- **Update the server:** `git push cat-server:cat-feeder main:main` from the Pi, then restart the program that changed. Never edit files there by hand.

## Events

- The camera only says what happened (`edge/helpers/send_events.py`). Everything that reacts to a cat listens to that and never asks the models.
- An event keeps its fields: `n` (its own number), `event`, `time`, `noticed`, `visit`, `cat`, `sure`, `box`. Add new ones, don't rename.
- The name can come later than the sit. Look for `named` with the same `visit`.
- Try things on the topic `cats/test` with another database (`CAT_DATA`, `BROKER_LOGIN` and `CAT_TOPIC`), never on `cats/events`.

## Ask the owner first

- Real food, or a motor.
- Stopping or restarting the camera.
- Putting a new model on the Pi. It also has to beat the live one on photos that neither has trained on.
- Changing a label the owner made. In the detector labels, `"by": "auto"` or `"by": "claude"` means the owner didn't make it.
- Starting a detector training.
- Pushing to GitHub.
- Heavy tests on the Pi while the camera is on.

## Never

- Delete photos on the server. It has the main copy.
- Make detector training data without `--held-back`. Then it also learns from the test photos.
- Commit photos, keys, home addresses or label files to this repo. It is public.
- Train on the times in `/data/cat_data/tests/held_back.txt` or on recordings in `runs/`. They are only for testing.
- Test on frames around a moving cat that `pick_frames.py` chose. Version 3 helped to pick them, so its score would look too good.
- Fill in an answer on a label page for a cat without a label. It gets saved without anyone looking at it.
- Send the owner a pile of cats to label. Look at them yourself, as `docs/first_live_events_report.md` explains.
- Say "the camera can do this" when it only worked on saved photos.

## What the labels mean

- **Box a cat** when its head or at least half of it shows. Blurry is fine if you can tell it's a cat. Skip photos with only a tail.

What a cat is doing has three groups. The owner made this final on 29 December 2026: don't add a group and don't ask to relabel old cats.

- **Sitting:** upright, front legs mostly straight.
- **Lying down:** the belly is on the floor.
- **Moving:** on its feet. Standing still counts too, because one photo can't show speed.
- **Left out:** crouching, when the belly doesn't touch the floor. It has a button on the label page, but no model trains on it.

And for the names:

- The owner's names for the cats are right, also when a model disagrees.

## Easy to get wrong

- Any program on the server with "train" in its name pauses Qwen, the home AI model that checks labels. So does opening the graphics card.
- Two trainings don't fit on the graphics card. Check `nvidia-smi` first.
- The Pi's SD card can freeze for up to 30 seconds. Nothing that has to be quick may wait for it.
- In the sitting tests, versions 1 and 2 used 5 random parts and version 3 used 28 December. Don't compare their totals directly.

## How the owner likes it

- **Replies:** very short bullets, the result first, at most one or two questions. Times in US Central with AM/PM.
- **Code:** as little as possible. No feature nobody asked for.
- **Commits:** at most 2 files each, with a short message, like "Moving cat detection added | saves 3 frames a second".
- **Whiteboards:** little text. Each box has the question it answers on top.
- **Reports:** only tests that were really run, in the owner's own words, with the downsides.
