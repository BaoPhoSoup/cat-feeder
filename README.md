# Cat feeder

A feeder that drops food only when a cat is sitting, so my two cats, Belly and Miso, learn to sit for it.
The feeder itself isn't built yet. This is the part that sees the cats.

1. A **Raspberry Pi** with a camera finds the cats and collects photos of them.
2. A **server** picks the best photos, labels them, and trains the models.
3. A better model goes back to the Pi.

What the camera sees becomes an **event**, like "Miso sat down". The camera only says what happened. Everything else listens, and never asks the
models:

```
            on the Pi, works without Wi-Fi                  |            on the server
camera -> models -> event maker -+-> pretend feeder         |
                                 +-> file on the Pi         |
                                 +-> sender ----------------+-> broker -> database -+-> Grafana
                                                            |                       +-> phone messages
```

## Where things are

```
edge/                                    runs on the Raspberry Pi
  collect_frames.py                      the camera program, always on: films, runs the models, collects frames
  helpers/
    check_moving_cat.py                  is a cat moving right now? Then 3 frames a second are saved
    find_events.py                       turns looks into events, like "Miso sat down"
    send_events.py                       every event goes from here to the feeder, the file and the server
    pretend_feeder.py                    would this cat get food now? There is no motor yet
    queue_frames.py                      frames wait in memory while the SD card is busy
  models/
    cat_detector_model.py                is there a cat, and where?
    name_classifier_model.py             Belly or Miso? Only asked about a cat that sits or lies down
    sitting_classifier_model.py          sitting, lying down or moving?
  sync/                                  sends frames to the server, frees space, backs up the labels

server/                                  runs on the server. One folder per step, in this order:
  data_curation/                         1. pick the frames and label them
    run_data_curation.py                 keeps everything below going
    pick_frames.py                       keeps the best frame of each second
    label_boxes/                         where is the cat? For the cat detector model
      label_with_yolo.py                 YOLO draws the boxes
      label_nearby_frames.py             follows the cat 5 seconds back and forward, and Qwen checks
      label_by_hand.py                   web page for what the AIs can't settle
      label_by_hand_grid.py              the same, 16 at once
    label_sitting/                       sitting, lying down or moving? For the sitting classifier model
      label_queue.py                     new cats get in line for a label
      label_with_qwen.py                 asks Qwen
      label_with_model.py                the sitting classifier model answers too. The same answer = the label
      label_by_hand.py                   web page for the rest, and for the names
    label_names/                         Belly or Miso? For the name classifier model
      label_same_spot.py                 copies a name to all photos of the cat in that spot
  train/                                 2. teach the models
    prepare_training_photos.py           turns labels into training photos for the cat detector model
    train_cat_detector.py
    train_sitting_classifier.py
    train_name_classifier.py
    export_to_edge.py                    makes the fast format for the Raspberry Pi
  validate/                              3. is the new version better?
    validate_cat_detector.py             finds cats, and draws no wrong boxes
    validate_cat_detector_moving.py      finds moving cats
    validate_cat_detector_runs.py        sees a running cat within 1 second
    validate_sitting_classifier.py
    validate_name_classifier.py
    validate_events.py                   plays a recording: which events come out?
  events/                                what the camera saw
    save_events.py                       from the broker into the database
    send_messages.py                     messages to the owner's phone: camera off, or a cat not seen for a day
  grafana/                               numbers for the graphs. cats_dashboard.json is the page about the cats

versions.toml                            which version of each model is in use. Change it here only
docs/                                    finished reports
old/                                     made the first name classifier model, not in use anymore
```

A file name starts with what it does: `label_with_...` = an AI labels, `label_by_hand` = the owner or Claude does it on a web page.
These are the same folders and names as on the whiteboard. Photos, labels and trained models are not in this repo. They're on the server's disk: `cat_data/`, `cat_versions/` and `weights/`.

Start everything from the project folder:

    uv run edge/collect_frames.py                       # on the Pi
    python -m server.data_curation.run_data_curation    # on the server

## Read more

- `IMPROVEMENTS.md`: what is going on now, and what comes next
- `AGENTS.md`: how we work, for people and AI agents
- `docs/`: how the models did
