# Finding and naming two cats on a Raspberry Pi camera

Status: 29 December 2026, morning. The fourth version of our own detector has run on the Pi since 28 December, 11:08 PM. It finds more moving cats than the third. The scores of all versions are on the [Cat detector metrics board](https://claude.ai/artifact/RpUBEXWqC4dCVRzqV8Phd6). The results in this report stop at the second version, except for the part about moving cats. The full test, on a separate day with labels checked by a person, is still to come.

## Goal

A cat feeder that drops food only when a cat is sitting, so that the cats learn to sit for food. For that, its camera
has to do three things:

1. **Find** two tabby cats, Belly and Miso, anywhere in the room.
2. **Name** them, so it knows which one it is looking at.
3. **Check** whether the cat is sitting.

This report covers the first step. The second exists but needs retraining. For the third, a first model is being trained, and it isn't on the camera yet.

## Before, now and next

```mermaid
flowchart LR
    subgraph P[Last session: names]
        direction TB
        P1[Camera out of focus, not yet noticed]
        P2[Standard detector finds the cats]
        P3[Photos sorted by hand]
        P4[Classifier trained: 72% to 94% correct]
        P1 --> P2 --> P3 --> P4
    end
    subgraph N[This session: finding]
        direction TB
        N1[Autofocus on, sharp photos]
        N2[Measured it: the detector is what misses cats]
        N3[Script boxes the cats and asks only when unsure]
        N4[Slow work moved to a server]
        N1 --> N2 --> N3 --> N4
    end
    subgraph G[Goal: anywhere in the room]
        direction TB
        G1[Detector fine-tuned on this room]
        G2[Finds 90% or more of the cats]
        G3[Classifier retrained, tells Belly from Miso]
        G4[Food drops only when the cat sits]
        G1 --> G2 --> G3 --> G4
    end
    P --> N --> G
```

| | Last session | This session | Goal |
|---|---|---|---|
| Picture | Out of focus | Sharp, with autofocus | Sharp |
| Finding cats (detector) | Standard model, misses not measured | Same model, now measured: 20 of 54 on one clip | Fine-tuned model: 90% or more |
| Naming cats (classifier) | Improved from 72% to 94% correct on the 20 December check photos | Unchanged, and unreliable on far-away cats | 95% or more for each cat |
| Checking that a cat sits | Not started | Not started | Food drops only when the cat sits |
| Labeling | Sorting photos by hand | Script draws the boxes, a person answers the unsure ones | Same script, for each new day |
| Where training runs | On the Pi | On a server | On a server |
| Testing | Photos from the same day | A whole separate day, planned | Passed on a day it never saw |

## How it works today

Two models run one after the other:

| | Detector (finds) | Classifier (names) |
|---|---|---|
| Question it answers | Where is a cat? | Is this cat Belly or Miso? |
| What it looks at | The whole photo | Only the inside of one box |
| What it gives back | A box around each cat | A name and how sure it is |
| Started from | `yolo26s`, trained by its makers on everyday photos | `yolo11n-cls`, trained by its makers on everyday photos |
| Trained on these cats | Yes, second version on 26 December | Yes, in the last session |

Both are YOLO models, so "YOLO" alone does not say which one is meant. This report says detector and classifier.

The classifier only sees what the detector finds, so a missed cat never gets a name.

### Where each step runs

The Raspberry Pi 5 does everything that has to happen live. A home server does the slow work, so the camera is never held up.

```mermaid
flowchart TD
    subgraph PI[Raspberry Pi: everything live]
        A[Camera] --> B[<b>Detector</b><br>finds the cats]
        B --> C[<b>Classifier</b><br>Belly or Miso?]
        A --> D[Saves photos]
    end
    subgraph SV[Server: the slow work]
        E[Stores the photos] --> F[Careful scan draws boxes]
        F --> G[A person answers<br>the unsure ones]
        G --> H[Trains a new detector]
        H --> I[Scores new against old]
    end
    D -- every minute --> E
    I -. if it meets the targets .-> B
    style B fill:#ffe0b2,stroke:#e67e22
    style H fill:#ffe0b2,stroke:#e67e22
    style C fill:#c8e6c9,stroke:#1e8449
```

### Saving photos without holding up the camera

The Pi's memory card (SD card) sometimes freezes for seconds, up to 30 in our tests. The program used to wait for it. During one 5-minute test recording, about 2 minutes of photos were lost that way.

Since 28 December, photos wait in a queue in memory, and a separate writer saves them one by one. Programmers call this the producer-consumer pattern.

```mermaid
flowchart LR
    A[Camera] --> B[Newest picture<br>in memory]
    B --> C[<b>Detector</b><br>finds the cats]
    B --> Q[<b>Queue</b> in memory<br>up to 300 files]
    Q --> W[<b>Writer</b><br>one file at a time]
    W --> S[SD card<br>can freeze]
    S -- every minute --> V[Server<br>labels and trains]
    style Q fill:#ffe0b2,stroke:#e67e22
    style S fill:#ffcdd2,stroke:#c0392b
```

It works like a restaurant kitchen. The waiter (camera) hangs order tickets on a rail (queue), and the cook (writer) takes the oldest one. If the stove (SD card) stops for a moment, only the cook waits. The tickets pile up until the stove works again, and the waiter never stops.

- **Normally** the queue is almost empty, because saving a photo takes less than a thousandth of a second.
- **The detector has no queue.** It always takes the newest picture, because in an old one the cat may already be gone.
- **If the queue fills up,** new photos are dropped and the detector carries on. That takes about 50 to 100 seconds of freezing.
- **If the power goes out,** the photos still in memory are lost.

In a test with a card that froze for 12 seconds, the new program saved every photo. The old one lost about a third.

## The plan

Work goes one step at a time. Each part gets its labels first, then a model, then a test, and only then a place on the camera.

```mermaid
flowchart LR
    subgraph A[1. Find moving cats]
        direction TB
        A1[Label photos of moving cats]
        A2[Train version 4]
        A3[Test: finds 94 of 136,<br>version 3 found 77]
        A4[Put it on the camera]
        A5[Real test: 30 of 30 runs<br>boxed within 1 second]
        A1 --> A2 --> A3 --> A4 --> A5
    end
    subgraph B[2. Sitting or lying down?]
        direction TB
        B1[Label by hand,<br>1,126 cats]
        B2[Train version 1]
        B3[Label new cats<br>automatically]
        B4[Real test: 30 sits]
        B1 --> B2 --> B3 --> B4
    end
    subgraph C[3. Belly or Miso?]
        direction TB
        C1[Name a cat once,<br>its other photos follow]
        C2[Train version 1]
        C3[Test it against<br>the old model]
        C1 --> C2 --> C3
    end
    A --> B --> C --> F[Food drops only<br>for a sitting cat]
    classDef done fill:#c8e6c9,stroke:#1e8449
    classDef now fill:#ffe0b2,stroke:#e67e22
    class A1,A2,A3,A4,B1,B2,B3,C1,C2,C3 done
    class A5,B4 now
```

Green is done, orange is happening now, and the rest is still to come.

## The problem

The detector misses cats that are far away, curled up or partly hidden.

| Test | Result |
|---|---|
| First 42 photos on 25 December, with a cat on the couch throughout | The live detector saved 36 of them as "no cat" |
| Sharp test clip with two cats, counting boxes scored 25% or higher | The live detector found 0 of 54 cat sightings |
| Same clip, at the 10% cutoff the live program uses | 20 of 54 |
| Same clip, slow careful scan (25% cutoff) | 52 of 54 |

The careful scan is the same detector run slowly: once on the whole photo and once on each of 12 overlapping pieces, so that small cats look bigger. The classifier is not part of it. The scan finds the cats, but takes about 10 seconds per photo on the Pi. The live detector takes 0.78 seconds. The careful scan is therefore too slow for live use, but it can label training photos. On the server's graphics card it takes about 0.9 seconds per photo.

The camera was also out of focus until 25 December. Autofocus is now on, and only photos taken since then are used.

## The method

We fine-tune the detector: we start from the existing `yolo26s` model and continue its training on photos of this room. The classifier stays as it is for now.

Training needs a box around every cat in every photo. A script draws most of them, and a person answers only what the script cannot settle. This runs while the camera is on: new photos are labeled about two minutes after they are taken.

```mermaid
flowchart TD
    A[Camera saves a photo every 5 seconds] --> B[Take one photo per 20 seconds]
    B --> C[Two scans: the standard detector, slow and careful,<br>and our own trained detector]
    C --> D{Good sighting, confirmed by a second one?}
    D -- Yes --> K[Label saved automatically]
    D -- No --> E{Cat in the same spot just before and after?}
    E -- No --> G[Ask a person, or leave the photo out]
    E -- Yes --> F{Weak hint there, or picture unchanged?}
    F -- Yes --> K
    F -- No --> G
    G -- Answered --> H[Label saved by a person]
    K --> I[Training photos]
    H --> I
    I --> J[Fine-tune the detector]
    J --> L{Meets the criteria on a new day?}
    L -- Yes --> M[Use it on the Pi]
    L -- No --> N[Collect more of what it missed]
    N --> A
```

A second sighting can be another photo, the other detector, or the photos taken a few seconds before and after. A cat that sits still is therefore confirmed by time, not by one lucky detection.

Six rules keep bad labels out:

- **A missing cat blocks the photo.** If a cat was visible and then disappears, the script asks where it went. Otherwise a photo with an unboxed cat would teach the detector to ignore cats.
- **"No cat" is never assumed.** If the scan finds nothing, the photo is left out unless a person confirms it is empty.
- **There are only two cats.** A photo with three boxes is always sent to a person.
- **Things don't move.** A weak box that comes back in the same spot for hours is asked about once. "Not a cat" then counts for every photo.
- **A weak hunch about a second cat blocks the photo.** If one cat is boxed and our detector half-sees another, the photo is not used.
- **Whole days are kept apart.** Photos taken seconds apart are nearly identical, so one full day is used only for checking.

### Checking that a cat is still there

Sometimes the detectors miss a cat in one photo but find it in the same spot just before and just after. The script then checks that spot again, and weaker evidence is enough:

```mermaid
flowchart TD
    A["Cat seen at this spot<br>just before and just after"] --> B["Photo in between:<br>no normal detection"]
    B --> C{"Check 1, our own detector:<br>at least 10% sure here?"}
    C -- Yes --> Y["Still there: box added"]
    C -- No --> D{"Check 2, standard detector, zoomed in:<br>at least 5% sure here?"}
    D -- Yes --> Y
    D -- No --> E{"Check 3, comparing pixels, no model:<br>spot at least 90% the same?"}
    E -- Yes --> Y
    E -- No --> N["Not sure: ask a person<br>or leave the photo out"]
```

Without the photos before and after, our own detector has to be at least 40% sure before a box counts. The idea resembles Bayesian reasoning: having just seen the cat there makes a weak hint more believable. The script does not calculate probabilities, though. It uses fixed cutoffs that we chose.

This check is a backup. On 26 December it supplied 2 of 449 automatic boxes, and a detector had found the cat directly in the other 447. It is only used for labeling. The live program on the Pi looks at each picture on its own.

### Labeling results so far

On the first 42 photos (about 15 minutes), the script labeled 27 by itself, asked 6 questions, and held back 9 until those are answered. The automatic boxes were checked by eye and all were on real cats.

By late evening, 196 photos were labeled: 104 by the script and 92 by a person.

The check also exposed a mistake in an earlier version, which marked photos as finished with one of the two cats missing. The first rule above is the fix.

On 26 December the script started using our own detector as well. On 185 photos it had not trained on, it found 38 cats that the careful scan had missed. The careful scan found 11 cats that our detector had missed, plus two objects that were not cats. Neither is enough alone, so the script uses both. All 57 automatic labels from the later photos were checked by eye and looked correct.

The first full night showed two more problems, and both now have a rule:

- **A helmet on the wall** got a weak "cat" box about 290 times, which became some 200 separate questions. With the "things don't move" rule, 260 open questions became 82.
- **Missed second cats.** In a check of 98 new automatic labels, 4 missed a second cat and 1 box covered only half a cat. The "weak hunch" rule would have caught 2 of those 4. All five were corrected by hand.

Claude answered 129 of the open questions by looking at each photo, and skipped 52 of those as unclear. These answers are marked in the label files, so they can be told apart from the user's own.

### Practice run

A first training run on 25 December tested the process, not the result. It trained on 84 photos and checked on 21 later photos from the same evening. On the server's graphics card it took about 8 minutes.

The new detector found all 24 cats in the check photos, against 17 for the old one. It also drew an extra box in 5 of the 21 photos, against 1. In one of those five the box was on a real cat that the label had missed. With the cutoff raised from 10% to 40%, only that photo was left, and the new detector still found 23 of the 24 cats. The cutoff was picked on these same photos, so it still has to be checked on a second day.

These numbers are too optimistic, because the check photos look much like the training photos. They do not count toward the criteria below.

### First version in use

On 26 December we trained on 143 photos and checked on 50 later photos from the same evening. We also tested on a hard clip that was not used for training. The cutoff was 40% for the new detector and 10% for the old one, as in live use.

| | Old detector | New detector |
|---|---|---|
| Cats found, 50 later photos | 43 of 50 (86%) | 47 of 50 (94%) |
| Photos with an extra box | 1 of 50 (2%) | 6 of 50 (12%) |
| Cats found, hard clip | 14 of 48 (29%) | 47 of 48 (98%) |
| Clip frames with an extra box | 2 of 28 (7%) | 7 of 28 (25%) |
| Time per scan on the Pi | 0.70 seconds | 0.70 seconds |

Most extra boxes in the 50 photos were on real cats that the automatic labels had missed. In the clip, some were on a person's legs. The clip was labeled by the careful scan, not by a person.

The new detector has run on the Pi since 26 December. It went live before passing the full test on a separate day, so the criteria below are still open.

### Second version, tested on daylight

Later on 26 December we trained a second version on 398 photos, 33 of them without a cat. All were taken in the evening or at night. We tested it on 59 photos from the following morning, which neither version had trained on. The morning light is very different. The photos were picked by time (one per minute, or one per 15 minutes while the room was empty), not by how easy they were.

The rule for replacing the first version was set before the result was known: at least as many cats found, no more photos with a wrong box, better on at least one of the two, and just as fast.

| | Old detector | First version | Second version |
|---|---|---|---|
| Cats found, daylight | 32 of 39 (82%) | 36 of 39 (92%) | 38 of 39 (97%) |
| Daylight photos with a wrong box | 8 of 59 (14%) | 1 of 59 (2%) | 0 of 59 (0%) |
| Cats found, hard clip | not recounted | 51 of 53 (96%) | 53 of 53 (100%) |
| Clip frames with a wrong box | not recounted | 3 of 28 | 1 of 28 |
| Time per scan on the Pi | 0.70 seconds | 0.68 seconds | 0.68 seconds |

The cutoffs were the live ones: 10% for the old detector, 40% for ours. The one wrong box left in the clip is on a person's legs.

These numbers have limits:

- **The answer key was corrected after the first count.** We looked at every extra box of both versions. Six cats on a chair, five in the clip and one in daylight, were missing from the key, and one clip box was in the wrong place. Before the correction the second version was ahead by one cat (84 of 86 against 83), with 8 photos with an extra box each.
- **Claude made the daylight labels,** starting from boxes drawn by the scans. A person has not checked them.
- **Many photos look alike.** One cat lay on the arm of the couch for much of the hour.
- **It is the same room and nearly the same day.**

## Photos of moving cats

A photo every 5 seconds is enough for a cat that sits still, but it misses a cat that runs past. So since 28 December, moving cats are saved and labeled in their own way:

```mermaid
flowchart TD
    subgraph PICK[Pick the photos]
        P1["Watch: the last 5 seconds<br>stay in memory"] --> P2["Cat moves: save 3 photos a second,<br>from 5 seconds before until 5 seconds after"]
        P2 --> P3["Server keeps the best photo<br>of each second"]
    end
    subgraph LABEL[Label them]
        L1["YOLO draws the box"] --> L2["Follow the cat back and forward,<br>5 seconds each way"]
        L2 --> L3["Qwen, an AI that can look at pictures,<br>double-checks: cat or not?"]
        L3 --> L4["Claude checks a sample by eye"]
    end
    P3 --> L1
    L4 --> T["Train the next version"]
    style PICK fill:#e8f5e9,stroke:#1e8449
    style LABEL fill:#e8f5e9,stroke:#1e8449
```

All seven steps work. What we measured along the way:

- **YOLO alone is not enough.** On 90 hard photos it found 125 of 133 cats, but also drew 52 boxes with no cat in them.
- **Qwen's "no" never deletes a label.** In 2,445 automatic boxes it caught 11 wrong ones, but it also said no to 133 real cats.
- **The labels are good, not perfect.** In a sample of 48, about 45 were fully right.

**Result:** version 4 trained on 3,086 photos, almost twice as many as version 3. In the test photos it finds 100 of 136 moving cats, and version 3 finds 77. With a stricter cutoff of 50% it finds 94, and then it makes about as few mistakes as version 3 or fewer. The goal is 123, so there is still work to do. The test is from the same day and room as part of the training photos, so a new day could score lower.

## Success criteria

These are proposed targets, set before training so the result cannot influence them. The old and new detector are tested on the same photos, at the same live settings.

| What is measured | Target | Today | After training |
|---|---|---|---|
| Detector: cats found | 90% or more | 20 of 54 (37%) on one clip | |
| Detector: photos with a wrong box | 5% or fewer | not measured | |
| Detector: time per scan on the Pi | 1 second or less | 0.78 seconds | |
| Classifier: correct, for each cat | 95% or more | Belly 92%, Miso 97% | not retrained yet |
| Classifier: confident but wrong | under 1% | 4% (11 of 271) | not retrained yet |

A detector counts as finished only when it meets all three detector targets on a separate day.

**Test photos**

- **Main test:** a full day the model never trained on, with every label checked by a person.
- **Second test:** 10 saved clips, never used for training. Some are blurry and some show mostly people, so they are harder in places. They still need boxes drawn by a person.

## Limits

- The clips and the first training photos come from the same room on the same day, so a good clip score alone does not prove it works on other days.
- The classifier's scores come from older photos taken on 20 December. On 25 December it called Belly "Miso" in some far-away shots, once at 97% confidence.
- The model is trained for this room and camera position. Moving the camera may require new photos.

## Next steps

1. Play with the cats while the camera records, and count: 30 of 30 runs with a box within 1 second.
2. Measure the speed of the two new models on the Pi: sitting, lying down or moving, and Belly or Miso.
3. Test both on new recordings. On saved photos, the first gets 785 of 873 cats right and the second names 154 of 163 sitting cats right. The old name model got 137.
4. Collect photos of the misses that are left: half-hidden cats, and people the detector takes for a cat.
5. Test everything on a new day, with labels checked by a person.
