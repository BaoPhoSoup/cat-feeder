# Blurry Cat Report

## Overview

This report covers how I improved data training and curation workflow for the blurry cat dataset.

My cats liked to play which causes them to fly across the screen. With the camera recording at 30 frames a second, many of the frames ended up being blurry, making it challenging to train the model effectively.

It was hard to pinpoint whether the cause of the slow inference was due to the lack of blurry frames, or whether the inference of the model itself was struggling with the blurry inputs.

To address this, I tested the Version 3 models with the blurry frames to see if they could handle the motion blur better and improve inference speed. After confirmation, I incorporated the blurry frames into the training dataset to enhance the model's robustness and overall performance.

This warranted a rewrite of the data curation workflow since the dataset needed more images of the blurry cats. We did one frame every 5 seconds, but it missed the running cats. So now we do 3 frames every one second when we detect movement or an initial box.

## Problem Scope

How was the blurry cat dataset curated and processed to improve model training and inference performance?

1. **Watch:** The detector looks at every change, or once a second. The last 5 seconds stay in memory.
2. **Save a moving cat:** The 5 seconds before, then 3 frames a second until 5 seconds after it stops.
3. **Keep the best:** The server keeps the best frame of each second and deletes the other two.
4. **YOLO draws the box:** In every frame where it's sure. Blurry is fine if you can tell it's a cat.
5. **Back and forward:** Follow the cat 5 seconds each way, frame by frame.
6. **Qwen double-checks:** Cat or not a cat? If YOLO and Qwen agree, the label is saved.
7. **Claude checks a sample:** About 45 of 48 labels from 28 December were right. Once per new version.

## Call outs

### What worked?

More ball play. Version 4 finds 94 moving cats instead of 77, with fewer wrong boxes. Blur isn't the main problem anymore.

### What does it still miss?

42 cats: 30 are small and half hidden at the bar chair, 10 are dark on the dark sofa, 2 are in the air. Only 13 of the 42 are blurry.

### What counts as moving?

A cat box in a new spot, or gone from its spot, and the picture there really changed. Technically, a cat counts as moving when its box overlaps less than 50% with where cats were in the last 10 seconds, and the picture there changed.

### Which frame is best?

The one with the most cats, the whole cat in view and the clearest frame

### Why back and forward?

Just before and after, the cat is usually still there, running and blurry.

### Can we trust Qwen?

Mostly. In 2,445 boxes it caught 11 wrong ones, but said no to 133 real cats. So a "no" never deletes a label.

## Success criteria

| What has to happen | Pass mark | Version 3 (cutoff 40%) | Version 4 (cutoff 50%) |
|---|---|---|---|
| A cat moves into view and gets a box within 1 second | Every time: 11 of 11 | 7 of 11 | 9 of 11 |
| Photo by photo: the moving cat gets a box | 9 of 10 photos: 123 of 136 | 77 of 136 | 94 of 136 |
| Few photos with a wrong box | 10 of 218 or fewer | 6 of 218 | 5 of 218 |
| The other cats still get a box | 98 of 109 | 103 of 109 | 102 of 109 |
| One look is as fast as it can be | Faster than the version before | 0.41 seconds, was 0.9 | 0.52 seconds, version 3 took 0.44 in the same test |

## Pitfalls

All right, there are some cons too.

- **It did slow down.** Version 4 was slower: 0.52 seconds a look, from version 3 which was 0.44 seconds in the same test.
- **It still misses cats.** 42 of the 136 moving cats get no box, and 2 of the 11 runs didn't get one within 1 second.
- **The cutoff is a trade-off.** At 40% version 4 finds 100 moving cats, but 9 of 218 photos get a wrong box. At 50% it finds 94, with 5 wrong.
- **The test is close to the training.** The test photos are from the same day and room as some of the training photos, so a new day could score lower.
