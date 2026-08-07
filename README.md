# Three Webcam Recorder

Run the local recording app:

```bash
cd /home/naradon/Riverpark-Works/Project-Three_Cameras
python record_three_webcams.py
```

The app opens a local browser page. If port `8765` is busy, it automatically
uses the next free port.

## Pages

`Record` shows the three live webcam previews. Choose a word from the spreadsheet
vocabulary list, press `Record`, perform the gesture, then press `Stop`. The
recording status and elapsed time are shown above the camera previews.

`Review` reads the `recordings/` folder directly: choose a word, choose a take,
play the left/middle/right videos together, then mark the take `Accept` or
`Reject`. Use the search box or status filters to show only words such as
`Not Recorded`, `Needs Review`, or `Done`. Accepted words are marked done in
`recording_progress.csv`. `Delete Take` removes the selected take's video files
and updates `recording_progress.csv`.

`Settings` lets you change camera source, output folder, width, height, FPS, and
FourCC for each camera by selecting detected devices and supported camera modes.
Settings are saved back into `camera_config.py`.

## Output

Files are saved as separate videos under the spreadsheet `VOCAB ID` slug:

```text
recordings/vocab_g1_id0341/left_angle/vocab_g1_id0341_left_angle_take_001.mp4
recordings/vocab_g1_id0341/middle_angle/vocab_g1_id0341_middle_angle_take_001.mp4
recordings/vocab_g1_id0341/right_angle/vocab_g1_id0341_right_angle_take_001.mp4
```

Recording the same vocab again automatically uses the next take number.

## Camera Modes

Each camera can use its own mode. In the Settings page:

- choose the detected device for each angle
- choose one of that camera's reported resolution/FPS/FourCC modes
- save settings to reopen the cameras with that mode

The Record page displays the actual mode OpenCV got from the camera.

## Vocabulary And Progress

`vocabulary.csv` is generated from `run-check_วิดีโอ500คำ_ชุดละ10คำ.xlsx`.

`recording_progress.csv` is safe to commit and share with teammates. It tracks:

- how many takes exist for each word
- accepted take
- rejected takes
- current status

`recordings/` is ignored and should not be committed, with one exception:
`recordings/vocab_g1_id0276/` is committed as an example of the expected
left/middle/right output layout.

## Portable Storage

Keep the repo/code in Git, but point `OUTPUT_ROOT` at a portable drive when you
need to store real videos elsewhere. You can change this in Settings or in
`camera_config.py`.

Examples:

```text
E:/sign-recordings
/media/naradon/DRIVE/sign-recordings
/Volumes/DRIVE/sign-recordings
```

This keeps `vocabulary.csv` and `recording_progress.csv` shareable while avoiding
huge video files in Git.

## Review Playback

The original dataset videos are kept untouched. For browser review, the app
creates ignored H.264 preview copies under `.review_cache/` when needed.

## Platform Notes

Linux uses stable `/dev/v4l/by-id/...` camera paths when available, so reconnecting
a webcam is less likely to swap left/middle/right. Windows and macOS fall back to
OpenCV camera indices; those should be verified in Settings after reconnecting.
