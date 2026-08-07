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

Saving writes `camera_config_local.py`, which is ignored by Git. That file holds
whatever is specific to the machine you are on and overrides the matching names
in `camera_config.py`. The committed `camera_config.py` keeps the shared defaults
and the Linux rig's `/dev/v4l/by-id/...` paths, so saving settings on a laptop
never breaks anyone else's camera mapping. Delete the local file to fall back to
the committed defaults.

## Output

Files are saved as separate videos under the spreadsheet `VOCAB ID` slug:

```text
recordings/vocab_g1_id0341/left_angle/vocab_g1_id0341_left_angle_take_001.mp4
recordings/vocab_g1_id0341/middle_angle/vocab_g1_id0341_middle_angle_take_001.mp4
recordings/vocab_g1_id0341/right_angle/vocab_g1_id0341_right_angle_take_001.mp4
```

Recording the same vocab again automatically uses the next take number.

## Splitting Takes Into Repetitions

Each take holds the same sign performed three times. `segment_takes.py` finds the
boundaries and cuts one clip per repetition, per angle:

```bash
python segment_takes.py --detect-only --contact-sheet   # propose cuts, cut nothing
python segment_takes.py                                 # detect and cut
```

Detection runs MediaPipe Pose on one angle only (`DETECT_ANGLE`, default
`middle`) and measures how far the higher wrist sits above the shoulder line, in
shoulder widths. The shoulder line is the reference rather than the hips because
a seated upper-body framing usually puts the hips outside the picture. Rest and
peak are calibrated per clip, so no fixed threshold has to transfer between
signers or camera setups.

The three angles are frame aligned by construction -- the recorder gives every
camera the same start timestamp -- so boundaries found on one angle are applied
to all three by frame index. Each cut starts `SEGMENT_PRE_ROLL` seconds before
the hands rise and ends `SEGMENT_TAIL_PAD` seconds after they drop.

Output goes to `segments/`, named by word rather than ID so files are usable
without a lookup. Originals are never modified:

```text
segments/ศ_VOCAB_G1_ID0341/left_angle/ศ_VOCAB_G1_ID0341_left_angle_take_001_rep_01.mp4
segments/ศ_VOCAB_G1_ID0341/take_001.segments.json
```

Only the accepted take is processed; pass `--all-takes` for the rest. Anything
that does not resolve to exactly three repetitions is marked `needs_manual` and
left for you: edit the frame numbers in the JSON and re-run with `--from-json`
to re-cut without re-detecting. `--contact-sheet` writes a thumbnail strip at
every boundary so cuts can be checked without opening the videos.

Needs `ffmpeg` on PATH. The pose model is fetched once into `.mediapipe_models/`.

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
a webcam is less likely to swap left/middle/right.

Windows stores cameras by DirectShow device name for the same reason: DirectShow
renumbers every camera whenever one is replugged, which would otherwise reassign
left/middle/right silently. The name is resolved to the current index each time
the cameras open, and a camera that is not connected reports that by name instead
of opening whichever device inherited its old index. Rigs built from several
identical cameras fall back to the unique PnP path, since those share a name.

Settings lists the modes each camera really supports on Windows by asking ffmpeg
(`-list_options`), because OpenCV can only report the mode already negotiated.

**OpenCV's DirectShow backend silently ignores `CAP_PROP_FOURCC`.** Asking for
MJPG at 1280x720 returns YUY2; the format request is dropped while the
resolution and fps requests are honoured. So on Windows the pixel format is not
something this app can choose, and Settings does not pretend otherwise: modes
that differ only by format are merged into one entry per resolution, and the
format is left unset so DirectShow negotiates whatever that resolution needs.

That also removes a trap. Two entries reading `1920x1080 @ 30 MJPG` and
`1920x1080 @ 30 YUY2` used to issue byte-identical `VideoCapture` calls, so
picking between them did nothing — while entries at different resolutions
behaved very differently, which made it look as though the format was the cause.
Merging drops the Windows mode list from roughly 400 entries to under 100.

### Choose the `msmf` backend on Windows

Because DirectShow will not switch to MJPG, a USB 2.0 webcam ends up sending raw
YUY2 — 1920x1080 at 30fps is about 1.0 Gbps, far past what the connection can
carry — so the camera negotiates itself down to single-digit frame rates. Media
Foundation picks a compressed format instead and the same cameras run at full
speed. Measured on one machine with all three streaming at once:

| camera | dshow 720p | msmf 720p | dshow 1080p | msmf 1080p |
|---|---|---|---|---|
| generic USB 2.0 webcam | 9.6 | 29.7 | **3.4** | **29.7** |
| Logitech C922 | 10.0 | 30.0 | **5.0** | **30.0** |
| RealSense D435i RGB | 30.0 | 30.0 | 30.0 | 30.0 |

This is not a bandwidth-sharing problem and moving cameras between ports does not
help: each camera reads exactly the same alone as it does alongside the other
two, and the machine has a single USB 3.1 host controller regardless of which
port is used. The limit is the format the backend negotiates.

Set `Backend` to `msmf` in Settings to use it. Cameras stay selectable by name:
Media Foundation exposes no device names and does not enumerate in DirectShow's
order, so `msmf_index_for()` fingerprints each index by the maximum resolution it
clamps to and matches that against the named list ffmpeg reports. A fingerprint
shared by two cameras is treated as no match rather than guessed.

`auto` still means DirectShow on Windows, because Media Foundation returns no
fourcc, reports fewer devices, and has not been exercised as widely here. Note
that the browser preview costs more under `msmf`: MJPG frames have to be decoded
and re-encoded for the preview stream, so lower `PREVIEW_FPS` if the capture rate
drops once all three previews are running.

None of this applies to Linux. V4L2 does honour the format request, MJPG is what
makes 1080p30 fit on USB 2.0 there, and the mode list is left exactly as the
driver reports it.

### Reading the live fps

The `live` figure on the Record page counts frames actually delivered, but it is
a single one-second window refreshed once a second -- so the first reading after
the cameras open covers their warm-up and reads far too low. Give it ten seconds
before believing it.

For ground truth, record a few seconds and count how many frames in the file are
distinct. `_record_loop` writes on a wall clock and repeats the most recent frame
when the camera has not produced a new one, so the file always holds
`fps x duration` frames; duplicates are what reveal a camera falling behind. A
healthy 1080p30 capture shows essentially no duplicates.

## Only one recorder at a time

The three cameras are exclusive, so a second copy of the app cannot open them.
Starting one now checks `SERVER_PORT` first, prints where the running copy is,
opens that page and exits, instead of quietly taking the next port and leaving
two processes fighting over the hardware -- which used to surface as an
unexplained failure to open the cameras, or a hang.

Settings also has **Release Cameras** and **Reopen Cameras**, so the hardware can
be handed to another program and taken back without restarting. Both refuse while
a recording is in progress.

`MIN_WIDTH` / `MIN_HEIGHT` / `MIN_FPS` in `camera_config.py` are a quality
*target*, not a gate. Settings recommends the best mode that clears them, sorts
those to the top of each dropdown and marks the rest `below target`, but saving
and recording still work underneath it -- a rig that cannot reach the target
would otherwise be impossible to use at all. The warnings appear in a yellow
banner after saving and after starting a take. Set `ENFORCE_QUALITY_FLOOR = True`
to make the target a hard requirement again.

### One frame rate for all three angles

`segment_takes.py` finds the repetition boundaries on one angle and applies them
to the other two **by frame number**, so the angles have to share a frame rate.
Each `VideoWriter` is built from the rate its camera negotiated, and all three
write on one shared clock, so equal rates give equal frame counts and frame N is
the same instant everywhere. Unequal rates silently misalign every cut.

Settings therefore has a single **Frame Rate (all angles)** control instead of a
per-camera rate. It offers only the rates all three selected cameras can deliver,
and each camera's `Camera Mode` then chooses a resolution at that rate. Changing
a camera re-derives the shared list. If the three have no rate in common the
control says so and each angle keeps its own, which is the one case where the cuts
will not line up.

A camera can still fall short of the rate it was given -- 1280x720 uncompressed
is about 440 Mbps, so two of them on one USB 2.0 bus will each deliver well under
30fps. That does not break alignment: the writer duplicates the most recent frame
to keep the shared clock, so the file is choppy but still frame-aligned with the
others. Recording warns when the negotiated rates differ.

macOS still falls back to plain OpenCV indices; verify those in Settings after
reconnecting anything.
