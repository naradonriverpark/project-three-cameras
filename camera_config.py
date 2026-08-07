"""
Recording app settings.

This file is committed and holds the shared project defaults, including the
Linux rig's camera nodes. The Settings page does NOT write here -- it writes
camera_config_local.py, which is gitignored, so every machine keeps its own
camera mapping without overwriting anyone else's.

Edit this file for defaults that should apply everywhere. Edit (or just save
from the Settings page) for anything specific to the machine you are on.
"""

# Local browser app address.
SERVER_HOST = '127.0.0.1'
SERVER_PORT = 8765

# OpenCV backend. Linux usually uses "v4l2".
# Other useful values are "auto", "dshow" for Windows, and "avfoundation" for macOS.
CAMERA_BACKEND = 'auto'

# Dataset quality target. Settings recommends the best mode that clears this
# and warns about anything below it, but nothing is refused: some machines
# simply cannot reach it (a RealSense behind a USB 2.0 hub tops out at
# 1280x720 @ 15fps) and a smaller take beats no take at all.
#
# Set ENFORCE_QUALITY_FLOOR = True on a rig that must never record below spec
# and the target becomes a hard requirement again -- below-target modes are
# refused by Settings and recording will not start.
MIN_WIDTH = 1280
MIN_HEIGHT = 720
MIN_FPS = 24
ENFORCE_QUALITY_FLOOR = False

# How long a camera may deliver nothing before the app calls it stalled and
# stops trusting it. A camera that drops off the USB bus goes on returning
# failed reads forever while the last good frame sits in memory, so without a
# timeout the preview looks live and a take records that frame over and over.
# Keep this well above the gap between frames (42ms at 24fps) and well below
# the length of a take.
CAMERA_STALL_SECONDS = 1.5

# Preferred mode. Settings picks the closest match to this that a camera can do.
PREFERRED_WIDTH = 1920
PREFERRED_HEIGHT = 1080
PREFERRED_FPS = 30

# Three physical camera streams.
# Keep this order as left, middle, right so saved folders stay consistent.
#
# width/height/fps/fourcc are per-camera requests:
# - use numbers like 1280, 720, 30, 60 when you want a specific mode
# - use None when you want OpenCV/the camera to keep its default
# - fourcc options commonly include "MJPG", "YUYV", or None
CAMERAS = [
    {
        "label": "left",
        "display_name": "Left Angle",
        "source": "/dev/v4l/by-id/usb-XHT_105_201105_WebCamera_01.00.00-video-index0",
        "folder": "left_angle",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "fourcc": "MJPG"
    },
    {
        "label": "middle",
        "display_name": "Middle Angle",
        "source": "/dev/v4l/by-id/usb-046d_C922_Pro_Stream_Webcam_3E629DDF-video-index0",
        "folder": "middle_angle",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "fourcc": "MJPG"
    },
    {
        "label": "right",
        "display_name": "Right Angle",
        "source": "/dev/v4l/by-id/usb-Intel_R__RealSense_TM__Depth_Camera_435i_Intel_R__RealSense_TM__Depth_Camera_435i_260343060120-video-index0",
        "folder": "right_angle",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "fourcc": "YUYV"
    }
]

# Live preview settings. These affect browser preview only, not recorded video.
# Use None to stream preview frames at the camera's original captured size.
PREVIEW_JPEG_WIDTH = 640
PREVIEW_JPEG_QUALITY = 85
PREVIEW_FPS = 15

# Recording output settings.
# OUTPUT_ROOT can be a relative folder like "recordings" or an absolute path
# on a portable drive, for example "E:/sign-recordings" on Windows or
# "/media/naradon/DRIVE/sign-recordings" on Linux.
#
# Files are saved like:
# recordings/hello/signer_02/left_angle/hello_signer_02_left_angle_take_001.mp4
OUTPUT_ROOT = 'recordings'
VIDEO_EXTENSION = '.mp4'
VIDEO_CODEC = 'mp4v'
TAKE_DIGITS = 3

# Signers.
# Every take is attributed to a signer, identified by a plain number chosen on
# the Record page before recording starts. The same word signed by two people
# gives two equally valid sets of takes, so take numbers run per signer and the
# signer sits in the path.
#
# signers.csv holds the numbers the dropdown offers. The Record page can add to
# it; nothing else writes it.
SIGNERS_CSV = 'signers.csv'
SIGNER_DIGITS = 2

# Rejected takes are moved here, never deleted. The layout mirrors OUTPUT_ROOT,
# so garbage/hello/signer_02/left_angle/... is the take that used to live at
# recordings/hello/signer_02/left_angle/... Move a folder back by hand to undo
# a rejection.
#
# A relative path lands beside OUTPUT_ROOT, not beside this file, so pointing
# OUTPUT_ROOT at a portable drive keeps rejections on that same drive -- where
# they are a rename rather than a copy of the whole take.
GARBAGE_ROOT = 'garbage'

# Vocabulary/progress tracking.
# vocabulary.csv is generated from the workbook and should be committed.
# recording_progress.csv is also safe to commit; recordings/ stays ignored.
VOCAB_WORKBOOK = 'run-check_วิดีโอ500คำ_ชุดละ10คำ.xlsx'
VOCAB_CSV = 'vocabulary.csv'
PROGRESS_CSV = 'recording_progress.csv'

# Repetition splitting (segment_takes.py).
# Each take holds the same sign performed several times. SEGMENT_ROOT receives
# one clip per repetition per angle; the original recordings are never touched.
# DETECT_ANGLE is the camera label the pose detector runs on ("auto" scores
# every angle and keeps the strongest signal).
# Absolute path to ffmpeg, used for browser review transcodes and nothing else.
# Leave empty to find it on PATH. Set it in camera_config_local.py if this
# machine keeps ffmpeg somewhere PATH does not cover.
FFMPEG_PATH = ''

SEGMENT_ROOT = 'segments'
SEGMENT_CSV = 'segments.csv'
DETECT_ANGLE = 'middle'
SEGMENT_PRE_ROLL = 1.0
SEGMENT_TAIL_PAD = 0.5

# Machine-specific overrides, loaded last so they win.
# camera_config_local.py is gitignored and is what the Settings page writes.
# Nothing above this line is ever rewritten by the app, so the Linux rig's
# camera paths survive someone saving settings on a different machine.
try:
    from camera_config_local import *  # noqa: F401,F403
except ImportError:
    pass
