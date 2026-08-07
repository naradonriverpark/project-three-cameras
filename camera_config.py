"""
Recording app settings.

Edit this file when the camera nodes or default recording options change.
The web app also has a Settings page that can save back into this file.
"""

# Local browser app address.
SERVER_HOST = '127.0.0.1'
SERVER_PORT = 8765

# OpenCV backend. Linux usually uses "v4l2".
# Other useful values are "auto", "dshow" for Windows, and "avfoundation" for macOS.
CAMERA_BACKEND = 'auto'

# Dataset quality floor. Every angle must clear this or recording is refused,
# and Settings will not offer modes below it.
MIN_WIDTH = 1280
MIN_HEIGHT = 720
MIN_FPS = 24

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
# recordings/hello/left_angle/hello_left_angle_take_001.mp4
OUTPUT_ROOT = 'recordings'
VIDEO_EXTENSION = '.mp4'
VIDEO_CODEC = 'mp4v'
TAKE_DIGITS = 3

# Vocabulary/progress tracking.
# vocabulary.csv is generated from the workbook and should be committed.
# recording_progress.csv is also safe to commit; recordings/ stays ignored.
VOCAB_WORKBOOK = 'run-check_วิดีโอ500คำ_ชุดละ10คำ.xlsx'
VOCAB_CSV = 'vocabulary.csv'
PROGRESS_CSV = 'recording_progress.csv'
