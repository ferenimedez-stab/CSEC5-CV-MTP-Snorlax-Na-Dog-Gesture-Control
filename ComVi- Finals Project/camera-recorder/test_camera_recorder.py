import unittest
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from camera_recorder import (
    camera_settings_endpoint,
    next_recording_path,
    prepare_recording_frame,
    read_mjpeg_frame,
    recording_frame_count,
)


class RecordingSettingsTests(unittest.TestCase):
    def test_frame_count_matches_duration_and_fps(self):
        self.assertEqual(recording_frame_count(12, 15), 180)

    def test_frame_count_rejects_out_of_range_values(self):
        for seconds, fps in ((0, 10), (3601, 10), (10, 0), (10, 31)):
            with self.subTest(seconds=seconds, fps=fps):
                with self.assertRaises(ValueError):
                    recording_frame_count(seconds, fps)

    def test_output_path_avoids_overwriting_existing_recording(self):
        timestamp = datetime(2026, 12, 15, 5, 0, 0)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            first = next_recording_path(folder, timestamp)
            first.touch()

            self.assertEqual(
                next_recording_path(folder, timestamp),
                folder / "esp32cam_20261215_050000_1.mp4",
            )

    def test_reads_jpeg_payload_from_multipart_stream(self):
        stream = BytesIO(
            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 4\r\n\r\n"
            b"JPEG\r\n--frame\r\nContent-Type: image/jpeg\r\n"
            b"Content-Length: 3\r\n\r\nEND\r\n--frame--\r\n"
        )

        self.assertEqual(read_mjpeg_frame(stream), b"JPEG")
        self.assertEqual(read_mjpeg_frame(stream), b"END")
        self.assertIsNone(read_mjpeg_frame(stream))

    def test_rejects_mjpeg_part_without_content_length(self):
        stream = BytesIO(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")

        with self.assertRaisesRegex(ValueError, "Content-Length"):
            read_mjpeg_frame(stream)

    def test_recording_frames_are_resized_to_esp32_default_resolution(self):
        import numpy as np

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        self.assertEqual(prepare_recording_frame(frame).shape, (600, 800, 3))

    def test_recording_frame_size_follows_selected_camera_size(self):
        import numpy as np

        frame = np.zeros((600, 800, 3), dtype=np.uint8)

        self.assertEqual(prepare_recording_frame(frame, (320, 240)).shape, (240, 320, 3))

    def test_camera_settings_endpoint_uses_camera_server_port(self):
        self.assertEqual(
            camera_settings_endpoint("http://10.75.230.166:81/stream"),
            "http://10.75.230.166/camera",
        )


if __name__ == "__main__":
    unittest.main()
