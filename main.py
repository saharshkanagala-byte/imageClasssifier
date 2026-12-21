"""Run YOLOv5 object detection on a YouTube video and save the annotated result."""
from time import perf_counter

import cv2
import torch
import yt_dlp


class YouTubeDetector:
    def __init__(self, url, out_file="output.avi", threshold=0.2):
        self.url = url
        self.out_file = out_file
        self.threshold = threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
        self.model.to(self.device)
        self.classes = self.model.names

    def get_video_stream(self):
        """Download the YouTube video, then open the local file."""
        options = {
            "format": "bestvideo[height<=360][vcodec^=avc1]/best[height<=360]",
            "outtmpl": "input_%(id)s.%(ext)s",
        }
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(self.url, download=True)
            path = ydl.prepare_filename(info)
        return cv2.VideoCapture(path)

    def score_frame(self, frame):
        """Return class labels and normalized [x1, y1, x2, y2, score] rows."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # the model expects RGB
        results = self.model(rgb)
        detections = results.xyxyn[0].cpu().numpy()
        return detections[:, -1].astype(int), detections[:, :-1]

    def plot_boxes(self, results, frame):
        """Draw boxes and labels for detections above the threshold."""
        labels, coords = results
        height, width = frame.shape[:2]
        for label, row in zip(labels, coords):
            if row[4] < self.threshold:
                continue
            x1, y1 = int(row[0] * width), int(row[1] * height)
            x2, y2 = int(row[2] * width), int(row[3] * height)
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, self.classes[int(label)], (x1, max(y1 - 5, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return frame

    def __call__(self):
        player = self.get_video_stream()
        if not player.isOpened():
            raise RuntimeError("Could not open the video stream.")

        size = (int(player.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(player.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        source_fps = player.get(cv2.CAP_PROP_FPS) or 20
        out = cv2.VideoWriter(self.out_file, cv2.VideoWriter_fourcc(*"MJPG"),
                              source_fps, size)
        try:
            while True:
                ret, frame = player.read()
                if not ret:
                    break
                frame = self.plot_boxes(self.score_frame(frame), frame)
                out.write(frame)
                cv2.imshow("Detections (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            player.release()
            out.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    detector = YouTubeDetector("https://www.youtube.com/watch?v=wqctLW0Hb_0")
    detector()