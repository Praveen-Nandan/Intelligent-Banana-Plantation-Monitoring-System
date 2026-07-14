import os
import cv2
import numpy as np
from ultralytics import YOLO


class TreeCountingDriver:

    def __init__(self):
        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "models",
                "tree_counter.pt"
            )
        )
        self.model = YOLO(model_path)

    def detect(self, image_np):

        results = self.model.predict(
            source=image_np,
            conf=0.6,
            iou=0.45,
            classes=[0],
            max_det=500
        )

        boxes = results[0].boxes.xywh.cpu().numpy()

        filtered_boxes = []
        for (x, y, w, h) in boxes:
            if 30 < w < 300 and 30 < h < 300:
                filtered_boxes.append((x, y, w, h))

        num_trees = len(filtered_boxes)

        annotated = image_np.copy()

        for i, (x, y, w, h) in enumerate(filtered_boxes, start=1):
            x_center = int(x)
            y_center = int(y)

            cv2.circle(annotated, (x_center, y_center), 5, (0, 255, 0), -1)

            cv2.putText(
                annotated,
                str(i),
                (x_center + 8, y_center - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

        cv2.putText(
            annotated,
            f"Count: {num_trees}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        return {
            "count": num_trees,
            "annotated_image": annotated
        }