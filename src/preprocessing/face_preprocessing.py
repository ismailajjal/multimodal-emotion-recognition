import cv2
import numpy as np
import mediapipe as mp
import torch
from torchvision import transforms


class FacePreprocessor:
    def __init__(self, image_size: int = 224, min_detection_confidence: float = 0.5):
        self.image_size = image_size
        self.mp_face = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_detection_confidence
        )
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_face_tensor(self, bgr_frame: np.ndarray):
        """
        Détecte le visage principal, le recadre et retourne un Tenseur (3, H, W).
        Retourne None si aucun visage n'est détecté (utile pour la résilience F6).
        """
        if bgr_frame is None or bgr_frame.size == 0:
            return None

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        results = self.mp_face.process(rgb_frame)

        if not results.detections:
            return None

        # Prend la détection avec la plus haute confiance
        detection = results.detections[0]
        bbox = detection.location_data.relative_bounding_box
        h, w, _ = rgb_frame.shape

        x1 = max(0, int(bbox.xmin * w))
        y1 = max(0, int(bbox.ymin * h))
        x2 = min(w, int((bbox.xmin + bbox.width) * w))
        y2 = min(h, int((bbox.ymin + bbox.height) * h))

        if x2 <= x1 or y2 <= y1:
            return None

        face_crop = rgb_frame[y1:y2, x1:x2]
        return self.transform(face_crop)