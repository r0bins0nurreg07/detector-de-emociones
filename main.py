import cv2
from deepface import DeepFace


VIDEO_PATH = "-----------------"
MIN_CONFIDENCE = 50
PROCESS_EVERY_FRAMES = 5
FRAME_DELAY = 1

EMOTIONS = {
    "happy": "Feliz",
    "sad": "Tristeza",
    "neutral": "Neutral",
}


def biggest_face(faces):
    return None if len(faces) == 0 else max(faces, key=lambda face: face[2] * face[3])


def crop_face(frame, face):
    x, y, w, h = face
    return frame[y:y + h, x:x + w]


def detect_emotion(face):
    result = DeepFace.analyze(face, actions=["emotion", "gender"], enforce_detection=False, silent=True)
    data = result[0] if isinstance(result, list) else result
    scores = data.get("emotion", {})

    emotion = max(EMOTIONS, key=lambda key: scores.get(key, 0))
    confidence = scores.get(emotion, 0)
    label = f"{EMOTIONS[emotion]} {confidence:.0f}%"
    gender = data.get("dominant_gender", "")

    if confidence < MIN_CONFIDENCE:
        label = f"Incierto ({label})"
    return f"{label} - {gender}"


def draw_result(frame, face, text):
    x, y, w, h = face
    label_width = max(170, len(text) * 13)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
    cv2.rectangle(frame, (x, y - 30), (x + label_width, y), (255, 255, 0), -1)
    cv2.putText(frame, text, (x + 6, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)


def main():
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    video = cv2.VideoCapture(VIDEO_PATH)

    if face_detector.empty() or not video.isOpened():
        print(f"Error: no se pudo abrir el detector o el video: {VIDEO_PATH}")
        return 1

    frame_count = 0
    last_result = ""

    while video.isOpened():
        ok, frame = video.read()
        if not ok:
            break

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
        face = biggest_face(faces)

        if face is not None:
            try:
                if frame_count % PROCESS_EVERY_FRAMES == 0 or not last_result:
                    last_result = detect_emotion(crop_face(frame, face))
                draw_result(frame, face, last_result)
            except Exception:
                pass

        cv2.imshow("Detector de Emociones", frame)
        if cv2.waitKey(FRAME_DELAY) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
