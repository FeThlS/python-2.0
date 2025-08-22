import cv2
import time
import argparse
import sys

def try_open_camera(preffered_index: int | None= None, max_index: int = 3) -> cv2.VideoCapture:
    indices = [preffered_index] if preffered_index is not None else []
    indices += [i for i in range(0, max_index + 1) if i not in indices and i is not None]

    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture()

def main():
    cascade_path = "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        print("Не удалось загрузить каскад, проверь наличие каскада в папке!")
        sys.exit(1)
    
    cap = try_open_camera()
    if not cap.isOpened():
        print("НЕ удалось открыть камеру! Проверь подключение!")
        sys.exit(1)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print('Чет не так, проверь камеру!')
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            cv2.putText(frame, f"Faces: {len(faces)}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            cv2.imshow("Face Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()



# https://github.com/opencv/opencv/blob/4.x/data/haarcascades/