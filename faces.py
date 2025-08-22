import cv2
import sys

def try_open_camera(max_index: int = 3) -> cv2.VideoCapture:
    """Перебирает индексы камер (0..max_index), пока не найдёт рабочую."""
    for idx in range(0, max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
        if cap.isOpened():
            print(f"✅ Камера открыта (index={idx})")
            return cap
        cap.release()
    return cv2.VideoCapture()  # пустая

def main():
    # Загружаем каскад для лиц
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        print("❌ Ошибка: каскад не загрузился.")
        print("Проверь наличие файла:", cascade_path)
        print("На Arch Linux пакет: pacman -S opencv")
        sys.exit(1)

    # Камера
    cap = try_open_camera()
    if not cap.isOpened():
        print("❌ Не удалось открыть камеру. Попробуй другой индекс (0/1/2).")
        sys.exit(1)

    print("[ГОРЯЧИЕ КЛАВИШИ]  q — выход")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("⚠️ Кадр не получен. Камера отключена?")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Поиск лиц
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            # Рисуем прямоугольники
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
