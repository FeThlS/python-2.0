import cv2
import argparse
import time
import sys

def try_open_camera(preferred_index: int | None = None, max_index: int = 3) -> cv2.VideoCapture:
    """Пытается открыть указанную камеру, если не получилось — перебирает 0..max_index."""
    indices = [preferred_index] if preferred_index is not None else []
    indices += [i for i in range(0, max_index + 1) if i not in indices and i is not None]

    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture()  # пустой

def set_resolution(cap: cv2.VideoCapture, width: int | None, height: int | None):
    """Пробует выставить разрешение камеры (может быть проигнорировано драйвером)."""
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

def build_parser():
    p = argparse.ArgumentParser(description="Детектор движения (реальное время) с подсчетом объектов.")
    p.add_argument("--camera", type=int, default=None, help="Индекс камеры (по умолчанию авто-поиск 0..3).")
    p.add_argument("--width", type=int, default=960, help="Желаемая ширина кадра.")
    p.add_argument("--height", type=int, default=540, help="Желаемая высота кадра.")
    p.add_argument("--history", type=int, default=500, help="Длина истории фона (MOG2).")
    p.add_argument("--var-threshold", type=float, default=16.0, help="Чувствительность MOG2.")
    p.add_argument("--min-area", type=int, default=900, help="Минимальная площадь контура, чтобы считать объект (px).")
    p.add_argument("--no-shadows", action="store_true", help="Отключить тени (чуть быстрее, меньше ложных срабатываний).")
    return p

def main():
    args = build_parser().parse_args()

    # 1) Камера
    cap = try_open_camera(args.camera)
    if not cap.isOpened():
        print("❌ Не удалось открыть ни одну веб-камеру.")
        sys.exit(1)

    set_resolution(cap, args.width, args.height)
    ok, test_frame = cap.read()
    if not ok:
        print("❌ Камера открылась, но кадр не читается.")
        cap.release()
        sys.exit(1)

    # 2) Фоновый вычитатель
    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=max(50, args.history),
        varThreshold=max(2.0, args.var_threshold),
        detectShadows=not args.no_shadows
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    show_mask = False
    mask_window_open = False
    prev_time = 0.0
    consecutive_failures = 0

    print("[ГОРЯЧИЕ КЛАВИШИ]  q — выход | m — показать/скрыть маску | r — сбросить фон | +/- — изменить min_area")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                consecutive_failures += 1
                if consecutive_failures > 5:
                    print("❌ Поток камеры прерван. Завершение.")
                    break
                time.sleep(0.02)
                continue
            consecutive_failures = 0

            frame_blur = cv2.GaussianBlur(frame, (5, 5), 0)
            fg = subtractor.apply(frame_blur)
            _, fg = cv2.threshold(fg, 250, 255, cv2.THRESH_BINARY)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=2)
            fg = cv2.dilate(fg, kernel, iterations=2)

            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            moving_boxes = []
            for c in contours:
                area = cv2.contourArea(c)
                if area < args.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                moving_boxes.append((x, y, w, h))
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

            cur = time.time()
            fps = 1.0 / (cur - prev_time) if prev_time else 0.0
            prev_time = cur

            cv2.putText(frame, f"Objects moving: {len(moving_boxes)}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"min_area: {args.min_area}px  ( +/- to change )", (10, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

            if len(moving_boxes) > 0:
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 2)

            # 6) Окна
            cv2.imshow("Motion Alarm - Camera", frame)

            # безопасная работа с маской
            if show_mask:
                cv2.imshow("Motion Mask (binary)", fg)
                mask_window_open = True
            elif mask_window_open:
                cv2.destroyWindow("Motion Mask (binary)")
                mask_window_open = False

            # 7) Горячие клавиши
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                show_mask = not show_mask
            elif key == ord('r'):
                subtractor = cv2.createBackgroundSubtractorMOG2(
                    history=max(50, args.history),
                    varThreshold=max(2.0, args.var_threshold),
                    detectShadows=not args.no_shadows
                )
                print("↺ Фон сброшен.")
            elif key in (ord('+'), ord('=')):
                args.min_area = int(args.min_area * 1.25)
                print(f"min_area -> {args.min_area}")
            elif key == ord('-'):
                args.min_area = max(100, int(args.min_area / 1.25))
                print(f"min_area -> {args.min_area}")

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
