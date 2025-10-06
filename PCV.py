import cv2
import time
import mediapipe as mp

# --- Inisialisasi MediaPipe Pose & Drawing ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def main():
    # Pakai CAP_DSHOW di Windows agar kamera cepat terbuka; aman di OS lain juga
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Gagal membuka kamera. Coba ganti index ke 1 atau 2.")
        return

    # (Opsional) atur resolusi
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Inisialisasi Pose
    pose = mp_pose.Pose(
        static_image_mode=False,       # untuk video/stream
        model_complexity=1,            # 0=cepat, 1=seimbang, 2=lebih teliti
        enable_segmentation=False,     # set True kalau mau mask background
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame tidak terbaca dari kamera.")
            break

        # OpenCV default: BGR -> MediaPipe butuh RGB
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Tingkatkan performa dengan menandai image as not writeable
        img_rgb.flags.writeable = False
        results = pose.process(img_rgb)
        img_rgb.flags.writeable = True

        # Kembali ke BGR untuk ditampilkan di OpenCV
        output = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Gambar landmarks & connections jika terdeteksi
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                output,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
            )

        # Hitung FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if curr_time > prev_time else 0.0
        prev_time = curr_time

        # Tampilkan FPS
        cv2.putText(output, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Body Tracking - MediaPipe Pose", output)

        # Tekan 'q' untuk keluar
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    pose.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
