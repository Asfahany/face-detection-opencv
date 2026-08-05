import cv2

def detect_faces():
    # Load Haar Cascade Classifier bawaan OpenCV untuk deteksi wajah
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Inisialisasi webcam (0 untuk webcam internal)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Kamera tidak dapat diakses.")
        return

    print("Tekan tombol 'q' untuk keluar.")

    while True:
        # Baca frame dari webcam
        ret, frame = cap.read()
        if not ret:
            print("Gagal mengambil frame.")
            break

        # Ubah frame ke grayscale untuk mempercepat proses deteksi
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Deteksi wajah dalam gambar
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Gambar kotak di sekeliling wajah yang terdeteksi
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, 'Face Detected', (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Tampilkan hasil di jendela aplikasi
        cv2.imshow('Face Detection - OpenCV Project', frame)

        # Keluar jika pengguna menekan tombol 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Bersihkan resource
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_faces()
