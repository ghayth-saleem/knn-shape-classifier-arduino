"""
تصنيف مباشر (Real-time) من كاميرا اللابتوب + إرسال أمر سيريال للأردوينو
=====================================================================
- 'S' -> مربع  -> ضو أخضر
- 'C' -> دائرة -> ضو أصفر

قبل التشغيل:
1. عدّل SERIAL_PORT تحت حسب البورت عندك
   - ويندوز: مثلا "COM3"
   - لينكس: مثلا "/dev/ttyUSB0" أو "/dev/ttyACM0"
   - ماك: مثلا "/dev/tty.usbmodemXXXX"
2. تأكد إنه الموديل (knn_model.joblib) موجود بنفس المجلد (شغّل 2_train_model.py قبل)
"""

import cv2
import numpy as np
import joblib
import serial
import time

IMG_SIZE = 32
MODEL_PATH = "knn_model.joblib"
SERIAL_PORT = "COM3"   # <-- غيّرها حسب جهازك
BAUD_RATE = 9600

LABELS = {0: "square", 1: "circle"}


def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    resized = cv2.resize(edges, (IMG_SIZE, IMG_SIZE))
    return resized


def main():
    knn = joblib.load(MODEL_PATH)

    ser = None
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)  # وقت بسيط عشان الأردوينو يرستارت ويجهز
        print(f"✅ تم الاتصال بالأردوينو على {SERIAL_PORT}")
    except Exception as e:
        print(f"⚠️ تحذير: مش قادر افتح البورت السيريال ({e})")
        print("رح يستمر البرنامج بالعرض بس بدون إرسال للأردوينو")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ مش قادر افتح الكاميرا")
        return

    last_sent = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed = preprocess(frame)
        feature = processed.flatten().reshape(1, -1)

        pred = knn.predict(feature)[0]
        label = LABELS[pred]

        display = frame.copy()
        color = (0, 255, 0) if label == "square" else (0, 255, 255)
        cv2.putText(display, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, color, 2)

        cv2.imshow("Camera", display)
        cv2.imshow("Processed (Model Input)",
                   cv2.resize(processed, (300, 300), interpolation=cv2.INTER_NEAREST))

        # نرسل بس لما التصنيف يتغيّر، عشان ما نغرق السيريال برسائل مكررة
        if ser is not None and label != last_sent:
            command = 'S' if label == "square" else 'C'
            ser.write(command.encode())
            print(f"📤 تم ارسال: {command} ({label})")
            last_sent = label

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    if ser is not None:
        ser.close()


if __name__ == "__main__":
    main()
