import cv2

video_path = r"D:\Developpement\python\NeuroCam\video_input\video1.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ OpenCV لم يتمكن من فتح الفيديو. جرب تحويله إلى صيغة أخرى.")
else:
    print("✅ OpenCV فتح الفيديو بنجاح.")
    ret, frame = cap.read()
    if ret:
        print(f"📏 أبعاد أول إطار: {frame.shape}")
    else:
        print("⚠️ لم أستطع قراءة الإطار الأول.")

cap.release()
