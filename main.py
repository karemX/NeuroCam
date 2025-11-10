import os
from utils.extract_frames import extract_frames
from utils.analyze_frames import analyze_faces

# مسار الفيديو
video_path = "video_input/video1.mp4"

# مجلد استخراج الفريمات
frames_output = "extracted_frames"

# استخراج الصور من الفيديو
extract_frames(video_path, frames_output, step=10)

# تحليل تعابير الوجه لكل صورة
analyze_faces(frames_output)
