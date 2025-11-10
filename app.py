import os
import sys
import subprocess
from flask import Flask, request, render_template, redirect, url_for, Markup

UPLOAD_FOLDER = "uploads"
RESULTS_FOLDER = "results"
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULTS_FOLDER"] = RESULTS_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return "⚠️ لم يتم اختيار ملف"
        file = request.files["file"]
        if file.filename == "":
            return "⚠️ اسم الملف فارغ"
        if file and allowed_file(file.filename):
            filename = file.filename
            video_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(video_path)

            # 🚀 استدعاء التحليل
            script_path = os.path.join(os.getcwd(), "test_deepface.py")
            try:
                result = subprocess.run(
                    [sys.executable, script_path, video_path],
                    check=True,
                    capture_output=True,
                    text=True
                )
            except subprocess.CalledProcessError as e:
                return f"❌ خطأ أثناء التحليل:<br><pre>{e.stderr or e.stdout}</pre>"

            # 📝 نخزن المخرجات (stdout) في ملف
            with open(os.path.join(app.config["RESULTS_FOLDER"], "last_results.txt"), "w", encoding="utf-8") as f:
                f.write(result.stdout)

            # ✅ بعد التحليل، نعرض زر فقط
            return f"""
            <h2>✅ تم التحليل بنجاح</h2>
            <form action="/show_results" method="get">
                <button type="submit">📊 إظهار التحاليل</button>
            </form>
            """

    return render_template("index.html")

@app.route("/show_results")
def show_results():
    result_file = os.path.join(app.config["RESULTS_FOLDER"], "last_results.txt")
    if os.path.exists(result_file):
        with open(result_file, "r", encoding="utf-8") as f:
            content = f.read()
        content_html = f"<pre>{content}</pre>"
    else:
        content_html = "<p>⚠️ لا توجد نتائج محفوظة</p>"

    return f"""
    <h2>📊 نتائج التحليل</h2>
    {Markup(content_html)}
    <br><br>
    <a href="/">⬅️ رجوع</a>
    """

if __name__ == "__main__":
    app.run(debug=True)
