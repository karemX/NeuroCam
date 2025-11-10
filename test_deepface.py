# neurocam_eye_with_eyes_annotation.py

# Analyse oculaire avec MediaPipe :
#   - Gaze, fixations (I-DT), saccades (Engbert & Kliegl), clignements (EAR)
#   - Sauvegarde CSV + métriques + vidéo annotée
#   - Vidéo annotée = نقطتين حمراوين على العينين فقط

import os, math, time, json
import numpy as np
import pandas as pd
from moviepy.editor import VideoFileClip
from PIL import Image, ImageDraw

try:
    import mediapipe as mp
    MP_OK = True
except Exception:
    MP_OK = False

VIDEO_PATH = r"D:\Developpement\python\NeuroCam\video_input\boy2.mp4"

CENTER_TOL_X = 0.12
CENTER_TOL_Y = 0.12

# ---------- Utils ----------
def _robust_std(v):
    med = np.median(v); mad = np.median(np.abs(v - med))
    return 1.4826*mad if mad > 0 else float(np.std(v))

def detect_fixations_idt(series, fps_est, window_ms=100, disp_thr=0.05):
    if not series: return np.zeros(0, dtype=bool)
    arr = np.array(series, dtype=np.float32)
    gx, gy = arr[:,1], arr[:,2]
    n = len(arr)
    mask = np.zeros(n, dtype=bool)
    win_size = max(1, int(round((window_ms/1000.0)*fps_est)))
    for i in range(0, n-win_size):
        win_x = gx[i:i+win_size]; win_y = gy[i:i+win_size]
        disp = (win_x.max()-win_x.min()) + (win_y.max()-win_y.min())
        if disp < disp_thr:
            mask[i:i+win_size] = True
    return mask

# ---------- MediaPipe ----------
LEFT_OUTER, LEFT_INNER = 33, 133
RIGHT_INNER, RIGHT_OUTER = 362, 263
LEFT_UP, LEFT_DOWN = 159, 145
RIGHT_UP, RIGHT_DOWN = 386, 374

def _dist(p1, p2, w, h):
    dx = (p1.x - p2.x) * w
    dy = (p1.y - p2.y) * h
    return math.hypot(dx, dy)

def mediapipe_gaze(video_path, sample_step=1):
    if not MP_OK: return None, None, None, None, None
    mp_face = mp.solutions.face_mesh
    series = []; ear_series = []; eyes_series = []
    clip = VideoFileClip(video_path); fps = clip.fps or 25.0; W, H = clip.size
    idx = 0
    with mp_face.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True) as fm:
        for frame in clip.iter_frames(dtype="uint8"):
            if (idx % sample_step) != 0: idx += 1; continue
            t = idx / fps; idx += 1
            img = Image.fromarray(frame, mode="RGB"); rgb = np.array(img)
            res = fm.process(rgb)
            if not res.multi_face_landmarks:
                series.append((t, 0.5, 0.5)); ear_series.append(np.nan)
                eyes_series.append((t, (0.5,0.5), (0.5,0.5)))
                continue
            lm = res.multi_face_landmarks[0].landmark
            li = lm[468] if len(lm) > 473 else lm[LEFT_OUTER]
            ri = lm[473] if len(lm) > 473 else lm[RIGHT_INNER]
            ex = (li.x + ri.x) / 2; ey = (li.y + ri.y) / 2
            series.append((t, float(ex), float(ey)))
            eyes_series.append((t, (li.x, li.y), (ri.x, ri.y)))

            left_open = _dist(lm[LEFT_UP], lm[LEFT_DOWN], W, H)
            left_w = _dist(lm[LEFT_OUTER], lm[LEFT_INNER], W, H) + 1e-6
            right_open = _dist(lm[RIGHT_UP], lm[RIGHT_DOWN], W, H)
            right_w = _dist(lm[RIGHT_OUTER], lm[RIGHT_INNER], W, H) + 1e-6
            ear = 0.5 * ((left_open/left_w) + (right_open/right_w))
            ear_series.append(ear)
    clip.close()
    arr = np.array(series, dtype=np.float32); t = arr[:,0]
    fps_est = 1.0/np.median(np.diff(t)) if len(t) > 1 else fps

    # Blink
    ear = np.array(ear_series)
    ear = pd.Series(ear).interpolate(limit_direction="both").rolling(5,1,True).mean().values
    thr = np.median(ear) - 2.5 * _robust_std(ear)
    blink_mask = ear < thr
    blink_indices = [i for i in range(1,len(blink_mask)) if blink_mask[i] and not blink_mask[i-1]]

    # Saccades
    gx, gy = arr[:,1], arr[:,2]
    gx_s = pd.Series(gx).rolling(3,1,True).mean().values
    gy_s = pd.Series(gy).rolling(3,1,True).mean().values
    vx = np.diff(gx_s, prepend=gx_s[0]) * fps_est
    vy = np.diff(gy_s, prepend=gy_s[0]) * fps_est
    sx = _robust_std(vx); sy = _robust_std(vy)
    lam = np.sqrt((vx/(sx+1e-9))**2 + (vy/(sy+1e-9))**2)
    sacc_mask = lam > 5
    sacc_count = int(np.sum((np.diff(sacc_mask.astype(int)) > 0).astype(int)))
    dur_s = float(t[-1] - t[0]); sacc_rate = sacc_count / max(dur_s, 1e-6)

    # Fixation
    fix_mask = detect_fixations_idt(series, fps_est)

    return series, eyes_series, blink_indices, sacc_mask, fix_mask, {
        "saccade_rate_hz": sacc_rate,
        "fps_est": fps_est
    }

# ---------- CSV ----------
def build_csv(video_path, series, blink_indices, sacc_mask, fix_mask):
    target = os.path.splitext(video_path)[0] + "_eyeloop.csv"
    arr = np.array(series); t, gx, gy = arr[:,0], arr[:,1], arr[:,2]
    df = pd.DataFrame({"t":t, "gaze_x":gx, "gaze_y":gy})
    df["fixation"] = fix_mask.astype(float)
    df["saccade"] = sacc_mask.astype(float) if len(sacc_mask) == len(df) else 0.0
    df["blink"] = 0.0
    for i in blink_indices:
        if 0 <= i < len(df): df.at[i,"blink"] = 1.0
    df["pupil_area"] = 0.0
    df.to_csv(target, index=False, encoding="utf-8")
    print("[CSV] cree ->", target)
    return target

def derive_metrics(df, metrics, blink_indices, duration_s):
    gx, gy = df["gaze_x"], df["gaze_y"]
    fix_ratio = float(df["fixation"].mean())
    sacc_rate = metrics.get("saccade_rate_hz", 0.0)
    gaze_center = float(((abs(gx-0.5)<CENTER_TOL_X) & (abs(gy-0.5)<CENTER_TOL_Y)).mean())
    disp = float(np.sqrt(np.var(gx) + np.var(gy)))
    blink_rate = len(blink_indices) / (duration_s/60.0 + 1e-6)
    def norm_disp(d): return 1.0 if d<=0.2 else (0.0 if d>=1.0 else 1-(d-0.2)/(1-0.2))
    score = np.clip(0.5*fix_ratio + 0.3*gaze_center + 0.2*norm_disp(disp), 0, 1)
    return {
        "fixation_ratio": fix_ratio,
        "saccade_rate_hz": sacc_rate,
        "blink_rate_per_min": blink_rate,
        "gaze_dispersion": disp,
        "gaze_center_ratio": gaze_center,
        "eye_tracking_score": score
    }

# ---------- Vidéo annotée ----------
def write_annotated_video(video_path, out_path, series, eyes_series):
    if not series: return False
    eyes_t = np.array([e[0] for e in eyes_series])
    lxs = np.array([e[1][0] for e in eyes_series]); lys = np.array([e[1][1] for e in eyes_series])
    rxs = np.array([e[2][0] for e in eyes_series]); rys = np.array([e[2][1] for e in eyes_series])

    def eyes_at(t):
        i = int(np.argmin(np.abs(eyes_t - t)))
        return (float(lxs[i]), float(lys[i])), (float(rxs[i]), float(rys[i]))

    clip = VideoFileClip(video_path); W, H = clip.size
    def draw_overlay(get_frame, t):
        frame = get_frame(t); img = Image.fromarray(frame); draw = ImageDraw.Draw(img)
        (lx,ly),(rx,ry) = eyes_at(t)
        lx,ly = int(np.clip(lx,0,1)*W), int(np.clip(ly,0,1)*H)
        rx,ry = int(np.clip(rx,0,1)*W), int(np.clip(ry,0,1)*H)
        r = 3  # ✅ حجم أصغر للنقاط
        draw.ellipse((lx-r,ly-r,lx+r,ly+r), fill=(255,0,0))
        draw.ellipse((rx-r,ry-r,rx+r,ry+r), fill=(255,0,0))
        draw.text((10,10),"Yeux (rouge)", fill=(0,255,0))
        return np.array(img)

    annotated = clip.fl(draw_overlay)
    annotated.write_videofile(out_path, codec="libx264", audio=False, verbose=False, logger=None)
    clip.close(); annotated.close(); return True

# ---------- Analyse principale ----------
def analyze_eye_only(video_path):
    print("[Analyse] :", video_path)
    series, eyes_series, blink_indices, sacc_mask, fix_mask, met = mediapipe_gaze(video_path)
    if series is None: return {}
    build_csv(video_path, series, blink_indices, sacc_mask, fix_mask)
    clip = VideoFileClip(video_path); dur = clip.duration; clip.close()
    df = pd.read_csv(os.path.splitext(video_path)[0] + "_eyeloop.csv")
    metrics = derive_metrics(df, met, blink_indices, dur)
    print("[Resume] :")
    for k,v in metrics.items(): print(f" - {k}: {v:.2f}")
    out_path = os.path.splitext(video_path)[0] + "_annotated.mp4"
    write_annotated_video(video_path, out_path, series, eyes_series)
    print("[Video annotee] :", out_path)
    return metrics

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_path = VIDEO_PATH
    analyze_eye_only(video_path)
