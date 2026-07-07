
# Smart Face Attendance System — Full Working App
import streamlit as st
import cv2
import face_recognition
import numpy as np
import os
import pandas as pd
import pickle
from datetime import datetime

st.set_page_config(page_title="Smart Face Attendance", page_icon="📸", layout="wide")

# ── Custom Styling ──────────────────────────────────────────────────────────
st.markdown("""
<style>
#MainMenu, footer, header {visibility:hidden;}
.block-container{padding-top:1.2rem;}
.card{background:#262730;padding:18px;border-radius:12px;border:1px solid #4a4a4a;}
</style>
""", unsafe_allow_html=True)

# ── Constants ───────────────────────────────────────────────────────────────
CSV_FILE = "attendance.csv"
PICKLE_FILE = "face_encodings.pkl"
KNOWN_FACE_DIR = "known_face"
TOLERANCE = 0.5  # lower = stricter matching

# ── Ensure required files/dirs exist ────────────────────────────────────────
os.makedirs(KNOWN_FACE_DIR, exist_ok=True)
if not os.path.exists(CSV_FILE):
    pd.DataFrame(columns=["Name", "Status", "Time"]).to_csv(CSV_FILE, index=False)

# ── Load face encodings ────────────────────────────────────────────────────
@st.cache_resource
def load_face_model():
    """Load known face encodings from pickle file, or build from images."""
    if os.path.exists(PICKLE_FILE):
        with open(PICKLE_FILE, "rb") as f:
            data = pickle.load(f)
        return data["encodings"], data["names"]
    else:
        # Build encodings from known_face directory
        encodings, names = [], []
        for name in os.listdir(KNOWN_FACE_DIR):
            person_folder = os.path.join(KNOWN_FACE_DIR, name)
            if not os.path.isdir(person_folder):
                continue
            for fn in os.listdir(person_folder):
                if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    img = face_recognition.load_image_file(
                        os.path.join(person_folder, fn)
                    )
                    face_encs = face_recognition.face_encodings(img)
                    if face_encs:
                        encodings.append(face_encs[0])
                        names.append(name)
        # Save for next time
        with open(PICKLE_FILE, "wb") as f:
            pickle.dump({"encodings": encodings, "names": names}, f)
        return encodings, names

known_encodings, known_names = load_face_model()

# ── Helper: check if attendance action is valid ─────────────────────────────
def can_mark(name, status):
    """Ensure Login → Logout → Login order per person per day."""
    df = pd.read_csv(CSV_FILE)
    if df.empty:
        return status == "Login"
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    today = datetime.now().date()
    today_entries = df[df["Time"].dt.date == today]
    person_entries = today_entries[today_entries["Name"] == name].sort_values(
        "Time", ascending=False
    )
    if person_entries.empty:
        return status == "Login"
    last_status = person_entries.iloc[0]["Status"]
    return (last_status == "Login" and status == "Logout") or \
           (last_status == "Logout" and status == "Login")

# ── Page Header ─────────────────────────────────────────────────────────────
st.title("📸 Smart Face Attendance System")
st.caption("AI-Powered Face Recognition Attendance")

# ── Dashboard Metrics ───────────────────────────────────────────────────────
try:
    df = pd.read_csv(CSV_FILE)
except Exception:
    df = pd.DataFrame(columns=["Name", "Status", "Time"])

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("👥 Registered Faces", len(set(known_names)) if known_names else 0)
with c2:
    today = datetime.now().date()
    if not df.empty:
        t = pd.to_datetime(df["Time"], errors="coerce")
        cnt = (t.dt.date == today).sum()
    else:
        cnt = 0
    st.metric("📅 Today's Entries", cnt)
with c3:
    st.metric("🕒 Current Time", datetime.now().strftime("%H:%M:%S"))

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ System Status")
    if known_encodings:
        st.success(f"🟢 Model Loaded — {len(known_encodings)} encoding(s)")
        st.info(f"Known people: **{', '.join(sorted(set(known_names)))}**")
    else:
        st.error("🔴 No face encodings found!")
        st.warning(
            "Add face images to `known_face/<person_name>/` and "
            "delete `face_encodings.pkl` to rebuild."
        )
    st.divider()
    st.info("📷 Capture your face using the camera below to mark attendance.")

# ── Main Layout: Camera + Recognition ──────────────────────────────────────
left, right = st.columns([2, 1])

with left:
    uploaded = st.camera_input("📸 Capture Face")

# ── Face Recognition Logic ──────────────────────────────────────────────────
recognized = None
confidence = 0.0

if uploaded and known_encodings:
    # Decode the captured image
    bytes_data = uploaded.getvalue()
    nparr = np.frombuffer(bytes_data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locs = face_recognition.face_locations(rgb)
    face_encs = face_recognition.face_encodings(rgb, face_locs)

    if face_encs:
        for enc in face_encs:
            matches = face_recognition.compare_faces(
                known_encodings, enc, tolerance=TOLERANCE
            )
            dists = face_recognition.face_distance(known_encodings, enc)

            if len(dists) > 0:
                best_idx = np.argmin(dists)
                if matches[best_idx]:
                    recognized = known_names[best_idx]
                    confidence = round((1 - dists[best_idx]) * 100, 1)
                    break
    elif face_locs:
        # Faces found but couldn't encode — unlikely but possible
        st.warning("⚠️ Face detected but encoding failed. Try again.")

# ── Recognition Results Panel ───────────────────────────────────────────────
with right:
    st.subheader("🔍 Recognition")

    if not known_encodings:
        st.error("No model loaded — cannot recognize faces.")
    elif not uploaded:
        st.info("👈 Take a photo to start recognition.")
    elif recognized:
        st.success("✅ Face Recognized!")
        st.metric("Employee", recognized)
        st.metric("Confidence", f"{confidence}%")

        status = st.radio(
            "Attendance Action", ["Login", "Logout"], horizontal=True
        )

        if st.button("✅ Mark Attendance", use_container_width=True):
            if can_mark(recognized, status):
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                new_row = pd.DataFrame(
                    [[recognized, status, now]],
                    columns=["Name", "Status", "Time"],
                )
                df = pd.concat([df, new_row], ignore_index=True)
                df.to_csv(CSV_FILE, index=False)
                st.balloons()
                st.success(f"🎉 {recognized} marked **{status}** at {now}")
            else:
                st.error(
                    "⚠️ Invalid action — check your last status. "
                    "(Must alternate Login ↔ Logout)"
                )
    else:
        st.warning("❌ No known face detected.")
        st.caption("Make sure you are registered and face the camera clearly.")

# ── Attendance Log ──────────────────────────────────────────────────────────
st.divider()
st.subheader("📋 Attendance Log")

# Re-read in case we just wrote
df_log = pd.read_csv(CSV_FILE)
if not df_log.empty:
    df_log["Time"] = pd.to_datetime(df_log["Time"], errors="coerce")
    df_log = df_log.sort_values("Time", ascending=False)
st.dataframe(df_log, use_container_width=True, hide_index=True)
