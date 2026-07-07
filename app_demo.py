
# Professional Streamlit Face Attendance UI (template)
import streamlit as st
import pandas as pd
from datetime import datetime

st.set_page_config(page_title="Smart Face Attendance", page_icon="📸", layout="wide")

st.markdown("""
<style>
#MainMenu, footer, header {visibility:hidden;}
.block-container{padding-top:1.2rem;}
.card{background:#262730;padding:18px;border-radius:12px;border:1px solid #4a4a4a;}
</style>
""", unsafe_allow_html=True)

st.title("📸 Smart Face Attendance System")
st.caption("AI Powered Face Recognition Attendance")

try:
    df = pd.read_csv("attendance.csv")
except:
    df = pd.DataFrame(columns=["Name","Status","Time"])

c1,c2,c3=st.columns(3)
with c1:
    st.metric("Employees", df["Name"].nunique() if not df.empty else 0)
with c2:
    today=datetime.now().date()
    if not df.empty:
        t=pd.to_datetime(df["Time"],errors="coerce")
        cnt=(t.dt.date==today).sum()
    else:
        cnt=0
    st.metric("Today's Entries", cnt)
with c3:
    st.metric("Current Time", datetime.now().strftime("%H:%M:%S"))

with st.sidebar:
    st.header("System Status")
    st.success("🟢 Ready")
    st.info("Place your face in front of the camera.")

left,right=st.columns([2,1])

with left:
    uploaded=st.camera_input("Capture Face")

recognized=None
confidence=0.0

if uploaded:
    # Integrate your existing face_recognition logic here.
    # Set recognized and confidence from your code.
    recognized="Demo User"
    confidence=98.6

with right:
    st.subheader("Recognition")
    if recognized:
        st.success("Face Recognized")
        st.metric("Employee", recognized)
        st.metric("Confidence", f"{confidence:.1f}%")
        status=st.radio("Attendance",["Login","Logout"],horizontal=True)
        if st.button("✅ Mark Attendance",use_container_width=True):
            now=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            new=pd.DataFrame([[recognized,status,now]],columns=["Name","Status","Time"])
            df=pd.concat([df,new],ignore_index=True)
            df.to_csv("attendance.csv",index=False)
            st.balloons()
            st.success(f"{recognized} marked {status}")
    else:
        st.warning("No known face detected.")

st.divider()
st.subheader("📋 Attendance Log")
if not df.empty:
    df["Time"]=pd.to_datetime(df["Time"],errors="coerce")
    df=df.sort_values("Time",ascending=False)
st.dataframe(df,use_container_width=True,hide_index=True)
