import time

import requests
import streamlit as st

from client import call

st.title("AerialVision: video tracking")
upload = st.file_uploader("Drone video", type=["mp4", "avi"])
if upload and st.button("Track objects"):
    try:
        job = call("POST", "/track", files={"file": (upload.name, upload)}).json()["job_id"]
        with st.spinner("Processing..."):
            while (info := call("GET", f"/jobs/{job}").json())["status"] in ("queued", "running"):
                time.sleep(2)
        if info["status"] == "completed":
            video = call("GET", f"/results/{job}").content
            st.video(video)
            st.download_button("Download", video, f"{job}.mp4")
        st.json(info)
    except requests.RequestException as error:
        st.error(f"API request failed: {error}")
