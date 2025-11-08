import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime
import tempfile
import time
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration
import av

# Page configuration
st.set_page_config(
    page_title="Aegis AI - PPE Compliance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme and styling
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stApp {
        background-color: #0e1117;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e2530 0%, #262d3d 100%);
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #2d3748;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .status-active {
        color: #10b981;
        font-weight: bold;
        font-size: 18px;
    }
    .helmet-badge {
        background-color: #10b981;
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-size: 12px;
    }
    .no-helmet-badge {
        background-color: #ef4444;
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-size: 12px;
    }
    h1 {
        color: #f1f5f9;
        font-weight: 700;
    }
    h2, h3 {
        color: #e2e8f0;
    }
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
    }
    .alert-box {
        background-color: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 15px;
        border-radius: 8px;
        color: #92400e;
        margin: 10px 0;
    }
    .success-box {
        background-color: #d1fae5;
        border-left: 4px solid #10b981;
        padding: 15px;
        border-radius: 8px;
        color: #065f46;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# RTC Configuration for WebRTC
RTC_CONFIGURATION = RTCConfiguration(
    {
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302",
                    "stun:global.stun.twilio.com:3478"
                ]
            }
        ]
    }
)

# Initialize session state
if 'event_log' not in st.session_state:
    st.session_state.event_log = []
if 'total_persons' not in st.session_state:
    st.session_state.total_persons = 0
if 'compliance_rate' not in st.session_state:
    st.session_state.compliance_rate = 0.0
if 'frames_processed' not in st.session_state:
    st.session_state.frames_processed = 0
if 'helmet_count' not in st.session_state:
    st.session_state.helmet_count = 0
if 'no_helmet_count' not in st.session_state:
    st.session_state.no_helmet_count = 0
if 'live_active' not in st.session_state:
    st.session_state.live_active = False
if 'historical_data' not in st.session_state:
    dates = pd.date_range(start='2025-11-01', periods=7, freq='D')
    st.session_state.historical_data = pd.DataFrame({
        'date': dates,
        'compliance': [82, 79, 85, 83, 88, 86, 87]
    })
if 'model_path' not in st.session_state:
    st.session_state.model_path = 'best.pt'
if 'confidence_threshold' not in st.session_state:
    st.session_state.confidence_threshold = 0.5
if 'selected_zone' not in st.session_state:
    st.session_state.selected_zone = 'Zone 1'

# Load YOLO model
@st.cache_resource
def load_model(model_path):
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def log_event(zone, status, confidence):
    """Log detection event"""
    event = {
        'time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'zone': zone,
        'status': status,
        'confidence': f"{confidence:.2f}"
    }
    st.session_state.event_log.append(event)
    if len(st.session_state.event_log) > 100:
        st.session_state.event_log = st.session_state.event_log[-100:]

def update_compliance():
    """Update compliance metrics"""
    total = st.session_state.helmet_count + st.session_state.no_helmet_count
    st.session_state.total_persons = st.session_state.no_helmet_count
    if total > 0:
        st.session_state.compliance_rate = (st.session_state.helmet_count / total) * 100
    else:
        st.session_state.compliance_rate = 0.0

# Video Transformer Class for WebRTC
class PPEVideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.model = None
        self.confidence = 0.5
        self.zone = "Zone 1"
        self.frame_count = 0

    def set_model(self, model):
        self.model = model

    def set_confidence(self, conf):
        self.confidence = conf

    def set_zone(self, zone):
        self.zone = zone

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")

        if self.model is None:
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        self.frame_count += 1

        # Process every frame for live feed
        try:
            results = self.model(img, conf=self.confidence, verbose=False)

            helmet_count = 0
            no_helmet_count = 0

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = self.model.names[cls]
                    label_lower = label.lower()
                    is_non_compliant = ("no" in label_lower) or ("without" in label_lower)

                    # Color coding
                    if label == 'helmet':
                        color = (0, 255, 0)  # Green
                        helmet_count += 1
                    elif is_non_compliant:
                        color = (0, 0, 255)  # Red
                        no_helmet_count += 1
                        # Log non-compliance event
                        if self.frame_count % 30 == 0:  # Log every 30 frames (~1 sec)
                            log_event(self.zone, label, conf)
                    else:
                        color = (255, 255, 0)  # Yellow
                        continue

                    # Draw bounding box
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                    # Draw label background
                    label_text = f"{label} {conf:.2f}"
                    (text_width, text_height), _ = cv2.getTextSize(
                        label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                    )
                    cv2.rectangle(img, (x1, y1 - text_height - 10),
                                (x1 + text_width, y1), color, -1)
                    cv2.putText(img, label_text, (x1, y1 - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Update session state (only every 30 frames to reduce overhead)
            if self.frame_count % 30 == 0:
                st.session_state.helmet_count += helmet_count
                st.session_state.no_helmet_count += no_helmet_count
                st.session_state.frames_processed = self.frame_count
                update_compliance()

            # Add info overlay
            overlay = img.copy()
            cv2.rectangle(overlay, (10, 10), (300, 100), (0, 0, 0), -1)
            img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)

            cv2.putText(img, f"Zone: {self.zone}", (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(img, f"Helmet: {helmet_count} | No Helmet: {no_helmet_count}",
                       (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(img, f"Frames: {self.frame_count}", (20, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        except Exception as e:
            cv2.putText(img, f"Error: {str(e)[:50]}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

def process_frame(frame, model, confidence_threshold=0.5):
    """Process a single frame and return annotated frame with detections"""
    results = model(frame, conf=confidence_threshold, verbose=False)

    helmet_count = 0
    no_helmet_count = 0
    detections = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]
            label_lower = label.lower()
            is_non_compliant = ("no" in label_lower) or ("without" in label_lower)

            if label == 'helmet':
                color = (0, 255, 0)
                helmet_count += 1
            elif is_non_compliant:
                color = (0, 0, 255)
                no_helmet_count += 1
            else:
                color = (255, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label_text = f"{label} {conf:.2f}"
            cv2.putText(frame, label_text, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            detections.append({
                'label': label,
                'confidence': conf,
                'bbox': (x1, y1, x2, y2),
                'non_compliant': is_non_compliant
            })

    return frame, helmet_count, no_helmet_count, detections

def create_compliance_gauge(compliance_rate):
    """Create a donut chart for compliance rate"""
    fig = go.Figure(go.Pie(
        values=[compliance_rate, 100-compliance_rate],
        labels=['Compliant', 'Non-Compliant'],
        hole=0.7,
        marker=dict(colors=['#10b981', '#ef4444']),
        textinfo='none',
        hoverinfo='label+percent'
    ))

    fig.add_annotation(
        text=f"{compliance_rate:.0f}%",
        x=0.5, y=0.5,
        font=dict(size=36, color='#10b981', family='Arial Black'),
        showarrow=False
    )

    fig.update_layout(
        showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(t=0, b=0, l=0, r=0),
        height=200
    )

    return fig

def create_trend_chart(data):
    """Create compliance trend line chart"""
    fig = px.line(data, x='date', y='compliance',
                  labels={'compliance': 'Compliance %', 'date': 'Date'},
                  markers=True)

    fig.update_traces(
        line=dict(color='#3b82f6', width=3),
        marker=dict(size=8, color='#3b82f6')
    )

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(30, 37, 48, 0.5)',
        font=dict(color='#e2e8f0'),
        xaxis=dict(
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)',
            title_font=dict(size=12)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)',
            range=[0, 100],
            title_font=dict(size=12)
        ),
        margin=dict(t=20, b=40, l=40, r=20),
        height=200
    )

    return fig

# Header
col_logo, col_title, col_status = st.columns([1, 6, 2])
with col_logo:
    st.markdown("### 🛡️")
with col_title:
    st.markdown("# Aegis AI")
    st.markdown("### Encouraging Safety, Not Surveillance")
with col_status:
    st.markdown("<p class='status-active'>● ACTIVE</p>", unsafe_allow_html=True)

st.divider()

# Main layout
left_panel, right_panel = st.columns([3, 2])

# LEFT PANEL - Live Processing
with left_panel:
    st.markdown("## 🎥 Live Processing")

    # Input mode selection
    input_mode = st.radio(
        "Select Input Mode:",
        ["📷 Image Upload", "🎬 Video Upload", "📹 Live Camera Feed"],
        horizontal=True,
        key="input_mode"
    )

    # Configuration in sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        st.session_state.model_path = st.text_input(
            "Model Path:",
            value=st.session_state.model_path,
            help="Path to your trained YOLO model"
        )

        st.session_state.confidence_threshold = st.slider(
            "Confidence Threshold:",
            0.0, 1.0,
            st.session_state.confidence_threshold,
            0.05
        )

        st.session_state.selected_zone = st.selectbox(
            "Select Zone:",
            ["Zone 1", "Zone 2", "Zone 3", "Zone 4"],
            index=["Zone 1", "Zone 2", "Zone 3", "Zone 4"].index(st.session_state.selected_zone)
        )

        st.divider()

        st.markdown("### 📊 Live Stats")
        st.metric("🚫 No Helmet Count", st.session_state.total_persons)
        st.metric("Helmet Detected", st.session_state.helmet_count)
        st.metric("Frames Processed", f"{st.session_state.frames_processed:,}")

        if st.button("🔄 Reset Counters"):
            st.session_state.helmet_count = 0
            st.session_state.no_helmet_count = 0
            st.session_state.frames_processed = 0
            st.session_state.total_persons = 0
            st.session_state.compliance_rate = 0.0
            st.rerun()

    st.divider()

    # Process based on input mode
    if input_mode == "📷 Image Upload":
        uploaded_file = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png'])

        col1, col2 = st.columns(2)

        if uploaded_file is not None:
            model = load_model(st.session_state.model_path)

            if model is not None:
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                with col1:
                    st.markdown("#### Original Image")
                    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

                with st.spinner("Processing..."):
                    processed_frame, helmet_count, no_helmet_count, detections = process_frame(
                        image, model, st.session_state.confidence_threshold
                    )

                    total = helmet_count + no_helmet_count
                    if total > 0:
                        st.session_state.helmet_count += helmet_count
                        st.session_state.no_helmet_count += no_helmet_count
                        update_compliance()

                        for det in detections:
                            if det['non_compliant']:
                                log_event(st.session_state.selected_zone, det['label'], det['confidence'])

                with col2:
                    st.markdown("#### Detected")
                    st.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB))

                st.markdown(f"""
                <div class='success-box'>
                    <strong>✅ Detection Complete!</strong><br>
                    Helmet: {helmet_count} | No Helmet: {no_helmet_count}
                </div>
                """, unsafe_allow_html=True)

    elif input_mode == "🎬 Video Upload":
        uploaded_video = st.file_uploader("Upload a video", type=['mp4', 'avi', 'mov'])

        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())

            model = load_model(st.session_state.model_path)

            if model is not None:
                process_btn = st.button("▶️ Process Video")

                if process_btn:
                    cap = cv2.VideoCapture(tfile.name)

                    stframe = st.empty()
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    current_frame = 0

                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break

                        if current_frame % 5 == 0:
                            processed_frame, h_count, nh_count, detections = process_frame(
                                frame, model, st.session_state.confidence_threshold
                            )

                            st.session_state.helmet_count += h_count
                            st.session_state.no_helmet_count += nh_count

                            stframe.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB))

                            for det in detections:
                                if det['non_compliant']:
                                    log_event(st.session_state.selected_zone, det['label'], det['confidence'])

                        current_frame += 1
                        st.session_state.frames_processed = current_frame
                        if frame_count:
                            progress_bar.progress(min(current_frame / frame_count, 1.0))
                        status_text.text(f"Processing frame {current_frame}/{frame_count if frame_count else '?'}")

                    cap.release()
                    update_compliance()

                    st.markdown(f"""
                    <div class='success-box'>
                        <strong>✅ Video Processing Complete!</strong><br>
                        Total Helmet: {st.session_state.helmet_count} | No Helmet: {st.session_state.no_helmet_count}
                    </div>
                    """, unsafe_allow_html=True)

    else:  # Live Camera Feed
        st.markdown("""
        <div class='alert-box'>
            <strong>⚠️ Camera Requirements:</strong><br>
            • Your browser will request camera permission<br>
            • Use HTTPS connection (ngrok provides this)<br>
            • Best performance on Chrome/Edge browsers<br>
            • If camera doesn't appear, check browser permissions
        </div>
        """, unsafe_allow_html=True)

        # Load model for live feed
        model = load_model(st.session_state.model_path)

        if model is not None:
            st.markdown("#### 📹 Live Camera Stream")

            # Create WebRTC streamer
            ctx = webrtc_streamer(
                key="ppe-detection",
                mode="sendrecv",
                rtc_configuration=RTC_CONFIGURATION,
                video_transformer_factory=PPEVideoTransformer,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 1280},
                        "height": {"ideal": 720}
                    },
                    "audio": False
                },
                async_processing=True,
            )

            # Pass model and settings to transformer
            if ctx.video_transformer:
                ctx.video_transformer.set_model(model)
                ctx.video_transformer.set_confidence(st.session_state.confidence_threshold)
                ctx.video_transformer.set_zone(st.session_state.selected_zone)
                st.session_state.live_active = ctx.state.playing
            else:
                st.session_state.live_active = False

            st.markdown("""
            <div style='margin-top: 20px; padding: 15px; background-color: #1e2530; border-radius: 8px;'>
                <strong>💡 Tips:</strong><br>
                • Click "START" to begin streaming<br>
                • Detections happen in real-time<br>
                • Check sidebar for live statistics<br>
                • Events are automatically logged when helmets are missing
            </div>
            """, unsafe_allow_html=True)
        else:
            st.error("❌ Failed to load model. Please check the model path.")

# RIGHT PANEL - Metrics & Analytics
with right_panel:
    st.markdown("## 📊 Analytics Dashboard")

    # Auto-refresh when live feed is active
    if st.session_state.live_active:
        time.sleep(2)
        st.rerun()

    # Key Metrics
    metric_col1, metric_col2 = st.columns(2)

    with metric_col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("🚫 No Helmet Count", st.session_state.total_persons)
        st.markdown("</div>", unsafe_allow_html=True)

    with metric_col2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("✅ Compliance", f"{st.session_state.compliance_rate:.1f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### Helmet Compliance")
    fig_gauge = create_compliance_gauge(st.session_state.compliance_rate)
    st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("#### Compliance Trend")
    fig_trend = create_trend_chart(st.session_state.historical_data)
    st.plotly_chart(fig_trend, use_container_width=True)

    # Recent Events
    st.markdown("#### 📋 Recent Events")

    if st.session_state.event_log:
        recent_events = st.session_state.event_log[-10:][::-1]
        df_events = pd.DataFrame(recent_events)

        st.dataframe(
            df_events,
            use_container_width=True,
            hide_index=True,
            column_config={
                "time": st.column_config.TextColumn("Time", width="medium"),
                "zone": st.column_config.TextColumn("Zone", width="small"),
                "status": st.column_config.TextColumn("Status", width="small"),
                "confidence": st.column_config.TextColumn("Confidence", width="small")
            }
        )
    else:
        st.info("No events logged yet. Start processing to see events.")

    # Export options
    st.divider()
    col_export1, col_export2 = st.columns(2)

    with col_export1:
        if st.button("📥 Export Log"):
            if st.session_state.event_log:
                df = pd.DataFrame(st.session_state.event_log)
                csv = df.to_csv(index=False)
                st.download_button(
                    "Download CSV",
                    csv,
                    f"event_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    "text/csv"
                )

    with col_export2:
        if st.button("🗑️ Clear Log"):
            st.session_state.event_log = []
            st.rerun()

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #64748b; padding: 20px;'>
    <p>🛡️ Aegis AI - Human-Centered Safety Compliance System</p>
    <p style='font-size: 12px;'>Privacy-Aware | Non-Punitive | Worker-Focused</p>
</div>
""", unsafe_allow_html=True)
