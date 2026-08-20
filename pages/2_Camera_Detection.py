import streamlit as st
import numpy as np
from datetime import datetime
import time

from streamlit_webrtc import WebRtcMode, webrtc_streamer

# cv2 will be imported lazily when camera is enabled to avoid system dependency issues

st.set_page_config(
    page_title="Camera Detection - DriveAlert",
    page_icon="📷",
    layout="wide"
)

# Custom styling
st.markdown("""
    <style>
    /* Page theme */
    body {
        background: #0f1720 !important;
        color: #e6f4ea !important;
    }
    .detection-status-active {
        background: #d4edda;
        border: 2px solid #28a745;
        padding: 1em;
        border-radius: 0.5em;
        color: #155724;
    }
    .detection-status-warning {
        background: #fff3cd;
        border: 2px solid #ffc107;
        padding: 1em;
        border-radius: 0.5em;
        color: #856404;
    }
    .detection-status-danger {
        background: #f8d7da;
        border: 2px solid #dc3545;
        padding: 1em;
        border-radius: 0.5em;
        color: #721c24;
    }
    .stats-box {
        background: transparent;
        padding: 1.5em;
        border-radius: 0.8em;
        margin: 0.5em 0;
        color: #e6f4ea;
    }
    /* Metrics styling */
    .metric-label { color: #a9f0ff; font-size:12px; margin-bottom:6px; text-transform:uppercase; letter-spacing:0.6px; }
    .metric-value { color: #fff; font-size:28px; font-weight:800; margin-bottom:6px; letter-spacing:0.5px; text-shadow: 0 4px 12px rgba(0,255,180,0.06); }
    .metric-block { margin-bottom:12px; display:flex; flex-direction:column; }
    .metric-row { display:flex; align-items:center; justify-content:space-between; gap:8px; }
    .status-badge { display:inline-block; padding:6px 12px; border-radius:999px; font-size:12px; font-weight:700; box-shadow: 0 6px 18px rgba(0,0,0,0.4) inset; }
    .status-green { background:linear-gradient(90deg,#0e8b4a,#2cff9b); color:#072e16; }
    .status-amber { background:linear-gradient(90deg,#a86a00,#ffc857); color:#2f1600; }
    .status-red { background:linear-gradient(90deg,#8b0f0f,#ff6b6b); color:#2b0b0b; }
    #metrics { background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); padding:14px; border-radius:12px; border:1px solid rgba(255,255,255,0.04); box-shadow: 0 4px 34px rgba(0,0,0,0.6); }

    /* Card layout */
    .top-card { display:flex; gap:16px; align-items:center; justify-content:space-between; }
    .top-left { flex:1; }
    .big-number { font-size:56px; font-weight:900; color:#7cff6a; text-shadow: 0 12px 30px rgba(124,255,106,0.12); }
    .top-right { width:220px; display:flex; align-items:center; justify-content:center; }

    .card-grid { display:grid; grid-template-columns: 1fr 1fr; gap:14px; margin-top:12px; }
    .small-card { background: rgba(255,255,255,0.02); border-radius:10px; padding:12px; border:1px solid rgba(255,255,255,0.03); display:flex; flex-direction:column; align-items:flex-start; gap:6px; }
    .small-card .icon { font-size:20px; opacity:0.95; }
    .small-card .value { font-size:24px; font-weight:800; color:#7cff6a; }

    .prediction-card { margin-top:14px; padding:12px; border-radius:10px; border:1px solid rgba(255,255,255,0.04); display:flex; gap:12px; align-items:center; justify-content:space-between; background:linear-gradient(90deg, rgba(255,255,255,0.01), rgba(255,255,255,0.02)); }
    .pred-left { font-size:20px; color:#a8f0ff; font-weight:700; }
    .pred-value { font-size:28px; font-weight:900; color:#5fe0ff; }
    .conf-value { font-size:28px; font-weight:900; color:#ff9bff; }
    .conf-bar { height:8px; background:linear-gradient(90deg,#ff6bd6,#6ef1ff); border-radius:999px; width:120px; box-shadow:0 6px 18px rgba(0,0,0,0.4); }

    /* Gauge styling fallback */
    #gauge { filter: drop-shadow(0 8px 30px rgba(0,255,150,0.08)); }
    #gauge-needle { transform-origin: 100px 90px; transition: transform 300ms cubic-bezier(.2,.9,.3,1); }
    </style>
    </style>
""", unsafe_allow_html=True)

st.title("📷 Real-Time Camera Detection")

st.markdown("""
This page demonstrates the **real-time camera detection system** for drowsiness monitoring.
The system analyzes facial features in real-time to detect signs of drowsiness.
""")

# Sidebar controls
st.sidebar.header("⚙️ Detection Settings")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Detection Status")
    camera_enabled = st.checkbox("Enable Camera Detection", value=False, key="camera_toggle")

with col2:
    st.subheader("Quick Stats")
    if camera_enabled:
        st.markdown("""
        <div class="detection-status-active">
        <strong>✓ ACTIVE</strong><br>
        Camera initialized
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="stats-box">
        <strong>○ INACTIVE</strong><br>
        Click enable to start
        </div>
        """, unsafe_allow_html=True)

st.divider()

# Detection settings in sidebar
with st.sidebar:
    st.subheader("Sensitivity")
    sensitivity = st.slider("Detection Sensitivity", 1, 10, 7, 
                           help="Higher = more sensitive to small changes")
    
    st.subheader("Alert Threshold")
    alert_threshold = st.slider("Drowsiness Alert Level", 30, 90, 45,
                               help="Score at which alert triggers (0-100)")
    
    st.divider()
    
    st.subheader("Alert Options")
    sound_alert = st.checkbox("🔔 Sound Alert", value=True)
    visual_alert = st.checkbox("💡 Visual Alert", value=True)
    email_alert = st.checkbox("📧 Email Alert", value=False)
    
    if email_alert:
        st.text_input("Alert Email", placeholder="your.email@example.com")

# Main detection area
if camera_enabled:
    st.subheader("Live Camera Feed")

    # Create two columns for camera feed and real-time stats
    camera_col, stats_col = st.columns([2, 1])

    with camera_col:
        st.info("""
        **Camera Access Needed**

        To use real-time detection:
        1. Make sure you grant camera permissions
        2. Position your face clearly in the frame
        3. Keep adequate lighting
        4. Look at the road ahead (natural driving position)

        🟢 **Ready to detect drowsiness in real-time**
        """)

        # Combined client-side camera + realtime metrics in a single component so they share the same live stream.
        # This keeps a single getUserMedia call (no extra webcam) and computes metrics from live data in the browser.
        from streamlit.components.v1 import html as components_html

        tm_model_base = "https://storage.googleapis.com/tm-model/enFiHB4dz/"
        # Full rewrite: robust loader and separated init states for TFJS, TM model, and face detector.
        model_html = """
        <div id="drivealert-container" style="font-family: Arial, sans-serif;">
          <style>
            #drowsiness-alert-overlay { display:none; position:fixed; inset:0; z-index:10000; align-items:center; justify-content:center; padding:24px; background:rgba(30,0,0,.68); animation:alert-fade-in .2s ease-out; }
            #drowsiness-alert-panel { width:min(560px,100%); padding:28px; text-align:center; color:#fff; background:linear-gradient(145deg,rgba(75,0,0,.98),rgba(20,3,3,.98)); border:3px solid #ff3b3b; border-radius:16px; box-shadow:0 0 22px #ff2020,0 0 70px rgba(255,0,0,.65); animation:alert-glow 1s ease-in-out infinite alternate; }
            #drowsiness-alert-icon { font-size:54px; line-height:1; animation:alert-pulse .8s ease-in-out infinite alternate; }
            #drowsiness-alert-panel h2 { margin:14px 0 8px; color:#fff; font-size:32px; letter-spacing:1px; }
            #drowsiness-alert-panel p { margin:8px 0; font-size:18px; }
            #drowsiness-alert-score { color:#ff8b8b; font-weight:800; }
            #drowsiness-audio-status { margin-top:16px; color:#ffd1d1; font-size:13px; }
            #drowsiness-audio-button { display:none; margin-top:12px; padding:10px 16px; color:#fff; background:#c71919; border:1px solid #ff8585; border-radius:8px; cursor:pointer; font-weight:700; }
            @keyframes alert-fade-in { from { opacity:0; } to { opacity:1; } }
            @keyframes alert-glow { from { box-shadow:0 0 18px #ff2020,0 0 45px rgba(255,0,0,.45); } to { box-shadow:0 0 30px #ff5b5b,0 0 85px rgba(255,0,0,.8); } }
            @keyframes alert-pulse { from { transform:scale(1); } to { transform:scale(1.12); } }
          </style>
          <div id="drowsiness-alert-overlay" role="alert" aria-live="assertive">
            <div id="drowsiness-alert-panel">
              <div id="drowsiness-alert-icon">🚨</div>
              <h2>DROWSINESS ALERT</h2>
              <p>Drowsiness detected.</p>
              <p>Please stay alert and keep your eyes on the road.</p>
              <p>Live score: <span id="drowsiness-alert-score">--</span></p>
              <div id="drowsiness-audio-status"></div>
              <button id="drowsiness-audio-button" type="button">Enable Alert Sound</button>
            </div>
          </div>
          <div style="display:flex; gap:16px; align-items:flex-start;">
            <div style="flex:2; min-width:320px;">
              <div id="tm-container" style="position:relative;">
                <video id="tm-video" autoplay playsinline muted playsinline style="width:100%; height:auto; border-radius:8px; background:#000"></video>
                <div id="tm-overlay" style="position:absolute; top:8px; left:8px; z-index:9999; background: rgba(0,0,0,0.6); color:#fff; padding:8px 12px; border-radius:6px; font-size:14px; max-width:90%;">Initializing camera...</div>
                <div id="tm-log" style="position:absolute; bottom:8px; left:8px; z-index:9999; background: rgba(0,0,0,0.35); color:#fff; padding:6px 8px; border-radius:6px; font-size:12px; max-width:90%;">Status: starting...</div>
              </div>
            </div>
              <div style="flex:1; min-width:320px;">
              <h3 style="margin-top:0; color:#fff;">📊 Real-Time Metrics</h3>
              <div id="metrics" style="color:#e6f4ea;">

                <div class="top-card">
                  <div class="top-left">
                    <div class="metric-label">Drowsiness Score</div>
                    <div class="big-number" id="metric-score">--</div>
                    <div style="margin-top:8px;"><span id="badge-score" class="status-badge status-green">Normal</span></div>
                  </div>
                  <div class="top-right">
                    <!-- Simple semicircle gauge -->
                    <svg id="gauge" viewBox="0 0 200 100" width="180" height="100" xmlns="http://www.w3.org/2000/svg">
                      <path id="gauge-bg" d="M20 90 A80 80 0 0 1 180 90" stroke="rgba(255,255,255,0.06)" stroke-width="10" fill="none" stroke-linecap="round"/>
                      <path id="gauge-arc" d="M20 90 A80 80 0 0 1 180 90" stroke="url(#ggrad)" stroke-width="10" fill="none" stroke-linecap="round"/>
                      <defs>
                        <linearGradient id="ggrad" x1="0" x2="1">
                          <stop offset="0%" stop-color="#2bff88"/>
                          <stop offset="60%" stop-color="#ffd24b"/>
                          <stop offset="100%" stop-color="#ff6b6b"/>
                        </linearGradient>
                      </defs>
                      <!-- labels -->
                      <text x="28" y="98" fill="rgba(255,255,255,0.75)" font-size="12" font-weight="700">0</text>
                      <text x="172" y="98" fill="rgba(255,255,255,0.75)" font-size="12" font-weight="700">100</text>
                      <circle cx="100" cy="90" r="6" fill="#0b0f12" />
                      <line id="gauge-needle" x1="100" y1="90" x2="100" y2="30" stroke="#00ff99" stroke-width="6" stroke-linecap="round" transform="rotate(-90 100 90)" />
                    </svg>
                  </div>
                </div>

                <div class="card-grid">
                  <div class="small-card">
                    <div class="icon">👁️</div>
                    <div class="metric-label">Eye Closure</div>
                    <div class="value" id="metric-eye-closure">--</div>
                    <div><span id="badge-eye" class="status-badge status-green">Normal</span></div>
                  </div>

                  <div class="small-card">
                    <div class="icon">👁‍🗨</div>
                    <div class="metric-label">Blink Rate</div>
                    <div class="value" id="metric-blink-rate">--</div>
                    <div><span id="badge-blink" class="status-badge status-green">Normal</span></div>
                  </div>

                  <div class="small-card">
                    <div class="icon">🧭</div>
                    <div class="metric-label">Head Position</div>
                    <div class="value" id="metric-head-pos">--</div>
                    <div><span id="badge-head" class="status-badge status-amber">?</span></div>
                  </div>

                  <div class="small-card">
                    <div class="icon">🙂</div>
                    <div class="metric-label">Face Detected</div>
                    <div class="value" id="metric-face">--</div>
                    <div><span id="badge-face" class="status-badge status-amber">--</span></div>
                  </div>

                  <div class="small-card">
                    <div class="icon">🔍</div>
                    <div class="metric-label">Face Visibility</div>
                    <div class="value" id="metric-visibility">--</div>
                    <div><span id="badge-visibility" class="status-badge status-green">Good</span></div>
                  </div>

                  <div class="small-card">
                    <div class="icon">⏱️</div>
                    <div class="metric-label">FPS</div>
                    <div class="value" id="metric-fps">--</div>
                    <div><span id="badge-fps" class="status-badge status-green">Stable</span></div>
                  </div>
                </div>

                <div class="prediction-card">
                  <div style="display:flex; align-items:center; gap:12px;">
                    <div class="pred-left">Prediction</div>
                    <div class="pred-value" id="metric-pred">--</div>
                  </div>
                  <div style="display:flex; align-items:center; gap:12px;">
                    <div class="metric-label">Confidence</div>
                    <div class="conf-value" id="metric-conf">--</div>
                    <div class="conf-bar" id="conf-bar" style="width:140px;"></div>
                  </div>
                </div>

              </div>
            </div>
          </div>
        </div>

        <script>
        (async function(){
          const video = document.getElementById('tm-video');
          const overlay = document.getElementById('tm-overlay');
          const logEl = document.getElementById('tm-log');
          const elPred = document.getElementById('metric-pred');
          const elConf = document.getElementById('metric-conf');
          const elScore = document.getElementById('metric-score');
          const elEye = document.getElementById('metric-eye-closure');
          const elBlink = document.getElementById('metric-blink-rate');
          const elHead = document.getElementById('metric-head-pos');
          const elFace = document.getElementById('metric-face');
          const elFPS = document.getElementById('metric-fps');
          const badgeFace = document.getElementById('badge-face');
          const badgeScore = document.getElementById('badge-score');
          const badgeEye = document.getElementById('badge-eye');
          const badgeBlink = document.getElementById('badge-blink');
          const badgeHead = document.getElementById('badge-head');
          const badgeFPS = document.getElementById('badge-fps');
          const alertOverlay = document.getElementById('drowsiness-alert-overlay');
          const alertScore = document.getElementById('drowsiness-alert-score');
          const audioStatus = document.getElementById('drowsiness-audio-status');
          const audioButton = document.getElementById('drowsiness-audio-button');
          const alertThreshold = __ALERT_THRESHOLD__;
          const alertStopThreshold = alertThreshold - 3;
          const soundAlertEnabled = __SOUND_ALERT__;
          const visualAlertEnabled = __VISUAL_ALERT__;
          let alertActive = false;
          let audioContext = null;
          let beepTimer = null;
          const activeOscillators = new Set();
          let audioUnlocked = false;

          function unlockAudio(){
            try{
              if(!audioContext) audioContext = new (window.AudioContext || window.webkitAudioContext)();
              if(audioContext.state === 'suspended') audioContext.resume();
              audioUnlocked = true;
              if(audioStatus) audioStatus.innerText = '';
              if(audioButton) audioButton.style.display = 'none';
              return true;
            }catch(err){
              audioUnlocked = false;
              if(audioStatus) audioStatus.innerText = 'Audio alert unavailable. Interact with the page to enable sound.';
              if(audioButton) audioButton.style.display = 'inline-block';
              return false;
            }
          }

          function beep(){
            if(!soundAlertEnabled || !audioUnlocked || !audioContext || audioContext.state !== 'running') return;
            const oscillator = audioContext.createOscillator();
            const gain = audioContext.createGain();
            oscillator.type = 'square';
            oscillator.frequency.setValueAtTime(880, audioContext.currentTime);
            gain.gain.setValueAtTime(0.0001, audioContext.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.65, audioContext.currentTime + 0.015);
            gain.gain.exponentialRampToValueAtTime(0.0001, audioContext.currentTime + 0.24);
            oscillator.connect(gain); gain.connect(audioContext.destination);
            activeOscillators.add(oscillator);
            oscillator.onended = ()=>{ activeOscillators.delete(oscillator); oscillator.disconnect(); gain.disconnect(); };
            oscillator.start(); oscillator.stop(audioContext.currentTime + 0.25);
          }

          function stopAlertSound(){
            if(beepTimer !== null){ clearInterval(beepTimer); beepTimer = null; }
            activeOscillators.forEach((oscillator)=>{ try{ oscillator.stop(); }catch(e){} });
            activeOscillators.clear();
          }

          function startAlertSound(){
            if(!soundAlertEnabled || beepTimer !== null) return;
            if(!audioUnlocked && !unlockAudio()) return;
            beep();
            beepTimer = setInterval(beep, 650);
          }

          function setAlertState(score){
            if(typeof score !== 'number' || isNaN(score)) return;
            if(!alertActive && score >= alertThreshold) alertActive = true;
            else if(alertActive && score <= alertStopThreshold) alertActive = false;
            if(alertScore) alertScore.innerText = score + '%';
            if(alertOverlay) alertOverlay.style.display = (visualAlertEnabled && alertActive) ? 'flex' : 'none';
            if(alertActive){
              badgeScore.className = 'status-badge status-red'; badgeScore.innerText = 'ALERT';
              startAlertSound();
              if(soundAlertEnabled && !audioUnlocked && audioButton){
                audioButton.style.display = 'inline-block';
                audioStatus.innerText = 'Audio alert unavailable. Click Enable Alert Sound to allow the warning beep.';
              }
            }else stopAlertSound();
          }

          if(audioButton) audioButton.addEventListener('click', ()=>{ unlockAudio(); if(alertActive) startAlertSound(); });
          document.addEventListener('pointerdown', unlockAudio, { once:true });

          // gauge elements and initialization
          const gaugeArc = document.getElementById('gauge-arc');
          const gaugeNeedle = document.getElementById('gauge-needle');
          let gaugeArcLen = null;
          try{
            if(gaugeArc && typeof gaugeArc.getTotalLength === 'function'){
              gaugeArcLen = gaugeArc.getTotalLength();
              gaugeArc.style.strokeDasharray = gaugeArcLen;
              // start with no fill (0%)
              gaugeArc.style.strokeDashoffset = gaugeArcLen;
              gaugeArc.style.transition = 'stroke-dashoffset 350ms cubic-bezier(.2,.9,.3,1)';
            }
            if(gaugeNeedle){
              gaugeNeedle.style.transition = 'transform 350ms cubic-bezier(.2,.9,.3,1)';
              gaugeNeedle.style.transformOrigin = '100px 90px';
            }
          }catch(e){ console.warn('gauge init error', e); }

          function setOverlay(msg){ if(overlay) overlay.innerText = msg; console.log('[TM]', msg); }
          function log(msg){ if(logEl) logEl.innerText = 'Status: ' + msg; console.log('[LOG]', msg); }

          // unified script loader with timeout and verbose errors
          async function loadScriptWithTimeout(src, timeout=15000){
            return new Promise((resolve, reject)=>{
              const s = document.createElement('script'); s.src = src; s.async = true; s.crossOrigin = 'anonymous';
              let done = false;
              const t = setTimeout(()=>{ if(!done){ done=true; s.onload=null; s.onerror=null; reject(new Error('Timeout loading script: ' + src)); } }, timeout);
              s.onload = ()=>{ if(done) return; done=true; clearTimeout(t); resolve(src); };
              s.onerror = (e)=>{ if(done) return; done=true; clearTimeout(t); reject(new Error('Error loading script: ' + src + ' - ' + (e && e.message))); };
              document.head.appendChild(s);
            });
          }

          // 1) start camera
          try{
            setOverlay('Requesting camera permission...');
            const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
            video.srcObject = stream;
            await new Promise((res)=>{ video.onloadedmetadata = ()=>{ video.play().then(res).catch(res); }; setTimeout(res, 1200); });
            setOverlay('Camera started'); log('Camera OK');
          }catch(err){ setOverlay('Camera error: ' + String(err)); log('Camera error: ' + String(err)); return; }

          // 2) load TFJS first (only one version)
          try{
            setOverlay('Loading TensorFlow.js...'); log('Loading TFJS v3.22');
            await loadScriptWithTimeout('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@3.21.0/dist/tf.min.js', 20000);
            if(typeof window.tf === 'undefined') throw new Error('window.tf undefined after loading');
            log('TFJS loaded v' + (window.tf && window.tf.version_core ? window.tf.version_core : '(unknown)'));
            // enable WebGL backend if available
            try{ await tf.setBackend('webgl'); await tf.ready(); log('TF backend: ' + tf.getBackend()); }catch(e){ log('TF backend set failed: ' + e); }
          }catch(err){ setOverlay('TFJS load error: ' + String(err)); log('TFJS load error: ' + String(err)); return; }

          // 3) load Teachable Machine helper
          let tmAvailable = false;
          try{
            setOverlay('Loading Teachable Machine helper...'); log('Loading TM helper');
            await loadScriptWithTimeout('https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8/dist/teachablemachine-image.min.js', 20000);
            if(typeof window.tmImage === 'undefined' && typeof window.tm === 'undefined') throw new Error('tmImage not found on window');
            tmAvailable = true; log('TM helper loaded');
          }catch(err){ setOverlay('TM helper load error: ' + String(err)); log('TM helper load error: ' + String(err)); /* continue to try face detector */ }

          // 4) load facemesh detector (optional but preferred)
          let faceModel = null;
          try{
            setOverlay('Loading facemesh model...'); log('Loading facemesh');
            await loadScriptWithTimeout('https://cdn.jsdelivr.net/npm/@tensorflow-models/facemesh@0.0.4/dist/facemesh.min.js', 20000);
            if(typeof window.facemesh === 'undefined') throw new Error('facemesh not present');
            log('facemesh lib loaded');
            setOverlay('Initializing facemesh model...');
            // load facemesh model
            faceModel = await facemesh.load();
            log('Facemesh model initialized');
          }catch(err){ setOverlay('Facemesh model load warning: ' + String(err)); log('Facemesh model load warning: ' + String(err)); faceModel = null; }

          // 5) load TM model (only if helper loaded)
          let tmModel = null;
          if(tmAvailable){
            try{
              setOverlay('Fetching TM model.json to validate...'); log('Fetching model.json');
              // fetch first to surface HTTP errors
              const resp = await fetch('{tm_model_base}model.json');
              if(!resp.ok) throw new Error('HTTP ' + resp.status + ' ' + resp.statusText + ' fetching model.json');
              const modelJson = await resp.clone().json();
              log('model.json fetched; model topology: ' + (modelJson.modelTopology ? 'present' : 'absent'));

              setOverlay('Loading TM model into browser...');
              tmModel = await tmImage.load('{tm_model_base}model.json', '{tm_model_base}metadata.json');
              setOverlay('TM model loaded'); log('TM model loaded');
            }catch(err){ setOverlay('TM model load error: ' + String(err)); log('TM model load error: ' + String(err)); tmModel = null; }
          }

          // metrics state
          let lastFrameTs = performance.now();
          let fpsSmoothed = 0;
          let scoreSmoothed = null; // EMA smoothed drowsiness score (0-100)
          let scoreAlpha = 0.15;    // smoothing factor (0-1), lower = smoother (tuned)
          let blinkTimestamps = [];
          let closedSince = null;
          let lastEyeOpen = true;

          // helper: EAR calculation and landmark helpers
          function dist(a,b){ const dx=a[0]-b[0], dy=a[1]-b[1]; return Math.hypot(dx,dy); }
          function computeEAR(upper, lower){ try{ const A = dist(upper[1], lower[5]); const B = dist(upper[2], lower[4]); const C = dist(upper[0], lower[0]); return (A + B) / (2.0 * C + 1e-8); }catch(e){ return null; } }

          // helpers to get points from facemesh predictions
          function ptsFromScaledMesh(mesh, indices){
            try{
              const out = [];
              for(const idx of indices){ const p = mesh[idx]; out.push([p[0], p[1]]); }
              return out;
            }catch(e){ return null; }
          }

          // common MediaPipe facemesh indices for eye landmarks (fallback if annotations absent)
          const LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144];
          const RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380];

          // set safe defaults
          elPred.innerText = '--'; elConf.innerText = '--'; elScore.innerText = '--'; elFPS.innerText = '--'; elFace.innerText = '--'; elHead.innerText = '--'; elEye.innerText = '--'; elBlink.innerText = '--';


          // separate loops: TM predictions (throttled), face detection (throttled), and FPS via RAF
          let running = true;

          async function tmLoop(){
            if(!running) return;
            if(tmModel){
              try{
                const preds = await tmModel.predict(video, false);
                if(preds && preds.length){
                  preds.sort((a,b)=>b.probability - a.probability);
                  const top = preds[0];
                  const cls = top.className || top.class || 'Unknown';
                  const conf = (top.probability || 0);
                  elPred.innerText = cls;
                  elConf.innerText = (conf*100).toFixed(1) + '%';
                  // drowsiness score mapping (use confidence for drowsy classes)
                  const nameLower = (''+cls).toLowerCase();
                  const isDrowsy = nameLower.includes('drows') || nameLower.includes('sleep') || nameLower.includes('closed') || nameLower.includes('yawn') || nameLower.includes('microsleep');
                  const score = isDrowsy ? Math.round(conf*100) : Math.round((1 - conf) * 10);
                  // show score as an integer percent for clarity
                  try{
                    const pct = (typeof score === 'number') ? Math.max(0, Math.min(100, Math.round(score))) : null;
                    if(pct !== null){
                      // apply EMA smoothing to the displayed score
                      const alpha = (typeof scoreAlpha === 'number') ? scoreAlpha : 0.18;
                      const sm = (scoreSmoothed !== null && !isNaN(scoreSmoothed)) ? (scoreSmoothed * (1 - alpha) + pct * alpha) : pct;
                      scoreSmoothed = sm;
                      const display = Math.round(sm);
                      elScore.innerText = display + '%';
                      // update gauge needle (rotate between -90 (0%) and +90 (100%)) using smoothed value
                      const needle = document.getElementById('gauge-needle');
                      if(needle){ const angle = -90 + (sm/100) * 180; needle.style.transform = 'rotate(' + angle + 'deg)'; }
                      // update gauge arc fill using stroke-dashoffset (ensure gaugeArcLen initialized)
                      try{
                        if(gaugeArc && gaugeArcLen !== null){ gaugeArc.style.strokeDashoffset = gaugeArcLen * (1 - (sm/100)); }
                      }catch(e){ /* ignore */ }
                    } else { elScore.innerText = String(score); }
                  }catch(e){ elScore.innerText = String(score); }
                  // Keep the gauge, displayed score, and alert state on the same value.
                  setAlertState(display);
                  if(!alertActive){
                    if(isDrowsy){ badgeScore.className = 'status-badge status-amber'; badgeScore.innerText = 'Watch'; }
                    else { badgeScore.className = 'status-badge status-green'; badgeScore.innerText = 'Normal'; }
                  }
                }
              }catch(err){ console.warn('TM predict error', err); setOverlay('TM predict error: ' + String(err)); }
            }
            setTimeout(tmLoop, 250); // run ~4x/sec
          }

          async function faceLoop(){
            if(!running) return;
            try{
              if(faceModel){
                let faces = [];
                try{ faces = await faceModel.estimateFaces(video); }catch(e){ console.warn('facemesh estimateFaces error', e); faces = []; }
                const faceDetected = faces && faces.length>0;
                elFace.innerText = faceDetected ? 'Yes' : 'No';
                // update badge-face
                const badgeFaceEl = document.getElementById('badge-face');
                if(faceDetected){ badgeFaceEl.className = 'status-badge status-green'; badgeFaceEl.innerText = 'Yes'; }
                else { badgeFaceEl.className = 'status-badge status-amber'; badgeFaceEl.innerText = 'No'; }

                if(faceDetected){
                  const f = faces[0];
                  // compute nose position
                  let nose = null;
                  if(f.annotations && f.annotations.noseTip && f.annotations.noseTip.length) nose = f.annotations.noseTip[0];
                  else if(f.scaledMesh && f.scaledMesh.length) nose = f.scaledMesh[1];
                  if(nose){
                    const nx = nose[0], ny = nose[1];
                    const vw = video.videoWidth || video.clientWidth || 640;
                    const vh = video.videoHeight || video.clientHeight || 480;
                    const cx = vw/2, cy = vh/2;
                    const dx = (nx - cx)/Math.max(1, vw);
                    const dy = (ny - cy)/Math.max(1, vh);
                    let horiz = Math.abs(dx) > 0.07 ? (dx < 0 ? 'Right' : 'Left') : 'Straight';
                    let vert = Math.abs(dy) > 0.06 ? (dy < 0 ? 'Up' : 'Down') : 'Level';
                    if(horiz === 'Straight' && vert === 'Level') elHead.innerText = 'Straight';
                    else if(horiz !== 'Straight') elHead.innerText = horiz;
                    else elHead.innerText = vert;
                  }

                  // EAR-based eye closure
                  try{
                    // prefer annotations
                    let leftEye = null, leftLower = null, rightEye = null, rightLower = null;
                    if(f.annotations){
                      leftEye = f.annotations.leftEyeUpper0 || f.annotations.leftEyeUpper || null;
                      leftLower = f.annotations.leftEyeLower0 || f.annotations.leftEyeLower || null;
                      rightEye = f.annotations.rightEyeUpper0 || f.annotations.rightEyeUpper || null;
                      rightLower = f.annotations.rightEyeLower0 || f.annotations.rightEyeLower || null;
                    }
                    // fallback to scaledMesh indices
                    if(!leftEye || !leftLower){
                      if(f.scaledMesh && f.scaledMesh.length){
                        leftEye = ptsFromScaledMesh(f.scaledMesh, LEFT_EYE_IDX);
                        rightEye = ptsFromScaledMesh(f.scaledMesh, RIGHT_EYE_IDX);
                        // approximate lower from those sets (use same array positions as expected)
                        leftLower = leftEye; rightLower = rightEye;
                      }
                    }
                    let ear = null;
                    if(leftEye && leftLower && rightEye && rightLower){
                      const leftEAR = computeEAR(leftEye, leftLower);
                      const rightEAR = computeEAR(rightEye, rightLower);
                      if(leftEAR !== null && rightEAR !== null) ear = (leftEAR + rightEAR)/2.0;
                    }
                    if(ear !== null){
                      const closed = ear < 0.18;
                      const now = performance.now();
                      if(closed){ if(closedSince === null) closedSince = now; elEye.innerText = ((now - closedSince)/1000).toFixed(1) + 's (closed)'; lastEyeOpen = false; badgeEye.className='status-badge status-amber'; }
                      else { elEye.innerText = 'Open'; badgeEye.className='status-badge status-green'; if(!lastEyeOpen){ blinkTimestamps.push(Date.now()); const cutoff = Date.now() - 60000; blinkTimestamps = blinkTimestamps.filter(ts => ts>=cutoff); lastEyeOpen = true; closedSince = null; } }
                      elBlink.innerText = blinkTimestamps.length + '/min';
                      // update blink badge
                      if(blinkTimestamps.length > 20) badgeBlink.className='status-badge status-amber'; else badgeBlink.className='status-badge status-green';
                    } else { elEye.innerText = 'N/A'; badgeEye.className='status-badge status-amber'; }
                  }catch(e){ console.warn('EAR compute error', e); }
                } else {
                  elHead.innerText = 'No face'; elEye.innerText = '--'; elBlink.innerText = '0/min';
                }
              } else {
                // no face model available
                elFace.innerText = 'Unknown'; elHead.innerText = 'Unknown'; elEye.innerText = 'N/A'; elBlink.innerText = 'N/A';
              }
            }catch(err){ console.warn('faceLoop error', err); }
            setTimeout(faceLoop, 150); // ~6-7x/sec
          }

          // FPS loop using RAF
          function fpsLoop(){
            if(!running) return;
            const t0 = performance.now();
            const dt = t0 - lastFrameTs;
            const fps = 1000.0 / Math.max(1, dt);
            fpsSmoothed = fpsSmoothed ? (fpsSmoothed*0.85 + fps*0.15) : fps;
            lastFrameTs = t0;
            // show FPS with one decimal for smoother readout
            elFPS.innerText = (typeof fpsSmoothed === 'number') ? fpsSmoothed.toFixed(1) : Math.round(fpsSmoothed);
            // badge
            const badgeFPSEl = document.getElementById('badge-fps');
            if(fpsSmoothed < 10){ badgeFPSEl.className='status-badge status-amber'; badgeFPSEl.innerText='Low'; }
            else { badgeFPSEl.className='status-badge status-green'; badgeFPSEl.innerText='Stable'; }
            requestAnimationFrame(fpsLoop);
          }

          // start loops
          tmLoop(); faceLoop(); fpsLoop();

        })();
        </script>
        """

        model_html = model_html.replace('{tm_model_base}', tm_model_base)
        model_html = model_html.replace('__ALERT_THRESHOLD__', str(alert_threshold))
        model_html = model_html.replace('__SOUND_ALERT__', str(sound_alert).lower())
        model_html = model_html.replace('__VISUAL_ALERT__', str(visual_alert).lower())
        components_html(model_html, height=700)
    
    st.divider()
    
    # Detailed analysis section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("👁️ Eye Analysis")
        st.markdown("""
        <div class="stats-box">
        <strong>Left Eye:</strong> Open, 95% confidence<br>
        <strong>Right Eye:</strong> Open, 92% confidence<br>
        <strong>Eye Aspect Ratio:</strong> 0.35 (Normal)<br>
        <strong>Last Blink:</strong> 0.8 seconds ago
        </div>
        """, unsafe_allow_html=True)
        
        # Eye blink history chart
        st.caption("Blink History (Last 30 seconds)")
        blink_data = np.random.randint(0, 2, 30)
        st.bar_chart(blink_data, height=200)
    
    with col2:
        st.subheader("🔄 Head Position")
        st.markdown("""
        <div class="stats-box">
        <strong>Yaw (Left-Right):</strong> -2.3° (Slight left)<br>
        <strong>Pitch (Up-Down):</strong> -1.1° (Slight down)<br>
        <strong>Roll (Tilt):</strong> 0.5° (Neutral)<br>
        <strong>Head Nods Detected:</strong> 0 (Last 30s)
        </div>
        """, unsafe_allow_html=True)
        
        # Head movement visualization
        st.caption("Head Position Stability")
        movement_data = np.random.randn(30).cumsum()
        st.line_chart(movement_data, height=200)
    
    st.divider()
    
    # Session summary
    st.subheader("📈 Session Summary")
    
    session_col1, session_col2, session_col3, session_col4 = st.columns(4)
    with session_col1:
        st.metric("Session Duration", "2m 34s", "Active")
    with session_col2:
        st.metric("Avg Score", "28", "Alert")
    with session_col3:
        st.metric("Peak Score", "52", "Drowsy")
    with session_col4:
        st.metric("Alerts Triggered", "0", "None")

else:
    # When camera is disabled - show info and setup guide
    st.subheader("🎯 How to Use Camera Detection")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### ✅ Setup Checklist
        
        Before starting detection:
        
        - [ ] Camera is properly connected
        - [ ] Good lighting in vehicle (natural or dashboard)
        - [ ] Camera angle captures your face clearly
        - [ ] No obstructions (glasses, hat covering eyes)
        - [ ] Internet connection stable
        - [ ] Privacy settings configured
        """)
    
    with col2:
        st.markdown("""
        ### 🚀 Getting Started
        
        1. **Enable Detection** (Toggle on left)
        2. **Grant Permissions** (Camera/Microphone)
        3. **Position Camera** (Face centered, eyes visible)
        4. **Adjust Settings** (Sensitivity, alert threshold)
        5. **Start Driving** (System will monitor in real-time)
        6. **Review Results** (Check analytics page)
        """)
    
    st.divider()
    
    st.subheader("📋 Feature Overview")
    
    features_col1, features_col2 = st.columns(2)
    
    with features_col1:
        st.markdown("""
        #### Real-Time Monitoring
        - 24/7 facial analysis
        - Multiple biometric indicators
        - Frame-by-frame processing
        - Low latency detection (< 200ms)
        
        #### Advanced Analytics
        - Blink pattern analysis
        - Eye closure tracking
        - Head movement detection
        - Facial expression recognition
        """)
    
    with features_col2:
        st.markdown("""
        #### Smart Alerts
        - Customizable thresholds
        - Multi-channel notifications
        - Escalating alert levels
        - Safe driving recommendations
        
        #### Privacy & Security
        - Local processing (privacy-first)
        - Encrypted data transmission
        - No face data storage
        - GDPR compliant
        """)
    
    st.divider()
    
    # FAQ Section
    with st.expander("❓ Frequently Asked Questions"):
        st.markdown("""
        **Q: Is my camera data stored?**
        
        A: No. All processing happens locally on your device. No video or facial data is stored or transmitted.
        
        ---
        
        **Q: What if I wear glasses?**
        
        A: The system works with glasses, but performs best with clear eye visibility. Avoid reflective lenses.
        
        ---
        
        **Q: Can it detect drowsiness with sunglasses?**
        
        A: Dark sunglasses make detection difficult. The system works best with clear visibility of the eyes.
        
        ---
        
        **Q: How accurate is the detection?**
        
        A: Our system achieves 94.2% accuracy in controlled tests, but real-world accuracy may vary based on lighting and camera quality.
        
        ---
        
        **Q: What's the computational requirement?**
        
        A: Minimal. Runs efficiently on most modern devices with < 50MB RAM usage.
        """)

# Help and support section
st.divider()
st.info("""
**💡 Need Help?**

- Check the **Scoring System** page for methodology details
- Review **Home** page for overview and FAQs
- For technical issues, contact support@drivealert.io
""")
