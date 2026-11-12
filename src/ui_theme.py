"""
Evadus-inspired Cyberpunk / Terminal UI Theme for RoadWatch Streamlit App (`src/ui_theme.py`).

Design Tokens:
- Base Background: #0a0a0a
- Terminal Green Accent: #00ff00 / rgba(0, 255, 0, 0.3)
- Crimson Alert (High Severity): #ff2f3f on #100a0b
- Electric Violet (AI / ML Stage): #a020f0 / #ce53ff
- Amber Warning (Medium Severity): #ffbd2e
- Fonts: 'Courier New', Courier, monospace (body/HUD) + Impact, 'Arial Black', sans-serif (glitch titles)
"""

import streamlit as st
import streamlit.components.v1 as components


EVADUS_CSS = """
<style>
@keyframes blink-cursor {
    0%, 49% { opacity: 1; }
    50%, 100% { opacity: 0; }
}

@keyframes scanline-sweep {
    0% { background-position: 0 0; }
    100% { background-position: 0 100%; }
}

/* Global Dark Terminal Background & Typography */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: #0a0a0a !important;
    color: #dbffdb !important;
    font-family: 'Courier New', Courier, monospace !important;
}

/* Subtle CRT scanline + radial green glow overlay */
[data-testid="stAppViewContainer"] {
    background-image:
        radial-gradient(circle at 50% 0%, rgba(0, 255, 0, 0.08) 0%, transparent 55%),
        repeating-linear-gradient(
            0deg,
            rgba(0, 255, 0, 0.015) 0px,
            rgba(0, 255, 0, 0.015) 1px,
            transparent 1px,
            transparent 3px
        ) !important;
}

/* Hide default Streamlit header bar decoration */
header[data-testid="stHeader"] {
    background: rgba(10, 10, 10, 0.0) !important;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #070c07 !important;
    border-right: 1px solid rgba(0, 255, 0, 0.28) !important;
    box-shadow: 4px 0 24px rgba(0, 255, 0, 0.08) !important;
}
section[data-testid="stSidebar"] * {
    font-family: 'Courier New', Courier, monospace !important;
}

/* Floating Pill Navbar */
.evadus-navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding: 12px 24px;
    margin: 0 auto 28px auto;
    max-width: 1180px;
    background: rgba(10, 25, 10, 0.55);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(0, 255, 0, 0.35);
    border-radius: 8px;
    box-shadow: 0 0 25px rgba(0, 255, 0, 0.14), inset 0 0 12px rgba(0, 0, 0, 0.6);
}
.evadus-brand {
    color: #00ff00;
    font-weight: 700;
    font-size: 15px;
    letter-spacing: 1.5px;
}
.evadus-nav-links {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    font-size: 13px;
    color: rgba(0, 255, 0, 0.78);
    letter-spacing: 1px;
}
.evadus-nav-links span.crimson {
    color: #ff4d5a;
}
.evadus-nav-cta {
    padding: 6px 14px;
    border: 1px solid rgba(0, 255, 0, 0.45);
    border-radius: 4px;
    color: #00ff00 !important;
    font-size: 12px;
    text-decoration: none !important;
    background: rgba(0, 255, 0, 0.06);
    transition: all 0.2s ease;
}
.evadus-nav-cta:hover {
    border-color: #00ff00;
    box-shadow: 0 0 14px rgba(0, 255, 0, 0.35);
}

/* Hero Banner */
.evadus-hero {
    text-align: center;
    padding: 18px 12px 10px 12px;
    margin-bottom: 18px;
}
.evadus-ascii-title {
    font-family: Impact, 'Arial Black', sans-serif !important;
    font-size: clamp(2.8rem, 6vw, 4.8rem);
    font-weight: 900;
    letter-spacing: 6px;
    line-height: 1.05;
    text-transform: uppercase;
    background: linear-gradient(90deg, #00f5ff 0%, #39b8ff 48%, #5b7cfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(3px 3px 0px rgba(0, 255, 0, 0.45)) drop-shadow(-2px -2px 0px rgba(0, 245, 255, 0.3));
    margin-bottom: 10px;
}
.evadus-subtitle {
    font-family: 'Courier New', Courier, monospace !important;
    font-size: 1.08rem;
    color: #d4e8d4;
    letter-spacing: 0.5px;
    margin-bottom: 22px;
}
.evadus-cursor {
    color: #00ff00;
    font-weight: bold;
    animation: blink-cursor 1s infinite;
}

/* 3-Card Terminal Ticker Row */
.evadus-ticker-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 16px;
    margin: 10px 0 26px 0;
}
.evadus-ticker-card {
    position: relative;
    background: rgba(10, 25, 10, 0.85);
    border: 1px solid rgba(0, 255, 0, 0.3);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 0 15px rgba(0, 255, 0, 0.1);
    overflow: hidden;
}
.evadus-ticker-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00ff00, transparent);
}
.evadus-ticker-quote {
    color: #e6f5e6;
    font-size: 0.92rem;
    line-height: 1.45;
    margin-bottom: 8px;
}
.evadus-ticker-src {
    color: #27c93f;
    font-size: 0.78rem;
    text-align: right;
}

/* Glitch Section Titles */
.evadus-section-title {
    font-family: Impact, 'Arial Black', sans-serif !important;
    font-size: 2.3rem;
    font-weight: 900;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #49d6ff;
    text-shadow: 2px 2px 0px #00ff00, -1px -1px 0px #a020f0;
    margin: 14px 0 12px 0;
}

/* Metric KPI Cards */
div[data-testid="stMetric"] {
    background: rgba(10, 25, 10, 0.72) !important;
    border: 1px solid rgba(0, 255, 0, 0.32) !important;
    border-radius: 10px !important;
    padding: 14px 16px !important;
    box-shadow: 0 0 16px rgba(0, 255, 0, 0.08) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: #00ff00 !important;
    box-shadow: 0 0 22px rgba(0, 255, 0, 0.18) !important;
}
div[data-testid="stMetric"] label {
    color: rgba(0, 255, 0, 0.8) !important;
    font-size: 0.78rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-family: Impact, 'Arial Black', sans-serif !important;
    letter-spacing: 1px !important;
}

/* Primary & Download Buttons */
.stButton > button, .stDownloadButton > button {
    background: rgba(10, 25, 10, 0.85) !important;
    color: #00ff00 !important;
    border: 1px solid rgba(0, 255, 0, 0.48) !important;
    border-radius: 5px !important;
    font-family: 'Courier New', Courier, monospace !important;
    font-weight: 700 !important;
    letter-spacing: 0.6px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: rgba(0, 255, 0, 0.14) !important;
    border-color: #00ff00 !important;
    color: #ffffff !important;
    box-shadow: 0 0 20px rgba(0, 255, 0, 0.3) !important;
    transform: translateY(-1px);
}

/* Tabs Styling */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(10, 20, 10, 0.75) !important;
    border: 1px solid rgba(0, 255, 0, 0.28) !important;
    border-radius: 8px !important;
    padding: 6px !important;
    gap: 6px !important;
}
.stTabs [data-baseweb="tab"] {
    color: #9bb89b !important;
    font-family: 'Courier New', Courier, monospace !important;
    font-size: 0.88rem !important;
    border-radius: 6px !important;
    padding: 8px 14px !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(0, 255, 0, 0.14) !important;
    color: #00ff00 !important;
    border: 1px solid rgba(0, 255, 0, 0.5) !important;
    box-shadow: 0 0 12px rgba(0, 255, 0, 0.18) !important;
}

/* File Uploader & Inputs */
[data-testid="stFileUploader"] {
    background: rgba(10, 22, 10, 0.65) !important;
    border: 1px dashed rgba(0, 255, 0, 0.45) !important;
    border-radius: 10px !important;
    padding: 10px !important;
}
.stTextInput input, .stNumberInput input {
    background-color: #0b110b !important;
    color: #e0ffe0 !important;
    border: 1px solid rgba(0, 255, 0, 0.3) !important;
    border-radius: 6px !important;
}

/* DataFrames & Tables */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(0, 255, 0, 0.3) !important;
    border-radius: 8px !important;
}

/* HUD Console Boxes */
.hud-console {
    position: relative;
    background: #0d140d;
    border: 1px solid rgba(0, 255, 0, 0.38);
    border-radius: 10px;
    padding: 16px 20px;
    margin: 12px 0 18px 0;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.55);
}
.hud-console-crimson {
    background: #100a0b;
    border: 1px solid #ff2f3f;
    box-shadow: 0 0 22px rgba(255, 47, 63, 0.18);
}
.hud-console-amber {
    background: #141008;
    border: 1px solid #ffbd2e;
    box-shadow: 0 0 22px rgba(255, 189, 46, 0.16);
}
.hud-console-purple {
    background: #0c0814;
    border: 2px solid #a020f0;
    box-shadow: 0 0 25px rgba(160, 32, 240, 0.22);
}
.hud-header-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 8px;
    margin-bottom: 10px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    font-size: 0.82rem;
    letter-spacing: 0.8px;
}
.hud-pill {
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 1px;
}
</style>
"""


PARTICLE_BG_HTML = """
<script>
(function() {
    const parentDoc = window.parent.document;
    if (parentDoc.getElementById('evadus-particle-canvas')) return;

    const canvas = parentDoc.createElement('canvas');
    canvas.id = 'evadus-particle-canvas';
    canvas.style.position = 'fixed';
    canvas.style.top = '0';
    canvas.style.left = '0';
    canvas.style.width = '100vw';
    canvas.style.height = '100vh';
    canvas.style.pointerEvents = 'none';
    canvas.style.zIndex = '0';
    canvas.style.opacity = '0.45';
    parentDoc.body.prepend(canvas);

    const ctx = canvas.getContext('2d');
    let w, h;
    function resize() {
        w = canvas.width = window.parent.innerWidth;
        h = canvas.height = window.parent.innerHeight;
    }
    resize();
    window.parent.addEventListener('resize', resize);

    const nodes = Array.from({length: 55}, () => ({
        x: Math.random() * w,
        y: Math.random() * h,
        vx: (Math.random() - 0.5) * 0.45,
        vy: (Math.random() - 0.5) * 0.45,
        r: Math.random() * 1.8 + 0.8
    }));

    function draw() {
        ctx.clearRect(0, 0, w, h);
        for (let i = 0; i < nodes.length; i++) {
            const a = nodes[i];
            a.x += a.vx;
            a.y += a.vy;
            if (a.x < 0 || a.x > w) a.vx *= -1;
            if (a.y < 0 || a.y > h) a.vy *= -1;

            ctx.beginPath();
            ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
            ctx.fillStyle = '#00ff00';
            ctx.fill();

            for (let j = i + 1; j < nodes.length; j++) {
                const b = nodes[j];
                const dx = a.x - b.x;
                const dy = a.y - b.y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 145) {
                    ctx.beginPath();
                    ctx.moveTo(a.x, a.y);
                    ctx.lineTo(b.x, b.y);
                    ctx.strokeStyle = `rgba(0, 255, 0, ${0.28 * (1 - dist / 145)})`;
                    ctx.lineWidth = 0.8;
                    ctx.stroke();
                }
            }
        }
        window.parent.requestAnimationFrame(draw);
    }
    draw();
})();
</script>
"""


def inject_evadus_theme() -> None:
    """Inject Evadus cyberpunk terminal CSS and interactive constellation particle canvas."""
    st.markdown(EVADUS_CSS, unsafe_allow_html=True)
    components.html(PARTICLE_BG_HTML, height=0, width=0)


def render_evadus_hero() -> None:
    """Render the Evadus-styled floating pill navbar, blocky cyan-blue hero, and 3-card ticker."""
    st.markdown(
        """
        <div class="evadus-navbar">
            <div class="evadus-brand">&gt;_ ROADWATCH // V3</div>
            <div class="evadus-nav-links">
                <span>[ INSPECTOR ]</span>
                <span class="crimson">[ SEVERITY_SLA ]</span>
                <span>[ BATCH_WARD ]</span>
                <span>[ CITY_MAP ]</span>
                <span>[ BENCHMARKS ]</span>
            </div>
            <a class="evadus-nav-cta" href="http://localhost:8000/docs" target="_blank">
                SWAGGER / API_DOCS
            </a>
        </div>

        <div class="evadus-hero">
            <div class="evadus-ascii-title">ROADWATCH</div>
            <div class="evadus-subtitle">
                // The fastest, explainable deep learning road inspection &amp; severity console<span class="evadus-cursor">_</span>
            </div>
        </div>

        <div class="evadus-ticker-grid">
            <div class="evadus-ticker-card">
                <div class="evadus-ticker-quote">&gt; Two-stage AI pipeline: MobileNetV2 + Grad-CAM explainability paired with Ultralytics YOLOv8 localization.</div>
                <div class="evadus-ticker-src">//STAGE_A+B: - VTU 1BCP308</div>
            </div>
            <div class="evadus-ticker-card">
                <div class="evadus-ticker-quote">&gt; Automated severity area ratio, 0-100 Priority Score, Municipal SLA tiers (&lt;48h) &amp; INR patching cost estimates.</div>
                <div class="evadus-ticker-src">//STAGE_C: - SEVERITY ENGINE</div>
            </div>
            <div class="evadus-ticker-card">
                <div class="evadus-ticker-quote">&gt; Privacy-first by design: automatic face &amp; vehicle license plate blurring with instant CSV &amp; PDF reports.</div>
                <div class="evadus-ticker-src">//ETHICS_SEC_13: - ZERO-PII MODE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hud_sla_card(
    severity: str,
    priority_score: float,
    tier_label: str,
    rec_action: str,
    privacy_blur: bool,
    faces_blurred: int,
    plates_blurred: int,
) -> None:
    """Render an Evadus-styled HUD console card for the Municipal SLA verdict."""
    if severity == "High" or priority_score >= 65.0:
        variant_cls = "hud-console-crimson"
        accent = "#ff2f3f"
        pill_bg = "rgba(255, 47, 63, 0.18)"
        status_tag = "CRITICAL // SLA < 48H"
    elif severity == "Medium" or priority_score >= 30.0:
        variant_cls = "hud-console-amber"
        accent = "#ffbd2e"
        pill_bg = "rgba(255, 189, 46, 0.16)"
        status_tag = "WARNING // SCHEDULED"
    else:
        variant_cls = ""
        accent = "#00ff00"
        pill_bg = "rgba(0, 255, 0, 0.14)"
        status_tag = "NOMINAL // ROUTINE"

    privacy_line = (
        f"<div style='margin-top:8px; font-size:0.82rem; color:#8fb88f;'>"
        f"&gt; PRIVACY_REDACTION_ACTIVE: {faces_blurred} face(s) and {plates_blurred} plate region(s) blurred.</div>"
        if privacy_blur
        else ""
    )

    st.markdown(
        f"""
        <div class="hud-console {variant_cls}">
            <div class="hud-header-bar">
                <span style="color:{accent}; font-weight:700;">roadwatch / municipal_sla_verdict</span>
                <span class="hud-pill" style="color:{accent}; border:1px solid {accent}; background:{pill_bg};">{status_tag}</span>
            </div>
            <div style="font-size:1.02rem; color:#ffffff; margin-bottom:6px;">
                &gt; <b>MAINTENANCE TIER:</b> <span style="color:{accent}; font-weight:700;">{tier_label}</span>
            </div>
            <div style="font-size:0.92rem; color:#cccccc;">
                &gt; <b>CIVIL ACTION:</b> {rec_action}
            </div>
            {privacy_line}
        </div>
        """,
        unsafe_allow_html=True,
    )
