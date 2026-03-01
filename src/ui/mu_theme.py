import base64
import os

# MU Brand Tokens
MU_PRIMARY   = "#A6192E"
MU_SECONDARY = "#76232F"
MU_RED       = "#D6001C"
MU_MAGENTA   = "#C6007E"
MU_PURPLE    = "#80225F"
MU_DARK      = "#373A36"
MU_NEUTRAL   = "#D6D2C4"
MU_SURFACE   = "#E6E4DC"
WHITE        = "#FFFFFF"

def load_base64(path: str) -> str:
    """Read a file and return base64 data URI (for images).
       Returns empty string if file not found, allowing fallbacks."""
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "rb") as f:
            data = f.read()
        import mimetypes
        mime_type, _ = mimetypes.guess_type(path)
        if not mime_type:
            mime_type = "application/octet-stream"
        encoded = base64.b64encode(data).decode('utf-8')
        return f"data:{mime_type};base64,{encoded}"
    except Exception:
        return ""


MU_CSS = f"""
/* ──────────────────────── Design Tokens (MU Brand) ───────────────────────── */
:root {{
    --mu-primary:   {MU_PRIMARY};
    --mu-secondary: {MU_SECONDARY};
    --mu-red:       {MU_RED};
    --mu-magenta:   {MU_MAGENTA};
    --mu-purple:    {MU_PURPLE};
    --mu-dark:      {MU_DARK};
    --mu-neutral:   {MU_NEUTRAL};
    --mu-surface:   {MU_SURFACE};
    --white:        {WHITE};
    
    /* Semantic mapping */
    --bg-page:      #1e1f1e;        /* Dark background, slightly offset from MU_DARK */
    --bg-card:      #262825;        /* Card background */
    --bg-header:    var(--mu-dark);
    --border:       rgba(255, 255, 255, 0.08);
    --text-main:    var(--white);
    --text-muted:   var(--mu-neutral);
    --accent:       var(--mu-primary);
    
    --c-run:        #4ade80;        /* Muted green for dark mode */
    --c-wait:       #fbbf24;        /* Amber */
    --c-err:        var(--mu-primary); 
    --c-pause:      var(--mu-purple);
    --c-idle:       var(--mu-neutral);
    
    --radius:       14px;
    --shadow:       0 4px 12px rgba(0, 0, 0, 0.25);
    --shadow-sm:    0 2px 6px rgba(0, 0, 0, 0.15);
}}

/* ──────────────────────── Global Typography ───────────────────────────────── */
body, .gradio-container {{
    background: var(--bg-page) !important;
    color: var(--text-main) !important;
    font-family: 'Arial', sans-serif !important;
}}

/* ──────────────────────── Header ───────────────────────────────── */
.mu-header-container {{
    background: var(--bg-header);
    border-bottom: 2px solid var(--mu-primary);
    padding: 16px 24px;
    margin: -16px -16px 16px -16px; /* Offset gradio padding */
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: var(--shadow);
    color: var(--white);
    position: relative;
    overflow: hidden;
}}

.mu-header-bg-ribbon {{
    position: absolute;
    top: 0;
    right: 0;
    bottom: 0;
    width: 40%;
    background-size: cover;
    background-position: right center;
    opacity: 0.15;
    pointer-events: none;
}}

.mu-header-left {{
    display: flex;
    align-items: center;
    gap: 16px;
    z-index: 1;
}}

.mu-crest-img {{
    height: 48px;
    width: auto;
    object-fit: contain;
}}

.mu-header-titles h1 {{
    margin: 0;
    font-weight: 700;
    font-size: 24px;
    color: var(--white);
    letter-spacing: -0.01em;
}}

.mu-header-titles p {{
    margin: 4px 0 0;
    font-size: 14px;
    color: var(--mu-surface);
    font-weight: 400;
}}

.mu-header-center {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    z-index: 1;
}}

.mu-header-right {{
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 4px;
    font-size: 13px;
    color: var(--mu-surface);
    z-index: 1;
}}

/* ──────────────────────── Status Pill ───────────────────────────────── */
.mu-status-pill {{
    display: inline-block;
    color: #fff;
    padding: 5px 16px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    box-shadow: var(--shadow-sm);
}}

/* ──────────────────────── Cards (Panels) ────────────────────────────────── */
.mu-card {{
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 16px 18px !important;
    margin-bottom: 12px !important;
    box-shadow: var(--shadow) !important;
}}
.mu-card-title {{
    font-size: 12px !important;
    font-weight: 700 !important;
    color: var(--mu-neutral) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    margin-bottom: 12px !important;
    padding-bottom: 8px !important;
    border-bottom: 1px solid var(--border) !important;
}}

/* ──────────────────────── Typography Hierarchy ──────────────────────── */
h1, h2, h3, h4, h5, h6 {{
    font-family: 'Arial', sans-serif !important;
    color: var(--white) !important;
}}

/* ──────────────────────── Inputs / Labels ──────────────────────── */
.gradio-container label,
.gradio-container .svelte-1gfkn6j {{
    color: var(--mu-surface) !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}}
.gradio-container input,
.gradio-container select,
.gradio-container textarea {{
    background: #1a1a1a !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    color: var(--white) !important;
    border-radius: 6px !important;
    font-size: 14px !important;
    padding: 8px 12px !important;
}}
.gradio-container input:focus,
.gradio-container select:focus,
.gradio-container textarea:focus {{
    border-color: var(--mu-primary) !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(166, 25, 46, 0.3) !important;
}}

/* ──────────────────────── Buttons ──────────────────────────────── */
.mu-actions {{
    display: flex;
    gap: 8px;
    margin-top: 8px;
}}
button.primary {{
    background: var(--mu-primary) !important;
    color: #fff !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 6px !important;
}}
button.primary:hover {{
    background: var(--mu-secondary) !important;
}}
button.secondary, button.stop {{
    background: transparent !important;
    color: var(--white) !important;
    font-weight: 600 !important;
    border: 1px solid var(--mu-neutral) !important;
    border-radius: 6px !important;
}}
button.secondary:hover, button.stop:hover {{
    background: rgba(255, 255, 255, 0.05) !important;
    border-color: var(--white) !important;
}}
button.stop {{
    border-color: var(--mu-red) !important;
    color: var(--mu-red) !important;
}}
button.stop:hover {{
    background: rgba(214, 0, 28, 0.1) !important;
}}
button:disabled {{
    opacity: 0.35 !important;
    pointer-events: none !important;
}}

/* ──────────────────────── Decoded output ───────────────────────── */
#decoded-text textarea {{
    font-size: 16px !important;
    line-height: 1.6 !important;
    font-family: 'Arial', sans-serif !important;
    color: var(--white) !important;
    min-height: 130px !important;
}}

/* ──────────────────────── Progress / Sliders ──────────────────────── */
input[type=range] {{
    accent-color: var(--mu-primary) !important;
}}
#buf-slider input[type=range]::-webkit-slider-runnable-track {{
    background: linear-gradient(to right, var(--mu-primary) 0%, var(--mu-red) 100%) !important;
    height: 6px;
    border-radius: 3px;
}}

/* ──────────────────────── Tabs ────────────────────────────────── */
.tabs > button {{
    color: var(--mu-neutral) !important;
    border-bottom: 2px solid transparent !important;
    background: transparent !important;
    font-weight: 600 !important;
    padding: 12px 16px !important;
    font-size: 14px !important;
}}
.tabs > button.selected {{
    color: var(--white) !important;
    border-bottom: 2px solid var(--mu-primary) !important;
}}

/* ──────────────────────── Tables / Dataframes ────────────────────────────────── */
.gradio-container table {{
    width: 100%;
    font-size: 13px !important;
    border-collapse: collapse !important;
}}
.gradio-container th {{
    color: var(--mu-surface) !important;
    background: var(--mu-dark) !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    font-size: 11px !important;
    letter-spacing: 0.06em !important;
    padding: 10px 12px !important;
    border-bottom: 2px solid var(--border) !important;
}}
.gradio-container td {{
    padding: 8px 12px !important;
    border-bottom: 1px solid var(--border) !important;
    color: var(--white) !important;
}}
.gradio-container tr:nth-child(even) td {{
    background: rgba(255, 255, 255, 0.02) !important;
}}
.gradio-container tr:hover td {{
    background: rgba(255, 255, 255, 0.05) !important;
}}

/* ──────────────────────── Error banner ─────────────────────────── */
#error-banner {{
    background: rgba(166, 25, 46, 0.15);
    border: 1px solid var(--mu-primary);
    border-radius: 6px;
    padding: 10px 16px;
    color: #ffb3b3;
    font-size: 13px;
    display: none;
}}
#error-banner.visible {{ display: block; }}

/* ──────────────────────── Pinned box ───────────────────────────── */
#pinned-box textarea {{
    border-left: 3px solid var(--mu-primary) !important;
    font-style: italic;
    color: var(--mu-surface) !important;
    font-size: 13px !important;
}}

/* ──────────────────────── Monitoring stats ─────────────────────── */
.stat-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 6px 0;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
}}
.stat-val {{
    font-weight: 700;
    color: var(--white);
    font-size: 15px;
}}

"""
