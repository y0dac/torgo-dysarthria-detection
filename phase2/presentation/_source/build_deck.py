"""Build 'Hearing the Difference' — TORGO dysarthric speech detection deck.

Motif: a 28-bar audio waveform (!!w01..!!w28). The same bars morph on every
slide: hero waveform -> unit chart -> pipeline dots -> clean waveform ->
bar charts -> confusion tiles -> header ribbon. Run:  python3 build_deck.py
"""
import copy, os, re
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from pptx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "Hearing the Difference - TORGO Dysarthric Speech.pptx")

# ---------- design tokens ----------
BG, SURF, SURF2, LINE = "FFFFFF", "F2F4F7", "FFFFFF", "D5DBE3"
TEXT, MUTED = "14213D", "5B6678"
TEAL, SLATE, AMBER = "0F8B8D", "5E7898", "C77700"
DISPLAY, BODY, MONO = "DISPLAY", "IBM Plex Sans", "IBM Plex Mono"
N = 28
TOTAL = 26

# speech-like envelopes: first half steady (control), second half irregular (dysarthric)
ENV = [0.35, 0.55, 0.75, 0.6, 0.85, 0.7, 0.5, 0.65, 0.9, 0.7, 0.55, 0.75, 0.6, 0.4,
       0.2, 0.95, 0.3, 0.12, 0.6, 1.0, 0.25, 0.1, 0.8, 0.45, 0.12, 0.7, 0.35, 0.18]
HALF = [SLATE] * 14 + [TEAL] * 14

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def rgb(h):
    return RGBColor.from_string(h)


def set_fill(shape, color, alpha=100):
    spPr = shape._element.spPr
    for tag in ("a:solidFill", "a:gradFill", "a:noFill"):
        for el in spPr.findall(qn(tag)):
            spPr.remove(el)
    fill = etree.SubElement(spPr, qn("a:solidFill"))
    c = etree.SubElement(fill, qn("a:srgbClr"), val=color)
    if alpha < 100:
        etree.SubElement(c, qn("a:alpha"), val=str(int(alpha * 1000)))
    # solidFill must come right after geometry (before a:ln)
    geom = spPr.find(qn("a:prstGeom"))
    geom.addnext(fill)


def no_line(shape):
    shape.line.fill.background()


def rect(slide, x, y, w, h, color, alpha=100, name=None, rounded=True, radius=None, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(max(w, 0.01)), Inches(max(h, 0.01)))
    if rounded:
        shp.adjustments[0] = 0.5 if radius is None else min(radius, 0.04)
    set_fill(shp, color, alpha)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        no_line(shp)
    shp.text_frame.text = ""
    if name:
        shp.name = name
    return shp


def oval(slide, x, y, w, h, color, alpha=100, name=None, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h))
    set_fill(shp, color, alpha)
    if line:
        shp.line.color.rgb = rgb(line); shp.line.width = Pt(1.25)
    else:
        no_line(shp)
    if name:
        shp.name = name
    return shp


def R(text, size=18, color=TEXT, font=BODY, bold=False, italic=False):
    return dict(text=text, size=size, color=color, font=font, bold=bold, italic=italic)


def text(slide, x, y, w, h, paras, name=None, align="l", anchor="t", spacing=None, after=0):
    """paras: list of paragraphs; each paragraph is a run dict or list of run dicts."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, dict):
        paras = [paras]
    for i, para in enumerate(paras):
        runs = para if isinstance(para, list) else [para]
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if spacing:
            p.line_spacing = spacing
        if after and i < len(paras) - 1:
            p.space_after = Pt(after)
        for r in runs:
            run = p.add_run()
            run.text = r["text"]
            f = run.font
            f.size = Pt(r["size"]); f.name = BODY if r["font"] == DISPLAY else r["font"]
            f.bold = r["bold"] or r["font"] == DISPLAY; f.italic = r["italic"]
            f.color.rgb = rgb(r["color"])
    if name:
        tb.name = name
    return tb


def dashed(slide, x1, y1, x2, y2, color, width=1.5):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = rgb(color)
    ln.line.width = Pt(width)
    ln.line.dash_style = MSO_LINE.DASH
    return ln


def glow(slide, cx, cy, size, color, alpha=30):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - size / 2), Inches(cy - size / 2), Inches(size), Inches(size))
    no_line(shp)
    spPr = shp._element.spPr
    grad = etree.fromstring(
        f'<a:gradFill xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" rotWithShape="1">'
        f'<a:gsLst><a:gs pos="0"><a:srgbClr val="{color}"><a:alpha val="{alpha*1000}"/></a:srgbClr></a:gs>'
        f'<a:gs pos="100000"><a:srgbClr val="{color}"><a:alpha val="0"/></a:srgbClr></a:gs></a:gsLst>'
        f'<a:path path="circle"><a:fillToRect l="50000" t="50000" r="50000" b="50000"/></a:path></a:gradFill>')
    for el in spPr.findall(qn("a:solidFill")):
        spPr.remove(el)
    spPr.find(qn("a:prstGeom")).addnext(grad)
    shp.name = "!!glow"
    return shp


# ---------- motif layouts (each returns 28 tuples: x, y, w, h, color, alpha) ----------
def hero(x0, x1, ymid, maxh, colors=None, alpha=100, env=ENV, wr=0.55):
    pitch = (x1 - x0) / N
    w = pitch * wr
    colors = colors or HALF
    out = []
    for i in range(N):
        h = max(0.08, env[i] * maxh)
        out.append((x0 + i * pitch + (pitch - w) / 2, ymid - h / 2, w, h, colors[i], alpha))
    return out


def ribbon(count=N, start=0):
    """compact header waveform at top right using bars start..start+count-1"""
    x1 = 11.75
    pitch = 0.075
    w = 0.04
    out = []
    for k in range(count):
        i = start + k
        h = max(0.04, ENV[i] * 0.26)
        x = x1 - (count - k) * pitch
        out.append((x, 7.1 - h / 2, w, h, HALF[i], 80))
    return out


def with_ribbon(used):
    """bars 0..len(used)-1 are placed as given; the rest form a shorter header ribbon."""
    return list(used) + ribbon(N - len(used), len(used))


def place_bars(slide, layout):
    for i, t in enumerate(layout):
        x, y, w, h, c, a = t[:6]
        rect(slide, x, y, w, h, c, a, name=f"!!w{i+1:02d}", rounded=False)


# ---------- slide scaffolding ----------
SLIDES = []


def new_slide(glow_spec, notes):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    s.notes_slide.notes_text_frame.text = notes.strip()
    s._anim = []
    SLIDES.append(s)
    return s


def image(s, name, x, y, w=None, h=None):
    pic = s.shapes.add_picture(os.path.join(HERE, "img", name), Inches(x), Inches(y),
                               Inches(w) if w else None, Inches(h) if h else None)
    pic.line.color.rgb = rgb(LINE); pic.line.width = Pt(0.75)
    return pic


def icon(s, name, color, x, y, size):
    return s.shapes.add_picture(os.path.join(HERE, "img", "icons", f"{name}_{color}.png"),
                                Inches(x), Inches(y), Inches(size), Inches(size))


def icon_badge(s, name, x, y, d=0.62, color="teal", fill=None, alpha=12):
    """icon centred in a soft tinted circle; returns both shapes"""
    c = oval(s, x, y, d, d, fill or TEAL, alpha)
    i = icon(s, name, color, x + d * 0.22, y + d * 0.22, d * 0.56)
    return c, i


def gridlines(s, x1, x2, base, H, levels=(0.25, 0.5, 0.75, 1.0)):
    out = []
    for lv in levels:
        y = base - lv * H
        ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
        ln.line.color.rgb = rgb("E6EAF0"); ln.line.width = Pt(0.75)
        out.append(ln)
    ax = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(base), Inches(x2), Inches(base))
    ax.line.color.rgb = rgb("B8C1CF"); ax.line.width = Pt(1.25)
    out.append(ax)
    return out


SECTIONS = ["Problem", "Paper", "Method", "Results", "Trust", "Compare", "Next"]


def section_of(idx):
    if idx <= 2: return 0
    if idx <= 5: return 1
    if idx <= 14: return 2
    if idx <= 18: return 3
    if idx == 19: return 4
    if idx <= 23: return 5
    if idx == 24: return 6
    return None


def stepper(s, active):
    """progress tracker, top right: labels + a pill that morphs to the active section"""
    x0, x1, n = 7.75, 12.63, len(SECTIONS)
    w = (x1 - x0) / n
    tr = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(0.86), Inches(x1), Inches(0.86))
    tr.line.color.rgb = rgb(LINE); tr.line.width = Pt(1); tr.name = "!!track"
    for k, lab in enumerate(SECTIONS):
        on = k == active
        text(s, x0 + k * w, 0.5, w, 0.3, R(lab, 11, TEAL if on else MUTED, BODY, bold=on), align="c", name=f"!!stp{k}")
    rect(s, x0 + active * w + w * 0.18, 0.83, w * 0.64, 0.07, TEAL, 100, name="!!prog", radius=0.5)


def A(s, shp):
    """register for staggered fade-in after the morph"""
    s._anim.append(shp)
    return shp


def header(s, kicker, title):
    if kicker != "BACKUP":
        kicker = f"{len(SLIDES) - 1:02d} · {kicker}"
    text(s, 0.7, 0.5, 6.9, 0.3, R(kicker, 14, TEAL, MONO, bold=True), name="!!kicker")
    sec = section_of(len(SLIDES)) if kicker != "BACKUP" else None
    if sec is not None:
        stepper(s, sec)
    text(s, 0.7, 0.88, 11.93, 0.8, R(title, 36, TEXT, DISPLAY), name="!!title", anchor="t")
    rule = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.7), Inches(1.78), Inches(12.63), Inches(1.78))
    rule.line.color.rgb = rgb(LINE); rule.line.width = Pt(1); rule.name = "!!rule"


def footer(s, idx=None):
    idx = len(SLIDES)
    text(s, 0.7, 6.98, 6, 0.25, R("Dysarthric speech detection · TORGO", 11, MUTED, MONO), name="!!foot")
    text(s, 10.63, 6.98, 2.0, 0.25, R(f"{idx:02d} / {TOTAL}", 11, MUTED, MONO), name="!!num", align="r")


def notes(one, talk, numbers, qa, bridge, time):
    lines = [f"ONE-LINER (if you remember nothing else): {one}", "", "TALK TRACK (say it your own way):"]
    lines += [f"• {t}" for t in talk]
    if numbers:
        lines += ["", f"NUMBERS TO QUOTE: {numbers}"]
    if qa:
        lines += ["", "IF ASKED:"]
        for q, a in qa:
            lines += [f"Q: {q}", f"A: {a}"]
    lines += ["", f"BRIDGE TO NEXT SLIDE: {bridge}", f"TIME: {time}"]
    return "\n".join(lines)


# =====================================================================
# 1  TITLE
s = new_slide((10.6, 5.4, 7.5, TEAL, 26), notes(
    "We built a model that listens to a short recording and flags whether the speaker has dysarthria.",
    ["Welcome. Introduce yourselves and the course.",
     "Look at the waveform: the left half is steady like a typical voice, the right half has the uneven bursts and pauses we associate with dysarthric speech.",
     "Our question: can classical machine learning hear that difference from audio alone?"],
    "", [],
    "\"First, what exactly are we trying to detect?\"", "~40 s"))
text(s, 0.7, 0.75, 9, 0.3, R("MACHINE LEARNING PROJECT · TORGO SPEECH DATASET", 14, TEAL, MONO, bold=True), name="!!kicker")
text(s, 0.7, 1.25, 10.5, 1.2, R("Hearing the difference", 54, TEXT, DISPLAY), name="!!title")
A(s, text(s, 0.7, 2.55, 8.6, 0.9, R("Detecting dysarthric speech from audio with hand-crafted acoustic features, an SVM and a Random Forest", 22, MUTED), spacing=1.1))
place_bars(s, hero(0.7, 12.63, 5.15, 2.3))
A(s, text(s, 0.7, 6.55, 5, 0.3, R("control voice — steady rhythm", 16, SLATE, MONO)))
A(s, text(s, 7.63, 6.55, 5, 0.3, R("dysarthric voice — uneven bursts", 16, TEAL, MONO), align="r"))

# =====================================================================
# 2  THE QUESTION
s = new_slide((11.2, 3.0, 6.5, SLATE, 18), notes(
    "Dysarthria is a motor speech disorder; we want a model that screens for it from a recording.",
    ["Dysarthria is caused by disruptions in the neuro-motor control of speech, for example cerebral palsy, ALS or Parkinson's disease (Schu et al., 2023). Understanding of language is not affected, only the motor commands to the speech muscles.",
     "Speech becomes slower, slurred and less precise, which is exactly what the waveform on the right hints at.",
     "Why it matters: today speech pathologists diagnose it with listening assessments, which Schu et al. (2023) describe as time-consuming and subjective. An automatic screen could support them.",
     "Our task is a binary classification: label 1 = dysarthric, label 0 = control."],
    "label 1 = dysarthric, 0 = control", [
        ("Is this diagnosis?", "No. It is a screening idea: flag recordings that deserve an expert's attention."),
        ("Why audio only?", "Audio is cheap to collect. TORGO also has tongue-sensor and video data, but a real app will only have a microphone."),
        ("Where is that from?", "The introduction of Schu, Janbakhshi & Kodrasi, ICASSP 2023, the paper we compare against later.")],
    "\"Before building anything, we looked at what a 2023 paper found about the dataset we use.\"", "~1 min"))
text(s, 0.7, 1.15, 6.9, 0.3, R("01 · THE QUESTION", 14, TEAL, MONO, bold=True), name="!!kicker")
stepper(s, 0)
text(s, 0.7, 1.6, 8.4, 2.6, R("Can a model hear dysarthria in a single recording?", 42, TEXT, DISPLAY), name="!!title", spacing=1.0)
cols = [("WHAT", "A motor speech disorder: slow, slurred, imprecise speech"),
        ("WHY IT MATTERS", "Expert listening tests are slow and subjective"),
        ("OUR TASK", "Binary classifier: dysarthric (1) vs control (0)")]
for i, (k, v) in enumerate(cols):
    x = 0.7 + i * 2.95
    A(s, text(s, x, 4.75, 2.7, 1.6, [R(k, 14, TEAL, MONO, bold=True), R(v, 18, TEXT)], after=6, spacing=1.1))
place_bars(s, hero(9.55, 12.63, 3.6, 3.6, wr=0.6))
footer(s, 2)

# =====================================================================
# P1  THE PAPER: MAIN IDEA
s = new_slide(None, notes(
    "Schu et al. asked whether TORGO classifiers learn the recording conditions instead of dysarthria, and tested it by training on non-speech alone.",
    ["The paper: G. Schu, P. Janbakhshi and I. Kodrasi, 'On using the UA-Speech and TORGO databases to validate automatic dysarthric speech classification approaches', ICASSP 2023, from the Idiap Research Institute and EPFL in Switzerland.",
     "Their starting point: TORGO and UA-Speech were collected to build speech recognisers, not to diagnose dysarthria. Yet many papers use them to validate dysarthria classifiers.",
     "Those papers silently assume both groups were recorded in the same quiet room with the same equipment. If that is not true, a classifier can tell the groups apart from the background alone.",
     "The test is simple: every recording has speech in the middle and non-speech (silence, noise) around it. Train the same classifier on each part separately.",
     "Speech only should work. Non-speech only should be at chance, around 50%, because there is no voice in it. If non-speech scores as high or higher, the model learned the room."],
    "", [
        ("Why would recording conditions differ between groups?", "Patients and controls were often recorded in different sessions, places or with different setups; the paper measures noisier dysarthric recordings in both databases."),
        ("Is this specific to TORGO?", "No: they show the same effect, even stronger, on the UA-Speech database.")],
    "\"Here is exactly what they did to test it.\"", "~1 min"))
header(s, "THE PAPER · MAIN IDEA", "Is the model hearing the voice, or the room?")
A(s, text(s, 0.7, 1.95, 11.9, 0.3, R("Schu, Janbakhshi & Kodrasi · ICASSP 2023 · Idiap Research Institute and EPFL", 13, MUTED, MONO)))
env_np = [0.06, 0.09, 0.05, 0.1, 0.07, 0.08, 0.06,
          0.45, 0.8, 0.6, 0.95, 0.7, 0.5, 0.85, 1.0, 0.65, 0.75, 0.9, 0.55, 0.7,
          0.07, 0.05, 0.09, 0.06, 0.08, 0.05, 0.07]
env_np = env_np[:7] + env_np[7:20] + [0.4] + env_np[20:]
cols_np = [AMBER] * 7 + [SLATE] * 14 + [AMBER] * 7
place_bars(s, hero(0.7, 12.63, 3.3, 1.45, colors=cols_np, env=env_np, wr=0.5))
pw = 11.93 / 28
for (a_, b_, lab, c) in ((0, 7, "non-speech", AMBER), (7, 21, "speech", SLATE), (21, 28, "non-speech", AMBER)):
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.7 + a_ * pw + 0.05), Inches(4.15), Inches(0.7 + b_ * pw - 0.05), Inches(4.15))
    ln.line.color.rgb = rgb(c); ln.line.width = Pt(2)
    A(s, ln)
    A(s, text(s, 0.7 + a_ * pw, 4.22, (b_ - a_) * pw, 0.3, R(lab, 14, c, MONO, bold=True), align="c"))
cards_np = [("mic", "slate", SLATE, "Train on speech only", "Should detect dysarthria: the voice is there."),
            ("volumex", "amber", AMBER, "Train on non-speech only", "Should be at chance (≈ 50%). If it scores high, it learned the room.")]
for i, (ic, icc, fc, t_, d_) in enumerate(cards_np):
    x = 0.7 + i * 6.13
    A(s, rect(s, x, 4.8, 5.8, 1.75, SURF, 100, radius=0.04))
    for shp in icon_badge(s, ic, x + 0.3, 5.1, 0.66, icc, BG, 100):
        A(s, shp)
    A(s, text(s, x + 1.2, 4.95, 4.4, 1.5, [R(t_, 20, TEXT, DISPLAY), R(d_, 16, MUTED)], after=4, anchor="m", spacing=1.05))
footer(s)

# =====================================================================
# P2  THE PAPER: WHAT THEY DID
SNR = [("UA-Speech", "control", -3.7, SLATE), ("UA-Speech", "dysarthric", -7.6, TEAL),
       ("TORGO", "control", -2.1, SLATE), ("TORGO", "dysarthric", -4.0, TEAL)]
s = new_slide(None, notes(
    "They measured the noise, cut every recording into speech and non-speech, and trained seven published classifiers on each part.",
    ["Step 1, measure the noise: a neural-network SNR estimator (signal-to-noise ratio) rates every utterance. Lower SNR means noisier.",
     "The chart shows their Table 2: in both databases the dysarthric recordings are noisier on average. TORGO: -2.1 dB for control vs -4.0 dB for dysarthric; UA-Speech: -3.7 vs -7.6 dB. The spread is huge (about 11 to 16 dB), so recording conditions vary a lot.",
     "Step 2, separate speech from non-speech: they use forced alignment from automatic speech recognisers as a voice activity detector, so they know exactly where speech starts and stops.",
     "Step 3: they re-implement 7 state-of-the-art dysarthria classifiers and train each one three times: on speech only, on non-speech only, and on the full recording.",
     "Step 4: compare speaker-level accuracy across the three conditions, on both UA-Speech and TORGO.",
     "Data they used: UA-Speech, 15 patients with cerebral palsy and 13 controls, 721 utterances each (one channel of the 7-microphone array). TORGO, 7 patients and 7 controls, only the 62 utterances per speaker that all speakers share, so phonetic content is matched."],
    "SNR (dB): TORGO control -2.1, dysarthric -4.0 · UA-Speech -3.7 vs -7.6 · TORGO: 7+7 speakers, 62 matched utterances", [
        ("What is SNR?", "Signal-to-noise ratio: how loud the speech is compared with the background, in decibels. Lower or negative means noisier."),
        ("What is forced alignment?", "A speech recogniser that knows the transcript lines it up with the audio, giving the start and end of the speech. Everything outside is non-speech."),
        ("Why only 62 utterances per TORGO speaker?", "So every speaker says the same words; differences then can't come from different content.")],
    "\"And here is how they implemented the seven classifiers.\"", "~1 min 15 s"))
header(s, "THE PAPER · METHOD", "Four steps to expose the bias")
steps_np = [("gauge", "Measure the noise", "A neural SNR estimator rates every utterance"),
            ("split", "Cut speech from non-speech", "Forced alignment marks exactly where speech is"),
            ("layers", "Train 7 published classifiers", "On speech only, non-speech only, and full recordings"),
            ("scale", "Compare the accuracies", "Leave-one-speaker-out, on UA-Speech and TORGO")]
for i, (ic, t_, d_) in enumerate(steps_np):
    y = 2.2 + i * 1.12
    for shp in icon_badge(s, ic, 0.7, y + 0.04, 0.62):
        A(s, shp)
    A(s, text(s, 1.55, y - 0.02, 5.3, 1.0, [R(t_, 19, TEXT, bold=True), R(d_, 15, MUTED)], after=2))
A(s, text(s, 7.4, 2.05, 5.23, 0.3, R("AVERAGE SNR, dB · LOWER = NOISIER", 13, MUTED, MONO, bold=True)))
used = []
for i, (db, grp, v, c) in enumerate(SNR):
    y = 2.75 + i * 0.6 + (0.35 if i >= 2 else 0)
    if i % 2 == 0:
        A(s, text(s, 7.4, y - 0.42, 3, 0.3, R(db, 14, TEXT, bold=True)))
    w = abs(v) / 7.6 * 3.0
    used.append((8.65, y, w, 0.34, c, 100))
    A(s, text(s, 7.4, y, 1.2, 0.34, R(grp, 14, MUTED), anchor="m"))
    A(s, text(s, 8.65 + w + 0.12, y, 1.0, 0.34, R(f"−{abs(v):.1f}", 15, TEAL if c == TEAL else TEXT, MONO, bold=True), anchor="m"))
place_bars(s, with_ribbon(used))
A(s, rect(s, 7.4, 5.25, 5.23, 1.35, SURF, 100, radius=0.04))
A(s, text(s, 7.6, 5.3, 4.9, 1.25, [R("UA-Speech: 15 patients + 13 controls, 721 utterances each", 14, TEXT),
                                   R("TORGO: 7 + 7 speakers, 62 matched utterances each", 14, TEXT)], after=6, anchor="m"))
footer(s)

# =====================================================================
# P3  THE PAPER: IMPLEMENTATION
s = new_slide(None, notes(
    "They re-implemented seven published dysarthria classifiers, from classic SVMs to wav2vec2, and evaluated all of them with the same strict protocol.",
    ["Three classic approaches: an SVM with an RBF kernel on three kinds of hand-crafted features. openSMILE: 6,373 ComParE-2016 features reduced with PCA to 95% of the variance. MFCCs: mean, variance, skewness and kurtosis of 12 MFCCs, 48 numbers. Sparsity: how sparse the spectrum is in each frequency bin (the shape parameter of a Chi distribution), 129 numbers. C and gamma chosen by grid search.",
     "Two deep approaches on Mel spectrograms (126 Mel bands, half-second segments): a CNN with two convolutional layers (32 and 64 channels), trained with Adam for 50 epochs; and speech representation learning (SRL), a CNN auto-encoder trained jointly with a classifier, SGD for 20 epochs.",
     "Two wav2vec2 approaches: wav2vec2 is a self-supervised speech model. They put a 2-layer MLP on top of its 768-dimensional embeddings, either fine-tuning the transformer too, or keeping wav2vec2 frozen and training only the MLP.",
     "Protocol for all seven: leave-one-speaker-out (each speaker is the test speaker once), 90/10 train/validation split of the remaining speakers, a speaker-level decision by majority vote over that speaker's utterances, 3 random seeds, z-scored features.",
     "Their headline result (we show the numbers later, next to ours): on TORGO, 6 of the 7 approaches score higher on non-speech than on speech, up to 100%. That is the trap our project is designed to avoid."],
    "7 approaches · leave-one-speaker-out · speaker-level majority vote · 3 seeds", [
        ("What is leave-one-speaker-out?", "Train on all speakers but one, test on that one, repeat for every speaker. The strictest way to guarantee the test speaker is unseen."),
        ("What is wav2vec2?", "A large model pre-trained on unlabelled speech; it turns audio into general-purpose embeddings that a small classifier can use."),
        ("Why does the frozen wav2vec2 resist the bias?", "It was pre-trained on lots of noisy speech, so its embeddings focus on speech, not background. But its accuracy on speech is also low (56 to 60% on TORGO).")],
    "\"Their result: most of these models score as well or better on pure silence, up to 100%. With that warning in mind, here is what we built, starting with the data.\"", "~1 min 15 s"))
header(s, "THE PAPER · IMPLEMENTATION", "Seven classifiers, one strict protocol")
colx = [(0.7, 2.35, "APPROACH"), (3.15, 4.45, "INPUT"), (7.7, 2.55, "MODEL"), (10.35, 2.28, "TRAINING")]
for x, w, lab in colx:
    A(s, text(s, x, 2.0, w, 0.3, R(lab, 12, MUTED, MONO, bold=True)))
impl = [("SVM + openSMILE", "6,373 ComParE features → PCA (95% var.)", "SVM, RBF kernel", "grid search C, γ", 0),
        ("SVM + MFCCs", "12 MFCCs: mean, var., skew, kurtosis (48)", "SVM, RBF kernel", "grid search C, γ", 0),
        ("SVM + sparsity", "spectral sparsity per frequency bin (129)", "SVM, RBF kernel", "grid search C, γ", 0),
        ("CNN", "Mel spectrogram, 126 bands, 0.5 s", "2 conv layers (32, 64)", "Adam, 50 epochs", 1),
        ("SRL", "Mel spectrogram", "CNN auto-encoder", "SGD, 20 epochs", 1),
        ("wav2vec2, fine-tuned", "self-supervised speech embeddings", "transformer + MLP", "AdamW", 2),
        ("wav2vec2, frozen", "self-supervised speech embeddings", "2-layer MLP only", "AdamW", 2)]
fam_col = [SLATE, TEAL, AMBER]
for i, (a_, b_, c_, d_, fam) in enumerate(impl):
    y = 2.38 + i * 0.5
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.7), Inches(y - 0.03), Inches(12.63), Inches(y - 0.03))
    ln.line.color.rgb = rgb(LINE); ln.line.width = Pt(0.75)
    A(s, oval(s, 0.7, y + 0.17, 0.12, 0.12, fam_col[fam]))
    A(s, text(s, 0.92, y, 2.15, 0.46, R(a_, 14, TEXT, bold=True), anchor="m"))
    for (x, w, _), val in zip(colx[1:], (b_, c_, d_)):
        A(s, text(s, x, y, w, 0.46, R(val, 14, MUTED if x > 3 else TEXT), anchor="m"))
A(s, rect(s, 0.7, 6.0, 11.93, 0.62, SURF, 100, radius=0.04))
A(s, text(s, 0.95, 6.0, 11.5, 0.62, [[R("PROTOCOL   ", 13, TEAL, MONO, bold=True),
                                      R("leave-one-speaker-out · 90/10 train/validation · speaker-level majority vote · 3 random seeds · z-scored features", 14, TEXT)]], anchor="m"))
place_bars(s, ribbon())
footer(s)

# =====================================================================
# 3  DATA
s = new_slide((2.5, 5.6, 7.0, SLATE, 20), notes(
    "17,633 short recordings, about two-thirds control and one-third dysarthric, from two microphones.",
    ["TORGO was collected by the University of Toronto with Holland Bloorview Kids Rehab hospital (the TORGO database paper, Rudzicz et al., 2012); we used the audio, via the Kaggle copy 'torgo-audio'.",
     "Each bar on the left is about 630 files: 18 bars of control, 10 of dysarthric. So the classes are imbalanced, roughly 65 / 35.",
     "Every utterance was recorded by two microphones: a head-mounted mic close to the mouth and an array mic further away. We treat them as two separate tracks.",
     "The 30 folders are speaker-sessions (for example F03S02 and F03S03 are two sessions of one speaker)."],
    "17,633 files · control 11,455 · dysarthric 6,178 · head 8,218 · array 9,415 · 30 speaker-session IDs · 16 kHz", [
        ("How many actual people?", "Fewer than 30; the folder IDs include the session number. The TORGO database paper and Schu et al. both describe 7 dysarthric and 7 control speakers."),
        ("Why keep the two mics apart?", "They sound very different (close vs distant), so mixing them would let the mic type dominate the features.")],
    "\"Raw audio is messy, so here is our pipeline from waveform to answer.\"", "~1 min"))
header(s, "THE DATA", "17,633 recordings from TORGO")
lay = []
for i in range(N):
    lay.append((0.7 + i * 0.225, 3.55, 0.15, 2.65, SLATE if i < 18 else TEAL, 100))
place_bars(s, lay)
A(s, text(s, 0.7, 2.3, 3.8, 1.1, [R("11,455", 34, SLATE, DISPLAY), R("control · 65%", 16, MUTED, MONO)]))
A(s, text(s, 4.75, 2.3, 2.5, 1.1, [R("6,178", 34, TEAL, DISPLAY), R("dysarthric · 35%", 16, MUTED, MONO)]))
A(s, text(s, 0.7, 6.35, 6.5, 0.3, R("each bar ≈ 630 recordings", 14, MUTED, MONO)))
stats = [("30", "speaker-session folders", "dysarthric and control speakers"),
         ("2", "microphones per utterance", "head-mounted 8,218 · array 9,415"),
         ("16 kHz", "mono audio", "one short utterance per file")]
for i, (big, lab, sub) in enumerate(stats):
    y = 2.3 + i * 1.45
    A(s, rect(s, 8.05, y, 4.58, 1.25, SURF, 92, radius=0.12))
    A(s, text(s, 8.3, y + 0.17, 1.6, 0.9, R(big, 28, TEXT, DISPLAY), anchor="m"))
    A(s, text(s, 9.95, y + 0.1, 2.6, 1.05, [R(lab, 16, TEXT, bold=True), R(sub, 14, MUTED)], anchor="m", after=2))
footer(s, 3)

# =====================================================================
# 4  PIPELINE
s = new_slide((6.6, 3.4, 9.0, TEAL, 16), notes(
    "Five steps: clean the audio, describe it with 137 numbers, keep the useful ones, train two models, then test the models' honesty.",
    ["Walk the line left to right; each dot on it is one of our waveform bars, now acting as a timeline.",
     "Step 1 cleans each clip. Step 2 turns a clip into 137 acoustic features. Step 3 keeps only the features that help (RFECV).",
     "Step 4 trains an SVM and a Random Forest. Step 5 is a sanity check: are the models hearing the speaker or just the room?",
     "Everything runs twice, once per microphone: Track A head mic, Track B array mic."],
    "137 features · 2 models · 2 tracks", [
        ("Deep learning?", "We chose classical ML with interpretable features; all modelling is scikit-learn on CPU. A CNN on spectrograms is a natural next step.")],
    "\"Let's start with step one: cleaning the audio.\"", "~1 min"))
header(s, "THE PIPELINE", "Waveform to verdict in five steps")
xs = [1.55, 4.3, 7.05, 9.8, 12.0]
xs = [1.85 + i * ((11.48 - 1.85) / 4) for i in range(5)]
lay = []
for i in range(N):
    x = xs[0] + i * (xs[-1] - xs[0]) / (N - 1)
    lay.append((x - 0.05, 3.25, 0.1, 0.1, TEAL if i % 2 else MUTED, 90))
place_bars(s, lay)
steps = [("Clean", "trim silence, normalise, denoise per mic"),
         ("Describe", "137 acoustic features per clip"),
         ("Select", "RFECV keeps the useful ones"),
         ("Train", "SVM and Random Forest"),
         ("Verify", "silence test: speaker or room?")]
for i, (t, d) in enumerate(steps):
    cx = xs[i]
    A(s, oval(s, cx - 0.45, 2.85, 0.9, 0.9, SURF2, 100, line=TEAL))
    A(s, icon(s, ["audiowaveform", "binary", "filter", "braincircuit", "shieldcheck"][i], "teal", cx - 0.25, 3.05, 0.5))
    A(s, oval(s, cx + 0.27, 2.71, 0.34, 0.34, TEAL, 100))
    A(s, text(s, cx + 0.23, 2.72, 0.42, 0.32, R(f"{i+1}", 12, BG, MONO, bold=True), align="c", anchor="m"))
    A(s, text(s, cx - 1.15, 4.0, 2.3, 1.4, [R(t, 22, TEXT, DISPLAY), R(d, 16, MUTED)], align="c", after=4, spacing=1.05))
A(s, rect(s, 0.7, 5.85, 11.93, 0.75, SURF, 92, radius=0.5))
A(s, text(s, 0.95, 5.85, 11.4, 0.75, [[R("RUN TWICE   ", 14, AMBER, MONO, bold=True), R("Track A: head-mounted mic      ·      Track B: array mic", 18, TEXT)]], anchor="m", align="c"))
footer(s, 4)

# =====================================================================
# 5  PREPROCESSING
s = new_slide((10.0, 4.6, 7.0, SLATE, 18), notes(
    "Each clip is trimmed, normalised and denoised, with settings tuned per microphone.",
    ["Load at 16 kHz. Trim leading and trailing silence: threshold 35 dB for the head mic, 25 dB for the array mic.",
     "Peak-normalise so loudness differences between recordings shrink.",
     "Denoise in two passes: noisereduce (non-stationary mode) and then a Wiener filter. The array mic gets stronger reduction (0.8 vs 0.75) because it is noisier. The idea of mic-specific processing comes from Schu et al. 2022.",
     "The right panel: grey is a raw clip with long silent tails; the coloured bars are the same clip after cleaning — tighter and louder.",
     "Honest note for Q&A: the noise sample used by the denoiser is the first 0.5 s AFTER trimming, which is mostly speech. That's on our fix list."],
    "top_db 35 / 25 · prop_decrease 0.75 / 0.8 · Wiener window 29 / 15", [
        ("Did denoising help?", "Visually yes, especially on dysarthric clips where a diffuse noise floor is mostly removed (Figure 4 in the notebook). We did not run an ablation without it."),
        ("Any files lost?", "62 of 17,633 failed feature extraction, mostly clips too short after trimming; 17,571 remain.")],
    "\"Once a clip is clean, we describe it with numbers the model can use.\"", "~1 min 15 s"))
header(s, "PREPROCESSING", "Cleaning every clip, per microphone")
pre = [("Load", "16 kHz mono"),
       ("Trim silence", "35 dB head · 25 dB array"),
       ("Normalise", "peak amplitude to 1.0"),
       ("Denoise", "noisereduce + Wiener filter, stronger on array")]
for i, (t, d) in enumerate(pre):
    y = 2.3 + i * 1.07
    for shp in icon_badge(s, ["fileaudio", "scissors", "volume2", "wandsparkles"][i], 0.7, y - 0.02, 0.6):
        A(s, shp)
    A(s, text(s, 1.55, y - 0.04, 4.9, 0.95, [R(t, 22, TEXT, bold=True), R(d, 16, MUTED)], after=2))
A(s, rect(s, 7.0, 2.2, 5.63, 4.5, SURF, 92, radius=0.06))
A(s, text(s, 7.3, 2.38, 3, 0.3, R("RAW", 14, MUTED, MONO, bold=True)))
raw_env = [0.05, 0.07, 0.05, 0.08, 0.06, 0.05, 0.07, 0.06, 0.09, 0.07, 0.2, 0.45, 0.3, 0.55, 0.35, 0.5, 0.25, 0.4,
           0.15, 0.3, 0.42, 0.2, 0.33, 0.12, 0.09, 0.07, 0.06, 0.08, 0.05, 0.07, 0.06, 0.05, 0.08, 0.06, 0.05, 0.07]
pitch = 5.03 / len(raw_env)
for i, e in enumerate(raw_env):
    h = e * 1.5
    A(s, rect(s, 7.3 + i * pitch + pitch * 0.2, 3.45 - h / 2, pitch * 0.55, h, MUTED, 55))
A(s, text(s, 7.3, 4.25, 4, 0.3, R("PREPROCESSED", 14, TEAL, MONO, bold=True)))
place_bars(s, hero(7.3, 12.33, 5.5, 1.55, wr=0.6))
footer(s, 5)

# =====================================================================
# 5b  PREPROCESSING ON A REAL CLIP
s = new_slide(None, notes(
    "On a real clip, preprocessing strips the background noise and leaves the speech standing out.",
    ["These figures come straight from our notebook run, head-mounted mic. Left pair: a control clip, raw then cleaned. Right pair: a dysarthric clip, raw then cleaned.",
     "Top row is the waveform; bottom row is the mel spectrogram, where darker means more energy at that frequency and moment.",
     "Look at the raw dysarthric spectrogram: a diffuse noise floor across all frequencies. After cleaning most of it is gone and the speech burst stands out clearly.",
     "The control clip changes less: it was already fairly clean, with some high-frequency background removed."],
    "16 kHz · 64 mel bands · head-mounted mic", [
        ("Why does the dysarthric clip have more noise?", "Schu et al. (2023) measured it across TORGO: dysarthric recordings average -4.0 dB SNR vs -2.1 dB for controls. That is exactly why we denoise.")],
    "\"With clean audio, we turn every clip into numbers.\"", "~50 s"))
header(s, "PREPROCESSING, ON A REAL CLIP", "Cleaning makes the speech stand out")
A(s, image(s, "preprocess_head.png", 1.2, 2.05, h=4.55))
A(s, text(s, 0.7, 6.65, 11.0, 0.25, R("Figure from our notebook run · head-mounted mic · waveform (top) and mel spectrogram (bottom)", 12, MUTED, MONO)))
place_bars(s, ribbon())
footer(s)

# =====================================================================
# 6  FEATURES
feat = [("MFCC (mean, std)", 26, SLATE), ("Δ MFCC", 26, SLATE), ("ΔΔ MFCC", 26, SLATE),
        ("Chroma", 24, SLATE), ("Spectral contrast", 14, SLATE), ("Jitter & shimmer", 5, TEAL),
        ("Pitch (F0)", 4, TEAL), ("Centroid", 2, SLATE), ("Bandwidth", 2, SLATE), ("Rolloff", 2, SLATE),
        ("Zero-crossing rate", 2, AMBER), ("RMS energy", 2, AMBER), ("Speech rate", 2, AMBER)]
s = new_slide((3.6, 4.5, 8.0, SLATE, 16), notes(
    "Every clip becomes 137 numbers that describe its sound, its voice quality and its timing.",
    ["Mean and standard deviation over time of each measurement, so a clip of any length becomes one fixed-length vector.",
     "Most features describe spectral shape (grey-blue): 13 MFCCs plus their first and second derivatives, chroma, spectral contrast.",
     "Teal features describe voice quality: pitch (F0 via pyin) and jitter/shimmer from Praat — these capture the instability typical of dysarthric voices.",
     "Amber features describe energy and timing: RMS loudness, zero-crossing rate and a simple speech-rate proxy.",
     "That's about 5 times richer than a standard 26-feature MFCC baseline."],
    "137 features in 13 groups · baseline 26", [
        ("What is an MFCC?", "Mel-frequency cepstral coefficients: a compact summary of the spectrum shaped like human hearing. The standard first feature for speech."),
        ("What are jitter and shimmer?", "Cycle-to-cycle variation in pitch (jitter) and loudness (shimmer); higher values mean a less stable voice."),
        ("Any redundant features?", "Yes: the two speech-rate features sum to 1, so one is redundant; feature selection handles that.")],
    "\"Before modelling, which of these actually separate the two groups?\"", "~1 min 15 s"))
header(s, "FEATURES", "137 numbers describe every clip")
used = []
for i, (lab, n, c) in enumerate(feat):
    y = 2.3 + i * 0.345
    used.append((3.35, y + 0.07, n / 26 * 4.4, 0.2, c, 100))
    A(s, text(s, 0.7, y, 2.55, 0.33, R(lab, 15, TEXT), anchor="m"))
    A(s, text(s, 3.35 + n / 26 * 4.4 + 0.12, y, 0.6, 0.33, R(str(n), 15, MUTED, MONO), anchor="m"))
place_bars(s, with_ribbon(used))
A(s, text(s, 9.1, 2.05, 3.5, 1.6, R("137", 96, TEXT, DISPLAY)))
A(s, text(s, 9.1, 3.7, 3.53, 0.8, [R("features per clip", 18, TEXT, bold=True), R("vs 26 in an MFCC-only baseline", 16, MUTED)], after=2))
leg = [(SLATE, "Spectral shape"), (TEAL, "Voice quality"), (AMBER, "Energy & timing")]
for i, (c, l) in enumerate(leg):
    y = 4.75 + i * 0.5
    A(s, oval(s, 9.1, y + 0.08, 0.2, 0.2, c))
    A(s, text(s, 9.45, y, 3.2, 0.36, R(l, 17, TEXT), anchor="m"))
footer(s, 6)

# =====================================================================
# 7  ANOVA
anova = [("RMS energy std", 2603, TEAL), ("Spectral contrast std, band 2", 1670, SLATE), ("RMS energy mean", 1616, TEAL),
         ("MFCC std, coef 10", 1156, SLATE), ("MFCC std, coef 12", 1007, SLATE), ("Chroma std, bin 10", 856, SLATE),
         ("Δ MFCC std, coef 10", 780, SLATE), ("Δ MFCC std, coef 12", 709, SLATE)]
s = new_slide((5.0, 3.0, 7.0, TEAL, 18), notes(
    "Loudness dynamics — how much the energy rises and falls — separate the two groups more than anything else.",
    ["This is an ANOVA F-score per feature: higher means the two classes' averages are further apart relative to their spread.",
     "Number one by a wide margin is the standard deviation of RMS energy (F = 2603), then spectral contrast variation and mean energy.",
     "Notice the pattern: the top features are almost all 'std' features — variability over time, which fits uneven, effortful speech.",
     "Our reading: dysarthric speech is slower and less steady, so its loudness rises and falls differently over time.",
     "(If asked) After peak normalisation, energy shape can also reflect the utterance type or recording setup, so the link to the disorder is our interpretation.",
     "This chart was computed on all the data for display only; the real feature selection used training data only."],
    "RMS std F = 2603 · all top-20 p < 0.001 · median F = 48.2", [
        ("Did you select features with ANOVA?", "No. ANOVA here is only for insight. Selection was done with RFECV on the training split (next slides)."),
        ("Why is variability so strong?", "Dysarthric speech tends to have irregular loudness and articulation over time, which shows up as larger standard deviations.")],
    "\"Next, the most important design decision: how we split the data.\"", "~1 min"))
header(s, "WHAT SEPARATES THEM", "Loudness dynamics lead the ranking")
used = []
for i, (lab, f, c) in enumerate(anova):
    y = 2.3 + i * 0.53
    w = f / 2603 * 3.9
    used.append((4.3, y + 0.1, w, 0.28, c, 100))
    A(s, text(s, 0.7, y, 3.5, 0.48, R(lab, 16, TEXT), anchor="m"))
    A(s, text(s, 4.3 + w + 0.12, y, 0.9, 0.48, R(f"{f:,}", 16, MUTED, MONO), anchor="m"))
place_bars(s, with_ribbon(used))
A(s, text(s, 0.7, 6.55, 8, 0.3, R("ANOVA F-score, top 8 of 137 · all p < 0.001", 14, MUTED, MONO)))
A(s, rect(s, 9.55, 2.3, 3.08, 4.15, SURF, 92, radius=0.08))
A(s, text(s, 9.8, 2.55, 2.6, 3.7, [R("Variability, not level", 22, TEXT, DISPLAY),
                                    R("7 of the top 8 measure how a feature changes over time.", 16, MUTED),
                                    R("What it suggests", 14, TEAL, MONO, bold=True),
                                    R("Dysarthric speech rises and falls less steadily over time.", 16, MUTED)], after=10, spacing=1.05))
footer(s, 7)

# =====================================================================
# 8  SPLIT
splits = [("Head mic · train", "6,811 files · 20 IDs", 64.5, False), ("Head mic · test", "1,373 files · 6 IDs", 60.1, False),
          ("Array mic · train", "6,419 files · 23 IDs", 58.6, False), ("Array mic · test", "2,968 files · 6 IDs", 82.6, True)]
s = new_slide((3.0, 4.0, 7.0, SLATE, 18), notes(
    "We split by speaker so the model is tested on voices it has never heard — otherwise it would just memorise voices.",
    ["If you split recordings randomly, the same person appears in train and test, and the model can score well by recognising the voice instead of the disorder.",
     "So we used GroupShuffleSplit: 80/20, grouped by speaker ID, seed 42, and asserted zero overlap.",
     "The bars show class balance in each split: grey-blue control, teal dysarthric.",
     "(If asked) The array test set is 82.6% control, more skewed than its training set; and the ID includes the session, so grouping by person is on our next-steps list."],
    "Head: train 6,811 / 20 IDs, test 1,373 / 6 · Array: train 6,419 / 23, test 2,968 / 6 · array test 82.6% control", [
        ("Why only one split?", "Time and simplicity. With only 6 test IDs this is high-variance; GroupKFold cross-validation is our first improvement."),
        ("Is there leakage?", "Possibly, at the session level. It is not proven, but grouping by the speaker part of the ID would rule it out, and scores could drop.")],
    "\"With splits fixed, we trimmed the 137 features down to the useful ones.\"", "~1 min 15 s"))
header(s, "FAIR TESTING", "Test on voices it has never heard")
A(s, text(s, 0.7, 2.35, 5.4, 2.0, R("A random split lets the model recognise voices instead of the disorder.", 28, TEXT, DISPLAY), spacing=1.0))
A(s, rect(s, 0.7, 4.45, 5.4, 1.65, SURF, 92, radius=0.1))
A(s, text(s, 0.95, 4.6, 5.0, 1.4, [R("GroupShuffleSplit", 18, TEXT, MONO, bold=True),
                                    R("80 / 20 split · grouped by speaker ID · zero ID overlap", 16, MUTED)], after=6, anchor="m"))
used = []
for i, (lab, sub, ctrl, warn) in enumerate(splits):
    y = 2.35 + i * 1.08
    wc = ctrl / 100 * 5.6
    used.append((7.03, y + 0.42, wc - 0.04, 0.4, SLATE, 100))
    used.append((7.03 + wc + 0.04, y + 0.42, 5.6 - wc - 0.04, 0.4, TEAL, 100))
    A(s, text(s, 7.03, y, 5.6, 0.35, [[R(lab + "   ", 16, TEXT, bold=True), R(sub, 14, MUTED)]], anchor="b"))
    A(s, text(s, 7.2, y + 0.42, 1.3, 0.4, R(f"{ctrl}%", 14, BG, MONO, bold=True), anchor="m"))
A(s, text(s, 7.03, 6.55, 5.6, 0.3, [[R("■ control  ", 14, SLATE, MONO), R("■ dysarthric", 14, TEAL, MONO)]]))
place_bars(s, with_ribbon(used))
footer(s, 8)

# =====================================================================
# 9  RFECV
s = new_slide((4.2, 4.5, 7.5, TEAL, 18), notes(
    "Feature selection kept 77 features for the head mic and only 37 for the array mic.",
    ["RFECV = recursive feature elimination with cross-validation: drop the 10 weakest features, re-score, repeat, keep the best size.",
     "The judge was a 50-tree Random Forest scored by F1 over 3 stratified folds, run separately for each mic, on training data only.",
     "Head mic kept 77 of 137; array mic kept 37.",
     "The cross-validated F1 curves were nearly flat above about 30 features, so many features carry overlapping information (MFCCs are strongly correlated)."],
    "137 → 77 head · 137 → 37 array · step 10 · 3-fold · F1", [
        ("Why RFECV and not a simpler filter?", "RFECV judges features by how much they help an actual model, not one at a time, so it handles correlated features like the MFCCs better.")],
    "\"With the features chosen, we trained two very different classifiers.\"", "~50 s"))
header(s, "FEATURE SELECTION", "Keep only what earns its place")
rows = [("All features", 137, MUTED), ("Head mic keeps", 77, TEAL), ("Array mic keeps", 37, SLATE)]
used = []
for i, (lab, n, c) in enumerate(rows):
    y = 2.45 + i * 1.35
    w = n / 137 * 6.6
    used.append((0.7, y + 0.42, w, 0.5, c, 100))
    A(s, text(s, 0.7, y, 4, 0.36, R(lab, 16, MUTED if i == 0 else TEXT, MONO, bold=i > 0)))
    A(s, text(s, 0.7 + w + 0.2, y + 0.22, 1.6, 0.9, R(str(n), 44, c if i else TEXT, DISPLAY), anchor="m"))
place_bars(s, with_ribbon(used))
A(s, rect(s, 9.35, 2.4, 3.28, 4.0, SURF, 92, radius=0.08))
A(s, text(s, 9.6, 2.65, 2.85, 3.6, [R("RFECV", 22, TEXT, DISPLAY),
                                    R("Drop 10 weakest features, re-score, repeat", 16, MUTED),
                                    R("Judge: Random Forest, 3-fold CV, F1", 16, MUTED),
                                    R("Training data only, per mic", 16, MUTED)], after=12, spacing=1.05))
footer(s, 9)

# =====================================================================
# 10  MODELS
s = new_slide((6.6, 4.3, 9.0, SLATE, 14), notes(
    "We compared an SVM and a Random Forest, each trained separately for each microphone: four models in total.",
    ["SVM: RBF kernel, features standardised inside a pipeline so test data never leaks into the scaler, class_weight balanced for the 65/35 imbalance, default C and gamma.",
     "Random Forest: 500 trees, unlimited depth, also class-balanced. Trees don't need scaling.",
     "Two algorithms times two microphones gives four models.",
     "No hyperparameter search yet — both use defaults. That's a cheap improvement for later."],
    "SVM RBF + StandardScaler · RF 500 trees · both class_weight=balanced", [
        ("Why these two?", "They are strong classical baselines with different biases: a smooth margin-based boundary vs an ensemble of decision trees."),
        ("Why balanced class weights?", "Controls outnumber dysarthric clips; without weighting, a model can look good by mostly predicting control.")],
    "\"So, how did they do?\"", "~50 s"))
header(s, "MODELS", "Two classifiers per microphone")
cards = [("Support Vector Machine", "SVM · RBF KERNEL", TEAL,
          ["Features standardised inside the pipeline", "Class-balanced weights", "Default C and gamma"]),
         ("Random Forest", "RF · 500 TREES", SLATE,
          ["Unlimited depth, no scaling needed", "Class-balanced weights", "Default settings otherwise"])]
for i, (t, tag, c, pts) in enumerate(cards):
    x = 0.7 + i * 6.13
    A(s, rect(s, x, 2.3, 5.8, 3.4, SURF, 92, radius=0.06))
    A(s, text(s, x + 0.35, 2.55, 5.1, 0.3, R(tag, 14, c, MONO, bold=True)))
    A(s, text(s, x + 0.35, 2.9, 5.1, 0.8, R(t, 28, TEXT, DISPLAY)))
    for shp in icon_badge(s, ["spline", "trees"][i], x + 4.75, 2.45, 0.75, "teal" if i == 0 else "slate", TEAL if i == 0 else SLATE):
        A(s, shp)
    A(s, text(s, x + 0.35, 3.85, 5.1, 1.7, [R("—  " + p, 18, MUTED) for p in pts], after=8))
A(s, text(s, 0.7, 6.0, 11.93, 0.5, [[R("2 algorithms × 2 microphones = ", 20, TEXT), R("4 models", 20, TEAL, bold=True),
                                    R("   ·   no hyperparameter search yet", 18, MUTED)]], align="c", anchor="m"))
place_bars(s, ribbon())
footer(s, 10)

# =====================================================================
# 11  RESULTS
res = [("Head mic", "SVM", 0.9088, 0.8493), ("Head mic", "Random Forest", 0.7865, 0.7026),
       ("Array mic", "SVM", 0.3689, 0.5989), ("Array mic", "Random Forest", 0.3903, 0.6213)]
s = new_slide((2.6, 3.8, 7.0, TEAL, 24), notes(
    "The head-mic SVM is the clear winner: it catches 91% of dysarthric clips with an AUC of 0.85.",
    ["Teal bars are dysarthric recall: of all dysarthric clips, how many did we catch. Grey-blue bars are ROC-AUC: how well the model ranks dysarthric above control overall (0.5 = coin flip, 1.0 = perfect).",
     "The dashed line is the 0.85 recall target we set as a clinical-style goal. Only the head-mic SVM clears it.",
     "The Random Forest on the head mic is decent but weaker (recall 0.79, AUC 0.70).",
     "The array mic is a different story — both models are close to chance. Next slides unpack both."],
    "Head SVM: recall 0.909, AUC 0.849, accuracy 0.711 · Head RF: 0.787 / 0.703 / 0.650 · Array SVM: 0.369 / 0.599 / 0.724 · Array RF: 0.390 / 0.621 / 0.725", [
        ("Why not show accuracy?", "Because classes are imbalanced, accuracy is misleading — the array track has 0.72 accuracy but is near chance. Recall and AUC tell the real story."),
        ("F1 scores?", "Dysarthric F1: head SVM 0.715, head RF 0.642, array SVM 0.317, array RF 0.330."),
        ("Is 0.85 an official threshold?", "No, it is our own target, drawn in the notebook's figures.")],
    "\"Here are the full curves from our notebook.\"", "~1 min 15 s"))
header(s, "RESULTS", "The head-mic SVM wins clearly")
base, top = 6.05, 2.65
H = base - top
for ln in gridlines(s, 0.75, 8.45, base, H):
    A(s, ln)
used = []
for gi, (trk, mdl, rec, auc) in enumerate(res):
    gx = 0.95 + gi * 1.95
    for bi, (v, c) in enumerate(((rec, TEAL), (auc, SLATE))):
        x = gx + bi * 0.68
        h = v * H
        used.append((x, base - h, 0.56, h, c, 100 if gi == 0 else 70))
        A(s, text(s, x - 0.2, base - h - 0.38, 0.96, 0.32, R(f"{v:.2f}", 16, TEXT if gi == 0 else MUTED, MONO, bold=gi == 0), align="c", anchor="b"))
    A(s, text(s, gx - 0.25, base + 0.12, 1.75, 0.62, [R(trk, 15, TEXT if gi == 0 else MUTED, bold=True), R(mdl, 14, MUTED)], align="c"))
place_bars(s, with_ribbon(used))
ty = base - 0.85 * H
A(s, dashed(s, 0.75, ty, 8.45, ty, AMBER, 1.5))
A(s, text(s, 5.2, ty - 0.36, 3.25, 0.3, R("recall target 0.85", 14, AMBER, MONO), align="r"))
A(s, text(s, 0.95, 2.05, 7, 0.3, [[R("■ dysarthric recall   ", 14, TEAL, MONO), R("■ ROC-AUC", 14, SLATE, MONO)]]))
A(s, rect(s, 9.15, 2.3, 3.48, 4.25, SURF, 92, radius=0.08))
A(s, text(s, 9.45, 2.5, 3.0, 4.0, [R("0.909", 54, TEAL, DISPLAY), R("recall on head mic", 16, MUTED),
                                   R("0.849", 54, SLATE, DISPLAY), R("ROC-AUC on head mic", 16, MUTED)], spacing=1.0, after=2))
footer(s, 11)

# =====================================================================
# 11b  ROC + PR FROM THE NOTEBOOK
s = new_slide(None, notes(
    "At every threshold the SVM stays well above chance and well ahead of the Random Forest.",
    ["Two figures from our notebook, head-mounted mic.",
     "Left, ROC curve: higher and further left is better. The SVM (blue) climbs steeply: AUC 0.849, against 0.703 for the Random Forest and 0.5 for chance (dashed diagonal).",
     "Right, precision-recall: the SVM keeps precision around 0.6 or better until recall is roughly 0.9. Average precision 0.782 vs 0.520.",
     "In plain words: the SVM's confidence scores are genuinely informative, so the threshold can be tuned to the use case."],
    "ROC-AUC 0.849 vs 0.703 · average precision 0.782 vs 0.520", [
        ("What does AUC 0.849 mean in plain words?", "Pick a random dysarthric clip and a random control clip: about 85% of the time the model scores the dysarthric one higher."),
        ("And the array mic?", "Its curves sit much closer to the diagonal (AUC about 0.60 to 0.62); see the microphone slide.")],
    "\"Now, what does that mean clip by clip?\"", "~1 min"))
header(s, "RESULTS, IN CURVES", "Far above chance at every threshold")
A(s, image(s, "roc_head.png", 0.9, 2.05, h=4.3))
A(s, image(s, "pr_head.png", 0.9 + 4.3 * 840 / 656 + 0.35, 2.05 + (4.3 - 4.3 * 635 / 656), h=4.3 * 635 / 656))
A(s, text(s, 0.9, 6.45, 5.5, 0.3, [[R("ROC · ", 14, MUTED, MONO), R("SVM AUC 0.849", 14, TEAL, MONO, bold=True), R("  vs RF 0.703", 14, MUTED, MONO)]]))
A(s, text(s, 0.9 + 4.3 * 840 / 656 + 0.35, 6.45, 5.7, 0.3, [[R("Precision-recall · ", 14, MUTED, MONO), R("SVM AP 0.782", 14, TEAL, MONO, bold=True), R("  vs RF 0.520", 14, MUTED, MONO)]]))
place_bars(s, ribbon())
footer(s)

# =====================================================================
# 12  CONFUSION
s = new_slide((4.3, 4.3, 6.5, TEAL, 22), notes(
    "It catches almost every dysarthric clip, but at the cost of many false alarms.",
    ["Read the grid: rows are the truth, columns are the prediction.",
     "Bottom-right: 498 of 548 dysarthric clips were caught — that's the 0.909 recall. Only 50 were missed.",
     "Top-right is the price: 347 of 825 control clips were wrongly flagged, so specificity is only 0.579 and precision 0.589.",
     "For a screening tool that trade-off is defensible — missing a case is worse than a second opinion — but it is not a diagnosis."],
    "TN 478 · FP 347 · FN 50 · TP 498 · sensitivity 0.909 · specificity 0.579 · precision 0.589", [
        ("Can you reduce false alarms?", "Yes, by moving the decision threshold up (we have probabilities) at the cost of some recall; tuning C and gamma may also help."),
        ("Head-mic Random Forest?", "TN 461, FP 364, FN 117, TP 431: more misses and slightly more false alarms than the SVM.")],
    "\"That's the head mic. Does the microphone matter?\"", "~1 min"))
header(s, "THE WINNER, UP CLOSE", "It catches 9 in 10 dysarthric clips")
gx, gy, t, g = 3.05, 2.7, 1.75, 0.14
cells = [(0, 0, 478, "true negatives", SLATE, 100), (0, 1, 347, "false alarms", AMBER, 35),
         (1, 0, 50, "missed", AMBER, 35), (1, 1, 498, "caught", TEAL, 100)]
used = [(gx + c_ * (t + g), gy + r_ * (t + g), t, t, col, al, 0.12) for r_, c_, v, lab, col, al in cells]
place_bars(s, used + ribbon(N - 4, 4))
for r_, c_, v, lab, col, al in cells:
    x, y = gx + c_ * (t + g), gy + r_ * (t + g)
    A(s, text(s, x, y + 0.35, t, 0.75, R(f"{v}", 40, BG if al > 50 else TEXT, DISPLAY), align="c", anchor="m"))
    A(s, text(s, x, y + 1.08, t, 0.35, R(lab, 14, BG if al > 50 else TEXT, MONO, bold=True), align="c"))
A(s, text(s, gx - 0.15, gy - 0.42, t + 0.3, 0.3, R("pred. control", 14, MUTED, MONO), align="c"))
A(s, text(s, gx + t + g - 0.15, gy - 0.42, t + 0.3, 0.3, R("pred. dysarthric", 14, MUTED, MONO), align="c"))
A(s, text(s, 0.7, gy, 2.2, t, R("actual control", 15, MUTED, MONO), align="r", anchor="m"))
A(s, text(s, 0.7, gy + t + g, 2.2, t, R("actual dysarthric", 15, MUTED, MONO), align="r", anchor="m"))
facts = [("498 / 548", "dysarthric clips caught", TEAL), ("Only 50", "dysarthric clips missed", TEXT),
         ("Built for screening", "recall first: flag for an expert's second look", TEXT)]
for i, (b, l, c) in enumerate(facts):
    y = 2.5 + i * 1.35
    A(s, text(s, 7.6, y, 5.0, 1.2, [R(b, 34 if i < 2 else 26, c, DISPLAY), R(l, 16, MUTED)], after=0, spacing=1.0))
footer(s, 12)

# =====================================================================
# 13  MICROPHONE PLACEMENT
s = new_slide(None, notes(
    "Microphone placement matters: the close, head-mounted mic carries far more usable signal than the distant array mic.",
    ["Same pipeline, same features, two microphones. ROC-AUC tells the story: 0.849 on the head mic against about 0.60 on the array mic.",
     "The TORGO database paper (Rudzicz et al., 2012) describes the array mic: it sits 61 cm in front of the speaker, so it records more room and less fine detail of the voice.",
     "Practical takeaway: a screening app should use a close or headset microphone.",
     "(Only if pushed) On the array track, accuracy of 0.72 is below the 0.83 you'd get by always predicting control, because its test set is 82.6% control. That is why we judge it by AUC and recall, not accuracy."],
    "AUC: head SVM 0.849 · head RF 0.703 · array RF 0.621 · array SVM 0.599 · array mic 61 cm away (TORGO database paper)", [
        ("Is the array model useful?", "Not yet: it ranks only slightly better than chance. Denoising tuned for distant audio, or features robust to room acoustics, are the next things to try."),
        ("Why not report accuracy?", "The classes are imbalanced, so accuracy can look fine while the model learns little. AUC and recall are the fair measures here.")],
    "\"A natural worry: is the head-mic model hearing the speaker, or just the room? We tested that.\"", "~1 min"))
header(s, "THE MICROPHONE MATTERS", "Close mic: strong signal. Far mic: weak")
mics = [("Head mic · SVM", 0.8493, TEAL, 100), ("Head mic · Random Forest", 0.7026, TEAL, 55),
        ("Array mic · Random Forest", 0.6213, SLATE, 55), ("Array mic · SVM", 0.5989, SLATE, 55)]
used = []
for i, (lab, v, c, al) in enumerate(mics):
    y = 2.2 + i * 1.02
    w = v * 7.0
    used.append((0.7, y + 0.4, w, 0.42, c, al))
    A(s, text(s, 0.7, y, 5, 0.34, R(lab, 16, TEXT, bold=i == 0)))
    A(s, text(s, 0.7 + w + 0.2, y + 0.3, 1.3, 0.62, R(f"{v:.3f}", 22, TEAL if i == 0 else TEXT, DISPLAY), anchor="m"))
place_bars(s, with_ribbon(used))
A(s, dashed(s, 4.2, 2.2, 4.2, 6.35, MUTED, 1.25))
A(s, text(s, 3.2, 6.4, 2.0, 0.3, R("chance = 0.5", 13, MUTED, MONO), align="c"))
A(s, text(s, 6.2, 6.4, 3.0, 0.3, R("ROC-AUC", 13, MUTED, MONO), align="r"))
A(s, rect(s, 9.55, 2.2, 3.08, 4.4, SURF, 100, radius=0.04))
A(s, text(s, 9.8, 2.4, 2.65, 4.1, [R("HEADSET MIC", 13, TEAL, MONO, bold=True), R("0.849", 40, TEAL, DISPLAY),
                                   R("ARRAY MIC, 61 CM AWAY", 13, SLATE, MONO, bold=True), R("≈ 0.60", 40, SLATE, DISPLAY),
                                   R("Use a close mic for screening.", 17, TEXT, bold=True)], after=6, spacing=1.0))
footer(s)

# =====================================================================
# 14  SILENCE TEST
s = new_slide((9.5, 4.4, 7.0, SLATE, 18), notes(
    "We fed the models pure silence; they scored near 50%, so they are not simply keying on background noise.",
    ["Idea: take only the silent bits that trimming removed — at least 250 ms of leading or trailing noise — and give them to the trained head-mic models.",
     "If a model had learned the room or the mic instead of the voice, it would still 'recognise' dysarthric recordings from silence alone and score high.",
     "Result on 232 silence segments: SVM 0.569, Random Forest 0.491 — close to the 0.5 coin flip. The notebook rates both a strong pass (rule: below 0.58).",
     "This is the paper's test, applied to our own models. Remember: their published models scored as well or better on non-speech as on speech.",
     "(If asked) With 232 samples the standard error is about 0.033, so the SVM's 0.569 is about two standard errors above chance: a good sign rather than proof."],
    "232 segments from 300 test files · SVM 0.569 · RF 0.491 · chance 0.500 · SE ≈ 0.033", [
        ("Why is 50% the target?", "Silence carries no speech, so an honest model should not be able to tell the classes apart from it."),
        ("Any weaknesses in the test?", "The silence skipped denoising, head-mic models were also applied to array silence, and the pass thresholds are our own.")],
    "\"Now let's put our numbers next to the paper's.\"", "~1 min"))
header(s, "INTEGRITY CHECK", "Speaker or room? Feed it silence")
how = [("1", "Keep only the silence that trimming cut away (≥ 250 ms)"),
       ("2", "Extract the same 137 features"),
       ("3", "Ask the head-mic models: dysarthric or control?")]
for i, (n_, d) in enumerate(how):
    y = 2.35 + i * 0.95
    A(s, oval(s, 0.7, y, 0.55, 0.55, SURF2, 100, line=SLATE))
    A(s, text(s, 0.7, y, 0.55, 0.55, R(n_, 16, SLATE, MONO, bold=True), align="c", anchor="m"))
    A(s, text(s, 1.5, y - 0.05, 5.0, 0.7, R(d, 18, TEXT), anchor="m"))
A(s, rect(s, 0.7, 5.25, 5.8, 1.3, SURF, 92, radius=0.12))
A(s, text(s, 0.95, 5.35, 5.4, 1.1, [R("Both models land near 50%. ", 20, TEXT, bold=True),
                                     R("They are listening to the speaker, not the room.", 16, MUTED)], anchor="m", spacing=1.05))
base, top = 6.1, 2.6
H = base - top
sil = [("SVM", 0.569, TEAL), ("Random Forest", 0.491, SLATE), ("Chance", 0.500, MUTED)]
for ln in gridlines(s, 7.4, 12.63, base, H):
    A(s, ln)
used = []
for i, (lab, v, c) in enumerate(sil):
    x = 7.7 + i * 1.6
    h = v * H
    used.append((x, base - h, 1.0, h, c, 100 if i < 2 else 45))
    A(s, text(s, x - 0.3, base - h - 0.62, 1.6, 0.55, R(f"{v:.3f}", 26, TEXT if i < 2 else MUTED, DISPLAY), align="c", anchor="b"))
    A(s, text(s, x - 0.45, base + 0.1, 1.9, 0.35, R(lab, 15, TEXT if i < 2 else MUTED, MONO), align="c"))
place_bars(s, with_ribbon(used))
A(s, dashed(s, 7.4, base - 0.5 * H, 12.63, base - 0.5 * H, MUTED, 1.25))
A(s, text(s, 7.4, 2.15, 5.23, 0.3, R("accuracy on silence only", 14, MUTED, MONO), align="c"))
footer(s, 14)

# =====================================================================
# 15a  SCHU ET AL.: THE NOISE, THEIR FIGURE VS OURS
s = new_slide(None, notes(
    "Schu et al. showed TORGO's dysarthric recordings are noisier than the controls'; our preprocessing removes exactly that noise.",
    ["Back to the paper from the start of the talk (Schu, Janbakhshi & Kodrasi, ICASSP 2023). Our notebook credits this group for the mic-specific denoising idea.",
     "Left is their Figure 1(b): raw TORGO spectrograms of a control and a dysarthric speaker. The dysarthric one is visibly noisier, especially at high frequencies.",
     "They measured it across the database (their Table 2): average SNR is -2.1 dB for control recordings and -4.0 dB for dysarthric ones.",
     "Why it matters: if one group is consistently noisier, a model can tell the groups apart from the noise alone, without listening to the speech.",
     "Right is our notebook run on a dysarthric clip, before and after our preprocessing: the diffuse noise floor is stripped away and only the speech remains."],
    "SNR control -2.1 dB vs dysarthric -4.0 dB (Schu et al., Table 2)", [
        ("Is this the same TORGO data?", "Yes, both use TORGO recordings. They use 62 phonetically matched utterances per speaker; we use all 17,571 clips that survived feature extraction, from both mics."),
        ("Does denoising fully remove the bias?", "It reduces it; our silence test is the evidence that the remaining models are not relying on noise.")],
    "\"Here's how our study lines up against theirs.\"", "~1 min"))
header(s, "VS. SCHU ET AL., ICASSP 2023", "They showed the noise. We remove it")
fw = 5.75
A(s, text(s, 0.7, 2.0, fw, 0.3, R("THE PAPER · FIG. 1(b), RAW TORGO", 13, MUTED, MONO, bold=True)))
A(s, text(s, 0.7 + fw * 0.06, 2.35, fw * 0.4, 0.3, R("Control", 15, SLATE, bold=True), align="c"))
A(s, text(s, 0.7 + fw * 0.55, 2.35, fw * 0.4, 0.3, R("Dysarthric", 15, TEAL, bold=True), align="c"))
A(s, image(s, "paper_fig1b_torgo.png", 0.7, 2.72, w=fw))
x2 = 12.63 - fw
A(s, text(s, x2, 2.0, fw, 0.3, R("OUR NOTEBOOK · DYSARTHRIC CLIP, HEAD MIC", 13, TEAL, MONO, bold=True)))
A(s, text(s, x2 + fw * 0.03, 2.35, fw * 0.42, 0.3, R("Raw", 15, TEXT, bold=True), align="c"))
A(s, text(s, x2 + fw * 0.53, 2.35, fw * 0.42, 0.3, R("After our preprocessing", 15, TEAL, bold=True), align="c"))
A(s, image(s, "ours_dys_spec.png", x2, 2.72, w=fw))
A(s, rect(s, 0.7, 5.3, 11.93, 1.3, SURF, 100, radius=0.04))
A(s, text(s, 1.0, 5.3, 4.0, 1.3, [R("−2.1 dB vs −4.0 dB", 26, TEXT, DISPLAY), R("average SNR, control vs dysarthric (paper)", 14, MUTED)], anchor="m"))
A(s, text(s, 5.3, 5.3, 7.1, 1.3, R("A noisier group lets a model 'detect' dysarthria from noise alone. Our pipeline strips that noise floor before any feature is computed.", 17, TEXT), anchor="m", spacing=1.05))
place_bars(s, ribbon())
footer(s)

# =====================================================================
# 15b  SCHU ET AL.: SIDE-BY-SIDE SETUP
s = new_slide(None, notes(
    "Same database, two studies: they exposed a weakness in TORGO studies; we built a detector designed to avoid it.",
    ["Question: they asked whether TORGO classifiers learn the recording environment instead of dysarthria. We asked whether we can detect dysarthria while avoiding that trap.",
     "Data: they used 7 dysarthric and 7 control speakers, 62 phonetically matched utterances each, about 870 utterances. We used 17,571 clips from both the head and array microphones, about 20 times more.",
     "Cleaning: they deliberately used raw recordings to expose the bias. We trim silence and denoise per microphone.",
     "Models: they re-implemented 7 published approaches (SVMs on openSMILE, MFCC and sparsity features, a CNN, speech representation learning, and wav2vec2). We use 137 hand-crafted features with RFECV, an SVM and a Random Forest.",
     "Testing: they use leave-one-speaker-out with speaker-level majority voting. We use a speaker-grouped split and report clip-level recall and AUC. Different protocols, so we compare patterns, not decimals."],
    "paper: 7 + 7 speakers, 62 utterances each (~870) · ours: 17,571 clips, 2 mics", [
        ("Why not use their exact protocol?", "Our project was built before the comparison; leave-one-speaker-out with speaker-level voting is a planned next step and would make the numbers directly comparable.")],
    "\"Now the head-to-head: their silence test, their models versus ours.\"", "~1 min"))
header(s, "VS. SCHU ET AL., ICASSP 2023", "Same database, two different studies")
A(s, rect(s, 7.4, 2.0, 5.23, 4.8, TEAL, 8, radius=0.03))
A(s, text(s, 2.35, 2.12, 4.8, 0.5, [R("SCHU ET AL.", 14, MUTED, MONO, bold=True), R("ICASSP 2023", 13, MUTED)]))
A(s, text(s, 7.65, 2.12, 4.8, 0.5, [R("OUR PROJECT", 14, TEAL, MONO, bold=True), R("this work", 13, TEAL)]))
rows = [("Question", "Do TORGO models learn the room, not the voice?", "Can we detect dysarthria and avoid that trap?"),
        ("Data", "7 + 7 speakers, 62 matched utterances each", "17,571 clips, head and array mics"),
        ("Cleaning", "Raw recordings, to expose the bias", "Silence trimming + mic-specific denoising"),
        ("Models", "7 published approaches: SVMs, CNN, SRL, wav2vec2", "137 features, RFECV, SVM and Random Forest"),
        ("Testing", "Leave-one-speaker-out, speaker-level accuracy", "Speaker-grouped split, clip-level recall and AUC")]
for i, (lab, pa, us) in enumerate(rows):
    y = 2.95 + i * 0.76
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.7), Inches(y - 0.06), Inches(12.63), Inches(y - 0.06))
    ln.line.color.rgb = rgb(LINE); ln.line.width = Pt(0.75)
    A(s, text(s, 0.7, y, 1.5, 0.65, R(lab, 16, TEXT, bold=True), anchor="m"))
    A(s, text(s, 2.35, y, 4.8, 0.65, R(pa, 15, MUTED), anchor="m"))
    A(s, text(s, 7.65, y, 4.8, 0.65, R(us, 15, TEXT, bold=i == 2), anchor="m"))
place_bars(s, ribbon())
footer(s)

# =====================================================================
# 15c  SCHU ET AL.: THE SILENCE TEST, HEAD TO HEAD
SIL = [("SVM +\nopenSMILE", 60.0, 82.2), ("SVM +\nMFCCs", 60.0, 88.9), ("SVM +\nsparsity", 73.3, 93.3),
       ("CNN +\nMel spec.", 53.3, 77.8), ("SRL +\nMel spec.", 71.1, 100.0), ("MLP + ft-\nwav2vec2", 60.0, 57.8),
       ("MLP +\nwav2vec2", 55.6, 57.8), ("Ours\nSVM", 71.1, 56.9), ("Ours\nRandom Forest", 65.0, 49.1)]
s = new_slide(None, notes(
    "On silence alone, the published models still 'detect' dysarthria, up to 100%; ours drop to chance, so ours are listening to speech.",
    ["This is the paper's key experiment, their Table 4 for TORGO: each approach is trained and tested on speech only (grey) and on non-speech only (amber).",
     "Read the amber bars on the left: on silence, the published SVMs reach 82 to 93% and the SRL model 100%. They are recognising the recording conditions, not the voice. 6 of the 7 score higher on silence than on speech.",
     "Now our two models on the right, from our own silence test: 56.9% and 49.1% on silence, right at the 50% chance line, and clearly lower than on speech (71.1% and 65.0%).",
     "So where published approaches fail the paper's test, our pipeline passes it. That's the strongest point of the project.",
     "Fair framing if asked: protocols differ. Their numbers are speaker-level accuracy with leave-one-speaker-out; ours are clip-level accuracy on held-out speaker-sessions, head mic, and our silence is the leading and trailing parts trimmed from each clip. Compare the pattern, not the exact decimals."],
    "paper Table 4, silence: SVM+MFCC 88.9% · SVM+sparsity 93.3% · SRL 100% · ours: SVM 56.9%, RF 49.1% (chance 50%)", [
        ("Aren't their speech scores comparable to yours?", "Different metrics: theirs is per speaker after majority voting, ours per clip. The comparison that holds across protocols is the gap between speech and silence, and there we go the right way."),
        ("Why does high accuracy on silence mean failure?", "Silence carries no speech. An honest dysarthria detector should be at chance on it; scoring high means it learned the microphone or the room.")],
    "\"So, where do we go beyond the paper?\"", "~1 min 30 s"))
header(s, "VS. SCHU ET AL., ICASSP 2023", "Silence fools published models. Not ours")
base, top = 5.75, 2.6
H = base - top
x0, pitch, bw = 0.95, 1.3, 0.44
A(s, rect(s, x0 + 7 * pitch - 0.2, 2.15, 2 * pitch + 0.05, 4.55, TEAL, 8, radius=0.03))
for ln in gridlines(s, 0.8, 12.55, base, H, levels=(0.25, 0.75, 1.0)):
    A(s, ln)
used = []
for gi, (lab, sp, si) in enumerate(SIL):
    gx = x0 + gi * pitch
    ours = gi >= 7
    for bi, (v, c) in enumerate(((sp, SLATE), (si, AMBER))):
        x = gx + bi * (bw + 0.06)
        h = v / 100 * H
        used.append((x, base - h, bw, h, c, 100))
        A(s, text(s, x - 0.12, base - h - 0.3, bw + 0.24, 0.26, R(f"{v:.0f}", 12, TEXT if (ours or bi) else MUTED, MONO, bold=ours and bi == 1), align="c", anchor="b"))
    A(s, text(s, gx - 0.15, base + 0.08, 2 * bw + 0.36, 0.5, [R(l_, 12, TEAL if ours else MUTED, bold=ours) for l_ in lab.split("\n")], align="c"))
place_bars(s, with_ribbon(used))
cy = base - 0.5 * H
A(s, dashed(s, 0.8, cy, 12.55, cy, MUTED, 1.0))
A(s, text(s, 0.8, 2.12, 6, 0.3, [[R("■ speech only   ", 13, SLATE, MONO, bold=True), R("■ silence only", 13, AMBER, MONO, bold=True), R("    - - chance 50%", 13, MUTED, MONO)]]))
A(s, text(s, x0 + 7 * pitch - 0.15, 2.22, 2 * pitch, 0.3, R("OUR MODELS", 13, TEAL, MONO, bold=True), align="c"))
A(s, text(s, 0.7, 6.65, 11.9, 0.25, R("Accuracy %. Paper: Schu et al. 2023, Table 4, speaker-level. Ours: clip-level, head mic, held-out sessions.", 11, MUTED, MONO)))
footer(s)

# =====================================================================
# 15d  SCHU ET AL.: WHERE WE GO FURTHER
s = new_slide(None, notes(
    "We go beyond the paper in four ways: we act on its warning, pass its silence test, keep speech ahead of silence, and use far more data.",
    ["1. The paper diagnoses the problem and asks the community to use TORGO 'with care'. We built the care into the pipeline: silence trimming and mic-specific denoising before features are computed.",
     "2. On silence, their SVMs score 82 to 93% (Table 4). Ours score 49 to 57%, essentially chance.",
     "3. For 6 of their 7 approaches, silence scores higher than speech. For both of ours, speech is clearly higher (71% vs 57% for the SVM).",
     "4. They used 62 matched utterances per speaker from 14 speakers, about 870 recordings. We used 17,571 clips from two microphones and modelled each microphone separately, which also showed that the close mic carries the useful signal.",
     "Keep the claim precise: we are not saying our accuracy beats theirs number for number (different protocols); we are saying our pipeline passes the test that the published approaches fail."],
    "silence: theirs 82-93% (SVMs) vs ours 49-57% · 6 of 7 theirs: silence > speech · ~870 vs 17,571 clips", [
        ("So is your model better than wav2vec2?", "On this particular test, wav2vec2 also stays near chance on silence, but its speech accuracy is only 56 to 60%. Ours keeps a clear lead of speech over silence."),
        ("What would make the comparison exact?", "Running their protocol: leave-one-speaker-out with speaker-level voting on the same 62 matched utterances. That is on our next-steps list.")],
    "\"Finally, where we take it next.\"", "~1 min 15 s"))
header(s, "WHERE WE GO FURTHER", "Four ways we go beyond the paper")
beyond = [("We act on their warning", "They diagnosed the noise bias. We built the fix into preprocessing."),
          ("Silence: chance, not 'accuracy'", "Their SVMs score 82–93% on silence. Ours: 49–57%."),
          ("Speech beats silence", "6 of their 7 models do better on silence. Both of ours do better on speech."),
          ("20× more data, both mics", "17,571 clips from two microphones vs about 870 utterances.")]
for i, (t_, f_) in enumerate(beyond):
    x = 0.7 + (i % 2) * 6.13
    y = 2.2 + (i // 2) * 2.3
    A(s, rect(s, x, y, 5.8, 2.05, SURF, 100, radius=0.04))
    for shp in icon_badge(s, ["shieldcheck", "volumex", "scale", "database"][i], x + 0.3, y + 0.28, 0.66, fill=BG, alpha=100):
        A(s, shp)
    A(s, text(s, x + 1.2, y + 0.24, 4.35, 1.7, [R(t_, 21, TEXT, DISPLAY), R(f_, 16, MUTED)], after=6, spacing=1.05))
place_bars(s, ribbon())
footer(s)

# =====================================================================
# 15d  NEXT STEPS
s = new_slide(None, notes(
    "Four clear next steps would make the system stronger and more general.",
    ["1. Group by person across sessions, so every test speaker is completely new. (Today the split is by speaker-session folder.)",
     "2. A smarter noise profile: estimate the noise from the silence that trimming removes, instead of the start of the clip.",
     "3. Run Schu et al.'s exact protocol (leave-one-speaker-out with speaker-level voting on their 62 matched utterances) so our numbers become directly comparable with their Table 4, and average over many speaker splits.",
     "4. Tune the SVM's settings and try a CNN on mel spectrograms to compare against our hand-crafted features."],
    "", [
        ("Which step matters most?", "Grouping by person. It is the strictest test of whether the model generalises to new speakers."),
        ("What went well?", "Selection and fitting on training data only, the scaler inside the pipeline, balanced class weights, separate mic tracks, a speaker-grouped split and the silence test.")],
    "\"Let me wrap up with the one thing to remember.\"", "~50 s"))
header(s, "NEXT STEPS", "Where we take it next")
nexts = [("Group by person", "Make every test speaker completely new"),
         ("Smarter noise profile", "Estimate noise from the trimmed-away silence"),
         ("Their protocol, our pipeline", "Leave-one-speaker-out, as in Schu et al."),
         ("Tuning and deep learning", "Tune the SVM; try a CNN on spectrograms")]
for i, (t_, f_) in enumerate(nexts):
    x = 0.7 + (i % 2) * 6.13
    y = 2.2 + (i // 2) * 2.2
    A(s, rect(s, x, y, 5.8, 1.95, SURF, 100, radius=0.04))
    for shp in icon_badge(s, ["users", "audiolines", "flaskconical", "slidershorizontal"][i], x + 0.3, y + 0.26, 0.66, fill=BG, alpha=100):
        A(s, shp)
    A(s, text(s, x + 1.2, y + 0.22, 4.35, 1.6, [R(t_, 22, TEXT, DISPLAY), R(f_, 17, MUTED)], after=6))
place_bars(s, ribbon())
footer(s)

# =====================================================================
# 16  CLOSING
s = new_slide((6.6, 5.3, 9.0, TEAL, 22), notes(
    "With one close microphone and 137 acoustic features, an SVM flags 9 in 10 dysarthric clips from speaker-sessions it has never heard.",
    ["Summarise: we cleaned audio per mic, described it with 137 features, selected features with RFECV and compared SVM and Random Forest.",
     "Headline: head-mic SVM, recall 0.909 and AUC 0.849 on held-out speaker-sessions, and it passes the silence check.",
     "Compared with Schu et al. (ICASSP 2023): published TORGO models score up to 100% on pure silence; ours stay at chance on silence and score clearly higher on speech.",
     "Thank the audience and invite questions. Use the IF ASKED lines on earlier slides — jump back with the slide number keys."],
    "recall 0.909 · AUC 0.849", [
        ("What would you do with more time?", "Regroup by speaker, cross-validate, tune, then try a CNN on mel spectrograms and compare.")],
    "Open the floor for questions.", "~40 s + Q&A"))
text(s, 0.7, 0.75, 9, 0.3, R("TAKEAWAY", 14, TEAL, MONO, bold=True), name="!!kicker")
text(s, 0.7, 1.2, 11.9, 1.0, R("A microphone can flag dysarthria.", 44, TEXT, DISPLAY), name="!!title")
A(s, text(s, 0.7, 2.15, 11.9, 1.0, R("9 in 10 dysarthric clips caught.", 44, TEAL, DISPLAY)))
A(s, text(s, 0.7, 3.3, 11.9, 0.5, R("Head-mic SVM · recall 0.909 · ROC-AUC 0.849 · at chance on silence, unlike published models", 16, MUTED, MONO)))
place_bars(s, hero(0.7, 12.63, 5.35, 1.9, env=ENV[:14] + ENV[:14][::-1], colors=[SLATE] * 14 + [TEAL] * 14))
A(s, text(s, 0.7, 6.55, 11.93, 0.45, R("Questions?", 26, TEXT, DISPLAY), align="c"))


# =====================================================================
# 17  BACKUP
s = new_slide(None, notes(
    "Backup only: show this if someone asks about limitations, then return to questions.",
    ["You do not need to present this slide. Use it if someone asks 'what are the weaknesses?'",
     "Each row has a short honest answer and what we would do about it."],
    "", [("What went well, then?", "Selection and fitting on training data only, the scaler inside the pipeline, balanced class weights, separate mic tracks, a speaker-grouped split and the silence test.")],
    "Return to the Questions slide (type its number and press Enter).", "as needed"))
header(s, "BACKUP", "Known limitations, if asked")
lims = [("Speaker IDs include the session", "One person may sit in train and test; regrouping by person is next"),
        ("One split, 6 test IDs", "Results vary by split; grouped cross-validation will give a spread"),
        ("Array accuracy 0.724 vs 0.827 always-control", "Why we judge the array mic by AUC and recommend a close mic"),
        ("Silence test: 232 segments, ± 0.033", "SVM 0.569 is a good sign, not proof"),
        ("Noise reference taken after trimming", "Next: estimate noise from the removed silence"),
        ("Protocol differs from Schu et al.", "Clip-level vs speaker-level accuracy: compare the pattern, not decimals")]
for i, (l_, a_) in enumerate(lims):
    y = 2.15 + i * 0.76
    A(s, text(s, 0.7, y, 5.6, 0.7, R(l_, 17, TEXT, bold=True), anchor="m"))
    A(s, text(s, 6.55, y, 6.08, 0.7, R(a_, 16, MUTED), anchor="m"))
    if i:
        ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.7), Inches(y - 0.05), Inches(12.63), Inches(y - 0.05))
        ln.line.color.rgb = rgb(LINE); ln.line.width = Pt(0.75)
place_bars(s, ribbon())
footer(s)

assert len(SLIDES) == TOTAL, len(SLIDES)

# ---------- speaker split: tag notes + handoffs ----------
SPK = {**{i: 1 for i in range(1, 10)}, **{i: 2 for i in range(10, 18)}, **{i: 3 for i in range(18, 26)}}
for i, sl in enumerate(SLIDES, 1):
    tf = sl.notes_slide.notes_text_frame
    t = tf.text
    if i == 1:
        t = t.replace("Welcome. Introduce yourselves and the course.",
                      "Welcome. Introduce the three of you and the split: Speaker 1 covers the problem, the Schu et al. 2023 paper, our data and cleaning; Speaker 2 our features, models and results; Speaker 3 the microphone finding, the silence test, how we compare with the paper, and the wrap-up.")
    if i == 9:
        t = t.replace("BRIDGE TO NEXT SLIDE: \"With clean audio, we turn every clip into numbers.\"",
                      "HANDOFF TO SPEAKER 2: \"With clean audio, [Speaker 2] will show how we turn every clip into numbers.\"")
    if i == 17:
        t = t.replace("BRIDGE TO NEXT SLIDE: \"That's the head mic. Does the microphone matter?\"",
                      "HANDOFF TO SPEAKER 3: \"That's the head mic. [Speaker 3] will show whether the microphone matters, and whether we pass the paper's silence test.\"")
    tag = f"SPEAKER {SPK[i]}" if i in SPK else "BACKUP: whoever is asked answers; Speaker 3 runs the Q&A"
    tf.text = f"{tag}\n\n{t}"

# ---------- transitions + animations (XML) ----------
MORPH = ('<mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
         '<mc:Choice xmlns:p159="http://schemas.microsoft.com/office/powerpoint/2015/09/main" Requires="p159">'
         '<p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
         'xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main" spd="slow" p14:dur="1200">'
         '<p159:morph option="byObject"/></p:transition></mc:Choice>'
         '<mc:Fallback><p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" spd="slow">'
         '<p:fade/></p:transition></mc:Fallback></mc:AlternateContent>')
PNS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def timing_xml(spids, step=70, dur=450, pics=()):
    cid = [4]

    def nid():
        cid[0] += 1
        return cid[0]
    effects = []
    for k, sp in enumerate(spids):
        a, b, c = nid(), nid(), nid()
        node = "afterEffect" if k == 0 else "withEffect"
        effects.append(
            f'<p:par><p:cTn id="{a}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" grpId="0" nodeType="{node}">'
            f'<p:stCondLst><p:cond delay="{k*step}"/></p:stCondLst><p:childTnLst>'
            f'<p:set><p:cBhvr><p:cTn id="{b}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
            f'<p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
            f'<p:to><p:strVal val="visible"/></p:to></p:set>'
            f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{c}" dur="{dur}"/>'
            f'<p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl></p:cBhvr></p:animEffect></p:childTnLst></p:cTn></p:par>')
    blds = "".join(f'<p:bldP spid="{sp}" grpId="0" animBg="1"/>' for sp in spids if sp not in pics)
    return (f'<p:timing xmlns:p="{PNS}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            f'<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
            f'<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
            + "".join(effects) +
            f'</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
            f'</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            f'<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
            f'</p:childTnLst></p:cTn></p:par></p:tnLst><p:bldLst>{blds}</p:bldLst></p:timing>')


for i, s in enumerate(SLIDES):
    root = s._element
    clr = root.find(qn("p:clrMapOvr"))
    anchor = clr
    if i > 0:
        mc = etree.fromstring(MORPH)
        clr.addnext(mc)
        anchor = mc
    if s._anim:
        spids = [shp.shape_id for shp in s._anim]
        pics = {shp.shape_id for shp in s._anim if shp.__class__.__name__ == "Picture"}
        anchor.addnext(etree.fromstring(timing_xml(spids, step=min(70, 1200 // len(spids)), pics=pics)))

for s in SLIDES:
    for shp in s.shapes:
        st = shp._element.find(qn("p:style"))
        if st is not None:
            shp._element.remove(st)

prs.core_properties.title = "Hearing the Difference — Dysarthric Speech Detection with TORGO"
prs.core_properties.subject = "Machine Learning course project"
prs.save(OUT)

# ---------- theme: colours + fonts in the master ----------
import zipfile, shutil, tempfile
tmp = OUT + ".tmp"
with zipfile.ZipFile(OUT) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.startswith("ppt/theme/theme"):
            x = data.decode("utf8")
            scheme = {"dk1": BG, "lt1": TEXT, "dk2": SURF, "lt2": MUTED, "accent1": TEAL, "accent2": SLATE,
                      "accent3": AMBER, "accent4": "41577A", "accent5": SURF2, "accent6": LINE, "hlink": SLATE, "folHlink": MUTED}
            for k, v in scheme.items():
                x = re.sub(rf"<a:{k}>.*?</a:{k}>", f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>', x, flags=re.S)
            x = re.sub(r'(<a:clrScheme name=")[^"]*', r"\1TORGO Studio", x)
            x = re.sub(r'(<a:majorFont><a:latin typeface=")[^"]*', rf"\1{BODY}", x)
            x = re.sub(r'(<a:minorFont><a:latin typeface=")[^"]*', rf"\1{BODY}", x)
            data = x.encode("utf8")
        zout.writestr(item, data)
shutil.move(tmp, OUT)
print("saved", OUT, len(SLIDES), "slides")
