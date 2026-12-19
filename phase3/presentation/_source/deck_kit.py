"""Design helpers of the Phase 2 deck "Hearing the Difference" (colours, waveform
motif, header, Morph transitions), reused unchanged. New here: code_panel()."""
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

# ---------- design tokens ----------
BG, SURF, SURF2, LINE = "FFFFFF", "F2F4F7", "FFFFFF", "D5DBE3"
TEXT, MUTED = "14213D", "5B6678"
TEAL, SLATE, AMBER = "0F8B8D", "5E7898", "C77700"
DISPLAY, BODY, MONO = "DISPLAY", "IBM Plex Sans", "IBM Plex Mono"
N = 28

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


SECTIONS = ["Phase 2", "Changes", "Results", "Why"]
TOTAL = 14


def section_of(idx):
    return {2: 0, 3: 0, 4: 1, 5: 1, 6: 2, 7: 3, 8: 3, 9: 3}.get(idx)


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
    text(s, 0.7, 6.98, 6, 0.25, R("Voice or room? · Phase 3 · TORGO", 11, MUTED, MONO), name="!!foot")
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


# ---------- code panels, read from the real project files ----------
PROJECT = os.path.dirname(os.path.dirname(HERE))
TOKEN = re.compile(r"""(?P<com>\#.*)|(?P<str>[rf]?"[^"]*")|(?P<kw>\b(?:def|return|if|for|in|else|not|assert|True|False|None|lambda)\b)|(?P<num>\b\d[\d.e-]*\b)""")


def code_runs(line, size):
    runs, pos = [], 0
    for m in TOKEN.finditer(line):
        if m.start() > pos:
            runs.append(R(line[pos:m.start()], size, TEXT, MONO))
        color = {"com": MUTED, "str": AMBER, "kw": TEAL, "num": SLATE}[m.lastgroup]
        runs.append(R(m.group(), size, color, MONO, bold=m.lastgroup == "kw"))
        pos = m.end()
    if pos < len(line) or not runs:
        runs.append(R(line[pos:] or " ", size, TEXT, MONO))
    return runs


def code_panel(s, x, y, w, file, first, last, size=14, mark=(), tag="", color=TEAL):
    """Show the lines from the one containing `first` to the next one containing `last`.
    `mark` = texts whose lines get a highlight. Returns the panel height."""
    lines = open(os.path.join(PROJECT, file), encoding="utf8").read().split("\n")
    a = next(i for i, l in enumerate(lines) if first in l)
    b = next(i for i, l in enumerate(lines) if i >= a and last in l)
    shown = lines[a:b + 1]
    cut = min(len(l) - len(l.lstrip()) for l in shown if l.strip())
    lh = size * 1.42 / 72
    h = 0.52 + lh * len(shown) + 0.14
    A(s, rect(s, x, y, w, h, SURF, 100, radius=0.03))
    A(s, rect(s, x, y + 0.14, 0.06, h - 0.28, color, 100, rounded=False))
    where = f"{file} · lines {a + 1} to {b + 1}" if b > a else f"{file} · line {a + 1}"
    A(s, text(s, x + 0.25, y + 0.13, w - 0.4, 0.26,
              [[R(tag + "   " if tag else "", 12, color, MONO, bold=True), R(where, 12, MUTED, MONO)]]))
    for k, l in enumerate(shown):
        if any(m in l for m in mark):
            A(s, rect(s, x + 0.2, y + 0.5 + k * lh, w - 0.35, lh, color, 16, rounded=False))
    A(s, text(s, x + 0.25, y + 0.5, 0.5, lh * len(shown),
              [R(str(a + 1 + k), size, "A3AEBD", MONO) for k in range(len(shown))], spacing=Pt(size * 1.42)))
    body = text(s, x + 0.78, y + 0.5, w - 0.9, lh * len(shown),
                [code_runs(l[cut:], size) for l in shown], spacing=Pt(size * 1.42))
    body.text_frame.word_wrap = False
    A(s, body)
    return h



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


import shutil, zipfile


def finish(OUT, title):
    """transitions, animations, theme, save"""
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

    prs.core_properties.title = title
    prs.core_properties.subject = "Machine Learning course project"
    prs.save(OUT)

    # ---------- theme: colours + fonts in the master ----------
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
