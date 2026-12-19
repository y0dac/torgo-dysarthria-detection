"""Check every text box fits, using the real font files. Run: python3 _source/fitcheck.py"""
import os, sys
from pptx import Presentation
from PIL import ImageFont
F = os.path.expanduser('~/Library/Fonts/')
files = {('IBM Plex Sans', False, False): 'IBMPlexSans-Regular.ttf', ('IBM Plex Sans', True, False): 'IBMPlexSans-Bold.ttf',
         ('IBM Plex Sans', False, True): 'IBMPlexSans-Italic.ttf', ('IBM Plex Mono', False, False): 'IBMPlexMono-Regular.ttf',
         ('IBM Plex Mono', True, False): 'IBMPlexMono-Bold.ttf'}
cache = {}
def font(n, b, i, sz):
    f = files.get((n, bool(b), bool(i))) or files[(n, bool(b), False)]
    if (f, sz) not in cache: cache[(f, sz)] = ImageFont.truetype(F + f, int(sz * 10))
    return cache[(f, sz)]
prs = Presentation(sys.argv[1] if len(sys.argv) > 1 else "Hearing the Difference - TORGO Dysarthric Speech.pptx")
bad = 0
for si, s in enumerate(prs.slides, 1):
    for sh in s.shapes:
        if not sh.has_text_frame or not sh.text_frame.text.strip(): continue
        W = sh.width / 914400 * 720; H = sh.height / 914400 * 72; tot = 0
        for p in sh.text_frame.paragraphs:
            line = 0; lines = 1; mx = 0
            for r in p.runs:
                for w in r.text.split(' '):
                    f = r.font; sz = f.size.pt; mx = max(mx, sz)
                    ww = font(f.name, f.bold, f.italic, sz).getlength(w + ' ')
                    if line + ww > W and line > 0: lines += 1; line = ww
                    else: line += ww
            ls = p.line_spacing if isinstance(p.line_spacing, float) else 1.0
            tot += lines * mx * 1.2 * ls + (p.space_after.pt if p.space_after else 0)
        if tot > H * 1.03 + 2:
            bad += 1; print(f"S{si} OVERFLOW need {tot:.0f}pt have {H:.0f}pt: {sh.text_frame.text[:70]!r}")
print("issues:", bad)
