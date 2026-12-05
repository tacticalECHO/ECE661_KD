"""Build the ECE 661 project poster from the course template.

The template's single slide is kept for its theme, layout and Duke logo group; every other shape
is replaced by the content below. Figures are copied from experiments/exp*/figures.

Usage:
    python poster/build_poster.py --template "<path to ECE661 Poster Template.pptx>"
Output:
    poster/poster.pptx   (export to PDF with PowerPoint)
"""

import argparse
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, unescape

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "poster" / "poster.pptx"
EMU = 914400

# palette: Duke navy for headings, template slate for body, dataviz colors for KD / CE
NAVY = "012169"
BODY = "344854"
INK = "0B0B0B"
MUTED = "6B7780"
KD = "2A78D6"
CE = "EB6834"
TINT = "EEF2F7"
RULE = "C9D1D9"

# font sizes in hundredths of a point (canvas is a 1:3.9 scale of the printed poster)
H1, H2, DESC, P, SMALL, CAP, STAT = 1400, 900, 620, 600, 500, 420, 1300

# columns (inches)
TOP, BOTTOM = 0.98, 5.42
COLW = 2.95
COLX = (0.30, 3.53, 6.76)

FIGS = {
    "temp": "experiments/expA/figures/temperature_sweep.png",
    "bias": "experiments/expA/figures/bias_correction.png",
    "capacity": "experiments/expA/figures/capacity.png",
    "expB": "experiments/expB/figures/test_comparison.png",
    "expC": "experiments/expC/figures/test_error_comparison.png",
}


class Slide:
    def __init__(self):
        self.shapes = []
        self.next_id = 200
        self.images = {}  # key -> (rId, media name)

    def _id(self):
        self.next_id += 1
        return self.next_id

    # ---------- text ----------
    @staticmethod
    def run(text, sz=P, color=BODY, b=False, i=False, baseline=0):
        attrs = f'lang="en-US" sz="{sz}" b="{int(b)}" i="{int(i)}" dirty="0"'
        if baseline:
            attrs += f' baseline="{baseline}"'
        return (f'<a:r><a:rPr {attrs}><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
                f'<a:latin typeface="Arial"/><a:cs typeface="Arial"/></a:rPr>'
                f'<a:t>{escape(text)}</a:t></a:r>')

    @staticmethod
    def para(runs, algn="l", bullet=False, space_after=0, line=110, sz=P, color=BODY):
        if isinstance(runs, str) and not runs.startswith("<a:r>"):
            runs = Slide.run(runs, sz=sz, color=color)
        elif isinstance(runs, list):
            runs = "".join(runs)
        bu = (f'<a:buClr><a:srgbClr val="{color}"/></a:buClr><a:buSzPct val="100000"/>'
              f'<a:buFont typeface="Arial"/><a:buChar char="&#8226;"/>') if bullet else "<a:buNone/>"
        ind = ' marL="80000" indent="-80000"' if bullet else ' marL="0" indent="0"'
        return (f'<a:p><a:pPr algn="{algn}"{ind}><a:lnSpc><a:spcPct val="{line * 1000}"/></a:lnSpc>'
                f'<a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="{space_after}"/>'
                f'</a:spcAft>{bu}</a:pPr>{runs}<a:endParaRPr lang="en-US" sz="{sz}"/></a:p>')

    @staticmethod
    def estimate_height(paras, w):
        """Rough height (inches) of Arial paragraphs in a box of width w (avg glyph = 0.455 em)."""
        total = 0.0
        for p in paras:
            sizes = [int(v) for v in re.findall(r'<a:rPr[^>]* sz="(\d+)"', p)] or [P]
            sz = max(sizes) / 100
            line = int(re.search(r'<a:spcPct val="(\d+)"', p).group(1)) / 100000
            after = int(re.search(r'<a:spcAft><a:spcPts val="(\d+)"', p).group(1)) / 100 / 72
            width = w - (0.0875 if "<a:buChar" in p else 0)
            plain = unescape(re.sub(r"<[^>]+>", "", p))
            chars_per_line = width * 72 / (sz * 0.455)
            lines = max(1, -(-len(plain) // int(chars_per_line)))
            total += lines * sz * 1.2 * line / 72 + after
        return total

    def flow(self, x, y, w, paras, gap=0.06, **kw):
        """Text box sized to its content; returns the y below it plus `gap`."""
        h = self.estimate_height(paras, w)
        self.text(x, y, w, h + 0.02, paras, **kw)
        return y + h + gap

    def text(self, x, y, w, h, paras, anchor="t", name="Text", fill=None, inset=0.0):
        sid = self._id()
        if isinstance(paras, str):
            paras = [self.para(paras)]
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        ins = int(inset * EMU)
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)} {sid}"/>'
            f'<p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{self._xfrm(x, y, w, h)}'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{fill_xml}<a:ln><a:noFill/></a:ln>'
            f'</p:spPr><p:txBody><a:bodyPr wrap="square" lIns="{ins}" tIns="{ins}" rIns="{ins}" '
            f'bIns="{ins}" anchor="{anchor}"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
            f'{"".join(paras)}</p:txBody></p:sp>')

    def header(self, x, y, title, desc=None, w=COLW):
        """Section header (+ optional descriptor). Returns the y below it."""
        self.text(x, y, w, 0.17, [self.para(self.run(title, sz=H2, color=NAVY, b=True))],
                  name="Section header")
        y += 0.19
        if desc:
            self.text(x, y, w, 0.12, [self.para(self.run(desc, sz=DESC, color=INK))],
                      name="Section descriptor")
            y += 0.14
        return y + 0.03

    # ---------- shapes ----------
    @staticmethod
    def _xfrm(x, y, w, h):
        return (f'<a:xfrm><a:off x="{int(x * EMU)}" y="{int(y * EMU)}"/>'
                f'<a:ext cx="{int(w * EMU)}" cy="{int(h * EMU)}"/></a:xfrm>')

    def box(self, x, y, w, h, fill=TINT, line=None, geom="roundRect", paras=None, name="Box",
            anchor="ctr", adj=8000, inset=0.04):
        sid = self._id()
        ln = (f'<a:ln w="6350"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
              if line else "<a:ln><a:noFill/></a:ln>")
        av = f'<a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst>' if geom == "roundRect" else "<a:avLst/>"
        ins = int(inset * EMU)
        body = "".join(paras) if paras else '<a:p><a:endParaRPr lang="en-US" sz="600"/></a:p>'
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{name} {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>{self._xfrm(x, y, w, h)}<a:prstGeom prst="{geom}">{av}</a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>{ln}</p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{ins}" tIns="{ins}" rIns="{ins}" bIns="{ins}" '
            f'anchor="{anchor}"><a:noAutofit/></a:bodyPr><a:lstStyle/>{body}</p:txBody></p:sp>')

    def arrow(self, x1, y1, x2, y2, color=MUTED, name="Arrow"):
        sid = self._id()
        flip = ""
        x, w = min(x1, x2), abs(x2 - x1)
        y, h = min(y1, y2), abs(y2 - y1)
        if x2 < x1:
            flip += ' flipH="1"'
        if y2 < y1:
            flip += ' flipV="1"'
        self.shapes.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{sid}" name="{name} {sid}"/><p:cNvCxnSpPr/><p:nvPr/>'
            f'</p:nvCxnSpPr><p:spPr><a:xfrm{flip}><a:off x="{int(x * EMU)}" y="{int(y * EMU)}"/>'
            f'<a:ext cx="{int(w * EMU)}" cy="{int(h * EMU)}"/></a:xfrm>'
            f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="9525"><a:solidFill>'
            f'<a:srgbClr val="{color}"/></a:solidFill><a:tailEnd type="triangle" w="sm" len="sm"/>'
            f'</a:ln></p:spPr></p:cxnSp>')

    def line(self, x1, y1, x2, y2, color=RULE, width=6350, name="Rule"):
        sid = self._id()
        self.shapes.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{sid}" name="{name} {sid}"/><p:cNvCxnSpPr/><p:nvPr/>'
            f'</p:nvCxnSpPr><p:spPr>{self._xfrm(x1, y1, x2 - x1, y2 - y1)}'
            f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="{width}"><a:solidFill>'
            f'<a:srgbClr val="{color}"/></a:solidFill></a:ln></p:spPr></p:cxnSp>')

    def image(self, key, x, y, w, crop_right=0.0, descr=""):
        """Place figure `key` at width w; height follows the (cropped) aspect ratio."""
        src = ROOT / FIGS[key]
        pw, ph = Image.open(src).size
        h = w * ph / (pw * (1 - crop_right))
        if key not in self.images:
            self.images[key] = (f"rIdFig{len(self.images) + 1}", f"poster_{key}.png")
        rid = self.images[key][0]
        sid = self._id()
        crop = f'<a:srcRect r="{int(crop_right * 100000)}"/>' if crop_right else ""
        self.shapes.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="Figure {key}" descr="{escape(descr)}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/>{crop}<a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr>{self._xfrm(x, y, w, h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')
        return y + h

    def table(self, x, y, col_w, rows, row_h=0.15, header_fill=NAVY, sz=SMALL):
        """Simple table drawn with text boxes and hairlines (renders identically everywhere)."""
        total_w = sum(col_w)
        for r, cells in enumerate(rows):
            yy = y + r * row_h
            if r == 0:
                self.box(x, yy, total_w, row_h, fill=header_fill, geom="rect", name="Table header")
            xx = x
            for c, cell in enumerate(cells):
                color = "FFFFFF" if r == 0 else (INK if c == 0 else BODY)
                self.text(xx + 0.03, yy, col_w[c] - 0.04, row_h,
                          [self.para(self.run(cell, sz=sz, color=color, b=(r == 0 or c == 0)))],
                          anchor="ctr", name="Table cell")
                xx += col_w[c]
            if r > 0:
                self.line(x, yy + row_h, x + total_w, yy + row_h)
        return y + len(rows) * row_h

    def stat(self, x, y, w, number, label, color=NAVY):
        self.box(x, y, w, 0.48, fill=TINT, name="Stat card", anchor="t", inset=0.035,
                 paras=[self.para(self.run(number, sz=STAT, color=color, b=True), algn="ctr"),
                        self.para(self.run(label, sz=CAP + 20, color=BODY), algn="ctr", line=100)])


def build_content(s):
    R = Slide.run
    Pp = Slide.para

    # ---------------- title block ----------------
    s.text(0.30, 0.16, 7.3, 0.50, [Pp(R("When Does the Teacher Help? Temperature, Missing Classes, "
                                        "Reverse and Decoupled Knowledge Distillation",
                                        sz=H1, color=INK, b=True), line=95)],
           anchor="t", name="Poster title")
    s.text(0.30, 0.68, 7.3, 0.14, [Pp([R("Wenhao Wu, Lewei Jiang, Ziheng Pan", sz=DESC, color=INK, b=True),
                                       R("     ECE 661, Fall 2026, Duke University", sz=DESC, color=MUTED)])],
           name="Authors")

    # ---------------- column 1: intro + method + discussion ----------------
    x = COLX[0]
    y = s.header(x, TOP, "Introduction & Motivation")
    y = s.flow(x, y, COLW, [Pp(
        "Knowledge distillation (KD) trains a small student on a teacher's temperature-softened outputs "
        "as well as the true labels [1]. These soft targets carry “dark knowledge”: how the "
        "teacher ranks the wrong classes. We test when this signal helps, where it comes from, and when "
        "it does not.", line=115)], name="Intro")
    y = s.flow(x, y, COLW, [Pp(R("Contributions", sz=P, color=INK, b=True))], gap=0.02,
               name="Contrib label")
    bullets = [
        ("Exp. A, MNIST: ", "soft targets cut test errors from 123 to 84 and teach a digit the student "
         "never saw (0% → 70%; 98% after a bias shift)."),
        ("Exp. B, CIFAR-10: ", "reverse KD from a comparable ResNet-34 teacher gives a ResNet-50 "
         "student no gain over cross-entropy (CE)."),
        ("Exp. C, CIFAR-100: ", "non-target knowledge (NCKD) gives most of the observed gain; "
         "decoupled KD (DKD) [2] adds 3.3 pp over CE."),
    ]
    y = s.flow(x, y, COLW, [Pp([R(a, b=True, color=INK), R(b)], bullet=True, space_after=150, line=112)
                            for a, b in bullets], gap=0.10, name="Contributions")

    y = s.header(x, y, "Methodology")
    bx_y = y
    s.box(x, bx_y, 0.78, 0.30, fill="FFFFFF", line=NAVY, name="Teacher box",
          paras=[Pp(R("Teacher", sz=P, color=NAVY, b=True), algn="ctr", line=100),
                 Pp(R("frozen, logits zₜ", sz=CAP + 20, color=BODY), algn="ctr", line=100)])
    s.box(x + 2.17, bx_y, 0.78, 0.30, fill="FFFFFF", line=KD, name="Student box",
          paras=[Pp(R("Student", sz=P, color=KD, b=True), algn="ctr", line=100),
                 Pp(R("logits zₛ", sz=CAP + 20, color=BODY), algn="ctr", line=100)])
    s.arrow(x + 0.80, bx_y + 0.11, x + 2.15, bx_y + 0.11, color=NAVY)
    s.text(x + 0.82, bx_y - 0.005, 1.31, 0.11,
           [Pp(R("soft targets σ(zₜ / T)", sz=CAP + 30, color=NAVY), algn="ctr")], name="Arrow label")
    s.arrow(x + 0.80, bx_y + 0.24, x + 2.15, bx_y + 0.24, color=CE)
    s.text(x + 0.82, bx_y + 0.125, 1.31, 0.11,
           [Pp(R("hard label y", sz=CAP + 30, color=CE), algn="ctr")], name="Arrow label")
    y = bx_y + 0.36

    eq = [
        Pp([R("L", sz=P, color=INK, i=True), R("KD", sz=P, color=INK, baseline=-25000),
            R(" = (1 − α) CE(y, σ(zₛ)) + αT² KL(σ(zₜ/T) ‖ σ(zₛ/T)),"
              "  α = 0.9", sz=P, color=INK)], algn="ctr", space_after=200),
        Pp([R("KL = TCKD + (1 − p", sz=P, color=INK), R("t", sz=P, color=INK, baseline=-25000),
            R(") NCKD      ", sz=P, color=INK),
            R("L", sz=P, color=INK, i=True), R("DKD", sz=P, color=INK, baseline=-25000),
            R(" = CE + α TCKD + β NCKD", sz=P, color=INK)], algn="ctr"),
    ]
    s.box(x, y, COLW, 0.30, fill=TINT, paras=eq, name="Equations", inset=0.03)
    y += 0.34
    y = s.flow(x, y, COLW, [Pp(
        "TCKD: target-vs-rest probabilities. NCKD: distribution over the other classes, damped by "
        "(1 − pₜ) inside KD. DKD uses α = 1, β = 8.",
        line=112)], name="Method text")
    rows = [
        ["Exp.", "Data", "Teacher → student", "Params", "Training"],
        ["A", "MNIST", "CNN → small CNN", "1.68M → 52k", "Adam, 60 ep"],
        ["B", "CIFAR-10", "ResNet-34 → ResNet-50", "21.3M → 23.5M", "SGD, 200 ep"],
        ["C", "CIFAR-100", "ResNet32×4 → ResNet8×4", "7.4M → 1.2M", "SGD, 240 ep"],
    ]
    y = s.table(x, y, [0.30, 0.52, 0.98, 0.62, 0.53], rows)
    y = s.flow(x, y + 0.02, COLW, [Pp(R("Validation = 5k images held out from training (model selection); "
                                        "test = the official 10k set. Main comparisons: 3 seeds (42, 123, 456); "
                                        "Exp. B's T = 2, 8: one seed, validation only. Nothing was tuned on "
                                        "the test set.",
                                        sz=CAP, color=MUTED))], gap=0.10, name="Table caption")

    y = s.header(x, y, "Discussion")
    disc = [
        ("Reverse KD (B): ", "T = 2, 4, 8 all trail CE on validation, and a label-smoothing control [3] "
         "(ε = 0.1) does not help either (−0.29 ± 0.25 pp vs. CE on test)."),
        ("TCKD alone hurts (C): ", "68.3% vs. 71.8% for CE, yet adding it to NCKD (= DKD) gains "
         "0.74 pp, positive in all 3 seeds."),
    ]
    s.flow(x, y, COLW, [Pp([R(a, b=True, color=INK), R(b)], bullet=True, space_after=150, line=112)
                        for a, b in disc], name="Discussion")

    # ---------------- column 2: Experiment A ----------------
    x = COLX[1]
    y = s.header(x, TOP, "Exp. A: Dark Knowledge on MNIST",
                 "CNN teacher (68 test errors) → 52k-parameter CNN student")
    w3 = (COLW - 0.16) / 3
    s.stat(x, y, w3, "123 → 84", "test errors, CE → KD (T = 4)")
    s.stat(x + w3 + 0.08, y, w3, "0 → 70%", "accuracy on a digit never seen in training", color=KD)
    s.stat(x + 2 * (w3 + 0.08), y, w3, "97.6%", "same digit after adding +5 to its logit", color=KD)
    y += 0.56
    yb = s.image("temp", x, y, 1.34, descr="Test errors versus temperature")
    s.text(x + 1.40, y + 0.02, COLW - 1.40, yb - y, [
        Pp([R("Temperature sweep. ", b=True, color=INK),
            R("All temperatures beat CE (123 ± 15 errors). T = 4 is best on both validation and "
              "test (84 ± 7); higher T flattens the targets and the gain shrinks slightly.")],
           line=115)], name="Temp text")
    y = yb + 0.08
    y = s.flow(x, y, COLW, [Pp([
        R("Missing digit. ", b=True, color=INK),
        R("Digit 1 is removed from the transfer set. CE never predicts it (0%); KD reaches "
          "69.8 ± 12.3% on test (72.6% on the full validation set) from soft targets alone. Adding δ ≈ 5 to its logit (calibrated on "
          "full-class validation data) gives 97.6% and cuts test errors 416 → 123; CE needs "
          "δ ≈ 29 and reaches only 85%.")], line=115)],
        gap=0.03, name="Missing digit text")
    y = s.image("bias", x, y, COLW, descr="Bias correction for the omitted digit")
    y = s.flow(x, y + 0.01, COLW, [Pp(R("Left: full-validation errors vs. added logit δ (thin lines: "
                                        "seeds). Right: digit-1 test accuracy before and after.",
                                        sz=CAP, color=MUTED), algn="ctr")], gap=-0.04, name="Caption")
    abl = [
        ("Capacity: ", "KD helps tiny students too (13k params: 160 → 120 errors; "
         "3k: 234 → 209)."),
        ("Regularization: ", "CE overfits (val. loss 0.05 → 0.3); student dropout gives ≈110 "
         "errors, KD from dropout teachers 72–79."),
    ]
    s.flow(x, y, COLW, [Pp([R(a, b=True, color=INK), R(b)], bullet=True, space_after=150, line=112)
                        for a, b in abl], name="Ablations")

    # ---------------- column 3: Exp B, Exp C, conclusion, references ----------------
    x = COLX[2]
    y = s.header(x, TOP, "Exp. B: Reverse KD on CIFAR-10",
                 "ResNet-34 teacher (95.18%) → ResNet-50 student")
    yb = s.image("expB", x, y, 1.38, crop_right=0.505, descr="CIFAR-10 test accuracy, CE vs reverse KD")
    s.text(x + 1.44, y + 0.02, COLW - 1.44, yb - y, [
        Pp("Teacher and CE student are comparable (val. 96.24% vs. 96.01%; test 95.18% vs. 95.61%).",
           line=115, space_after=200),
        Pp([R("KD (T = 4): ", b=True, color=KD), R("95.51 ± 0.07%")], line=115),
        Pp([R("CE: ", b=True, color=CE), R("95.61 ± 0.07%")], line=115, space_after=200),
        Pp("Paired by seed the difference is −0.09 ± 0.13 pp: no measurable benefit.",
           line=115)], name="Exp B text")
    y = yb + 0.12

    y = s.header(x, y, "Exp. C: Decoupled KD on CIFAR-100",
                 "ResNet32×4 teacher (78.65%) → ResNet8×4 student (6× fewer params)")
    yb = s.image("expC", x, y, 1.55, descr="CIFAR-100 test errors by method")
    rows = [["Method", "Test acc."], ["CE", "71.78%"], ["KD", "72.91%"], ["TCKD", "68.31%"],
            ["NCKD", "74.38%"], ["DKD", "75.12%"]]
    s.table(x + 1.62, y + 0.02, [0.62, 0.71], rows, row_h=0.13)
    y = max(yb, y + 0.02 + 6 * 0.13) + 0.03
    y = s.flow(x, y, COLW, [Pp(
        "NCKD alone beats KD by 1.5 pp; DKD is best, 75.12 ± 0.41% (paper: 76.32%).",
        line=112)], gap=0.10, name="Exp C text")

    y = s.header(x, y, "Conclusion")
    concl = [
        "Gains track the teacher–student gap (clear in A and C, none in B), but data and recipes "
        "also differ. Within A, stronger teachers give better students (54 → 72, 68 → 84 errors).",
        "Non-target knowledge carries much of the benefit: an unseen digit (A) and most of DKD's "
        "gain under our weighting (C).",
        "A validation-calibrated logit bias recovers many missing-class errors without retraining.",
    ]
    y = s.flow(x, y, COLW, [Pp(c, bullet=True, space_after=120, line=112) for c in concl],
               gap=0.08, name="Conclusion")

    y = s.flow(x, y, COLW, [Pp(R("References", sz=SMALL, color=INK, b=True))], gap=0.01,
               name="References label")
    refs = [
        "[1] G. Hinton et al. Distilling the knowledge in a neural network. NIPS DL Workshop, 2015.",
        "[2] B. Zhao et al. Decoupled knowledge distillation. CVPR, 2022.",
        "[3] L. Yuan et al. Revisiting knowledge distillation via label smoothing regularization. CVPR, 2020.",
    ]
    s.flow(x, y, COLW, [Pp(R(r, sz=CAP, color=MUTED), line=110, space_after=60) for r in refs],
           name="References")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(args.template) as z:
            z.extractall(tmp)
        slide_path = tmp / "ppt/slides/slide1.xml"
        xml = slide_path.read_text(encoding="utf-8")

        # keep the Duke logo group (Google Shape;88) and drop every other template shape
        logo = re.search(r'<p:grpSp><p:nvGrpSpPr><p:cNvPr id="88".*?</p:grpSp>', xml, re.S).group(0)
        head = xml[: xml.index("<p:spTree>")]
        tree_head = re.search(r"<p:spTree>.*?</p:grpSpPr>", xml, re.S).group(0)
        tail = xml[xml.index("</p:spTree>"):]

        s = Slide()
        build_content(s)
        slide_path.write_text(head + tree_head + "".join(s.shapes) + logo + tail, encoding="utf-8")

        # relationships: layout, notes, logo image, figures
        rels_path = tmp / "ppt/slides/_rels/slide1.xml.rels"
        rels = rels_path.read_text(encoding="utf-8")
        keep = [m for m in re.findall(r"<Relationship [^>]*/>", rels)
                if 'Id="rId1"' in m or 'Id="rId2"' in m or 'Id="rId8"' in m]
        img_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
        for key, (rid, media) in s.images.items():
            shutil.copy(ROOT / FIGS[key], tmp / "ppt/media" / media)
            keep.append(f'<Relationship Id="{rid}" Type="{img_type}" Target="../media/{media}"/>')
        rels_path.write_text(re.sub(r"<Relationship .*</Relationships>",
                                    "".join(keep) + "</Relationships>", rels, flags=re.S),
                             encoding="utf-8")

        # remove template images no longer referenced anywhere
        all_rels = "".join(p.read_text(encoding="utf-8") for p in tmp.rglob("*.rels"))
        for media in (tmp / "ppt/media").iterdir():
            if media.name not in all_rels:
                media.unlink()

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            ct = tmp / "[Content_Types].xml"
            z.write(ct, ct.name)  # content types first
            for f in sorted(tmp.rglob("*")):
                if f.is_file() and f != ct:
                    z.write(f, f.relative_to(tmp).as_posix())
    print("Saved", out)


if __name__ == "__main__":
    main()
