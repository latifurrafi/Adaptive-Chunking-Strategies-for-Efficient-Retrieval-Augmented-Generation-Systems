# -*- coding: utf-8 -*-
"""Generate the Research & Publication Plan PDF for the Adaptive Chunking project."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    ListFlowable, ListItem, HRFlowable, KeepTogether, Flowable
)

OUT = "Research_Publication_Plan_Adaptive_Chunking_RAG.pdf"

# ---------- palette ----------
NAVY   = colors.HexColor("#1F3A5F")
BLUE   = colors.HexColor("#2E5E8C")
ACCENT = colors.HexColor("#C1440E")   # burnt orange accent
LIGHT  = colors.HexColor("#EEF3F8")
LIGHT2 = colors.HexColor("#F6F8FB")
GREY   = colors.HexColor("#555555")
LINE   = colors.HexColor("#B9C7D6")
GREEN  = colors.HexColor("#1E6B4F")

# ---------- styles ----------
ss = getSampleStyleSheet()
styles = {}
styles['title'] = ParagraphStyle('title', parent=ss['Title'], fontName='Helvetica-Bold',
                                 fontSize=22, leading=27, textColor=NAVY, spaceAfter=4)
styles['subtitle'] = ParagraphStyle('subtitle', parent=ss['Normal'], fontName='Helvetica',
                                     fontSize=12.5, leading=17, textColor=BLUE, spaceAfter=2)
styles['meta'] = ParagraphStyle('meta', parent=ss['Normal'], fontName='Helvetica',
                                 fontSize=9.5, leading=14, textColor=GREY)
styles['h1'] = ParagraphStyle('h1', parent=ss['Heading1'], fontName='Helvetica-Bold',
                              fontSize=14.5, leading=18, textColor=colors.white,
                              backColor=NAVY, borderPadding=(6,8,6,8), spaceBefore=16, spaceAfter=9)
styles['h2'] = ParagraphStyle('h2', parent=ss['Heading2'], fontName='Helvetica-Bold',
                              fontSize=11.5, leading=15, textColor=NAVY, spaceBefore=10, spaceAfter=4)
styles['h3'] = ParagraphStyle('h3', parent=ss['Heading3'], fontName='Helvetica-Bold',
                              fontSize=10.2, leading=13, textColor=ACCENT, spaceBefore=7, spaceAfter=3)
styles['body'] = ParagraphStyle('body', parent=ss['Normal'], fontName='Helvetica',
                                fontSize=9.6, leading=14, alignment=TA_JUSTIFY, spaceAfter=6,
                                textColor=colors.HexColor("#1A1A1A"))
styles['bullet'] = ParagraphStyle('bullet', parent=styles['body'], spaceAfter=3, alignment=TA_LEFT)
styles['cell'] = ParagraphStyle('cell', parent=ss['Normal'], fontName='Helvetica',
                                fontSize=8.3, leading=11, textColor=colors.HexColor("#1A1A1A"))
styles['cellb'] = ParagraphStyle('cellb', parent=styles['cell'], fontName='Helvetica-Bold')
styles['cellw'] = ParagraphStyle('cellw', parent=styles['cell'], textColor=colors.white,
                                 fontName='Helvetica-Bold', fontSize=8.5)
styles['cellc'] = ParagraphStyle('cellc', parent=styles['cell'], alignment=TA_CENTER)
styles['boxh'] = ParagraphStyle('boxh', parent=styles['body'], fontName='Helvetica-Bold',
                                fontSize=10, textColor=NAVY, spaceAfter=3, alignment=TA_LEFT)
styles['box'] = ParagraphStyle('box', parent=styles['body'], fontSize=9.4, spaceAfter=2)
styles['note'] = ParagraphStyle('note', parent=styles['body'], fontSize=8.8, textColor=GREY,
                                leading=12, alignment=TA_LEFT)
styles['foot'] = ParagraphStyle('foot', parent=ss['Normal'], fontName='Helvetica',
                                fontSize=7.5, textColor=GREY)

def P(t, s='body'): return Paragraph(t, styles[s])

def bullets(items, style='bullet', bullet_color=ACCENT):
    return ListFlowable(
        [ListItem(P(t, style), leftIndent=10, value='•') for t in items],
        bulletType='bullet', start='bullet', leftIndent=14, bulletColor=bullet_color,
        bulletFontSize=8, spaceBefore=0, spaceAfter=4)

def numbered(items, style='bullet'):
    return ListFlowable(
        [ListItem(P(t, style), leftIndent=10) for t in items],
        bulletType='1', leftIndent=16, bulletFormat='%s.', spaceAfter=4)

def boxed(flowables, bg=LIGHT, border=LINE, pad=8):
    t = Table([[flowables]], colWidths=[170*mm])
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,-1),bg),
        ('BOX',(0,0),(-1,-1),0.8,border),
        ('LEFTPADDING',(0,0),(-1,-1),pad),('RIGHTPADDING',(0,0),(-1,-1),pad),
        ('TOPPADDING',(0,0),(-1,-1),pad),('BOTTOMPADDING',(0,0),(-1,-1),pad),
        ('LINEBEFORE',(0,0),(0,-1),3,ACCENT),
    ]))
    return t

def table(data, col_widths, header=True, zebra=True, header_bg=NAVY, font=8.3, align_center_cols=None):
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    cmds = [
        ('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
        ('GRID',(0,0),(-1,-1),0.4,LINE),
        ('FONTSIZE',(0,0),(-1,-1),font),
    ]
    if header:
        cmds += [('BACKGROUND',(0,0),(-1,0),header_bg),
                 ('LINEBELOW',(0,0),(-1,0),0.8,NAVY)]
    if zebra:
        start = 1 if header else 0
        for r in range(start, len(data)):
            if (r-start) % 2 == 1:
                cmds.append(('BACKGROUND',(0,r),(-1,r),LIGHT2))
    if align_center_cols:
        for c in align_center_cols:
            cmds.append(('ALIGN',(c,0),(c,-1),'CENTER'))
    t.setStyle(TableStyle(cmds))
    return t

# ---------- a simple architecture diagram flowable ----------
class Arch(Flowable):
    def __init__(self, w=170*mm, h=82*mm):
        super().__init__(); self.w=w; self.h=h
    def wrap(self, *a): return (self.w, self.h)
    def box(self, c, x, y, w, h, text, fill, tcol=colors.white, fs=7.6, bold=True):
        c.setFillColor(fill); c.setStrokeColor(colors.HexColor("#0F2238")); c.setLineWidth(0.6)
        c.roundRect(x, y, w, h, 3, fill=1, stroke=1)
        c.setFillColor(tcol)
        c.setFont('Helvetica-Bold' if bold else 'Helvetica', fs)
        lines = text.split('\n')
        ty = y + h/2 + (len(lines)-1)*(fs+1)/2 - fs/2 + 1
        for ln in lines:
            c.drawCentredString(x+w/2, ty, ln); ty -= (fs+1.5)
    def arrow(self, c, x1, y1, x2, y2):
        c.setStrokeColor(GREY); c.setLineWidth(1.1); c.line(x1,y1,x2,y2)
        import math
        ang = math.atan2(y2-y1, x2-x1); a=3.2*mm
        c.setFillColor(GREY)
        c.lines([(x2,y2, x2-a*math.cos(ang-0.4), y2-a*math.sin(ang-0.4)),
                 (x2,y2, x2-a*math.cos(ang+0.4), y2-a*math.sin(ang+0.4))])
    def draw(self):
        c = self.canv; H=self.h
        # ----- OFFLINE (one-time) distillation group -----
        c.setDash([2.2,2.2]); c.setStrokeColor(GREY); c.setLineWidth(0.8)
        c.roundRect(0, H-20*mm, 152*mm, 18.5*mm, 3, fill=0, stroke=1)
        c.setDash()
        c.setFillColor(GREY); c.setFont('Helvetica-Oblique', 6.6)
        c.drawString(2*mm, H-5.6*mm, "OFFLINE  -  one-time knowledge distillation (no cost at serving time)")
        self.box(c, 3*mm,   H-18*mm, 44*mm, 9.5*mm, "Expensive Teacher\n(semantic / agentic / LLM)", colors.HexColor("#6B2D5C"), fs=6.7)
        self.box(c, 55*mm,  H-18*mm, 38*mm, 9.5*mm, "Silver boundary\nlabels", colors.HexColor("#6B2D5C"), fs=6.9)
        self.box(c, 101*mm, H-18*mm, 48*mm, 9.5*mm, "Train tiny classifier\n(LogReg / GBDT)", colors.HexColor("#6B2D5C"), fs=6.9)
        self.arrow(c, 47*mm, H-13.2*mm, 55*mm, H-13.2*mm)
        self.arrow(c, 93*mm, H-13.2*mm, 101*mm, H-13.2*mm)
        # ----- ONLINE chunking row -----
        self.box(c, 0,      H-42*mm, 28*mm, 13*mm, "Document\n(+ structure)", BLUE)
        self.box(c, 34*mm,  H-42*mm, 56*mm, 13*mm, "Cheap features\nstructural cues + static-emb / TF-IDF cohesion", NAVY, fs=6.8)
        self.box(c, 96*mm,  H-42*mm, 44*mm, 13*mm, "LeanChunk\nboundary detector (threshold T)", ACCENT, fs=7.0)
        self.box(c, 146*mm, H-42*mm, 24*mm, 13*mm, "Chunks\n-> Index", NAVY, fs=7)
        self.arrow(c, 28*mm,  H-35.5*mm, 34*mm,  H-35.5*mm)
        self.arrow(c, 90*mm,  H-35.5*mm, 96*mm,  H-35.5*mm)
        self.arrow(c, 140*mm, H-35.5*mm, 146*mm, H-35.5*mm)
        # offline -> detector (dashed feed)
        c.setDash([2.2,2.2]); c.setStrokeColor(GREY); c.setLineWidth(1.0)
        c.line(120*mm, H-20*mm, 118*mm, H-29*mm)
        c.setDash()
        # ----- downstream held constant -----
        self.box(c, 34*mm, H-60*mm, 136*mm, 12*mm,
                 "Downstream RAG held constant:  Retrieve (BM25 / Dense / Hybrid)  ->  fixed LLM generator", BLUE, fs=7.3)
        self.arrow(c, 158*mm, H-42*mm, 158*mm, H-48*mm)
        # ----- evaluation bar -----
        self.box(c, 0, H-80*mm, 170*mm, 14*mm,
                 "Evaluate:  boundary-agreement with teacher  +  downstream quality  x  cost\nGoal -> teacher-level quality at fixed-size-level cost  (top-left of the Pareto)",
                 colors.HexColor("#3B6E47"), fs=7.3)
        self.arrow(c, 100*mm, H-60*mm, 100*mm, H-66*mm)

# ---------- page furniture ----------
def header_footer(canvas, doc):
    canvas.saveState()
    # top rule
    canvas.setStrokeColor(LINE); canvas.setLineWidth(0.6)
    canvas.line(20*mm, 287*mm, 190*mm, 287*mm)
    canvas.setFont('Helvetica', 7.5); canvas.setFillColor(GREY)
    canvas.drawString(20*mm, 289*mm, "Research & Publication Plan")
    canvas.drawRightString(190*mm, 289*mm, "Adaptive Chunking for Efficient RAG")
    # footer
    canvas.line(20*mm, 14*mm, 190*mm, 14*mm)
    canvas.drawString(20*mm, 10*mm, "Prepared 20 June 2026")
    canvas.drawCentredString(105*mm, 10*mm, "Confidential working document")
    canvas.drawRightString(190*mm, 10*mm, "Page %d" % doc.page)
    canvas.restoreState()

# ============================================================
story = []

# ----- COVER -----
story.append(Spacer(1, 22*mm))
bar = Table([[""]], colWidths=[170*mm], rowHeights=[3])
bar.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),ACCENT)])); story.append(bar)
story.append(Spacer(1, 8))
story.append(P("Research &amp; Publication Plan", 'title'))
story.append(P("Adaptive Chunking Strategies for Efficient Retrieval-Augmented Generation Systems", 'subtitle'))
story.append(Spacer(1, 6))
story.append(P("A roadmap to a strong, reproducible conference paper", 'meta'))
story.append(Spacer(1, 10))
story.append(HRFlowable(width="100%", thickness=0.7, color=LINE))
story.append(Spacer(1, 8))

cover_tbl = Table([
    [P("Prepared for", 'cellb'), P("Md. Latifur Rahman Rafi &mdash; Daffodil International University", 'cell')],
    [P("Date", 'cellb'), P("20 June 2026", 'cell')],
    [P("Topic area", 'cellb'), P("Retrieval-Augmented Generation &middot; Information Retrieval &middot; NLP", 'cell')],
    [P("Stage", 'cellb'), P("Pre-experiment planning (11 papers collected; datasets not yet selected)", 'cell')],
    [P("Direction", 'cellb'), P("<b>Option C</b> &mdash; a novel lightweight chunker that matches semantic-chunk quality at fixed-size cost", 'cell')],
    [P("Deliverable", 'cellb'), P("8-page conference paper: the chunker (&ldquo;LeanChunk&rdquo;) + a reproducible cost-aware evaluation", 'cell')],
], colWidths=[32*mm, 138*mm])
cover_tbl.setStyle(TableStyle([
    ('VALIGN',(0,0),(-1,-1),'TOP'),
    ('LINEBELOW',(0,0),(-1,-2),0.3,LINE),
    ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
]))
story.append(cover_tbl)
story.append(Spacer(1, 12))

# Executive summary box on cover
es = []
es.append(P("Executive summary", 'boxh'))
es.append(P("Chunking is the highest-leverage, least-standardised stage of the RAG pipeline. The 11 papers you "
            "collected show a field that is <b>fragmented</b>: dozens of chunking strategies (fixed, recursive, "
            "semantic, late, contextual, hierarchical, structure-aware, query-adaptive) are each evaluated on "
            "<b>different datasets, with different retrievers and metrics</b>, and a strong NAACL 2025 paper even "
            "argues that expensive semantic chunking is often <i>not worth the cost</i>. No single work fairly "
            "compares these strategies on the same footing, and the existing &ldquo;adaptive&rdquo; methods either "
            "ignore computational cost or are validated narrowly.", 'box'))
es.append(P("<b>Chosen contribution (Option C):</b> a <b>novel lightweight chunker (&ldquo;LeanChunk&rdquo;)</b> that "
            "reaches the chunk quality of expensive semantic / LLM chunkers at roughly <b>fixed-size cost</b>. It "
            "replaces per-sentence transformer embeddings with <b>cheap signals</b> (document structure + static "
            "embeddings / TF-IDF cohesion) and is optionally <b>distilled</b> from an expensive &ldquo;teacher&rdquo; "
            "chunker offline. This turns the field&rsquo;s open &ldquo;is it worth the cost?&rdquo; question into a "
            "concrete <b>win condition</b>: dominate semantic chunking on the quality&ndash;cost Pareto (same quality, "
            "far cheaper) while beating fixed-size on quality at near-identical cost.", 'box'))
story.append(boxed(es))
story.append(Spacer(1, 6))
story.append(P("This document contains: a synthesis of your 11 papers, the precise research gap, the proposed method, "
               "a full experimental methodology (datasets / baselines / metrics), the paper outline, a 14-week "
               "timeline, ranked target venues, a risk register, and a curated list of <b>additional papers you "
               "should add</b> to the literature review.", 'note'))

story.append(PageBreak())

# ===== 1. BACKGROUND =====
story.append(P("1 &nbsp; Background &amp; Motivation", 'h1'))
story.append(P("Retrieval-Augmented Generation (RAG) grounds large language models (LLMs) in external knowledge to "
               "reduce hallucination and inject up-to-date, domain-specific facts. Every RAG pipeline begins by "
               "<b>chunking</b> source documents into retrievable units. This single design choice propagates through "
               "the whole system: it determines what can be retrieved, how coherent the retrieved context is, how "
               "many tokens the generator consumes, and ultimately answer quality, latency and cost.", 'body'))
story.append(P("Despite its importance, chunking remains the most ad-hoc stage of RAG. Strategies range from trivial "
               "(fixed-size, recursive) to expensive (LLM/agentic, contextual retrieval). Practitioners lack "
               "principled guidance on <i>which strategy to use for which document and query</i>, and on whether the "
               "extra compute of &ldquo;smart&rdquo; chunking actually pays off. The word <b>Efficient</b> in your "
               "title is therefore not decorative &mdash; it is the crux of a publishable contribution.", 'body'))

box1 = [P("Why this topic can yield a strong paper", 'boxh'),
        bullets([
            "<b>Timely &amp; active:</b> your own corpus shows 2025&ndash;2026 venues (NAACL, Neurocomputing, ECIR-style, arXiv) actively publishing on chunking.",
            "<b>Clear unsolved problem:</b> no fair, cross-domain, cost-aware comparison exists; methods are evaluated in silos.",
            "<b>Cheap to run well:</b> with open-source embedders + a single fixed open LLM and dataset subsets, the full study is feasible on a modest GPU / free API budget.",
            "<b>Two artifacts:</b> a benchmark + a method = high citation potential and an easy reproducibility checkmark for reviewers.",
        ])]
story.append(boxed(box1, bg=LIGHT2))

# ===== 2. LITERATURE SYNTHESIS =====
story.append(P("2 &nbsp; Synthesis of Your 11 Collected Papers", 'h1'))
story.append(P("The table groups your papers by the role they play in the story. Note the diversity of datasets and "
               "the absence of a shared evaluation protocol &mdash; this fragmentation <i>is</i> your opening.", 'body'))

hdr = [P("#", 'cellw'), P("Paper (short)", 'cellw'), P("Category", 'cellw'), P("Core idea", 'cellw'),
       P("Datasets", 'cellw'), P("Role in your story", 'cellw')]
rows = [
 ["1","Is Semantic Chunking Worth the Cost? (NAACL 2025)","Critique / motivation",
  "Systematic test shows semantic chunking rarely justifies its compute vs fixed-size.",
  "Retrieval + QA tasks","<b>Anchor motivation</b> &mdash; the cost-quality question you answer."],
 ["2","Adaptive Chunking: Method Selection (Ekimetrics)","Adaptive (doc-aware)",
  "Selects chunker per document via 5 intrinsic metrics; 2 new chunkers; +correctness.",
  "Legal, technical, social sci.","Closest prior art; you add <b>query-awareness + cost</b>."],
 ["3","AQACO: Query-Aware Chunking Optimisation (IJSR)","Adaptive (query-aware)",
  "Bayesian opt + RL to tune chunk params per query; large reported gains.",
  "MS MARCO, NQ, HotpotQA, FEVER, SciFact, FiQA","Direct competitor; <b>weak venue / not reproducible</b> &rarr; opportunity."],
 ["4","Query-Adaptive Semantic Chunking &mdash; QASC","Adaptive (query-aware)",
  "Query-embedding seed sentences + window expansion at chunk time.",
  "100 technical docs, 40 queries","Competitor with a <b>small corpus</b>; you generalise &amp; scale."],
 ["5","Growing-Window Semantic Chunking (U. Alcala)","Semantic chunker",
  "New semantic splitter fixing weak semantic boundaries; full eval framework.",
  "Custom RAG eval set","Baseline + evaluation-design reference."],
 ["6","Hierarchical Text Segmentation Chunking (VNU)","Hierarchical",
  "Segment + cluster; retrieve at segment and cluster level.",
  "NarrativeQA, QuALITY, QASPER","Baseline for long/narrative docs."],
 ["7","Reconstructing Context (U. Bologna)","Advanced techniques",
  "Late chunking vs contextual retrieval: coherence vs efficiency trade-off.",
  "RAG eval set","Source of two strong baselines + cost framing."],
 ["8","Structure-Aware Tabular Chunking &mdash; STC","Structure-aware",
  "Row-tree, token-constrained split, overlap-free merge for tables.",
  "MAUD","Tabular baseline; motivates per-type routing."],
 ["9","Chunking in Oil &amp; Gas Enterprise Docs","Empirical (domain)",
  "4 strategies on enterprise docs; structure-aware best; all fail on diagrams.",
  "Proprietary O&amp;G corpus","Evidence that best strategy is <b>domain-dependent</b>."],
 ["10","W-RAC: Web Retrieval-Aware Chunking (Yellow.ai)","Cost-efficient",
  "Treat chunking as planning, not generation; ~10x lower LLM cost.",
  "Web corpus","Cost-reduction baseline; aligns with your efficiency angle."],
 ["11","AIR-RAG: Adaptive Iterative Retrieval (Neurocomputing)","Adjacent (retrieval)",
  "Iterative retrieval refinement, no retraining (not chunking per se).",
  "TriviaQA, PopQA, HotpotQA, 2WikiMH, PubHealth, StrategyQA","Related-work breadth; shows &lsquo;adaptive&rsquo; trend in RAG."],
]
data = [hdr]
for r in rows:
    data.append([P(r[0],'cellc'), P(r[1],'cellb'), P(r[2],'cell'), P(r[3],'cell'), P(r[4],'cell'), P(r[5],'cell')])
story.append(table(data, [7*mm, 31*mm, 24*mm, 42*mm, 28*mm, 38*mm]))
story.append(Spacer(1,4))
story.append(P("<b>Pattern across all 11:</b> overlapping ambitions, zero shared benchmark. Datasets, retrievers, "
               "embedders and metrics differ in almost every paper, so their numbers are <i>not comparable</i>. "
               "Several &lsquo;adaptive&rsquo; claims (esp. #3) come from weak venues or tiny corpora. That is the "
               "vacuum a rigorous, reproducible study fills.", 'note'))

story.append(PageBreak())

# ===== 3. RESEARCH GAP =====
story.append(P("3 &nbsp; The Research Gap", 'h1'))
gap = [
 ("G1 &mdash; No fair, cross-domain comparison",
  "Chunking families are evaluated on disjoint datasets/metrics. There is no apples-to-apples leaderboard across heterogeneous document types under one protocol."),
 ("G2 &mdash; Cost is ignored or under-reported",
  "Most papers report only quality. Only #1, #7 and #10 treat compute seriously. Quality-per-dollar / quality-per-token Pareto analysis is largely missing."),
 ("G3 &mdash; Adaptivity is partial",
  "Existing adaptive methods are either document-aware (#2) OR query-aware (#3, #4), never jointly, and none condition on an explicit compute budget."),
 ("G4 &mdash; Weak reproducibility",
  "Strong-claim adaptive papers (#3, #4) use small or proprietary data and are hard to reproduce; the community lacks a trusted, open chunking benchmark."),
 ("G5 &mdash; Router overhead unquantified",
  "If choosing a strategy costs more than it saves, adaptivity is pointless. No prior work measures whether the decision step is net-positive."),
]
gd = [[P("Gap", 'cellw'), P("Description", 'cellw')]]
for a,b in gap: gd.append([P(a,'cellb'), P(b,'cell')])
story.append(table(gd, [46*mm, 124*mm]))
story.append(Spacer(1,6))
story.append(P("Your title promises the two ideas reviewers will look for: <b>Efficient</b> (your method&rsquo;s core &mdash; "
               "directly attacks G2 and the cost critique) and <b>Adaptive</b> (the boundary threshold and structural-prior "
               "weighting adjust per document type). LeanChunk also lands a fair, cost-aware comparison (G1) and is "
               "reproducible by construction (G4). The plan below turns this into testable claims.", 'body'))

# ===== 4. CONTRIBUTION =====
story.append(P("4 &nbsp; Proposed Contribution &amp; Novelty (Option C)", 'h1'))
story.append(P("You have committed to <b>Option C: a novel lightweight chunker</b>. This is the highest-novelty path; "
               "the rest of this section makes it concrete and, crucially, defines a <b>clear win condition</b> so the "
               "paper has a defensible result a reviewer cannot wave away.", 'body'))

story.append(P("The idea: distil expensive chunk quality into a cheap detector", 'h2'))
story.append(P("Semantic chunking is &ldquo;expensive&rdquo; mainly because it embeds <i>every sentence</i> with a "
               "transformer before deciding boundaries &mdash; and the NAACL 2025 paper (#1) shows that cost is often "
               "not repaid. <b>LeanChunk</b> (working name) attacks exactly that cost. It decides chunk boundaries "
               "from <b>cheap, embedding-light signals</b> and, optionally, learns to <b>mimic an expensive teacher "
               "chunker</b> that is run only once, offline. At serving time there is no per-sentence transformer pass, "
               "so chunking cost collapses toward fixed-size while quality stays near the teacher.", 'body'))

ctr = [P("Headline contributions", 'boxh'),
       numbered([
        "<b>LeanChunk &mdash; a lightweight boundary detector</b> built from three cheap ingredients (ablated separately): "
        "(i) <i>free structural priors</i> (headings, paragraphs, markdown/HTML, punctuation); (ii) <i>static-embedding / TF-IDF cohesion</i> "
        "between adjacent windows (~100&ndash;500&times; cheaper than transformer sentence embeddings, CPU-only); (iii) a <i>tiny boundary classifier</i> (LogReg / GBDT).",
        "<b>Chunking-by-distillation:</b> generate silver boundary labels offline with an expensive teacher (semantic / agentic / LLM chunker) and train the tiny classifier to reproduce them &mdash; quality is &lsquo;bought&rsquo; once and served cheaply forever.",
        "<b>A tunable quality&ndash;cost dial:</b> the boundary threshold T and structural-prior weighting adapt per document type, making the method genuinely <i>adaptive</i> as well as <i>efficient</i> (honours the title).",
        "<b>A reproducible, cost-aware evaluation</b> placing LeanChunk against all major chunking families on one protocol, with a teacher (upper bound) and fixed-size (lower bound) to expose headroom.",
       ], 'box')]
story.append(boxed(ctr, bg=LIGHT))
story.append(Spacer(1,5))

story.append(P("Proposed method &amp; evaluation pipeline", 'h2'))
story.append(Arch())
story.append(P("Figure 1. Offline (dashed, one-time): an expensive teacher chunker produces silver boundary labels that "
               "train a tiny classifier. Online: LeanChunk reads cheap structural + static-embedding features and the "
               "learned detector (threshold T) places boundaries with no transformer pass; the downstream RAG pipeline "
               "is held constant so differences are attributable to chunking. Success = teacher-level quality at "
               "fixed-size-level cost (top-left of the quality &times; cost Pareto).", 'note'))

story.append(Spacer(1,4))
story.append(P("How Option C relates to A and B (your safety net)", 'h2'))
alt = [[P("Option", 'cellw'), P("What you build", 'cellw'), P("Status", 'cellw')],
 [P("C. LeanChunk <b>(your choice)</b>",'cellb'),
  P("A cheap boundary detector (distilled from a teacher) that matches semantic quality at fixed-size cost.",'cell'),
  P("<b>Primary contribution.</b> High novelty; clear win condition defined above.",'cell')],
 [P("B. Cost-aware benchmark",'cellb'),
  P("The fair, cross-domain, cost-vs-quality comparison you must run anyway to evaluate LeanChunk.",'cell'),
  P("<b>Built into C</b> &mdash; your fallback paper if the headline win proves elusive.",'cell')],
 [P("A. Adaptive router",'cellb'),
  P("A model that selects among strategies per document/query.",'cell'),
  P("Deferred; a natural follow-up paper once LeanChunk exists.",'cell')],
]
story.append(table(alt, [40*mm, 86*mm, 44*mm]))
story.append(P("Because evaluating C requires the rigorous comparison in B, you always have a publishable result: even "
               "if LeanChunk only <i>ties</i> semantic chunking on quality, doing so at fixed-size cost is itself the "
               "answer to the field&rsquo;s open cost question.", 'note'))

story.append(PageBreak())

# ===== 5. RESEARCH QUESTIONS =====
story.append(P("5 &nbsp; Research Questions &amp; Hypotheses", 'h1'))
rq = [[P("RQ", 'cellw'), P("Question", 'cellw'), P("Hypothesis", 'cellw')],
 [P("RQ1",'cellb'),
  P("Can cheap, embedding-light signals (structure + static-emb / TF-IDF cohesion) reproduce the chunk boundaries chosen by expensive semantic / LLM chunkers?",'cell'),
  P("Yes &mdash; boundary-agreement F1 with the teacher is high, especially on structured text.",'cell')],
 [P("RQ2",'cellb'),
  P("Does distilling an expensive teacher chunker into a tiny classifier preserve downstream RAG quality?",'cell'),
  P("Downstream EM/F1 and faithfulness stay within noise of the teacher.",'cell')],
 [P("RQ3",'cellb'),
  P("Where does LeanChunk sit on the quality-cost Pareto vs fixed-size, semantic, late, contextual and structure-aware chunking?",'cell'),
  P("It <i>dominates</i> semantic chunking (similar quality, far lower cost) and beats fixed-size on quality at near-identical cost.",'cell')],
 [P("RQ4",'cellb'),
  P("Does one trained detector generalise across domains/document types without per-domain retraining?",'cell'),
  P("It transfers with only a small quality drop on unseen domains.",'cell')],
]
story.append(table(rq, [12*mm, 96*mm, 62*mm]))

# ===== 6. METHODOLOGY =====
story.append(P("6 &nbsp; Methodology", 'h1'))
story.append(P("6.1 &nbsp; Datasets (unify what the field uses in silos)", 'h2'))
ds = [[P("Domain", 'cellw'), P("Dataset(s)", 'cellw'), P("Why included", 'cellw')],
 [P("Open-domain QA",'cellb'), P("Natural Questions, HotpotQA (multi-hop), TriviaQA",'cell'), P("Standard; multi-hop stresses context completeness.",'cell')],
 [P("Web / passage",'cellb'), P("MS MARCO",'cell'), P("Large-scale passage retrieval; web-style text.",'cell')],
 [P("Scientific",'cellb'), P("QASPER, SciFact",'cell'), P("Long, structured papers; citation-heavy.",'cell')],
 [P("Narrative / long",'cellb'), P("NarrativeQA, QuALITY",'cell'), P("Tests long-context &amp; hierarchical chunking.",'cell')],
 [P("Financial",'cellb'), P("FiQA-2018",'cell'), P("Domain shift; mixed jargon.",'cell')],
 [P("Legal / contracts",'cellb'), P("CUAD or MAUD",'cell'), P("Clause structure; structure-aware payoff.",'cell')],
 [P("Tabular",'cellb'), P("Spreadsheet/CSV set (MAUD-style)",'cell'), P("Forces structure-aware chunking (per #8).",'cell')],
]
story.append(table(ds, [30*mm, 60*mm, 80*mm]))
story.append(P("Use <b>fixed-size stratified subsets</b> (e.g. 300&ndash;1000 queries/dataset) to keep cost feasible while "
               "preserving statistical power. Reserve 2 domains entirely for a <b>generalisation hold-out</b> (RQ3).", 'note'))

story.append(P("6.2 &nbsp; Baselines, teachers, and the proposed method", 'h2'))
story.append(bullets([
  "<b>Cheap baselines (cost floor):</b> fixed-size (multiple sizes), recursive character, sentence/sliding window.",
  "<b>Semantic / expensive (also serve as teachers):</b> breakpoint/percentile semantic, growing-window (#5), late chunking + contextual retrieval (#7), agentic/LLM chunking. These set the quality bar and produce silver labels for distillation.",
  "<b>Structure-aware &amp; hierarchical:</b> Markdown/HTML-aware, tabular row-tree (#8), segment+cluster (#6); optionally RAPTOR-style.",
  "<b>Query-adaptive competitor:</b> QASC-style (#4).",
  "<b>Proposed &mdash; LeanChunk variants:</b> structural-only; structural + static-emb/TF-IDF cohesion; full distilled classifier. Ablating these isolates where the quality comes from.",
]))

story.append(P("6.3 &nbsp; Held-constant pipeline (so only chunking varies)", 'h2'))
story.append(bullets([
  "<b>Embedders:</b> one strong open model (e.g. BGE-large or E5) for all; report one alt embedder as robustness check.",
  "<b>Retrievers:</b> BM25, dense, and hybrid (RRF) &mdash; chunking interacts with retriever type.",
  "<b>Generator:</b> one fixed open LLM (e.g. Llama-3.1-8B-Instruct or Qwen2.5-7B) for fairness and reproducible cost.",
  "<b>Top-k:</b> fixed k (and a small sweep) identical across strategies.",
]))

story.append(P("6.4 &nbsp; Metrics &mdash; report quality AND cost", 'h2'))
me = [[P("Axis", 'cellw'), P("Metrics", 'cellw')],
 [P("Retrieval quality",'cellb'), P("Recall@k, nDCG@k, MRR, context precision/recall.",'cell')],
 [P("Answer quality",'cellb'), P("Exact Match / token-F1, answer correctness, faithfulness &amp; answer-relevance (RAGAS / LLM-judge).",'cell')],
 [P("Cost / efficiency",'cellb'), P("Indexing time, chunking tokens &amp; $ (esp. for LLM chunkers), query latency, #chunks, index size.",'cell')],
 [P("Summary",'cellb'), P("Quality-per-token and quality-per-dollar; Pareto frontier; area-under-Pareto.",'cell')],
]
story.append(table(me, [34*mm, 136*mm]))

story.append(P("6.5 &nbsp; LeanChunk design &amp; experimental protocol", 'h2'))
story.append(bullets([
  "<b>Boundary features (per candidate split point):</b> structural cues (heading/paragraph/list/markdown, sentence terminators), static-embedding or TF-IDF cosine between left/right windows, window-length stats, lexical-overlap drop, cue words.",
  "<b>Teacher &amp; silver labels:</b> run an expensive teacher (semantic / agentic / LLM chunker) offline; mark its boundaries as positive labels; train the tiny classifier to reproduce them (knowledge distillation).",
  "<b>Model:</b> logistic regression or gradient-boosted trees over the cheap features; threshold T sweeps the quality/cost dial. CPU-only at inference.",
  "<b>Baselines:</b> fixed-size (lower bound), recursive, semantic/late/contextual, structure-aware, hierarchical, QASC; the <b>teacher</b> itself as the quality upper bound.",
  "<b>Splits:</b> train/val/test with a strict <b>domain hold-out</b> to test cross-domain transfer (RQ4).",
  "<b>Evaluation axes:</b> (a) boundary-agreement with teacher (P/R/F1, RQ1); (b) downstream RAG quality (RQ2); (c) cost (RQ3).",
  "<b>Ablations:</b> structural-only vs +static-emb vs +distillation; threshold T sweep; teacher choice; embedder/retriever robustness.",
  "<b>Stats:</b> means with 95% CIs over &ge;3 seeds; significance tests vs fixed-size and vs the teacher.",
]))

story.append(PageBreak())

# ===== 7. EXPECTED RESULTS =====
story.append(P("7 &nbsp; Expected Results &amp; Key Figures", 'h1'))
story.append(bullets([
  "<b>Figure A &mdash; Pareto plot (the money figure):</b> quality vs cost; LeanChunk sits top-left, near the teacher but at fixed-size cost.",
  "<b>Table 1 &mdash; Boundary agreement:</b> P/R/F1 of LeanChunk boundaries vs the teacher, per domain (RQ1).",
  "<b>Table 2 &mdash; Downstream quality:</b> Recall@k, nDCG, EM/F1, faithfulness for LeanChunk vs all baselines + teacher (RQ2).",
  "<b>Table 3 &mdash; Cost study:</b> chunking time/tokens, CPU vs GPU, index build &mdash; showing ~fixed-size cost (RQ3).",
  "<b>Figure B &mdash; Ablation + threshold sweep:</b> structural-only vs +static-emb vs +distillation; T as the quality/cost dial.",
  "<b>Table 4 &mdash; Cross-domain transfer:</b> one trained detector applied to held-out domains (RQ4).",
]))
story.append(boxed([P("The defensible win (why this passes review even in the worst case)", 'boxh'),
                    P("Your headline claim is <b>cost-dominance</b>, not just higher accuracy: if LeanChunk merely "
                      "<i>matches</i> semantic chunking quality while costing as little as fixed-size, that alone "
                      "answers the field&rsquo;s open &ldquo;is it worth the cost?&rdquo; question. The boundary-agreement "
                      "and cost studies are informative on their own, and the cost-aware comparison you build is a "
                      "reusable artifact &mdash; so there is always a publishable result.", 'box')], bg=LIGHT2))

# ===== 8. PAPER STRUCTURE =====
story.append(P("8 &nbsp; Paper Structure (8 pages + refs)", 'h1'))
ps = [[P("Section", 'cellw'), P("Content", 'cellw'), P("~Length", 'cellw')],
 [P("Abstract",'cellb'), P("Problem, the cost-quality gap, benchmark + router, headline numbers.",'cell'), P("0.5 col",'cellc')],
 [P("1. Introduction",'cellb'), P("Chunking matters; field is fragmented &amp; cost-blind; contributions bullet list.",'cell'), P("1 pg",'cellc')],
 [P("2. Related Work",'cellb'), P("Chunking families; adaptive methods; evaluation/critique; position vs #1&ndash;#11 + added refs.",'cell'), P("1 pg",'cellc')],
 [P("3. Problem &amp; Taxonomy",'cellb'), P("Formalise chunking; quality-cost objective; strategy taxonomy.",'cell'), P("0.75 pg",'cellc')],
 [P("4. LeanChunk (method)",'cellb'), P("Cheap features, teacher &amp; distillation, classifier, threshold dial.",'cell'), P("1.25 pg",'cellc')],
 [P("5. Evaluation Setup",'cellb'), P("Corpora, baselines + teacher, retrievers/generator, metrics (quality &amp; cost).",'cell'), P("0.75 pg",'cellc')],
 [P("6. Experiments",'cellb'), P("Boundary agreement, downstream quality, cost, Pareto, ablations, transfer.",'cell'), P("2 pg",'cellc')],
 [P("7. Analysis &amp; Discussion",'cellb'), P("When/why adaptivity helps; decision guide; threats to validity.",'cell'), P("0.75 pg",'cellc')],
 [P("8. Limitations &amp; Conclusion",'cellb'), P("Scope, multimodal gap, future work; release artifacts.",'cell'), P("0.25 pg",'cellc')],
]
story.append(table(ps, [30*mm, 122*mm, 18*mm]))

# ===== 9. TIMELINE =====
story.append(P("9 &nbsp; Timeline (14 weeks, adjustable)", 'h1'))
tl = [[P("Phase", 'cellw'), P("Weeks", 'cellw'), P("Milestones", 'cellw'), P("Output", 'cellw')],
 [P("0. Finalise scope",'cellb'), P("1",'cellc'), P("Lock direction (A), pick venue, freeze datasets &amp; models.",'cell'), P("1-page proposal",'cell')],
 [P("1. Lit review",'cellb'), P("1&ndash;2",'cellc'), P("Add missing refs (&sect;11); write Related Work draft.",'cell'), P("&sect;2 draft",'cell')],
 [P("2. Pipeline + benchmark",'cellb'), P("2&ndash;5",'cellc'), P("Implement portfolio, retrievers, metrics, harness; data subsets.",'cell'), P("Reproducible code",'cell')],
 [P("3. Baselines + teacher",'cellb'), P("5&ndash;7",'cellc'), P("Run all baselines; generate teacher silver labels; lock cost study.",'cell'), P("Tables 1/3, Fig A",'cell')],
 [P("4. LeanChunk",'cellb'), P("7&ndash;9",'cellc'), P("Cheap features, distil classifier, ablations, threshold sweep, transfer.",'cell'), P("Tables 2/4, Fig B",'cell')],
 [P("5. Writing",'cellb'), P("9&ndash;12",'cellc'), P("Full draft; figures final; decision guide.",'cell'), P("Complete paper",'cell')],
 [P("6. Polish + submit",'cellb'), P("12&ndash;14",'cellc'), P("Internal review, reproducibility pack, format to venue.",'cell'), P("Submission",'cell')],
]
story.append(table(tl, [34*mm, 16*mm, 86*mm, 34*mm]))
story.append(P("Starting now (20 Jun 2026), a 14-week plan targets a <b>late-September / early-October</b> submission window "
               "&mdash; aligned with ECIR-style and winter conference / ACL-rolling-review deadlines (verify exact dates).", 'note'))

story.append(PageBreak())

# ===== 10. VENUES =====
story.append(P("10 &nbsp; Target Venues (ranked by fit &amp; realism)", 'h1'))
story.append(P("Always confirm the current call-for-papers and deadline on the official site; dates below are typical "
               "windows, not guarantees.", 'note'))
vn = [[P("Tier", 'cellw'), P("Venue", 'cellw'), P("Why it fits", 'cellw'), P("Typical window", 'cellw')],
 [P("Reach",'cellb'), P("SIGIR / EMNLP / ACL / NAACL (main or Findings)",'cell'), P("Top IR/NLP homes for RAG + retrieval; Findings is realistic.",'cell'), P("ARR rolling; SIGIR ~Jan",'cell')],
 [P("Strong fit",'cellb'), P("ECIR",'cell'), P("IR-focused, benchmark-friendly, student-accessible.",'cell'), P("Submissions ~Oct",'cell')],
 [P("Strong fit",'cellb'), P("CIKM",'cell'), P("Applied IR + KM; loves benchmarks &amp; systems.",'cell'), P("Abstracts ~May",'cell')],
 [P("Strong fit",'cellb'), P("COLING / *SEM / EACL",'cell'), P("Solid NLP venues; empirical work welcome.",'cell'), P("Varies",'cell')],
 [P("Workshops",'cellb'), P("RAG / KnowledgeNLP / FEVER / IR workshops at *ACL, SIGIR, NeurIPS",'cell'), P("Fast, friendly first-paper route; strong feedback.",'cell'), P("Co-located",'cell')],
 [P("Applied",'cellb'), P("IEEE Big Data / ICDM / regional IEEE conferences",'cell'), P("Good fit for empirical + system papers; accessible.",'cell'), P("Varies",'cell')],
]
story.append(table(vn, [20*mm, 52*mm, 66*mm, 32*mm]))
story.append(P("<b>Recommended path:</b> aim for <b>ECIR or CIKM</b> as the primary target (great fit for a "
               "benchmark+method IR paper), with a <b>RAG/IR workshop</b> as a fast fallback and *ACL Findings as the "
               "reach option once results are strong.", 'body'))

# ===== 11. ADDITIONAL LITERATURE =====
story.append(P("11 &nbsp; Literature Gap: Papers You Should Add", 'h1'))
story.append(P("Your 11 papers are a strong, current core but skew toward recent chunking methods. Reviewers will "
               "expect (a) foundational anchors, (b) the seminal chunking methods your work builds on/compares to, "
               "and (c) standard evaluation references. Add the items marked <b>Must</b> at minimum.", 'body'))

story.append(P("11.1 &nbsp; Foundational anchors (Must)", 'h3'))
la1 = [[P("Reference", 'cellw'), P("Why add it", 'cellw'), P("Priority", 'cellw')],
 [P("Lewis et al., 2020 &mdash; RAG for Knowledge-Intensive NLP",'cell'), P("The original RAG paper; mandatory citation.",'cell'), P("Must",'cellc')],
 [P("Karpukhin et al., 2020 &mdash; Dense Passage Retrieval (DPR)",'cell'), P("Foundational dense retrieval; chunk granularity context.",'cell'), P("Must",'cellc')],
 [P("Gao et al., 2023 &mdash; RAG for LLMs: A Survey",'cell'), P("Canonical survey to frame the field &amp; pipeline.",'cell'), P("Must",'cellc')],
 [P("Guu et al., 2020 &mdash; REALM",'cell'), P("Early retrieval-augmented LM; related-work depth.",'cell'), P("Nice",'cellc')],
]
story.append(table(la1, [78*mm, 74*mm, 18*mm]))

story.append(P("11.2 &nbsp; Seminal / recent chunking methods you must compare or cite (Must)", 'h3'))
la2 = [[P("Reference", 'cellw'), P("Why add it", 'cellw'), P("Priority", 'cellw')],
 [P("Chen et al., 2024 &mdash; Dense X Retrieval (proposition chunking)",'cell'), P("Proposition-level granularity &mdash; a key chunking baseline you currently miss.",'cell'), P("Must",'cellc')],
 [P("Sarthi et al., 2024 &mdash; RAPTOR",'cell'), P("Tree/recursive-summary chunking; pairs with your hierarchical baseline (#6).",'cell'), P("Must",'cellc')],
 [P("Günther et al., 2024 &mdash; Late Chunking (Jina)",'cell'), P("The original of a method #7 only evaluates; cite the source.",'cell'), P("Must",'cellc')],
 [P("Anthropic, 2024 &mdash; Contextual Retrieval",'cell'), P("Original of the other technique in #7; widely cited.",'cell'), P("Must",'cellc')],
 [P("Zhao et al., 2024 &mdash; Meta-Chunking",'cell'), P("Efficient logical-perception segmentation; very close to your theme.",'cell'), P("Must",'cellc')],
 [P("Zhong et al., 2024 &mdash; Mix-of-Granularity",'cell'), P("Adaptive granularity routing &mdash; your nearest neighbour; must position against.",'cell'), P("Must",'cellc')],
 [P("Duarte et al., 2024 &mdash; LumberChunker",'cell'), P("LLM-based dynamic segmentation; strong agentic baseline.",'cell'), P("Nice",'cellc')],
 [P("Smith et al., 2024 &mdash; ChunkRAG",'cell'), P("Chunk-level filtering; complementary view of chunk utility.",'cell'), P("Nice",'cellc')],
]
story.append(table(la2, [70*mm, 82*mm, 18*mm]))

story.append(P("11.3 &nbsp; Evaluation, embedders &amp; benchmarks (Must / Nice)", 'h3'))
la3 = [[P("Reference", 'cellw'), P("Why add it", 'cellw'), P("Priority", 'cellw')],
 [P("Es et al., 2023 &mdash; RAGAS",'cell'), P("Standard RAG eval (faithfulness, relevance) &mdash; you will use it.",'cell'), P("Must",'cellc')],
 [P("Thakur et al., 2021 &mdash; BEIR",'cell'), P("Standard zero-shot retrieval benchmark &amp; metrics framing.",'cell'), P("Must",'cellc')],
 [P("Muennighoff et al., 2023 &mdash; MTEB",'cell'), P("Embedding benchmark; justify embedder choice.",'cell'), P("Nice",'cellc')],
 [P("Saad-Falcon et al., 2024 &mdash; ARES",'cell'), P("Automated RAG evaluation; methodology support.",'cell'), P("Nice",'cellc')],
 [P("Reimers &amp; Gurevych, 2019 &mdash; Sentence-BERT",'cell'), P("Sentence embeddings underpinning semantic chunking.",'cell'), P("Nice",'cellc')],
 [P("Xiao et al., 2023 / Wang et al., 2022 &mdash; BGE / E5",'cell'), P("Cite whichever embedder you actually use.",'cell'), P("Must",'cellc')],
]
story.append(table(la3, [70*mm, 82*mm, 18*mm]))
story.append(Spacer(1,4))
story.append(boxed([P("Bottom line on literature", 'boxh'),
   P("Your core is good, but <b>add ~8 must-have references</b>: Lewis 2020, Karpukhin 2020, Gao 2023 (survey), "
     "Chen 2024 (propositions), Sarthi 2024 (RAPTOR), the Late-Chunking and Contextual-Retrieval originals, "
     "Meta-Chunking and Mix-of-Granularity (your closest competitors), plus RAGAS &amp; BEIR for evaluation. "
     "With these, the related-work section will look complete and credible to a top-venue reviewer.", 'box')], bg=LIGHT))

story.append(PageBreak())

# ===== 12. RISKS =====
story.append(P("12 &nbsp; Risk Register &amp; Mitigations", 'h1'))
rk = [[P("Risk", 'cellw'), P("Likelihood / Impact", 'cellw'), P("Mitigation", 'cellw')],
 [P("LeanChunk shows no clear quality win over fixed-size",'cellb'), P("Med / High",'cellc'),
  P("Frame the win as <b>cost-dominance over semantic</b> (same quality, far cheaper), not just accuracy; report boundary-agreement + cost study as standalone results; keep the cost-aware comparison as the fallback paper; show teacher (upper) vs fixed (lower) to expose headroom.",'cell')],
 [P("Compute/API budget too high",'cellb'), P("Med / Med",'cellc'),
  P("Teacher runs <b>once, offline</b>, on a subset to make silver labels; prefer a strong non-LLM semantic teacher to bound cost; cache embeddings; dataset subsets; one open LLM generator.",'cell')],
 [P("&lsquo;Yet another chunking paper&rsquo; perception",'cellb'), P("Med / High",'cellc'),
  P("Lead with cost-quality Pareto + reproducible benchmark; that framing is missing in prior work.",'cell')],
 [P("Reproducing competitors (AQACO/QASC)",'cellb'), P("High / Med",'cellc'),
  P("Re-implement faithfully; if infeasible, compare conceptually and state clearly.",'cell')],
 [P("Multimodal docs (P&amp;IDs, images) out of scope",'cellb'), P("Low / Low",'cellc'),
  P("Scope to text/tabular; cite #9; list multimodal as explicit future work.",'cell')],
 [P("LLM-judge noise in answer metrics",'cellb'), P("Med / Med",'cellc'),
  P("Use RAGAS + EM/F1 together; report agreement; multiple seeds + CIs.",'cell')],
]
story.append(table(rk, [56*mm, 24*mm, 90*mm]))

# ===== 13. NEXT STEPS =====
story.append(P("13 &nbsp; Immediate Next Steps", 'h1'))
story.append(numbered([
  "<b>Pick the teacher chunker</b> (the quality target to distil) and the <b>cheap-feature set</b> for LeanChunk; settle on a working name.",
  "<b>Freeze the experimental matrix</b>: 5&ndash;7 datasets (with 2 hold-out), embedder, retrievers, one generator LLM, fixed k; choose the <b>primary venue</b> (ECIR or CIKM).",
  "<b>Add the must-have references</b> from &sect;11 and draft Related Work (&sect;2).",
  "<b>Build the vertical slice</b>: one dataset end-to-end &mdash; teacher labels &rarr; LeanChunk classifier &rarr; retrieve/generate &rarr; quality + cost.",
  "<b>Run the pilot</b> to confirm the win condition (boundary-agreement &amp; cost-dominance) <i>before</i> scaling out.",
  "<b>Populate the empty <font face='Courier'>Datasets/</font> folder</b> and set up a public repo with a reproducibility README.",
], 'bullet'))
story.append(Spacer(1,6))
story.append(boxed([P("How I can help next", 'boxh'),
   bullets([
     "Turn this plan into a ready-to-edit paper skeleton (LaTeX/Overleaf or Word) with the section scaffold from &sect;8.",
     "Build the evaluation harness (chunkers + retrievers + metrics) and a cost logger.",
     "Draft the formal BibTeX for every reference in &sect;2 and &sect;11.",
     "Create the dataset-download + preprocessing scripts to fill the Datasets/ folder.",
   ])], bg=LIGHT2))
story.append(Spacer(1,8))
story.append(HRFlowable(width="100%", thickness=0.7, color=LINE))
story.append(P("Prepared as a working plan for the project &lsquo;Adaptive Chunking Strategies for Efficient "
               "Retrieval-Augmented Generation Systems&rsquo;. All venue dates are indicative &mdash; verify against "
               "official calls before committing.", 'foot'))

# ---------- build ----------
doc = SimpleDocTemplate(OUT, pagesize=A4,
                        leftMargin=20*mm, rightMargin=20*mm,
                        topMargin=22*mm, bottomMargin=18*mm,
                        title="Research & Publication Plan - Adaptive Chunking for Efficient RAG",
                        author="Md. Latifur Rahman Rafi")
doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print("WROTE", OUT)
