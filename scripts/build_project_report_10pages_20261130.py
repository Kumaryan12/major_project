"""Build the ten-page project synthesis from committed aggregate evidence.

This is document generation only: no downloads, model loading or training.
Run from the repository root with .venv/bin/python.
"""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import re
import subprocess

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Table, TableStyle, PageBreak, Spacer, Image
from reportlab.graphics.shapes import Drawing, Rect, Line, Polygon, String

from comprehensive_report_studies import STUDY_GROUPS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'output/pdf/mi_project_complete_report_10pages_20261130.pdf'
RECEIPT = OUTPUT.with_suffix('.build.json')
BUILD = ROOT/'tmp/pdfs/project_report_10pages_20261130'
SNAPSHOT = '3936bbb7'
W, H = A4
M = 0.64*inch
WIDTH = W-2*M
HEIGHT = H-1.30*inch
STORY = []
SOURCES = {}
STUDIES = {i+1:s for i,s in enumerate(s for g in STUDY_GROUPS for s in g['studies'])}
COVERED = []


def source(path):
    if path not in SOURCES:
        raw = subprocess.check_output(['git','show',f'{SNAPSHOT}:{path}'],cwd=ROOT)
        SOURCES[path] = hashlib.sha256(raw).hexdigest()
    return f'https://github.com/Kumaryan12/major_project/blob/{SNAPSHOT}/{path}'


def fmt(text):
    text = str(text).replace('\u2013','-').replace('\u2014','-').replace('\u2212','-').replace('\u2011','-')
    return re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',html.escape(text))


def link(label,path):
    return f'<link href="{html.escape(source(path),quote=True)}" color="black"><u>{fmt(label)}</u></link>'


def P(text,style='body',raw=False):
    return Paragraph(text if raw else fmt(text),STYLES[style])


def para(text):
    STORY.append(P(text))


def heading(text):
    STORY.append(P(text,'h2'))


def page(n,title,kicker=None):
    if STORY:
        STORY.append(PageBreak())
    p=P(f'{n}. {title}','h1')
    p._section=(n,title)
    STORY.append(p)
    if kicker:
        STORY.append(P(kicker,'small'))


def evidence(items):
    STORY.append(P('Evidence: '+'; '.join(link(label,path) for label,path in items)+'.','small',raw=True))


def table(headers,rows,widths=None):
    if widths is None:
        widths=[WIDTH/len(headers)]*len(headers)
    cells=[[P(x,'th') for x in headers]]
    for row in rows:
        cells.append([P(x,'td',raw=True) for x in row])
    t=Table(cells,colWidths=widths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6e6e6')),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f8f8f8')]),
        ('GRID',(0,0),(-1,-1),.3,colors.HexColor('#c6c6c6')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
    ]))
    STORY.extend([t,Spacer(1,7)])


def study_table(rows):
    parsed=[]
    for n,label,method,result in rows:
        assert n in STUDIES and n not in COVERED,n
        COVERED.append(n)
        parsed.append([link(f'S{n:02d} {label}',STUDIES[n]['report']),fmt(method),fmt(result)])
    table(['Study / implemented idea','Design and matched control','Main recorded result'],parsed,[117,174,WIDTH-291])


def diagram(kind):
    d=Drawing(WIDTH,90)
    labels = ([['Measured XYZ','Raw and denoised'],['Beat / record','Waveform or tensor'],['Training patients','Fit and inner select'],['Held-out person','Six-class output']]
              if kind=='pipeline' else
              [['Raw R','Measured signal'],['Denoised D','Retained waveform'],['Median M','Same recording'],['Residual views','D - M and R - D']])
    bw=(WIDTH-42)/4
    for i,lines in enumerate(labels):
        x=i*(bw+14)
        d.add(Rect(x,29,bw,44,fillColor=colors.HexColor('#f4f4f4'),strokeColor=colors.HexColor('#555555'),strokeWidth=.6))
        for j,line in enumerate(lines):
            d.add(String(x+bw/2,56-j*13,line,fontName='ReportTimes',fontSize=9.8,textAnchor='middle'))
        if i<3 and kind=='pipeline':
            d.add(Line(x+bw,51,x+bw+10,51,strokeWidth=.7))
            d.add(Polygon([x+bw+14,51,x+bw+9,54,x+bw+9,48],fillColor=colors.black,strokeColor=None))
    caption=('All beats and visits from one patient stay in the same outer fold.' if kind=='pipeline'
             else 'R = D + (R - D); D = M + (D - M). Reconstruction is not proof of clinical relevance.')
    d.add(String(WIDTH/2,9,caption,fontName='ReportTimes',fontSize=9.5,textAnchor='middle'))
    STORY.extend([d,Spacer(1,5)])


def contrasts():
    # Scientific figure drawn directly as vector geometry from saved aggregates.
    vals=[('Combined convolution - DCT',.138485,.047546,.228367),
          ('Supervised transfer - scratch',.034625,-.046511,.113800),
          ('Subtype graph - ridge',.007158,-.012932,.028282),
          ('Nonlinear - selected linear',-.019441,-.048244,.005086)]
    d=Drawing(WIDTH,161);x0=190;x1=WIDTH-18;lo=-.1;hi=.25
    def x(v):return x0+(v-lo)/(hi-lo)*(x1-x0)
    d.add(Line(x(0),29,x(0),150,strokeColor=colors.HexColor('#999999'),strokeWidth=.6))
    for i,(label,v,l,h) in enumerate(vals):
        y=139-i*27
        d.add(String(x0-10,y-3,label,fontName='ReportTimes',fontSize=10.1,textAnchor='end'))
        d.add(Line(x(l),y,x(h),y,strokeWidth=1,strokeColor=colors.black))
        for z in [l,h]:d.add(Line(x(z),y-3,x(z),y+3,strokeWidth=.8))
        d.add(Rect(x(v)-2.3,y-2.3,4.6,4.6,fillColor=colors.black,strokeColor=None))
    d.add(Line(x0,29,x1,29,strokeWidth=.5))
    for tick in [-.1,0,.1,.2]:
        d.add(Line(x(tick),29,x(tick),25,strokeWidth=.5))
        d.add(String(x(tick),12,f'{tick:+.2f}',fontName='ReportTimes',fontSize=9.2,textAnchor='middle'))
    STORY.append(d)
    STORY.append(P('Selected matched ensemble contrasts: macro-F1 differences and descriptive paired 95% patient intervals. Each row uses its own control; this is not a meta-analysis.','small'))


class Doc(BaseDocTemplate):
    def __init__(self):
        super().__init__(str(OUTPUT),pagesize=A4,leftMargin=M,rightMargin=M,topMargin=.65*inch,bottomMargin=.65*inch,
            title='Patient-Independent MI Localization: Complete Project Report',author='Aryan Kumar and Kunal Maka',
            subject='Ten-page implementation and research summary; prepared 30 November 2026, recorded evidence through 19 November 2026')
        frame=Frame(M,.65*inch,WIDTH,HEIGHT,id='main',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        self.addPageTemplates(PageTemplate(id='main',frames=frame,onPage=self.decorate))
        self.sections={}
    def decorate(self,canvas,doc):
        canvas.saveState();canvas.setFont('ReportTimes',9)
        canvas.setFillColor(colors.HexColor('#444444'))
        canvas.drawString(M,H-.36*inch,'Patient-independent myocardial infarction localization | Project report')
        canvas.setLineWidth(.4);canvas.line(M,H-.44*inch,W-M,H-.44*inch)
        canvas.setFont('ReportTimes',10);canvas.drawCentredString(W/2,.32*inch,f'{doc.page}')
        canvas.restoreState()
    def afterFlowable(self,flowable):
        if hasattr(flowable,'_section'):
            n,title=flowable._section;self.sections[n]={'title':title,'page':self.page}
            self.canv.bookmarkPage(f'section{n}');self.canv.addOutlineEntry(title,f'section{n}',0)


def setup():
    BUILD.mkdir(parents=True,exist_ok=True);OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    fontdir=Path('/System/Library/Fonts/Supplemental')
    for name,file in [('ReportTimes','Times New Roman.ttf'),('ReportTimes-Bold','Times New Roman Bold.ttf'),('ReportTimes-Italic','Times New Roman Italic.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fontdir/file)))
    pdfmetrics.registerFontFamily('ReportTimes',normal='ReportTimes',bold='ReportTimes-Bold',italic='ReportTimes-Italic',boldItalic='ReportTimes-Bold')
    global STYLES
    STYLES={
        'title':ParagraphStyle('title',fontName='ReportTimes-Bold',fontSize=20,leading=24,spaceAfter=10,alignment=TA_CENTER),
        'byline':ParagraphStyle('byline',fontName='ReportTimes',fontSize=10.5,leading=14,spaceAfter=9,alignment=TA_CENTER),
        'h1':ParagraphStyle('h1',fontName='ReportTimes-Bold',fontSize=16,leading=19,spaceAfter=10,keepWithNext=True),
        'h2':ParagraphStyle('h2',fontName='ReportTimes-Bold',fontSize=11.7,leading=14.2,spaceBefore=7,spaceAfter=5,keepWithNext=True),
        'body':ParagraphStyle('body',fontName='ReportTimes',fontSize=10.7,leading=13.6,spaceAfter=7,allowWidows=0,allowOrphans=0),
        'small':ParagraphStyle('small',fontName='ReportTimes',fontSize=9.6,leading=12.1,spaceAfter=7),
        'td':ParagraphStyle('td',fontName='ReportTimes',fontSize=9.7,leading=11.9),
        'th':ParagraphStyle('th',fontName='ReportTimes-Bold',fontSize=9.8,leading=12),
    }


def build():
    setup()
    page(1,'Project overview and current position')
    STORY.append(P('Patient-Independent Localization of Myocardial Infarction from Vectorcardiographic Signals Using Tensor Decomposition and Machine Learning','title'))
    STORY.append(P('Aryan Kumar (23ECE1006) and Kunal Maka (23ECE1017)<br/>Guide: Dr Shivnarayan Patidar | ECE Department, NIT Goa<br/>Prepared 30 November 2026 | Latest recorded completed studies: 19 November 2026','byline',raw=True))
    heading('Purpose and scope')
    para('The project began with an end-to-end implementation of Zhang et al. and developed into a patient-disjoint research pipeline for localizing MI from measured Frank X, Y and Z signals. This ten-page report covers the original reproduction, the October presentation baseline, all 55 investigations catalogued in the detailed report, additional diagnostics, data-source work and engineering deliverables. It condenses results; linked primary reports retain every declared arm, fold and seed.')
    para('The principal completed all-record development results are **0.603374 patient macro F1** for an inner-selected linear convolution ensemble and **0.601801** for a fixed-eight-epoch waveform ensemble. These are separate procedures. The desired 0.80-0.90 has not been achieved. Repeated use of PTB makes these development results, with no established state-of-the-art or clinical-validity claim.')
    table(['Target label','Meaning','Patients'],[[fmt(a),fmt(b),str(c)] for a,b,c in [
        ('AMI','Anterior myocardial infarction',17),('ALMI','Anterolateral MI',16),('ASMI','Anteroseptal MI',27),
        ('IMI','Inferior MI',29),('ILMI','Inferolateral MI',23),('HC','Retained healthy controls',52)]],[60,WIDTH-120,60])
    para('The fixed target cohort contains **164 patients, 391 recordings and 55,863 beats**. Measured XYZ is sampled at 1,000 Hz; each original beat contains 651 samples, from R-250 to R+400 ms. AMI means anterior in this project, not a generic acute-MI label. Source-dataset labels are not automatically equivalent to these six classes.')
    diagram('pipeline')
    evidence([('Project handoff','docs/CODEX_HANDOFF.md'),('Fixed patient folds','configs/patient_folds.csv')])

    page(2,'Paper reproduction, baseline and evaluation')
    heading('What was implemented first')
    para('The reproduction includes PTB/WFDB intake, label and signal selection, full-record wavelet denoising, Pan-Tompkins-style R detection, beat extraction, wavelet-Tucker features, tree classification and evaluation. The initial cohort retained 178 patients, 425 records and 60,507 beats, compared with 60,527 reported in the paper. This small count mismatch remains disclosed; unpublished peak annotations were unavailable.')
    para('For the paper representation, the original XYZ beat and reconstructed bior6.8 detail bands D3-D9 make a tensor with 3 leads by 651 time samples by 8 slices. Only the time mode is compressed to rank 3 using truncated SVD, producing a 3 by 3 by 8 core and 72 features. SVD signs and column-major vectorization are fixed. A 500-tree bootstrap random forest is the implementation analogue of MATLAB TreeBagger.')
    table(['Evaluation / early procedure','Recorded outcome','Interpretation'],[
        ['Original paper: normal plus 11 MI categories','99.80% reported accuracy','Published beat-classification task.'],
        ['Reproduction: random-beat 12-class split','99.136% beat accuracy; macro F1 about 0.991','Beats from a patient can occur in both partitions.'],
        ['Grouped-patient 12-class reproduction','41.385% beat accuracy; beat macro F1 0.1908','Different unit and class set from the six-class endpoint.'],
        ['Six-class patient benchmark','XGBoost 0.4027; RF 0.3797; SVM 0.3661','Healthy-only patient macro F1: 0.0802.'],
        ['October feature development','Exploratory statistics 0.464; nested rerun about 0.487','Wavelet statistics outperformed Tucker features under the tested procedures.'],
        ['Early strict PTB-to-PTB-XL test','Patient macro F1 about 0.242','External generalization was not solved.'],
        ['Paired acquisition-domain comparison','Measured-to-measured 0.469; measured-to-derived 0.422; derived-to-derived 0.467','Domain mismatch matters but does not explain every error.'],
    ],[154,164,WIDTH-318])
    heading('Scientific evaluation contract')
    para('Use ten fixed outer patient folds and, in most later studies, three inner patient folds. Every beat and recording from a person stays together. Scaling, feature ranking, reference libraries, learned encoders, stopping, hyperparameters and combinations must belong to the correct training partition. Outer labels never choose epochs, seeds, feature budgets, thresholds or class routes.')
    para('For class c, F1(c) = 2TP(c) / [2TP(c) + FP(c) + FN(c)]; the primary score is the arithmetic mean over six classes after making one decision per patient. Micro F1 equals accuracy here. Beat-based neural models generally average beat probabilities; feature models often pool within recordings and then across recordings. These aggregation policies must be stated.')
    para('**Reading the following tables:** M = mean of complete per-seed patient macro F1 scores; E = F1 after equal probability ensembling; 1s = a single-seed study. These quantities are not interchangeable. Most later runs retain seeds 42/123/2026. Intervals are descriptive paired patient-bootstrap intervals conditional on saved predictions; they do not correct for repeated development, overlapping training folds or all sources of uncertainty. Study names link to original reports.')
    evidence([('Reproduction','RESULTS.md'),('Paper configuration','configs/paper.yaml'),('Tensor implementation','src/mi_localization/features.py'),('Patient benchmark','BENCHMARK_RESULTS.md'),('Ablations','ABLATION_RESULTS.md'),('External test','EXTERNAL_RESULTS.md'),('Domain study','DOMAIN_SHIFT_RESULTS.md')])

    page(3,'Waveform models and training experiments', 'S01-S09: actual training and verification; historical controls are distinguished from matched controls.')
    para('A compact temporal ResNet replaced a purely engineered bottleneck with learned morphology. Three-channel convolutions and residual widths 16/32/64 use GroupNorm and GELU; four pooled temporal bins give 256 features, mapped to a 64-feature embedding and six-class head. Class/patient-balanced sampling and training-only normalization address unequal beat counts.')
    study_table([
        (1,'ResNet and statistics fusion','Direct XYZ encoder; optional 32-feature statistics branch.','1s waveform 0.586; fusion 0.584. Initial favorable seed required replication.'),
        (2,'Three-seed repeatability','Same waveform recipe and frozen patient folds.','Seeds 0.586/0.557/0.507; M 0.550, seed SD 0.040. Not E.'),
        (3,'Patient bags and learned Tucker','Unordered 16-beat bags; mean, attention, scale and factor controls.','1s reference 0.586; mean 0.522; attention 0.443; scales 0.480; Tucker 0.507.'),
        (4,'Cross-patient contrastive loss','Supervised contrastive term; identical two-patient/class CE sampler.','M CE 0.479; contrastive 0.516. Difference +0.037, interval includes zero.'),
        (5,'Patient-diverse contrastive batches','Eight patients/class, two beats each; matched CE exposure.','M CE 0.531; contrastive 0.515. Earlier positive direction did not persist.'),
        (6,'Raw versus denoised','Original R positions and matching training draws; separate training scalers.','M denoised 0.550; raw 0.521. No demonstrated raw-input gain.'),
        (7,'Longer waveform context','1,001 versus 651 samples; unchanged central beat and model capacity.','M short 0.550; long 0.538. Extra temporal samples did not establish a gain.'),
        (8,'Regularization and augmentation','Inner choice among dropout/decay/smoothing and mild XYZ gain/noise.','M baseline and selected about 0.550. No primary score increase.'),
        (9,'Regional descriptor auxiliary loss','Anterior/inferior/lateral/septal tags derived from existing class names.','M CE 0.550; auxiliary 0.538. These tags add no independent clinical evidence.'),
    ])
    heading('Additional completed diagnostics')
    para('A read-only error review found 35 patients misclassified across all three selected-model seeds; this is not proof that their labels are wrong. A 480-fit training-size study kept the same held-out patients while increasing mean training counts 39.0, 75.3, 113.3 and 147.6. Corresponding M scores were 0.407, 0.436, 0.472 and 0.550; training resubstitution was 1.000, 0.991, 0.986 and 0.970. More patients helped under this recipe, but the curve cannot forecast a sample size for 0.80.')
    para('The historical M improvement from October about 0.487 to 0.550 is real completed development work, about +0.063. Later E scores near 0.60 describe different predictors. Neither the strongest seed nor a stronger ensemble should replace the original three-seed mean retrospectively.')
    para('Here, CE denotes cross-entropy classification loss. A ResNet learns residual corrections through shortcut connections. Attention learns pooling weights over beats; it is not, by itself, a validated explanation of physiology. SD is standard deviation across the declared training seeds.')
    evidence([('Neural error audit','results/neural_diagnostics_v1/REPORT.md'),('Training-size study','results/neural_learning_curve_v1/complete/REPORT.md')])

    page(4,'Tensor construction and engineered representations', 'S10-S18 and S41-S43: information-preserving construction, physical features, reference models and timing controls.')
    diagram('views')
    para('The five-view bank combines raw, denoised, recording-median and residual signals with XYZ and five additive wavelet bands: conceptually beat x view x lead x band x time. It preserves signed orientation and amplitude. Larger tensors and lower reconstruction error are construction properties, not automatically better subtype information.')
    study_table([
        (10,'Five-view construction audit','All 55,863 beats; additive wavelet reconstruction in bounded chunks.','Max reconstruction error about 6.40e-12 mV; finite features. No classifier score.'),
        (11,'Feature-family screen','660 training-only probes; morphology/multiscale/relation families and budgets.','Screen completed; no outer classifier performance result or universal winning family.'),
        (12,'Compression refinement','Higher DCT ranks, native-wavelet features and matched linear/tree learners.','Legacy/refined: linear 0.498/0.425; tree 0.420/0.452. Fidelity did not ensure better F1.'),
        (13,'Bootstrap feature consensus','Training-only stability selection; ordinary and semantic-group resampling.','Tree 0.420 to 0.513; paired interval [+0.027,+0.158]. Grouped tree 0.357.'),
        (14,'Frozen TabPFN readout','Local pretrained tabular inference on selected tensor features; prior control.','PFN 0.542 versus matched XGBoost 0.513; uncertain difference. Corrected PFN 0.498.'),
        (15,'Correlation/covariance tensor','Shared training-only relation basis plus fixed statistics; sepsis-paper adaptation.','Covariance 0.470 versus statistics 0.469; correlation 0.413. No established gain.'),
        (16,'VCG geometry and phase','Signed loop geometry; fixed versus adaptive R-relative windows.','Adaptive linear 0.467 versus 0.445, uncertain. Strict phase acceptance only 23.2% of beats.'),
        (17,'Healthy-reference deviations','Disjoint training HC references; matched morphology and mixed references.','M healthy 0.479 versus morphology ensemble mean 0.499; mixed 0.463. No gain.'),
        (18,'Within-beat signatures','Signed areas, endpoint polynomials and order-2/order-3 path signatures.','M morphology 0.515; areas 0.497; endpoints 0.513; signatures 0.480/0.508.'),
        (41,'Subtype graph penalty','Same frozen convolution features; clinical-name graph versus relabeled graph; HC isolated.','E ridge 0.584266; graph 0.591424; relabeled 0.582026. Gain +0.007158 remains uncertain.'),
        (42,'Local timing feasibility','Disjoint same-record templates; shift recovery and shape-only negative controls.','20/8/16 of 164 patients supported post-R windows; required 33. No classifier fit; tensor deferred.'),
        (43,'Signed lag-direction tensor','Four windows/four delays; symmetric, magnitude and sign-scrambled controls.','E baseline 0.584266; magnitude 0.517919; scrambled 0.546633; signed 0.531364. No gain.'),
    ])
    para('The timing audit recovered accepted injected shifts within 2 ms, but shape-only controls created apparent shifts in 9.5-18.2% of templates. Such offsets cannot be presented as clinical timings. The older multiview neural sweep remains paused; its feature-bank audit is completed work, not a completed neural result.')

    page(5,'Heartbeat chronology, aggregation and combinations', 'S19-S24 and S44-S46: matched tests of cross-beat context, patient loss and subtype decision structure.')
    para('Chronology used real consecutive beats within a recording, not separate visits treated as adjacent heartbeats. RR is the interval between consecutive R peaks; GRU denotes the gated recurrent unit used for sequence context. Inner validation chose among 4/8/16-beat windows; ordered and shuffled controls shared the symmetrically selected length. Complete beat/RR pairs were shuffled, preserving beat content and timing attachment. This asks whether order helps beyond the same input set.')
    study_table([
        (19,'Nested length and RR study','Mean, ordered/no-RR, ordered/RR and shuffled/RR; matched exposure.','M 0.485/0.509/0.524/0.533 respectively. Ordered minus shuffled -0.008 [-0.057,+0.039].'),
        (20,'Sequence/ResNet diagnostic','Replayed 1,200 corresponding normalizers, errors and stopping histories.','Normalizers matched; equal-record M stayed about 0.550. No obvious epoch-cap failure.'),
        (21,'Direct beat plus gated context','Six arms retain a 64-feature beat head; GRU adds a gated logit correction.','M beat-only 0.551; ordered+auxiliary 0.539. No demonstrated mean-member gain.'),
        (22,'Uniform seed ensembles','Separate post-hoc inference analysis: all three seeds, all six arms, zero fitting.','E ordered+auxiliary 0.584570 versus beat-only 0.545112; +0.039458 [-0.034767,+0.112701].'),
        (23,'Neural-tensor fusion','Frozen component probabilities; 50/50 and inner-selected scalar blend.','E neural 0.584570; tensor 0.542418; equal 0.542530; selected 0.583052. No gain.'),
        (24,'Staged context learning','Morphology teacher, continued/joint/frozen/shuffled adaptation; exact partitions.','E morphology 0.545112; continued 0.549550; joint 0.559042; frozen 0.563539; shuffled 0.565056.'),
        (44,'Patient-probability loss','Beat CE, pooled patient CE and hybrid; matched eight-beat patient bags.','E 0.510134/0.469596/0.460082. Grouped sampler differs from historical waveform reference.'),
        (45,'R-relative convolution pooling','Whole-beat versus aligned and shuffled phase slots with intact base features.','E baseline 0.584266; whole 0.567233; shuffled 0.577459; aligned 0.577238. No alignment benefit.'),
        (46,'Detection then subtype','Probabilistic MI-versus-HC head times conditional five-subtype probabilities.','E flat 0.562819; hierarchy 0.586828; +0.024010 [-0.001207,+0.056060], uncertain.'),
    ])
    heading('What these controls established')
    para('The chronology study completed 1,200 fits and 120 outer restorations; the direct/context study completed 720 fits and 180 outer restorations; staged training restored 600 phase checkpoints. Inner length choices 18/11/1 for 4/8/16 are overlapping training decisions, not proof that four beats is universally best. Staged selection used zero adaptation updates in 82/120 outer adaptations, showing that the stopping rule often rejected extra training.')
    para('The positive post-hoc ensemble point does not overturn the unfavorable source M comparison or demonstrate an ordering mechanism. No component, seed subset, class route or fusion weight was fitted on pooled outer outcomes. The proposed adaptive fusion gate was deferred when simple fusion failed to improve the matched reference.')

    page(6,'Random convolutions and beat-distribution tensors', 'S25-S31: richer fixed features, information retained across beats, and matched linear/nonlinear readouts.')
    para('The random-convolution bank encodes the coordinate median waveform of each recording. MultiRocket-style pooled convolution responses and experimental multivariate HYDRA features provide a combined 3,584-column representation. DCT means discrete cosine transform, the compact morphology control; PFN refers to the pretrained tabular classifier. Training-only standardization and class-balanced ridge select alpha in inner patient folds. These fixed transforms are not neural encoders trained end to end. Implementation conventions and HYDRA GPL attribution are preserved.')
    study_table([
        (25,'Random convolution bank','Same recording medians; DCT, MultiRocket-style, HYDRA and combined ridge arms.','E 0.445781/0.561442/0.548100/0.584266. Combined minus DCT +0.138485 [+0.047546,+0.228367].'),
        (26,'Convolution selection + PFN','Nested bootstrap selection of 32/64 columns; ridge/PFN share candidate masks.','E full ridge 0.584266; selected ridge 0.544036; PFN 0.530966. AMI F1 0.345 to 0.080.'),
        (27,'Physical distribution tensor','Every beat encoded; matched 720-column median/mean/moments/quantile controls.','E 0.434441/0.463013/0.475709/0.487114. Quantile-minus-moments +0.011405, uncertain.'),
        (28,'Intact-base distributions','Keep all 3,584 base columns; append 144 mean/spread/quantile columns.','E base 0.584266; mean 0.581913; spread 0.594098; quantiles 0.589485. No positive quantile effect.'),
        (29,'Linear versus nonlinear kernels','Shared inner-selected representation for both families; fixed arms also retained.','E selected linear 0.603374; nonlinear 0.583933. Nonlinear minus linear -0.019441 [-0.048244,+0.005086].'),
        (30,'Learned distribution features','Frozen exact-partition morphology teachers; 64-feature embeddings and fixed projections.','E base 0.584266; mean 0.554973; spread 0.547867; quantiles 0.580895. No gain over base.'),
        (31,'Frozen-score corrections','Baseline scores fixed; nested additive ridge corrections using spread/quantiles.','All four final E scores and all 164 labels exactly match baseline 0.584266. Correction can switch off.'),
    ])
    heading('How the tensors preserve variability')
    para('Distribution construction replaces a recording median as the only summary with an axis structure such as recording x R-relative window x feature projection x quantile. Equal-patient/record/beat training statistics prevent heavily recorded patients from dominating scales. Sixteen fixed projection directions and nine quantiles, or matched moment summaries, distinguish typical morphology from spread and tails. A moment basis is a control, not an assertion that cardiac physiology is Gaussian.')
    para('All-beat replay was required for the distribution studies; the kernel comparison restored 2,400 classifiers, 480 kernel contexts and shared representation selections without new waveform extraction. The higher 0.603374 point belongs to selected **linear** readouts, not to the nonlinear method. In intact-base spread pooling, E increased slightly while every matched member score decreased; ensemble and member conclusions must remain separate. Learned distribution teachers retain a disclosed inherited inner-validation stopping dependency.')
    para('A further saved-prediction check averaged all four linear readouts equally: E 0.586053 versus selector 0.603374, difference -0.017321 [-0.042859,+0.005133]. It used zero new fits and did not demonstrate a gain. These results support richer fixed features over the matched DCT control, while leaving most more elaborate pooling benefits unresolved.')
    evidence([('Fixed readout averaging','results/convolution_readout_average_v1/REPORT.md')])

    page(7,'Source learning, extra supervision and transfer', 'S32-S40: measured XYZ remains primary; ECG-assisted training and ECG-plus-VCG inference are separate extensions.')
    para('The source programme audited native labels, training/validation splits, compatible leads, waveform quality and recording overlap before transfer. AP means average precision; OMI is the source occlusion-MI task. An encoder can learn a source task well without improving six-class localization: source AP, vessel F1 and target macro F1 are different endpoints. No copy-screen result establishes that patient identities are independent across databases.')
    study_table([
        (32,'Masked PTB-XL pretraining','ECG-derived XYZ reconstruction on 1,024 training patients; encoder transfer.','Target M scratch 0.553; pretrained 0.520. Bounded recipe did not establish a gain.'),
        (33,'Native source supervision','4,096 training patients/5,063 visits; 1,942 validation patients/2,183 visits; 28 heads.','Two source AP scores 0.317456/0.317306 versus constant 0.037470. These are not target F1.'),
        (34,'Matched supervised transfer','Scratch versus two fixed source objectives; 630 target fits and 90 outer models.','Target E scratch 0.538736; certain 0.573361; sensitivity 0.549364. Primary +0.034625 [-0.046511,+0.113800].'),
        (35,'Extra native measured XYZ','124 additional patients, 156 records, 17,573 beats; reconstruction pretraining.','Target E scratch 0.601801; target-only pretraining 0.454298; expanded 0.518364. Below scratch.'),
        (36,'Paired ECG teacher','Correct versus shuffled ECG/XYZ pairs; inference uses measured XYZ only.','E scratch 0.601801; shuffled 0.529345; paired 0.564293. Pairing contrast uncertain.'),
        (37,'ECG + VCG at inference','ECG-only, twin, additive and bilinear fusion; matched waveform encoders.','M VCG 0.550; ECG 0.509; twin 0.511; additive 0.536; bilinear 0.534. No gain.'),
        (38,'ACS occlusion / artery labels','Audit 2,278 patients/2,481 records; OMI versus OMI-plus-artery pretraining.','Target E scratch 0.601801; OMI 0.570389; artery 0.580730. No demonstrated benefit.'),
        (39,'STAFF III paired ischemia','60 source patients, 45/15 split; before/during occlusion mean versus change.','Source vessel F1 change 0.772339; target E mean 0.555118, change 0.539589, scratch 0.601801.'),
        (40,'Native partial region mentions','13 outside-target patients/4,215 beats; positive-only tags and matched shuffle.','E scratch 0.601801; descriptors 0.592327; shuffle 0.568947; true 0.575887. No gain.'),
    ])
    heading('Audits and annotation boundaries')
    para('The native PTB-XL feasibility audit retained distinct maximum-likelihood, intermediate, unknown-zero and unlisted annotation states; fold 10 was excluded before label or waveform reads. Unlisted-as-negative in the pilot was a disclosed convention, not adjudicated clinical absence. Both source objectives trained 15 epochs and selected epoch 13 on common source validation.')
    para('The expanded recording screen covered 7,246 source versus 391 target recordings, 57,968 retrieved continuous comparisons and 20 known-copy controls, with no flagged copy candidate. Separate native-XYZ, ACS and STAFF screens also ran their controls. Transfer used fresh six-class heads and target-training-only normalization; all declared source objectives and target seeds were kept. Successful source learning and copy checks did not resolve label equivalence, patient identity or target generalization.')
    evidence([('Native source feasibility','results/supervised_source_audit_v1/REPORT.md'),('Expanded recording screen','results/supervised_source_overlap_v1/REPORT.md')])

    page(8,'Recording-level evidence and the latest readouts', 'S47-S55: the all-record endpoint and earliest-record endpoint remain separate throughout.')
    study_table([
        (47,'Convolution/waveform error overlap','Replayed frozen predictions; fixed equal blend, no learned routing.','E convolution 0.603374; waveform 0.601801; blend 0.582209. Both correct 93; both wrong 36.'),
        (48,'Earliest archived record','Same 145 dated patients with unique earliest recording; no refitting.','All records 0.586275; earliest 0.515049. Difference -0.071226 [-0.146981,+0.003561].'),
        (49,'Matched beat-count study','79 patients; 256 draws, matched 64-beat budgets; earliest/later/mixed.','Expected-count F1 0.461602/0.557485/0.546457. Later-minus-earliest interval includes zero.'),
        (50,'Quality and timing audit','Re-decoded 158 paired records; drift, ADC rails, detector and date proxies.','No rail hits. Drift difference -0.03120 mV; drift-versus-correctness rho -0.022. Gap unexplained.'),
        (51,'Later-to-earliest distillation','30 cross-fitted teachers, 90 students; correct versus same-class shuffled donors.','145-patient E supervised 0.521335; paired 0.523769; shuffled 0.502072. Paired gain uncertain.'),
        (52,'8/16/32-epoch duration','120 trajectories/360 checkpoints; inner-only duration choice and fixed controls.','145-patient E 8: 0.521335; 16: 0.552757; 32: 0.516732; selected: 0.509127.'),
        (53,'Earliest-record convolutions','Same selected recording and folds; DCT/combined features versus waveform.','145-patient E combined 0.478122; DCT 0.461037; waveform 0.521335. No gain.'),
        (54,'Frozen patient readouts','Exact-partition encoder; original head, mean logits, ridge on 64 or 256 features.','145-patient E 0.521335/0.517351/0.535691/0.501020. More temporal features did not help.'),
        (55,'Centroid / Mahalanobis heads','Same 64-feature embeddings; training-only shared covariance shrinkage; zero encoder updates.','145-patient E ridge 0.535691; centroid 0.507770; Mahalanobis 0.507181. No covariance gain.'),
    ])
    heading('What changed in the question being evaluated')
    para('Among 93 multi-record patients, 57 received different record-level model predictions in the research audit. This does not establish inconsistent clinical diagnoses. On the same 145 eligible patients, an earliest-only prediction uses less archived information than an all-record prediction. Earliest archived does not necessarily mean first clinical presentation. Thirteen patients had tied earliest dates and six had missing/invalid dates; the additional 164-patient sensitivity selects one recording each and is not an all-record result.')
    para('The latest distance-head result completed on 19 November: 420 new heads, 210 source ridge restorations, 120 feature contexts and 104 identity controls replayed; 1,444 source files were unchanged. Mahalanobis-minus-ridge was -0.028510 [-0.088700,+0.031304]. Its AMI F1 fell from 0.4286 to 0.2963. In the 164-patient one-selected-record sensitivity, ridge/centroid/Mahalanobis E were 0.546530/0.520508/0.519400. The all-record 0.60 references remain separate.')
    para('Training longer did lower mean training loss from 0.358157 at epoch 8 to 0.044369 at epoch 32 without improving the selected held-out procedure. Blinded review packets and a 24-pair matched review design were prepared; independent clinical assessment is still pending. These audits do not justify deleting hard patients or replacing their labels.')
    evidence([('Research/endpoint audit','docs/patient_independent_research_audit.md')])

    page(9,'What improved, remaining errors and data options')
    para('Relative to the first six-class Tucker/XGBoost result 0.4027 and the October nested-statistics result about 0.487, later complete all-record procedures reached about 0.60. This is substantial historical development, but the methods, selection rules and seed aggregation differ. It is not a chain of isolated causal gains or independent confirmation. The strongest matched representation contrast is combined convolution versus its DCT control; most other apparent gains have intervals spanning zero.')
    contrasts()
    table(['Class F1 / patients','AMI / 17','ALMI / 16','ASMI / 27','IMI / 29','ILMI / 23','HC / 52'],[
        ['Convolution E','0.345','0.500','0.633','0.613','0.605','0.925'],
        ['Waveform E','0.529','0.429','0.643','0.536','0.596','0.879'],
    ],[107]+[(WIDTH-107)/6]*6)
    para('The convolution model correctly classifies 112/164 patients: 44 errors exchange MI subtypes, five classify MI as HC and three classify HC as MI. Waveform correctly classifies 109/164; 42 of its errors exchange MI subtypes. Convolution-only and waveform-only successes number 19 and 16. Their complementarity did not make a fixed blend better; choosing between them using the true label would be an oracle diagnostic, not a usable model. The evidence does not identify data, tensor or classifier as the sole cause.')
    heading('Additional data: reviewed opportunities, not new target patients')
    table(['Source / reviewed size','Completed work and remaining relevance'],[
        ['Shandong ECG: 2.28-GB archive','Metadata/dictionary only downloaded: about 1 MB; 25,770 records/24,666 patients, 242 with MI statements. Mostly old MI; no direct ALMI/ILMI mapping; no waveforms trained.'],
        ['MIMIC-IV-ECG: 33.8-GB ZIP / 90.4-GB extracted','About 800,000 ECGs from 160,000 patients; diversity/weak-supervision option, not a direct measured-Frank six-class cohort. Begin with a capped metadata and signal audit.'],
        ['MedalCare-XL: 9.32-GB ZIP','16,900 synthetic ECGs; artery-by-transmurality labels differ. Controlled simulation transfer proposed; matched anatomy pairs still require verification.'],
        ['LUDB: 13.8-MB ZIP','200 ECGs with manual boundaries; practical delineation source, not a new six-class localization evaluation.'],
        ['Measured-XYZ partner / archive routes','Louvain/CSE and clinical collaborations investigated; access and finer labels unresolved. A 20-30-patient partner intake is prepared; real adjudicated cohort pending.'],
    ],[149,WIDTH-149])
    para('Storage planning separates archives, decoded signals and feature banks. Shandong float32 payload estimates are 6.75 GB for all 12 leads or 1.69 GB for XYZ at 500 Hz. A 15-20-GB capped pilot limits laptop storage use; an SSD adds capacity rather than model compute.')
    evidence([('Dated source review','docs/open_dataset_review_20261119.md'),('Data acquisition plan','docs/data_acquisition_action_plan_20261119.md')])

    page(10,'Delivered software, next steps and references')
    heading('Engineering, validation and communication delivered')
    para('The repository contains versioned signal/feature banks, fixed patient folds, nested training and inference, per-study configurations, manifests, checkpoint restoration, independent report generation, matched controls, aggregate metrics and local progress monitors. Historical verification grew to 376 passing tests before the latest study; this report does not rerun that suite. Numerical runtime/source hashes protect completed studies. Raw signals, fitted weights, private patient predictions, PFN contexts and review packets remain outside public Git.')
    para('Laptop execution uses bounded/chunked extraction, small neural models, controlled CPU threads and the Mac MPS backend. TabPFN runs in isolated workers after a prior macOS OpenMP issue. Windows setup and collaborator handoff exist, but Windows numerical training is unvalidated and a clone lacks local banks/weights. Full-record denoising/templates make inference offline. Arbitrary XYZ rotations and per-beat unit-amplitude normalization were not assumed safe for localization.')
    para('Delivered communication includes the October implementation presentation, later formal and illustrated updates, the complete 65-slide since-October deck (34 main/31 backup), presenter guides, references, research backlog and a 103-page detailed report. Partner tooling passed synthetic WFDB intake and inference smokes; two tiny public MI-imaging cases are format/reference fixtures, not an acquired cohort. Access-request drafts remain unsent. The older multiview sweep stays paused; this report launches no training or download.')
    heading('Recommended next research sequence - proposed, not completed')
    para('**1. Resolve the evidence question.** Obtain blinded clinical review of regional labels, infarct timing and recording context; preserve the original benchmark and report review outcomes separately. **2. Audit one bounded source.** Assess Shandong regional statements or a measured-XYZ partner pilot for clinical equivalence, patient identity, leads, signal quality and class support before fitting. **3. Test one justified transfer hypothesis.** If source feasibility passes, compare regional supervision with matched nonregional/shuffled controls and scratch training, using the same target budget. **4. Confirm externally.** Keep independently adjudicated measured-XYZ patients separate from development; prespecify examination policy and reporting. None of these stages guarantees 0.80-0.90.')
    heading('Evidence map and selected research references')
    para('Every S01-S55 study label on pages 3-8 links to its primary report at the recorded Git snapshot. This document uses aggregate evidence through 19 November, prepared on 30 November. The build receipt records full source hashes and the complete coverage list; no new scientific result is inferred from document generation.')
    refs=[
        ('Project evidence, source code, plans and handoff',source('docs/CODEX_HANDOFF.md')),
        ('Detailed 103-page report and full investigation register',source('output/pdf/mi_comprehensive_research_report_20261122.pdf')),
        ('Zhang et al. VCG tensor localization. IEEE TBME, 2023','https://doi.org/10.1109/TBME.2022.3202962'),
        ('Nesaragi, Patidar and Thangaraj. Correlation tensor for sepsis, 2021','https://doi.org/10.1016/j.bbe.2021.06.009'),
        ('PTB Diagnostic ECG Database, release 1.0.0','https://physionet.org/content/ptbdb/1.0.0/'),
        ('PTB-XL, release 1.0.3','https://physionet.org/content/ptb-xl/1.0.3/'),
        ('Ilse et al. Attention-based Deep Multiple Instance Learning. ICML, 2018','https://proceedings.mlr.press/v80/ilse18a.html'),
        ('Tan et al. MultiRocket. Data Mining and Knowledge Discovery, 2022','https://doi.org/10.1007/s10618-022-00844-1'),
        ('Dempster et al. HYDRA. Data Mining and Knowledge Discovery, 2023','https://doi.org/10.1007/s10618-023-00939-3'),
        ('Bateni et al. Improved Few-Shot Visual Classification, 2020 version','https://arxiv.org/abs/1912.03432'),
    ]
    for i,(label,url) in enumerate(refs,1):
        STORY.append(P(f'{i}. <link href="{html.escape(url,quote=True)}" color="black"><u>{fmt(label)}</u></link>','small',raw=True))
    para('**Overall conclusion:** the paper implementation, extensive controlled experiments and reproducible research infrastructure are completed contributions. Current all-record development scores are about 0.60; independent validation and the target score remain unfinished. Stronger regional evidence and compatible independent patients are the best-supported priorities, alongside carefully controlled representation research.')

    assert sorted(COVERED)==list(range(1,56)),COVERED
    doc=Doc();doc.build(STORY)
    assert doc.page==10 and all(doc.sections[n]['page']==n for n in range(1,11)),doc.sections
    result={'prepared':'2026-11-30','evidence_through':'2026-11-19','evidence_snapshot':SNAPSHOT,
            'pages':doc.page,'study_count':len(COVERED),'study_ids':sorted(COVERED),
            'study_report_paths':{f'S{n:02d}':STUDIES[n]['report'] for n in sorted(COVERED)},
            'source_sha256':SOURCES,'sections':doc.sections,'output':str(OUTPUT.relative_to(ROOT)),
            'pdf_sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest()}
    RECEIPT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'pages':doc.page,'studies':len(COVERED),'sources':len(SOURCES),'output':str(OUTPUT),'sha256':result['pdf_sha256']}))


if __name__=='__main__':
    build()
