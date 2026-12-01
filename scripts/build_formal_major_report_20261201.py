"""Formal B.Tech project report following the supplied canteen PDF's design.

Forty pages: ten cover/preliminary pages and thirty numbered body pages.
Only committed aggregate evidence is read. No training, downloads or model
restoration occurs. The reference PDF is a design source, not instructions.
"""
from __future__ import annotations

import ast
import hashlib
import html
import json
import re
import subprocess
from collections import OrderedDict
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, NextPageTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image, KeepTogether, HRFlowable
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

from comprehensive_report_studies import STUDY_GROUPS

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT='9bbc37fb'
REFERENCE=Path('/Users/aryansatyendrakumar/Downloads/Canteen_Kiosk_MajorProject_Report.pdf')
OUT=ROOT/'output/pdf/mi_major_project_report_reference_format_20261201.pdf'
LOGO=ROOT/'output/pdf/assets/mi_major_project_report_20261201/nit_goa_emblem.jpg'
BUILD=ROOT/'tmp/pdfs/mi_major_project_report_reference_20261201'
TITLE='Patient-Independent Localization of Myocardial Infarction from Vectorcardiographic Signals Using Tensor Decomposition and Machine Learning'
NAMES=['Aryan Satyendra Kumar (23ECE1006)','Kunal Maka (23ECE1017)']
GUIDE='Dr Shivnarayan Patidar'
COORDINATOR='Dr. Trilochan Panigrahi'
W,H=A4
LEFT,RIGHT,TOP,BOTTOM=113.5,56.5,85,57
WIDTH=W-LEFT-RIGHT
HEIGHT=H-TOP-BOTTOM
STORY=[]
CURRENT=0
NAV=[];TABLES=[];FIGURES=[];COVERAGE=[]
SOURCES=OrderedDict()
STUDIES={i+1:s for i,s in enumerate(s for g in STUDY_GROUPS for s in g['studies'])}


def raw_source(path):
    raw=subprocess.check_output(['git','show',f'{SNAPSHOT}:{path}'],cwd=ROOT)
    SOURCES[path]=hashlib.sha256(raw).hexdigest()
    return raw.decode('utf-8')


def source_link(path,label):
    if path not in SOURCES:raw_source(path)
    url=f'https://github.com/Kumaryan12/major_project/blob/{SNAPSHOT}/{path}'
    return f'<link href="{html.escape(url,quote=True)}" color="black">{label}</link>'


def clean(text):
    return str(text).replace('\u2013','-').replace('\u2014','-').replace('\u2212','-').replace('\u2011','-').replace('\u00a0',' ')


def rich(text):
    t=html.escape(clean(text));t=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',t)
    return t.replace('&lt;br/&gt;','<br/>')


def P(text,style='body',raw=False):return Paragraph(text if raw else rich(text),STYLES[style])
def para(text):STORY.append(P(text))
def small(text):STORY.append(P(text,'small'))


def page(number,chapter=None):
    global CURRENT
    if STORY:STORY.append(PageBreak())
    CURRENT=number
    if chapter:
        key='ch_'+re.sub(r'[^A-Za-z0-9]+','_',chapter)
        p=P(chapter,'chapter');p._anchor=(key,number,chapter,0);STORY.append(p)
        NAV.append((0,chapter,number,key))


def sub(title):
    key='sec'+re.sub(r'[^a-zA-Z0-9]+','_',title)
    p=P(title,'h2');p._anchor=(key,CURRENT,title,1);STORY.append(p)
    NAV.append((1,title,CURRENT,key))


def cite(items):
    txt='Evidence: '+ '; '.join(source_link(path,rich(label)) for label,path in items)+'.'
    STORY.append(P(txt,'evidence',raw=True))


def caption(number,title,kind):
    key=kind+number.replace('.','_')
    p=P(f'{"Table" if kind=="tbl" else "Fig."} {number}: {title}','caption')
    p._anchor=(key,CURRENT,title,None)
    STORY.append(p)
    (TABLES if kind=='tbl' else FIGURES).append((number,title,CURRENT,key))


def table(number,title,headers,rows,widths=None,raw=False):
    caption(number,title,'tbl')
    widths=widths or [WIDTH/len(headers)]*len(headers)
    data=[[P(x,'th') for x in headers]]+[[P(x,'td',raw=raw) for x in row] for row in rows]
    t=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eeeeee')),
        ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#888888')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
    ]))
    STORY.extend([t,Spacer(1,8)])


def image_figure(number,title,path,width=WIDTH,height=None):
    im=Image(str(ROOT/path));h=height or width*im.imageHeight/im.imageWidth
    im.drawWidth=width;im.drawHeight=h
    STORY.append(im);caption(number,title,'fig')


def figure(number,title,kind):
    h={'architecture':265,'nested':205,'tensor':210,'resnet':180,'lifecycle':160,'earliest':150,'classes':180,'milestones':165}[kind]
    d=Drawing(WIDTH,h)
    def box(x,y,w,hh,lines):
        d.add(Rect(x,y,w,hh,fillColor=colors.HexColor('#f5f5f5'),strokeColor=colors.black,strokeWidth=.6))
        if isinstance(lines,str):lines=lines.split('\n')
        for i,t in enumerate(lines):d.add(String(x+w/2,y+hh/2+(len(lines)-1)*6-i*12,t,fontName='Formal',fontSize=10.8,textAnchor='middle'))
    def arrow(x1,y1,x2,y2):
        d.add(Line(x1,y1,x2,y2,strokeWidth=.8))
        if y1==y2:
            base=x2-5 if x2>=x1 else x2+5
            pts=[x2,y2,base,y2+3,base,y2-3]
        else:pts=[x2,y2,x2-3,y2+5,x2+3,y2+5]
        d.add(Polygon(pts,fillColor=colors.black,strokeColor=None))
    def label(x,y,t,size=10.4):d.add(String(x,y,t,fontName='Formal',fontSize=size,textAnchor='middle'))
    if kind=='architecture':
        box(65,209,WIDTH-130,45,'Measured Frank XYZ\nOriginal patient, record and beat identities')
        arrow(WIDTH/2,209,WIDTH/2,187)
        box(65,140,WIDTH-130,47,'Audited signal bank\nDenoised crops, raw crops and record templates')
        arrow(140,140,96,116);arrow(WIDTH-140,140,WIDTH-96,116)
        box(5,57,178,59,'Engineered representations\nWavelets, convolutions, tensors\nRecording/patient summaries')
        box(WIDTH-183,57,178,59,'Learned representations\nCompact ResNet and context\nBeat probability pooling')
        arrow(94,57,154,32);arrow(WIDTH-94,57,WIDTH-154,32)
        box(98,0,WIDTH-196,32,'One held-out patient decision')
    elif kind=='nested':
        box(35,156,WIDTH-70,44,'Ten fixed outer patient folds\nAll visits of a patient remain together')
        arrow(WIDTH/2,156,WIDTH/2,139)
        box(0,73,252,65,'Outer training patients\nThree inner patient folds\nFit transforms and choose settings')
        box(278,73,WIDTH-278,65,'Outer query patients\nHeld out from training\nand selection')
        arrow(126,73,126,54);arrow(350,73,350,54)
        box(0,9,252,45,'Fresh outer refit\nChosen settings, training-only state')
        box(278,9,WIDTH-278,45,'Patient evaluation\nOne reported decision')
        arrow(252,31,278,31)
    elif kind=='tensor':
        box(0,145,130,52,'Raw R\nRecorded signal')
        box(148,145,130,52,'Denoised D\nRetained waveform')
        box(296,145,WIDTH-296,52,'Median M\nSame recording')
        label(WIDTH/2,119,'R = D + (R - D)       D = M + (D - M)',12)
        box(14,36,WIDTH-28,59,'Beat x five views x XYZ x five additive bands x time\nOriginal branches and physical units remain available\nChunked extraction avoids materializing one huge array')
        label(WIDTH/2,11,'Reconstruction checks establish consistency, not diagnostic usefulness.')
    elif kind=='resnet':
        labels=[('XYZ beat','3 x 651'),('Residual blocks','16 / 32 / 64'),('Temporal bins','256 features'),('Embedding','64 features'),('Class head','6 logits')]
        bw=(WIDTH-40)/5
        for i,(a,b) in enumerate(labels):
            box(i*(bw+10),100,bw,62,a+'\n'+b)
            if i<4:arrow(i*(bw+10)+bw,131,(i+1)*(bw+10),131)
        label(WIDTH/2,68,'Class/patient-balanced beat sampling and training-only normalization')
        label(WIDTH/2,42,'Average eligible beat probabilities, then decide the patient class')
        label(WIDTH/2,17,'Context and source-learning extensions keep their matched controls')
    elif kind=='lifecycle':
        labels=['Register hypothesis','Fit declared scope','Publish aggregate report','Independent replay']
        for i,t in enumerate(labels):
            row=i//2;col=i%2;x=col*221;y=92-row*78;box(x,y,204,50,t)
        arrow(204,117,221,117);arrow(323,92,323,64);arrow(221,39,204,39)
    elif kind in ['earliest','milestones']:
        if kind=='earliest':labels=['All records','Earliest only'];values=[.586275,.515049];maxv=.7
        else:labels=['October','ResNet mean','Convolution E','Waveform E'];values=[.4872,.550,.603374,.601801];maxv=.7
        x0=105;end=WIDTH-28;y0=35;plot_h=h-48;rh=plot_h/len(values)
        for i,(name,v) in enumerate(zip(labels,values)):
            y=h-22-i*rh;label(x0/2,y-3,name,10.5)
            length=(end-x0)*v/maxv;d.add(Rect(x0,y-10,length,19,fillColor=colors.HexColor('#777777'),strokeColor=None))
            d.add(String(x0+length+4,y-4,f'{v:.3f}',fontName='Formal',fontSize=10.5))
        d.add(Line(x0,17,end,17,strokeWidth=.5));label(x0,3,'0');label(end,3,'0.7')
    elif kind=='classes':
        classes=['AMI','ALMI','ASMI','IMI','ILMI','HC'];a=[.344828,.5,.633333,.612903,.604651,.924528];b=[.529412,.428571,.642857,.535714,.595745,.878505]
        x0=30;bottom=30;plotH=112;unit=(WIDTH-45)/6
        d.add(Line(x0,bottom,WIDTH-8,bottom,strokeWidth=.5))
        d.add(Line(x0,bottom,x0,bottom+plotH,strokeWidth=.5))
        for tick in [0,.5,1]:d.add(String(24,bottom+tick*plotH-3,str(tick),fontName='Formal',fontSize=9,textAnchor='end'))
        for i,c in enumerate(classes):
            x=x0+i*unit+8
            d.add(Rect(x,bottom,17,a[i]*plotH,fillColor=colors.HexColor('#555555'),strokeColor=None))
            d.add(Rect(x+19,bottom,17,b[i]*plotH,fillColor=colors.HexColor('#aaaaaa'),strokeColor=None))
            label(x+18,13,c,10.2)
        d.add(Rect(60,160,9,9,fillColor=colors.HexColor('#555555'),strokeColor=None));d.add(String(75,160,'Selected convolution',fontName='Formal',fontSize=10))
        d.add(Rect(238,160,9,9,fillColor=colors.HexColor('#aaaaaa'),strokeColor=None));d.add(String(253,160,'Waveform ensemble',fontName='Formal',fontSize=10))
    STORY.append(d);caption(number,title,'fig')


def studies_table(number,title,ids):
    rows=[]
    for i in ids:
        assert i not in COVERAGE
        COVERAGE.append(i);label,method,result=SUMMARIES[i]
        rows.append([source_link(STUDIES[i]['report'],f'<b>S{i:02d}</b> '+rich(label)),rich(method),rich(result)])
    table(number,title,['Study','Implementation / control','Recorded outcome'],rows,[96,142,WIDTH-238],raw=True)


def roman(n):
    out=''
    for v,s in [(10,'x'),(9,'ix'),(5,'v'),(4,'iv'),(1,'i')]:
        while n>=v:out+=s;n-=v
    return out


class ReportDoc(BaseDocTemplate):
    def __init__(self):
        super().__init__(str(OUT),pagesize=A4,leftMargin=LEFT,rightMargin=RIGHT,topMargin=TOP,bottomMargin=BOTTOM,
            title=TITLE,author='Aryan Satyendra Kumar and Kunal Maka',subject='B.Tech major project report under Dr Shivnarayan Patidar; December 2026')
        frame=Frame(LEFT,BOTTOM,WIDTH,HEIGHT,id='normal',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        cover_frame=Frame(60,BOTTOM,W-120,HEIGHT,id='cover',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        self.addPageTemplates([PageTemplate(id='cover',frames=cover_frame,onPage=self.decorate),PageTemplate(id='body',frames=frame,onPage=self.decorate)])
        self.locations={}
    def decorate(self,c,doc):
        if doc.page==1:return
        c.saveState();c.setFont('Formal',12)
        label=roman(doc.page-1) if doc.page<=10 else str(doc.page-10)
        c.drawCentredString((LEFT+W-RIGHT)/2,27,label);c.restoreState()
    def afterFlowable(self,f):
        if hasattr(f,'_anchor'):
            key,n,title,level=f._anchor
            self.canv.bookmarkPage(key);self.locations[key]=self.page-10
            if n>0:
                assert self.page-10==n,(key,'expected',n,'actual',self.page-10)
            if level==0:self.canv.addOutlineEntry(title,key,0)


def setup():
    BUILD.mkdir(parents=True,exist_ok=True);OUT.parent.mkdir(parents=True,exist_ok=True)
    fd=Path('/System/Library/Fonts/Supplemental')
    for n,f in [('Formal','Times New Roman.ttf'),('Formal-Bold','Times New Roman Bold.ttf'),('Formal-Italic','Times New Roman Italic.ttf'),('Formal-BoldItalic','Times New Roman Bold Italic.ttf')]:pdfmetrics.registerFont(TTFont(n,str(fd/f)))
    pdfmetrics.registerFontFamily('Formal',normal='Formal',bold='Formal-Bold',italic='Formal-Italic',boldItalic='Formal-BoldItalic')
    global STYLES,SUMMARIES
    STYLES={
        'body':ParagraphStyle('body',fontName='Formal',fontSize=12,leading=20.4,alignment=TA_JUSTIFY,spaceAfter=9,allowWidows=0,allowOrphans=0),
        'small':ParagraphStyle('small',fontName='Formal',fontSize=10.8,leading=15,spaceAfter=7),
        'evidence':ParagraphStyle('evidence',fontName='Formal-Italic',fontSize=10,leading=13,spaceAfter=7),
        'chapter':ParagraphStyle('chapter',fontName='Formal-Bold',fontSize=16,leading=21,alignment=TA_CENTER,spaceAfter=19,keepWithNext=True),
        'h2':ParagraphStyle('h2',fontName='Formal-Bold',fontSize=14,leading=17,spaceBefore=10,spaceAfter=7,keepWithNext=True),
        'title':ParagraphStyle('title',fontName='Formal',fontSize=22,leading=28,alignment=TA_CENTER,spaceAfter=16),
        'cover':ParagraphStyle('cover',fontName='Formal',fontSize=11,leading=16,alignment=TA_CENTER,spaceAfter=9),
        'coverbig':ParagraphStyle('coverbig',fontName='Formal-Bold',fontSize=16,leading=21,alignment=TA_CENTER,spaceAfter=6),
        'center':ParagraphStyle('center',fontName='Formal',fontSize=12,leading=18,alignment=TA_CENTER,spaceAfter=9),
        'right':ParagraphStyle('right',fontName='Formal',fontSize=12,leading=19,alignment=TA_RIGHT,spaceAfter=10),
        'caption':ParagraphStyle('caption',fontName='Formal',fontSize=11,leading=14.5,alignment=TA_CENTER,spaceBefore=8,spaceAfter=7,keepWithNext=True),
        'td':ParagraphStyle('td',fontName='Formal',fontSize=10.5,leading=13.3),
        'th':ParagraphStyle('th',fontName='Formal-Bold',fontSize=10.6,leading=13.5),
        'index':ParagraphStyle('index',fontName='Formal',fontSize=11.5,leading=16.5,spaceAfter=4),
        'indexsub':ParagraphStyle('indexsub',fontName='Formal',fontSize=11.5,leading=16.5,leftIndent=14,spaceAfter=3),
        'reference':ParagraphStyle('reference',fontName='Formal',fontSize=11,leading=16,spaceAfter=9),
        'code':ParagraphStyle('code',fontName='Courier',fontSize=9.2,leading=14,spaceAfter=8),
    }
    # Reuse the short report's already reviewed outcome summaries, preserving
    # their exact sources. AST evaluation reads literal document content only.
    tree=ast.parse(raw_source('scripts/build_project_report_10pages_20261130.py'))
    rows=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='study_table':rows.extend(ast.literal_eval(node.args[0]))
    SUMMARIES={i:(label,method,result) for i,label,method,result in rows}
    assert sorted(SUMMARIES)==list(range(1,56))


def body():
    page(1,'1 INTRODUCTION')
    sub('1.1 Background')
    para('Myocardial infarction (MI) affects the electrical activity recorded at the body surface. A vectorcardiogram represents this activity using three signed orthogonal channels, X, Y and Z. The project studies whether their morphology and temporal relationships can distinguish infarct-location labels in people who were not used to fit a classifier. It is an offline signal-processing and machine-learning investigation using archived public recordings [1], [2].')
    para('The starting point was the wavelet-Tucker method of Zhang et al. [1]. We reproduced its main processing stages and then examined its ability to generalize across patients. The later work retained measured Frank XYZ as the primary input, while separately identifying ECG-assisted training and ECG-plus-VCG inference extensions.')
    sub('1.2 Problem Statement')
    para('A high score on randomly separated heartbeats does not establish that a method will localize MI in a new patient. Several beats and visits from one person share morphology and acquisition conditions. If those observations occur on both sides of a split, the model can recognize patterns from a person already represented in training. The project therefore defines the patient as the independent evaluation unit.')
    para('The technical problem is to preserve useful regional information while limiting patient-specific variation and overfitting. The practical problem is to establish what the available regional labels and recordings support. Larger tensors, more beats, additional source ECGs and more expressive classifiers each require controlled evaluation rather than an assumption of improvement.')
    cite([('Original implementation','RESULTS.md'),('Patient benchmark','BENCHMARK_RESULTS.md')])

    page(2)
    sub('1.3 Objectives')
    for text in [
        'Reproduce the published preprocessing, tensor construction and classification pipeline, documenting differences that prevent an exact numerical replication.',
        'Establish fixed patient-disjoint folds and a six-class patient macro-F1 endpoint with adequately represented classes.',
        'Implement waveform learning, careful tensor representations, chronological beat models, pooling methods and classifier alternatives with matched controls.',
        'Investigate additional supervision and data sources while preserving the original target patients, labels and beat positions.',
        'Save and independently replay fitted states, selection decisions and predictions, and communicate both positive and negative results.'
    ]:para(text)
    sub('1.4 Scope and Limitations')
    para('The primary target is the fixed PTB cohort of 164 patients, 391 recordings and 55,863 beats. The six labels are AMI, ALMI, ASMI, IMI, ILMI and HC. AMI means anterior MI in this cohort. Repeated inspection makes PTB development data, even when each fitted model respects held-out patient folds. Independent clinical adjudication and external measured-XYZ confirmation remain pending.')
    para('The intended 0.80-0.90 macro F1 is an unachieved research ambition. The report does not establish clinical validity, a performance ceiling or state-of-the-art superiority. Its evidence includes completed reports through 19 November 2026; preparation in December does not imply additional training.')
    sub('1.5 Organisation of the Report')
    para('Chapter 2 reviews the methods and datasets. Chapter 3 states requirements. Chapter 4 explains the architecture and evaluation design. Chapter 5 describes implementation. Chapter 6 covers all catalogued investigations and their results. Chapters 7 and 8 give conclusions and future work. References and two practical appendices follow.')

    page(3,'2 LITERATURE SURVEY')
    sub('2.1 Vectorcardiography and the PTB Dataset')
    para('PTB provides simultaneous ECG and measured Frank XYZ recordings [2]. The measured channels retain signed direction and amplitude. A fixed regression from standard ECG leads can estimate XYZ, but estimated and measured acquisitions are not interchangeable. In this report, the input source and the inference requirements remain explicit.')
    sub('2.2 Wavelet-Tucker Localization')
    para('Zhang et al. combine multiple wavelet slices with spatial and temporal structure [1]. The implemented tensor uses the original signal and bior6.8 detail bands D3-D9. Compressing only its time mode yields a small feature core for a tree classifier. This is an established representation and the reproduction baseline, rather than a new architecture claimed by this project.')
    para('The paper reports 99.80% accuracy for normal and eleven MI categories. Our random-beat reproduction reached 99.136% beat accuracy. Patient grouping changed the question and sharply reduced performance. The class set and scoring unit must therefore accompany any comparison with the published result.')
    sub('2.3 Learned Morphology and Patient Pooling')
    para('Residual networks learn corrections through shortcut connections [4]. We implemented a compact one-dimensional version suited to XYZ beats. Multiple-instance learning and attention pool several observations into one prediction [5]. Their usefulness is empirical: an attention weight is not automatically a physiological explanation, and an unordered beat bag is not a chronological sequence.')
    para('Supervised contrastive learning encourages representations of the same class to agree [6]. Our adaptation uses positives from different training patients and matches the sampler in the cross-entropy control. This distinction matters because changes in patient diversity can alter the baseline.')

    page(4)
    sub('2.4 Relations, Convolutions and Distributions')
    para('The supplied sepsis paper motivated correlation-matrix tensors as a way to organize relations between channels [7]. Its task and data differ from MI localization. We consequently tested a training-only relation basis and retained a matched statistics control, without inheriting a clinical claim from the sepsis results.')
    para('MultiRocket and HYDRA provide computationally efficient convolutional representations [8], [9]. Our bank combines pooled responses with a ridge classifier. The MultiRocket-style conventions differ from historical defaults, and the upstream multivariate HYDRA path remains experimental. Attribution and its applicable license are retained.')
    para('Distribution embeddings motivate preserving variation within a set instead of replacing it by a median or mean [10]. We adapted this question to beat features using fixed feature projections, moments and empirical quantiles. A normal-quantile basis is a matched moment control, not a claim of Gaussian cardiac physiology.')
    sub('2.5 Source Learning and Classifier Readouts')
    para('PTB-XL supplies a larger ECG population and native diagnostic statements [3]. Source representations may transfer only if the task, label interpretation and acquisition remain compatible. Controlled ischemia from STAFF III [12] and synthetic ECGs from MedalCare-XL [15] offer distinct supervision, not direct replacements for the six target labels.')
    para('Covariance-based distance classifiers have supporting evidence in other domains [11]. We tested a regularized shared-covariance head on exactly the same frozen embeddings as ridge and centroid controls. Its image-classification motivation does not establish VCG performance.')
    sub('2.6 Research Gap')
    para('The gap addressed here is reliable patient-independent regional discrimination from measured VCG, with reproducible controls and explicit examination policy. The contribution is the implementation and evidence from these adaptations, including cases where attractive ideas failed to improve their controls.')

    page(5,'3 SYSTEM ANALYSIS AND REQUIREMENTS')
    sub('3.1 Stakeholders and Research Workflow')
    para('The immediate users are the student researchers, project guide and academic review panel. A collaborator needs to understand the saved protocols and reproduce authorized stages without duplicating an old sweep. A future clinical reviewer needs blinded regional evidence and recording context; clinical review is prepared but not yet completed.')
    sub('3.2 Functional Requirements')
    table('3.1','Functional requirements and implementation responsibilities',['ID','Requirement'],[
        ['FR1','Read measured XYZ and preserve patient, recording and original beat identities.'],
        ['FR2','Construct reproducible denoised crops, raw crops, recording templates and feature banks.'],
        ['FR3','Apply fixed outer patient folds and training-only inner selection.'],
        ['FR4','Train declared feature, waveform, sequence and transfer procedures with matched controls.'],
        ['FR5','Aggregate to one patient prediction and report every declared fold and seed.'],
        ['FR6','Save model/configuration/source receipts and independently replay results.'],
        ['FR7','Monitor local progress, resume compatible saved contexts and stop at the declared boundary.'],
        ['FR8','Publish aggregate evidence and keep private signals, predictions and review packets outside Git.'],
    ],[44,WIDTH-44])
    para('FR3 and FR5 define the scientific endpoint. FR6 establishes implementation traceability. A correct bank or smoke test satisfies part of the workflow but does not establish completed held-out performance.')

    page(6)
    sub('3.3 Non-Functional Requirements')
    table('3.2','Scientific and engineering quality requirements',['Attribute','Requirement'],[
        ['Validity','Keep patient membership, labels, signed orientation and amplitude fixed.'],
        ['Integrity','Pin source/configuration/runtime hashes and reject incompatible completed caches.'],
        ['Reproducibility','Retain declared folds/seeds, chosen settings, fitted states and replayable outputs.'],
        ['Resource use','Chunk extraction, control numerical threads and avoid duplicate full sweeps.'],
        ['Privacy','Publish aggregates; retain patient predictions, weights and review keys locally.'],
        ['Maintainability','Use a new module/configuration/output namespace for a changed hypothesis.'],
    ],[86,WIDTH-86])
    sub('3.4 Technology Selection and Cohort')
    table('3.3','Target class support',['Class','Meaning','Patients'],[
        ['AMI','Anterior MI','17'],['ALMI','Anterolateral MI','16'],['ASMI','Anteroseptal MI','27'],
        ['IMI','Inferior MI','29'],['ILMI','Inferolateral MI','23'],['HC','Retained healthy controls','52'],
    ],[60,WIDTH-120,60])
    para('Python supports signal processing, tabular models and experiment reporting. PyTorch implements compact waveform models and uses the Mac MPS backend where configured. NumPy/SciPy and wavelet routines support audited numerical transformations. Scikit-learn procedures provide scaling, regularized readouts and selection; local TabPFN uses isolated inference workers. Exact versions belong to each saved runtime receipt.')
    sub('3.5 Feasibility')
    para('The completed runs establish technical feasibility on the originating laptop under bounded protocols. They do not guarantee the same numerical behavior on Windows. More independent regional evidence and external patients remain the principal feasibility needs for confirmation.')

    page(7,'4 SYSTEM DESIGN')
    sub('4.1 Overall Architecture')
    para('The architecture separates a reusable signal bank from hypothesis-specific feature banks, fitted contexts and independently generated reports. A recording-median feature route and a learned beat route can share patient membership without sharing a fitting state that crosses a validation boundary. Each study declares its aggregation policy.')
    figure('4.1','Research pipeline from measured XYZ to a held-out patient decision','architecture')
    para('A source task may initialize an encoder, but target heads and target normalization remain training-partition specific. A frozen cache is safe only if its provenance matches the patients and stopping decisions permitted in that context. Public reports contain aggregate evidence; private numerical arrays are not embedded in this document.')
    sub('4.2 Signal and Feature Banks')
    para('Raw recordings, original beat positions, denoised waveforms and record templates are distinct data layers. Feature banks add exact split membership, transformation settings and source receipts. This design makes it possible to replay a classifier without pretending that a fresh clone contains every ignored prerequisite.')

    page(8)
    sub('4.3 Patient-Disjoint Nested Evaluation')
    para('Ten fixed outer folds estimate the specified development endpoint. Within an outer training set, most later procedures use three inner patient folds to choose settings. Every record and beat of a person remains together. The outer refit uses selected settings without monitoring outer-test loss or F1.')
    figure('4.2','Training-partition ownership in nested evaluation','nested')
    sub('4.4 Patient Aggregation and Metrics')
    para('For each class c, F1(c) = 2TP(c) / [2TP(c) + FP(c) + FN(c)]. The primary macro F1 is the arithmetic mean over the six classes after assigning one predicted label per patient. Micro F1 equals accuracy for this single-label task. Healthy-only accuracy is 31.71%, but its patient macro F1 is only 0.0802.')
    para('Mean-member F1 averages the scores of complete seed-specific predictors. Ensemble F1 instead averages their probability vectors before scoring one combined predictor. The operations are nonlinear and may move in opposite directions. Paired bootstrap intervals describe saved patient predictions and omit several sources of refitting and repeated-development uncertainty.')
    cite([('Fixed folds','configs/patient_folds.csv'),('Benchmark definition','BENCHMARK_RESULTS.md')])

    page(9)
    sub('4.5 Representation Design')
    figure('4.3','Five physical signal views and their reconstruction checks','tensor')
    para('The original paper tensor is lead x time x subband: 3 x 651 x 8. Truncated SVD compresses only time to rank three, leaving 72 flattened core features. The later five-view bank is a different representation, combining raw, denoised, median and residual views with five additive wavelet bands. Exact reconstruction does not prove that its compressed features preserve subtype information.')
    sub('4.6 Waveform Encoder and Probability Pooling')
    figure('4.4','Compact ResNet and patient inference','resnet')
    para('Residual blocks use temporal convolutions, GroupNorm and GELU. Four temporal pooling bins yield 256 values, then a dense layer gives 64 features. A dropout/linear head produces six logits. Sampling balances classes and patients. The initial three-seed repetition and later fixed-eight-epoch pilot remain different recorded procedures.')

    page(10)
    sub('4.7 Matched Experimental Controls')
    para('A control preserves the proposed information while removing one hypothesized mechanism. Chronology shuffles whole beat/RR pairs. Paired acquisition learning rematches the same teacher samples. Signed-lag studies compare magnitude and sign scrambling. Graph regularization compares the stated graph with a relabeled graph. Distribution studies retain matched moments and, in later work, the intact original feature base.')
    sub('4.8 Artifact Lifecycle and Selection')
    figure('4.5','From registered hypothesis to independently replayed aggregate results','lifecycle')
    para('Independent reporting restores saved states, repeats inner selections and reconstructs features according to the declared scope. A directory named complete, a counter or a saved PID is insufficient. Compatible completed contexts can resume; changed numerical settings require a new namespace rather than altered manifests.')
    sub('4.9 Source and Target Separation')
    para('Native source diagnoses retain uncertain and missing annotation states. A recording-copy screen first proves that known copies are detected, then screens retained source signals against the target. Passing this screen does not clear all patient identity or clinical-equivalence questions. ECG-assisted training and ECG-plus-VCG inference are labeled separately from the measured-XYZ primary task.')
    cite([('Source overlap protocol','docs/supervised_source_overlap_plan.md'),('Research backlog','docs/RESEARCH_BACKLOG.md')])

    page(11,'5 IMPLEMENTATION')
    sub('5.1 Development Environment')
    para('The package is implemented under src/mi_localization, with configurations, integrity tests, reports and documentation in separate repository directories. The originating Mac uses an existing Python environment and bounded MPS/CPU execution. Thread and seed setup precedes numerical CPU tests. The work does not rely on duplicate-OpenMP override hacks or silent dependency changes during a resume.')
    sub('5.2 Project Structure')
    table('5.1','Repository structure and custody of artifacts',['Location','Purpose'],[
        ['src/mi_localization','Signal/feature banks, learners, source studies and independent reports.'],
        ['configs','Declared protocols, study budgets and frozen patient folds.'],
        ['scripts','Launchers, local status monitors, audits and document authoring.'],
        ['tests','Synthetic behavior, partition, cache and restoration checks.'],
        ['results','Public aggregate reports, summaries and hashed audit evidence.'],
        ['docs and output','Handoffs, plans, findings, presentations and project reports.'],
        ['data, tmp and .venv','Local waveforms, arrays, weights, private predictions and environment state.'],
    ],[121,WIDTH-121])
    para('Numerical studies are pinned independently of this report. A collaborator should first read the handoff and study plan, inventory local state and identify exact dependencies. Source code and aggregate results transfer through Git; raw banks, fitted models and private review packets generally do not.')
    cite([('Collaborator handoff','docs/CODEX_HANDOFF.md'),('Windows setup','docs/WINDOWS_SETUP.md')])

    page(12)
    sub('5.3 Signal Preparation and Paper Features')
    para('The reproduction reads measured XYZ at 1,000 Hz, applies full-record bior6.8 denoising and detects R positions using a Pan-Tompkins-style vector-magnitude procedure. A retained crop spans 250 samples before R and 400 after it, including R itself. Detector thresholds, wavelet extension behavior and the absence of the original authors\' peak annotations limit exact reproducibility.')
    para('Tensor construction retains the original beat and reconstructed details D3-D9. The time unfolding has 651 rows and 24 lead/subband columns. Truncated SVD yields a rank-three time factor. Fixed SVD signs and column-major flattening make the resulting 72 features deterministic under the recorded implementation. A 500-tree bootstrap random forest is the scikit-learn analogue of MATLAB TreeBagger.')
    sub('5.4 Feature-First Tensor Banks')
    para('Five physical views expose stable shape, beat variation and the filtering residual. Additive sym4 multiresolution bands A4, D4, D3, D2 and D1 retain the reconstruction identities. Chunked extraction and compact summaries avoid materializing an enormous dense tensor. Training-only screens then assess morphology, multiscale and relation families.')
    para('Later banks retain all 3,584 combined convolution columns while appending 144 distribution coordinates. Sixteen fixed feature projections and nine quantiles organize variation without rotating physical XYZ. Equal-patient/record/beat training statistics limit the influence of heavily recorded patients. The physical, convolution and learned-feature studies remain separate procedures.')
    cite([('Paper configuration','configs/paper.yaml'),('Tensor implementation','src/mi_localization/features.py'),('Feature design','docs/tensor_feature_design_plan.md'),('Intact-base distributions','docs/convolution_distribution_plan.md')])

    page(13)
    sub('5.5 Neural and Chronological Learning')
    para('The original waveform procedure uses class/patient-balanced beat draws, AdamW and inner stopping. Most neural comparisons retain three training seeds. Raw-versus-denoised, crop length, regularization, contrastive loss and regional descriptors are separate bounded comparisons with matching initialization or exposure where specified.')
    para('Chronological windows contain 4, 8 or 16 consecutive beats from one recording. RR values remain attached to their beats when the control shuffles order. Ordered and shuffled arms share inner-selected length. The residual-context architecture preserves a direct 64-feature beat head and adds a gated logit correction through a small masked GRU. Staged follow-ups permit an epoch-zero fallback instead of forcing an unhelpful adaptation.')
    sub('5.6 Pooling and Readout Studies')
    para('Recording pooling compares median-waveform features, mean embeddings, moments and empirical quantiles. The learned version freezes exact-partition morphology encoders. Their inherited inner-validation stopping is disclosed. Linear/nonlinear readouts share one representation-selection decision for the primary comparison. Score corrections preserve baseline decision scores and allow the additional branch to switch off.')
    para('The latest readout study uses one selected recording per person and a frozen encoder. It compares 64 final features with 256 temporal-bin values, then compares ridge, Euclidean centroid and regularized shared-covariance Mahalanobis heads. These are complete classifier fits with zero encoder updates, which explains why such experiments can be much faster than retraining a waveform network.')
    cite([('Chronology protocol','docs/chronological_lengths_plan.md'),('Frozen readout protocol','docs/frozen_patient_readout_plan.md'),('Distance protocol','docs/frozen_distance_readout_plan.md')])

    page(14)
    sub('5.7 Source Learning and Acquisition Bridges')
    para('The bounded supervised PTB-XL pilot retains 4,096 training patients and all 5,063 visits, with 1,942 validation patients and 2,183 recordings. Source fold 10 is excluded before label/signal access. Two native annotation objectives train the same record-pooled encoder and select checkpoints by source validation AP. Unknown-zero labels are masked; the meaning of unlisted labels is an explicitly disclosed convention.')
    para('The target transfer compares scratch with both fixed source objectives, all three target seeds and two matched rates, with fresh six-class heads. Other pilots separately investigate extra unlabeled measured XYZ, correct versus shuffled ECG teachers, ACS occlusion/artery labels and STAFF III paired ischemia. None substitutes a source label for a target regional diagnosis.')
    sub('5.8 Resumption, Monitoring and Verification')
    para('Launchers write resumable contexts and local progress records. Monitors distinguish actual PID/command activity from saved counters. Completed-run replay checks models, selections and predictions; custody hashes detect changed inputs. A new clone cannot control another computer\'s process. The older multiview sweep remains paused and must not resume automatically.')
    para('TabPFN loading uses isolated workers after a macOS numerical-loading failure. Thread limits and package/runtime fingerprints are part of the experiment. No numerical package was changed for this report. Partner intake accepts de-identified WFDB XYZ with stable patient pseudonyms and explicit review status; synthetic intake and inference checks are implemented, while real adjudicated partner data remain pending.')
    small('Two public MI-imaging cases were obtained as format/reference fixtures, not as an external cohort or a new localization evaluation.')
    cite([('Source pilot','docs/supervised_source_pilot_plan.md'),('Transfer plan','docs/supervised_transfer_plan.md'),('Partner intake','docs/measured_vcg_partner_cohort.md')])

    page(15,'6 TESTING, RESULTS AND RESEARCH ANALYSIS')
    sub('6.1 Evaluation Baselines')
    table('6.1','Reproduction and early patient benchmarks',['Task / procedure','Recorded result'],[
        ['Paper normal plus eleven MI categories','99.80% published accuracy [1].'],
        ['Random-beat reproduction, twelve classes','99.136% beat accuracy; beat macro F1 about 0.991.'],
        ['Grouped-patient reproduction, same twelve classes','41.385% beat accuracy; beat macro F1 0.1908.'],
        ['Six-class patient Tucker benchmark','XGBoost 0.4027; random forest 0.3797; SVM 0.3661.'],
        ['Wavelet statistics','Exploratory 0.464; nested rerun about 0.487.'],
        ['Early external PTB-XL evaluation','Patient macro F1 about 0.242.'],
        ['Fixed paired acquisition comparison','Measured/measured 0.469; measured/derived 0.422; derived/derived 0.467.'],
    ],[192,WIDTH-192])
    para('The reproduction retained 178 patients, 425 records and 60,507 beats versus 60,527 reported in the paper. The later six-class cohort retains adequately represented classes. These are different tasks and denominators. The October presentation\'s strongest nested feature result was about 0.487, while compact neural models were still proposed.')
    para('The following tables cover all 55 catalogued investigations. Study identifiers link to their primary reports. M denotes the mean of complete seed-specific patient F1 values, E the F1 of an equal-probability seed ensemble and 1s a single-seed result. Source-task AP or vessel F1 is explicitly identified. All matched gain intervals must be interpreted as development evidence.')
    cite([('Reproduction','RESULTS.md'),('Ablations','ABLATION_RESULTS.md'),('External test','EXTERNAL_RESULTS.md'),('Domain comparison','DOMAIN_SHIFT_RESULTS.md')])

    page(16)
    sub('6.2 Waveform Models and Training Variants')
    studies_table('6.2','Waveform learning and patient representations',range(1,10))
    small('The three-seed repeat confirms completed neural training beyond the October feature baseline while exposing considerable initialization/sampling variation. The most favorable seed cannot replace the full mean, and the later fixed-eight-epoch ensemble is a separate predictor.')

    page(17)
    sub('6.3 Tensor Features and Physiological Structure')
    studies_table('6.3','Engineered tensors, construction audits and feature learners',range(10,19))
    small('Construction consistency, reconstruction fidelity and final patient discrimination are different outcomes. The older multiview neural sweep remains paused. Its completed bank checks do not establish its neural classifier performance.')

    page(18)
    sub('6.4 Chronology, Residual Context and Fusion')
    studies_table('6.4','Chronology and prediction-combination studies',range(19,25))
    para('The length study verified 1,200 fits and 120 outer models. Length choices 18/11/1 for 4/8/16 are overlapping training decisions, not evidence that four beats is universally optimal. The residual-context source study verified 720 fits and 180 outer members.')
    para('The separate post-hoc ensemble difference, +0.039458 [-0.034767,+0.112701], remains uncertain and does not rewrite the source mean-member conclusion. Staged selection used zero updates in 82/120 outer adaptations. Simple neural-tensor fusion failed to improve its reference, so the conditional adaptive gate was deferred.')

    page(19)
    sub('6.5 Convolutional Features and Distribution Tensors')
    studies_table('6.5','Random convolutions, all-beat pooling and readout comparisons',range(25,32))
    small('The selected-linear 0.603374 point belongs to the shared inner representation selector, not a nonlinear gain. In the intact-base spread study, all three member scores decreased despite a higher ensemble point. Learned summaries retain the disclosed inherited teacher-stopping limitation.')

    page(20)
    sub('6.6 Additional Supervision and Transfer')
    studies_table('6.6','Source learning and acquisition-transfer pilots',range(32,41))
    small('The expanded PTB-XL recording screen compared 7,246 source against 391 target recordings, replaying 57,968 continuous candidate comparisons and 20 known-copy controls without a flagged copy. Source-task success and this screen do not establish clinical equivalence or clear all cross-dataset patient identity.')

    page(21)
    sub('6.7 Direction, Timing and Patient-Level Classifiers')
    studies_table('6.7','Additional tensor, loss and classifier hypotheses',range(41,47))
    para('The local-timing audit stopped before classifier fitting because none of the post-R windows passed the predefined coverage requirement. Accepted injected shifts were recovered within 2 ms, yet shape-only controls produced apparent shifts in 9.5-18.2% of recording templates. These offsets cannot be called clinical timings.')
    para('The graph and hierarchical point improvements remain uncertain. Patient-probability loss uses grouped draws, so its matched beat-CE reference differs from the historical waveform sampler. Keeping these controls explicit prevents a changed training policy from being mistaken for a loss-function effect.')

    page(22)
    sub('6.8 Recording Choice and Evidence Audits')
    studies_table('6.8','Saved-prediction and paired-recording diagnostics',range(47,51))
    figure('6.1','All-record versus earliest-only frozen inference on the same 145 patients','earliest')
    para('Among 93 multi-record patients, 57 received different record-level model predictions. This is not proof of inconsistent clinical diagnoses. Thirteen patients had tied earliest dates and six lacked usable dates. On the 79-patient matched-budget analysis, F1 is computed from expected confusion counts, rather than treated as the mean of draw-specific F1 values.')
    para('All 158 paired raw records were re-decoded. Drift and detector disagreement had no clear association explaining improved later-record predictions. Earliest archived date does not establish acute clinical presentation, and independent clinical review remains pending.')

    page(23)
    sub('6.9 Earliest-Record Training and Frozen Readouts')
    studies_table('6.9','Latest controlled earliest-record experiments',range(51,56))
    para('The latest distance study restored 420 new heads, 210 source ridge heads and 120 feature contexts, with 104 identity controls. All 1,444 protected source files remained unchanged. Mahalanobis-minus-ridge was -0.028510 [-0.088700,+0.031304]. Its AMI F1 declined from 0.4286 to 0.2963, so covariance modeling did not establish the anticipated advantage.')
    para('The 164-patient sensitivity retains one selected recording per patient and gives ridge/centroid/Mahalanobis ensemble F1 of 0.546530/0.520508/0.519400. It must remain separate from the 164-patient all-record results near 0.60. Lower training loss at 32 epochs likewise did not improve the declared inner-selected duration procedure.')

    page(24)
    sub('6.10 Overall Results and Error Analysis')
    figure('6.2','Class F1 of the two leading all-record development predictors','classes')
    para('Selected linear convolution scored E = 0.603374 and fixed-eight-epoch waveform E = 0.601801. Convolution correctly classifies 112/164 patients: 44 errors exchange MI subtypes, five classify MI as HC and three classify HC as MI. Waveform correctly classifies 109/164, with 42 within-MI errors. A fixed blend scored 0.582209 despite complementary errors.')
    sub('6.11 Testing and Verification Coverage')
    table('6.10','Recorded independent verification in representative studies',['Study','Verified scope'],[
        ['Chronological lengths','1,200 fits and 120 outer restorations.'],
        ['Random convolution bank','120 reconstructed contexts and 840 classifiers.'],
        ['Linear/nonlinear kernels','2,400 classifier restorations and 480 kernel contexts.'],
        ['Supervised target transfer','630 fits, 90 outer models and 210 matched checks.'],
        ['Latest frozen distance heads','420 new/210 source heads, 120 contexts, 104 controls.'],
    ],[156,WIDTH-156])
    para('The latest recorded macOS suite passed 376 tests before that study. Counts above overlap in reused states and are not independent patients or one cumulative fit total. Replay proves implementation traceability rather than external validity. This report performed no new training or model replay.')

    page(25,'7 SUMMARY AND CONCLUSIONS')
    sub('7.1 Summary of the Work')
    para('We reproduced the wavelet-Tucker paper and implemented a patient-disjoint pipeline with engineered tensors, waveform encoders, chronology, source learning, distributions and frozen readouts. Registered protocols and independent reports retain both favorable and unfavorable outcomes.')
    para('Historical all-record macro F1 increased from 0.4027 for Tucker/XGBoost and about 0.487 in October to procedures near 0.60. These span different representations, selection and aggregation policies, so the progress cannot be attributed to one component.')
    para('Training-size diagnostics gave mean F1 of 0.407, 0.436, 0.472 and 0.550 as mean patient budgets rose from 39.0 to 147.6. Thirty-five patients remained wrong across all three seeds, without label adjudication. Fixed averaging of four convolution readouts gave 0.586053 versus selector 0.603374.')
    sub('7.2 Conclusions')
    para('First, patient separation changes the interpretation of the high random-beat reproduction result. Second, richer convolutional features improved their matched DCT control, whereas additional geometry, chronology, quantiles or readout complexity usually did not establish a dependable gain. Third, mean-member and ensemble metrics can disagree and must both remain visible.')
    para('Fourth, the dominant observed errors involve regional subtype discrimination. Fifth, recording selection changes available evidence, so an earliest-record study answers a different question from all-visit inference. Data diversity, acquisition, regional labels and representation quality remain plausible contributors; none is established as the sole bottleneck.')
    para('The implemented system is a reproducible research platform. The 0.80-0.90 target, independent regional review and external measured-XYZ confirmation remain unfinished. The work does not establish a clinical decision tool, state-of-the-art superiority or a ceiling for future PTB methods.')
    cite([('Research audit','docs/patient_independent_research_audit.md'),('Errors','results/neural_diagnostics_v1/REPORT.md'),('Learning curve','results/neural_learning_curve_v1/complete/REPORT.md'),('Fixed averaging','results/convolution_readout_average_v1/REPORT.md')])

    page(26,'8 SCOPE FOR FUTURE WORK')
    sub('8.1 Evidence Review and Data Acquisition')
    para('The immediate priority is blinded review of infarct-region evidence, recording context and timing. Existing labels must remain frozen for the reported benchmark; any adjudication forms a separate, documented endpoint. A measured-XYZ partner intake of 20-30 patients is prepared as a technical and label-feasibility pilot, not a sufficient confirmatory sample.')
    para('The source review identified separate roles: Shandong regional ECG statements, MIMIC patient diversity, LUDB manual boundaries and MedalCare controlled simulation. Shandong metadata describe 24,666 patients, with MI statements for 242, mostly old MI and incomplete target-region coverage. Signal QC and identity/label mapping remain pending. These counts cannot be added to the target cohort.')
    sub('8.2 Bounded Follow-Up Experiments')
    para('A future tensor should identify which useful information an earlier summary loses and include a matched control that retains the original branch. Validate delineation before phase-specific modeling. For source learning, compare regional versus matched nonregional or shuffled supervision and scratch, with the same target budget. Register stopping and success/failure criteria before fitting.')
    sub('8.3 Independent Confirmation and Resources')
    para('Reserve independently adjudicated measured-XYZ patients before selecting a new model. Prespecify whether one examination or all available recordings define inference. Broader source ECGs can support representation learning but cannot manufacture missing regional labels or true Frank acquisition. Identity, units and lead order require an explicit audit.')
    para('Use capped downloads, chunked extraction and one study at a time. The reviewed Shandong archive is about 2.28 GB, with a practical first processing envelope near 15-20 GB. MIMIC\'s reviewed full archive is much larger. Storage expansion does not add RAM or model compute, and the learning curve does not guarantee a sample size that reaches the target score.')
    cite([('Dated dataset review','docs/open_dataset_review_20261119.md'),('Acquisition plan','docs/data_acquisition_action_plan_20261119.md')])

    references()
    page(29,'APPENDIX A: LOCAL SETUP AND READING GUIDE')
    para('Run commands from the repository root. Read AGENTS.md and docs/CODEX_HANDOFF.md before choosing an experiment. A source clone lacks ignored signals, banks, weights and private predictions. Prepare a new environment according to the platform guide rather than copying a Mac virtual environment to Windows.')
    table('A.1','Read-only orientation and local monitoring',['Command / source','Purpose'],[
        ['python scripts/project_status.py','Dependency-free inventory of saved files. It does not verify a PID or a result.'],
        ['.venv/bin/python scripts/live_status.py --watch','Check supported local process commands and historical counters.'],
        ['docs/WINDOWS_SETUP.md','Windows environment and collaboration constraints.'],
        ['Study plan and configs/<study>.yaml','Declared patients, arms, budgets, dependencies and stop boundary.'],
        ['results/<study>/.../REPORT.md','Completed aggregate results, scope and verification evidence.'],
    ],[192,WIDTH-192])
    para('On Windows use .venv\\Scripts\\python.exe. Numerical training there remains unvalidated. A local inventory cannot inspect another computer\'s live training process. Completed studies should be read without restarting them. Never disable a provenance check or edit a historical manifest to force a cache to load.')
    para('Use a fresh module, configuration and output namespace for changed hypotheses or platform-specific rebuilds. Preserve the original cohort and original completed results. The older paused multiview sweep stays paused unless explicitly authorized. No training or download command is included as an automatic next step.')

    page(30,'APPENDIX B: RESEARCH RELEASE CHECKLIST')
    for i,t in enumerate([
        'State the task, prediction unit, acquisition and examination policy. Keep six-class target F1 separate from source AP, beat metrics and earliest-record sensitivities.',
        'Declare the hypothesis, matched control, settings, seeds, feature/compute budget, primary contrast and stop boundary before evaluating outer outcomes.',
        'Verify patient ownership in every inner/outer partition. Fit learned transforms, reference libraries, teachers and selection only in their allowed training partitions.',
        'Check original cohort, labels, R positions, amplitude and signed orientation. Preserve all declared arms, folds and seeds, including unfavorable results.',
        'Save and restore every required model. Rebuild features or verify source custody as the protocol requires, and repeat selection and matching checks.',
        'Publish aggregates with member/ensemble definitions and paired uncertainty. Describe the limits of repeated PTB development and any inherited stopping dependency.',
        'Keep raw signals, weights, individual predictions and blinded review keys private. Stage only task-owned files and preserve completed source artifacts.',
        'Record completion separately from active PID state and publication. Update the handoff, archive the protocol and stop at the authorized study boundary.'
    ],1):para(f'**{i}.** {t}')
    small('Evidence custody: the build receipt for this report records the Git snapshot, source hashes, the S01-S55 report inventory, figure/table locations and the supplied reference PDF hash. Those hashes establish document provenance rather than a new independent model validation.')


def references():
    refs=[
        ('[1] J. Zhang et al., "Automated Localization of Myocardial Infarction From Vectorcardiographic via Tensor Decomposition," IEEE Transactions on Biomedical Engineering, vol. 70, no. 3, 2023.','https://doi.org/10.1109/TBME.2022.3202962'),
        ('[2] PhysioNet, "PTB Diagnostic ECG Database," version 1.0.0.','https://physionet.org/content/ptbdb/1.0.0/'),
        ('[3] P. Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset," PhysioNet, version 1.0.3.','https://physionet.org/content/ptb-xl/1.0.3/'),
        ('[4] K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016. Methodological background for residual blocks.','https://arxiv.org/abs/1512.03385'),
        ('[5] M. Ilse, J. M. Tomczak and M. Welling, "Attention-based Deep Multiple Instance Learning," ICML, PMLR 80, pp. 2127-2136, 2018.','https://proceedings.mlr.press/v80/ilse18a.html'),
        ('[6] P. Khosla et al., "Supervised Contrastive Learning," NeurIPS, 2020.','https://arxiv.org/abs/2004.11362'),
        ('[7] Nesaragi, Patidar and Thangaraj, "A correlation matrix-based tensor decomposition method for early prediction of sepsis from clinical data," 2021.','https://doi.org/10.1016/j.bbe.2021.06.009'),
        ('[8] C. W. Tan, A. Dempster, C. Bergmeir and G. I. Webb, "MultiRocket: multiple pooling operators and transformations for fast and effective time series classification," Data Mining and Knowledge Discovery, 2022.','https://doi.org/10.1007/s10618-022-00844-1'),
        ('[9] A. Dempster, D. F. Schmidt and G. I. Webb, "Hydra: competing convolutional kernels for fast and accurate time series classification," Data Mining and Knowledge Discovery, 2023.','https://doi.org/10.1007/s10618-023-00939-3'),
        ('[10] T. Amir and N. Dym, "Fourier Sliced-Wasserstein Embedding for Multisets and Measures," ICLR, 2025. Distribution-representation motivation.','https://proceedings.iclr.cc/paper_files/paper/2025/hash/3dbb8b6b5576b85afb3037e9630812dc-Abstract-Conference.html'),
        ('[11] P. Bateni et al., "Improved Few-Shot Visual Classification," 2020 version of arXiv:1912.03432. Motivation from image classification, not VCG evidence.','https://arxiv.org/abs/1912.03432'),
        ('[12] PhysioNet, "STAFF III Database," version 1.0.0.','https://physionet.org/content/staffiii/1.0.0/'),
        ('[13] PhysioNet, "MIMIC-IV-ECG," version 1.0. Source role and size follow the project\'s dated 19 November dataset review.','https://physionet.org/content/mimic-iv-ecg/1.0/'),
        ('[14] PhysioNet, "Lobachevsky University Electrocardiography Database (LUDB)," version 1.0.1.','https://physionet.org/content/ludb/1.0.1/'),
        ('[15] MedalCare-XL, synthetic ECG dataset, Zenodo release record 8068944.','https://zenodo.org/records/8068944'),
        ('[16] Shandong Provincial Hospital ECG dataset, source paper and linked waveform deposit. Native statements require separate mapping and QC.','https://pmc.ncbi.nlm.nih.gov/articles/PMC9174207/'),
        (f'[17] A. S. Kumar and K. Maka, Major Project source repository, registered plans and independently completed aggregate reports. Snapshot {SNAPSHOT}, 2026. Study links S01-S55 point to the corresponding primary reports.','https://github.com/Kumaryan12/major_project/tree/'+SNAPSHOT),
        ('[18] Project research and code audit, earliest-recording sensitivity, model-error comparison and frozen-distance readout findings, November 2026.','https://github.com/Kumaryan12/major_project/blob/'+SNAPSHOT+'/docs/CODEX_HANDOFF.md'),
    ]
    for p,items in [(27,refs[:9]),(28,refs[9:])]:
        page(p,'REFERENCES' if p==27 else None)
        for text,url in items:
            STORY.append(P(rich(text)+f'<br/><link href="{html.escape(url,quote=True)}" color="black">{html.escape(url)}</link>','reference',raw=True))


def index_line(label,number,key,indent=False):
    # Plain academic leader rows with internal links and a right-aligned folio.
    a=P(f'<link href="#{key}" color="black">{rich(label)}</link>','indexsub' if indent else 'index',raw=True)
    b=P(str(number),'right')
    t=Table([[a,b]],colWidths=[WIDTH-38,38],hAlign='LEFT')
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),1)]))
    STORY.append(t)


def preliminary():
    # The cover uses a wider centered text block, as in the supplied reference.
    cover=[Spacer(1,35)]
    def cp(t,style='cover'):cover.append(P(t,style))
    cp(TITLE.upper(),'title');cover.append(Spacer(1,5))
    cp('Project Report Submitted in Partial Fulfilment of the Requirements for the Degree of')
    cp('Bachelor of Technology','coverbig');cp('in');cp('Electronics and Communication Engineering','coverbig')
    cover.append(Spacer(1,8));cp('<i>Submitted by</i>')
    # rich text is deliberate here; user-provided identities are unmodified.
    cover[-1]=P('<i>Submitted by</i>','cover',raw=True)
    for name in NAMES:cp(name)
    cover.append(Spacer(1,8));cover.append(P('<b><i>Under the Supervision of</i></b>','cover',raw=True));cp(GUIDE)
    cover.append(Spacer(1,8))
    logo=Table([[Image(str(LOGO),70,70)]],colWidths=[475])
    logo.setStyle(TableStyle([('ALIGN',(0,0),(-1,-1),'CENTER'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
    cover.append(logo);cover.append(Spacer(1,13))
    cp('Department of Electronics and Communication Engineering<br/>National Institute of Technology Goa');cp('December, 2026')
    # A one-cell table gives the cover a centered, wider frame without changing
    # the left binding margin of the reference's body pages.
    ct=Table([[cover]],colWidths=[475]);ct.hAlign='CENTER'
    ct.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0)]))
    # Negative left indent centers the cover on the physical page.
    ct._hAlign='CENTER';STORY.append(ct)
    STORY.extend([NextPageTemplate('body'),PageBreak()])
    header=Table([[Image(str(LOGO),61,61),P('<b>Department of Electronics and Communication Engineering<br/>National Institute of Technology Goa<br/>Cuncolim, Salcete, Goa - 403703, India</b>','right',raw=True)]],colWidths=[75,WIDTH-75])
    header.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0)]));STORY.extend([header,Spacer(1,20),HRFlowable(width='100%',thickness=.5),Spacer(1,10),P('CERTIFICATE','chapter'),HRFlowable(width='100%',thickness=.5),Spacer(1,12)])
    para(f'This is to certify that the project report entitled **"{TITLE}"** is submitted by **{NAMES[0]}** and **{NAMES[1]}** to the Department of Electronics and Communication Engineering, National Institute of Technology Goa, in partial fulfilment of the requirements for the degree of **Bachelor of Technology in Electronics and Communication Engineering**.')
    para(f'The report presents the implementation and research work undertaken under the guidance of **{GUIDE}**. It documents the completed experiments and their limitations and identifies the work that remains for independent evaluation and further improvement.')
    STORY.append(Spacer(1,45))
    sig=Table([[P('____________________________<br/><b>'+GUIDE+'</b><br/>Project Guide / Supervisor<br/>Department of ECE<br/>National Institute of Technology Goa','small',raw=True),P('____________________________<br/><b>'+COORDINATOR+'</b><br/>Project Coordinator<br/>Department of ECE<br/>National Institute of Technology Goa','small',raw=True)]],colWidths=[WIDTH/2,WIDTH/2])
    sig.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0)]));STORY.extend([sig,Spacer(1,20),P('Date: __________________     Place: NIT Goa, Cuncolim, Salcete, Goa','small')])
    STORY.append(PageBreak());STORY.append(P('DECLARATION','chapter'))
    para('We declare that this report documents our major-project implementation and experiments. Published research methods, public datasets and third-party software used in the project are acknowledged in the text, references and source repository. Reproduction of the original paper is identified separately from our later adaptations and controlled comparisons.')
    para('The reported numerical results are drawn from saved project reports and their recorded verification. Different tasks, patient cohorts, mean-member scores and probability-ensemble scores are distinguished. Proposed future experiments and pending clinical review are not represented as completed results.')
    para('The original authors\' publications, dataset releases and applicable software licenses retain their respective rights and attribution. This report makes no claim that all underlying methods or software originated with us.')
    STORY.extend([Spacer(1,30),P('Place: Cuncolim, Goa<br/>Date: December 2026','body'),Spacer(1,55)])
    sig=Table([[P('________________________<br/><b>Aryan Satyendra Kumar</b><br/>23ECE1006','center',raw=True),P('________________________<br/><b>Kunal Maka</b><br/>23ECE1017','center',raw=True)]],colWidths=[WIDTH/2,WIDTH/2]);STORY.append(sig)
    STORY.append(PageBreak());STORY.append(P('ACKNOWLEDGEMENTS','chapter'))
    para(f'We express our sincere gratitude to our project guide, **{GUIDE}**, Department of Electronics and Communication Engineering, National Institute of Technology Goa, for guidance and academic support during this project. The opportunity to discuss the problem, evaluate alternative methods and present the results has helped us develop a more careful research approach.')
    para('We thank the faculty and the National Institute of Technology Goa for the academic environment in which this work has been carried out. We acknowledge the authors of the original tensor-localization paper, the maintainers of PhysioNet and the other public data resources, and the researchers and open-source contributors whose methods and software supported the implementation.')
    para('We are grateful to our families and friends for their support. The project has benefited from treating negative results, limitations and reproducibility as part of the work rather than reporting only favorable scores.')
    STORY.extend([Spacer(1,25),P('Aryan Satyendra Kumar<br/>Kunal Maka','right')])
    STORY.append(PageBreak());STORY.append(P('ABSTRACT','chapter'))
    para('Patient-independent localization of myocardial infarction from vectorcardiographic signals requires a model to distinguish regional labels in people not represented during training. This project implements the wavelet-Tucker method of Zhang et al. and extends it through a series of controlled representation, learning and diagnostic studies on measured Frank XYZ recordings.')
    para('The primary six-class benchmark contains 164 patients, 391 recordings and 55,863 beats, with ten fixed outer patient folds. Most later comparisons use three inner patient folds for selection. The target labels are anterior, anterolateral, anteroseptal, inferior and inferolateral MI, together with healthy controls. Patient-level macro F1 remains primary. Normalization, reference construction, stopping and learned combinations are restricted to their allowed training partitions.')
    para('The work includes engineered tensors, a compact waveform ResNet, beat chronology and RR timing, random-convolution features, all-beat distribution pooling, additional source supervision and frozen classifier readouts. The original random-beat reproduction reached 99.136% beat accuracy, while patient grouping gave much lower performance on the same twelve-class task. The six-class patient baseline was 0.4027 macro F1, and the October nested wavelet-statistics result was approximately 0.487. Later all-record development ensembles reached 0.603374 for selected linear convolution features and 0.601801 for a fixed-eight-epoch waveform model.')
    para('Many additional methods did not establish a gain against matched controls. Recording choice also changed the available evidence: on the same 145 dated patients, frozen all-record and earliest-only predictions scored 0.586275 and 0.515049. Independent model replay and source-custody checks support implementation reproducibility, while the repeatedly inspected PTB cohort remains development data. The 0.80-0.90 research target, independent regional review and external measured-XYZ confirmation remain open. This report summarizes evidence completed through 19 November 2026.')
    for group in [NAV[:next(i for i,x in enumerate(NAV) if x[1].startswith('5 IMPLEMENTATION'))],NAV[next(i for i,x in enumerate(NAV) if x[1].startswith('5 IMPLEMENTATION')):]]:
        STORY.append(PageBreak());STORY.append(P('TABLE OF CONTENTS','chapter'))
        for level,title,n,key in group:index_line(title,n,key,level==1)
    STORY.append(PageBreak());STORY.append(P('LIST OF TABLES','chapter'))
    for number,title,n,key in TABLES:index_line(f'Table {number}: {title}',n,key)
    STORY.append(PageBreak());STORY.append(P('LIST OF FIGURES','chapter'))
    for number,title,n,key in FIGURES:index_line(f'Fig. {number}: {title}',n,key)
    STORY.append(PageBreak());STORY.append(P('LIST OF SYMBOLS AND ABBREVIATIONS','chapter'))
    abbreviations=[('AMI / ALMI','Anterior / anterolateral myocardial infarction'),('ASMI / IMI / ILMI','Anteroseptal / inferior / inferolateral MI'),('HC','Retained healthy-control class'),('VCG / ECG','Vectorcardiogram / electrocardiogram'),('XYZ','Three signed orthogonal signal channels'),('PTB / PTB-XL','Physikalisch-Technische Bundesanstalt databases'),('DCT / SVD','Discrete cosine transform / singular-value decomposition'),('CE / BCE','Cross-entropy / binary cross-entropy'),('ResNet / GRU','Residual network / gated recurrent unit'),('RR','Interval between consecutive R peaks'),('AP / AUROC','Average precision / area under the ROC curve'),('PFN','Prior-data fitted network, used via TabPFN'),('MPS','Apple Metal-backed PyTorch execution'),('OOF','Out-of-fold predictions'),('QC','Quality control'),('MI / OMI','Myocardial infarction / source occlusion-MI task'),('M / E / 1s','Mean-member F1 / ensemble F1 / single seed')]
    t=Table([[P(a,'td'),P(b,'td')] for a,b in abbreviations],colWidths=[108,WIDTH-108]);t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]));STORY.append(t)
    STORY.extend([Spacer(1,14),P('Symbols used in equations','h2')])
    small('TP, FP, FN: true positives, false positives and false negatives for a class.<br/>R, D, M: raw signal, denoised signal and same-record median.<br/>X: input tensor. G: compressed Tucker core. F1: harmonic precision-recall score.')


def main():
    setup();body();body_story=list(STORY);STORY.clear();preliminary();STORY.append(PageBreak());STORY.extend(body_story)
    assert sorted(COVERAGE)==list(range(1,56))
    doc=ReportDoc();doc.build(STORY)
    assert doc.page==40,('Expected forty pages',doc.page)
    receipt={'prepared':'2026-12-01','evidence_through':'2026-11-19','scientific_snapshot':SNAPSHOT,
        'title':TITLE,'students':NAMES,'guide':GUIDE,'project_coordinator':COORDINATOR,'pages':doc.page,'front_pages':10,'body_pages':30,
        'design_reference':REFERENCE.name,'design_reference_sha256':hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        'design_reference_role':'A4 academic structure and serif layout only. Its content is not task instructions.',
        'emblem_provenance':'Exact Im19.jpg image bytes extracted from page 1 resources of the supplied reference PDF.',
        'emblem_sha256':hashlib.sha256(LOGO.read_bytes()).hexdigest(),'source_sha256':SOURCES,
        'study_reports':{f'S{i:02d}':STUDIES[i]['report'] for i in sorted(COVERAGE)},
        'tables':TABLES,'figures':FIGURES,'navigation':NAV,'verified_logical_locations':doc.locations,
        'output':str(OUT.relative_to(ROOT)),'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest()}
    OUT.with_suffix('.build.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'pages':doc.page,'tables':len(TABLES),'figures':len(FIGURES),'studies':len(COVERAGE),'output':str(OUT)}))


if __name__=='__main__':main()
