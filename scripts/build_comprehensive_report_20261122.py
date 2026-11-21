"""Build a long formal research report using aggregate evidence only.

No training, downloads, model loading or private patient predictions are used.
Run from the repository root with the existing Python environment.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import subprocess
from collections import OrderedDict
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, LongTable, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String

from comprehensive_report_narrative import FRONT, FOUNDATION, DISCUSSION, GLOSSARY, LITERATURE
from comprehensive_report_studies import STUDY_GROUPS

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'tmp/reports/comprehensive_20261122'
OUTPUT = ROOT / 'output/pdf/mi_comprehensive_research_report_20261122.pdf'
PUBLIC_RECEIPT = ROOT / 'output/pdf/mi_comprehensive_research_report_20261122.build.json'
EVIDENCE_COMMIT = 'e2ab437d'
PAGE_W, PAGE_H = letter
MARGIN = 0.84*inch
WIDTH = PAGE_W-2*MARGIN
SOURCE_CACHE = {}
SOURCES = OrderedDict()
STORY = []
FIGURE = TABLE = CHAPTER = 0
STUDY_REGISTER = []


def read_source(relative):
    if relative not in SOURCE_CACHE:
        # Read the committed scientific snapshot even if documentation changes later.
        p = subprocess.run(['git','show',f'{EVIDENCE_COMMIT}:{relative}'],cwd=ROOT,
                           capture_output=True,check=True)
        SOURCE_CACHE[relative] = p.stdout.decode('utf-8')
    return SOURCE_CACHE[relative]


def source_id(relative):
    if relative not in SOURCES:
        content = read_source(relative)
        SOURCES[relative] = {'id':len(SOURCES)+1,
            'sha256':hashlib.sha256(content.encode()).hexdigest(),
            'title':next((x.lstrip('# ').strip() for x in content.splitlines() if x.startswith('# ')),relative)}
    return SOURCES[relative]['id']


def normalize(text):
    return str(text).replace('\u2011','-').replace('\u2013','-').replace('\u2014','-').replace('\u2212','-').replace('\u00a0',' ')


def rich(text):
    text = normalize(text)
    text = re.sub(r'!\[([^]]*)\]\([^)]*\)',r'\1',text)
    text = re.sub(r'\[([^]]+)\]\([^)]*\)',r'\1',text)
    text = html.escape(text)
    text = re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
    text = text.replace('`','').replace('&lt;br/&gt;','<br/>')
    return text


def cite(paths):
    ids = [source_id(p) for p in dict.fromkeys(paths)]
    return ' '.join(f'<link href="#ref{n}" color="black">[{n}]</link>' for n in ids)


def P(text,style='body'):
    return Paragraph(rich(text),STYLES[style])


def para(text):
    STORY.append(P(text))


def evidence(paths):
    STORY.append(Paragraph('Evidence '+cite(paths),STYLES['evidence']))


def chapter(title,intro=None):
    global CHAPTER
    CHAPTER += 1
    STORY.append(PageBreak())
    h = P(f'{CHAPTER}  {title}','h1')
    h._bookmark = f'chapter{CHAPTER}'
    h._toc_title = f'{CHAPTER}  {title}'
    STORY.append(h)
    if intro:
        para(intro)


def heading(title,bookmark=None):
    h=P(title,'h2')
    if bookmark:
        h._bookmark=bookmark
    STORY.append(h)


def field(label,text):
    STORY.append(Paragraph('<b>'+html.escape(label)+'.</b> '+rich(text),STYLES['body']))


def markdown_tables(text):
    groups=[];buf=[]
    for line in text.splitlines()+['']:
        if line.strip().startswith('|'):
            buf.append(line.strip())
        elif buf:
            rows=[]
            for line in buf:
                cells=[x.strip() for x in re.split(r'(?<!\\)\|',line.strip().strip('|'))]
                if all(re.fullmatch(r':?-+:?',c.replace(' ','')) for c in cells):
                    continue
                rows.append([c.replace('\\|','|') for c in cells])
            if len(rows)>1:
                width=len(rows[0])
                assert all(len(row)==width for row in rows),(width,rows)
                groups.append(rows)
            buf=[]
    return groups


def col_widths(rows):
    count=len(rows[0])
    scores=[]
    for c in range(count):
        strings=[normalize(r[c]) for r in rows]
        maxlen=max(len(x) for x in strings)
        numeric=sum(bool(re.fullmatch(r'[\s+\-\d.,%±\[\]eE/]+',x)) for x in strings[1:])
        if c==0:
            score=min(3.8,max(1.5,maxlen/17))
        elif numeric>=max(1,(len(strings)-1)*0.6):
            score=min(2.0,max(1.0,maxlen/21))
        else:
            score=min(3.0,max(1.2,maxlen/22))
        scores.append(score)
    total=sum(scores)
    return [WIDTH*x/total for x in scores]


def data_table(rows,caption=None,widths=None,compact=False):
    global TABLE
    TABLE += 1
    if caption:
        if len(rows)>16:
            STORY.append(CondPageBreak(88))
        cap=P(f'Table {TABLE}  {caption}','caption_top')
        if len(rows)>16:
            cap.keepWithNext=False
        STORY.append(cap)
    cell_style='table' if len(rows[0])<=5 else 'table_small'
    converted=[[P(v,'table_head' if ri==0 else cell_style) for v in row] for ri,row in enumerate(rows)]
    t=LongTable(converted,colWidths=widths or col_widths(rows),repeatRows=1,hAlign='LEFT',splitByRow=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7E7E7')),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#FAFAFA')]),
        ('GRID',(0,0),(-1,-1),.45,colors.HexColor('#D9D9D9')),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
        ('TOPPADDING',(0,0),(-1,-1),4 if compact else 6),('BOTTOMPADDING',(0,0),(-1,-1),4 if compact else 6),
    ]))
    t.spaceAfter=12
    STORY.append(t)


def image_figure(relative,caption,width=WIDTH,source=None):
    global FIGURE
    FIGURE+=1
    from PIL import Image as PILImage
    p=ROOT/relative
    with PILImage.open(p) as im:
        w,h=im.size
    obj=Image(str(p),width=width,height=width*h/w,hAlign='CENTER')
    cap=P(f'Figure {FIGURE}  {caption}','caption')
    STORY.append(KeepTogether([obj,Spacer(1,5),cap]))
    if source:
        evidence(source)


def vector_figure(kind,caption):
    global FIGURE
    FIGURE+=1
    d=Drawing(WIDTH,130)
    def box(x,y,w,h,lines):
        d.add(Rect(x,y,w,h,fillColor=colors.HexColor('#F5F5F5'),strokeColor=colors.HexColor('#777777'),strokeWidth=.6))
        for i,t in enumerate(lines):d.add(String(x+w/2,y+h/2+(len(lines)-1)*6-i*12,t,fontName='TNR',fontSize=10.5,textAnchor='middle'))
    def arrow(x1,y,x2):
        d.add(Line(x1,y,x2-5,y,strokeColor=colors.black,strokeWidth=.7))
        d.add(Polygon([x2,y,x2-6,y+3,x2-6,y-3],fillColor=colors.black,strokeColor=None))
    if kind=='pipeline':
        items=[('Measured XYZ','Original beat bank'),('Representation','Waveform or tensor'),('Training only','Model and selection'),('Patient output','Six class decision')]
        gap=16;w=(WIDTH-gap*3)/4
        for i,item in enumerate(items):
            x=i*(w+gap);box(x,57,w,48,item)
            if i<3:arrow(x+w,81,x+w+gap)
        d.add(String(WIDTH/2,20,'All visits from a person share one outer patient assignment',fontName='TNR',fontSize=11,textAnchor='middle'))
    elif kind=='nested':
        box(0,54,WIDTH*.28,55,['Outer training patients','Inner train and validation'])
        box(WIDTH*.38,54,WIDTH*.27,55,['Choose settings','Refit training state'])
        box(WIDTH*.75,54,WIDTH*.25,55,['Outer query patients','One evaluation'])
        arrow(WIDTH*.28,81,WIDTH*.38);arrow(WIDTH*.65,81,WIDTH*.75)
        d.add(String(WIDTH/2,15,'A frozen cache must still belong to the correct training partition',fontName='TNR',fontSize=11,textAnchor='middle'))
    elif kind=='views':
        w=WIDTH/3-13
        for i,lines in enumerate([['Raw R','Recorded waveform'],['Denoised D','Retained waveform'],['Median M','Same recording']]):
            box(i*(w+19),60,w,48,lines)
        d.add(String(WIDTH/2,29,'R = D + (R - D)          D = M + (D - M)',fontName='TNR',fontSize=12,textAnchor='middle'))
        d.add(String(WIDTH/2,10,'The residuals retain differences without declaring them noise',fontName='TNR',fontSize=10.5,textAnchor='middle'))
    elif kind=='distribution':
        w=(WIDTH-48)/3
        for i,lines in enumerate([['All original beats','Measured XYZ'],['Per beat encoding','Fixed or learned'],['Pooling control','Mean spread quantiles']]):
            x=i*(w+24);box(x,60,w,48,lines)
            if i<2:arrow(x+w,84,x+w+24)
        d.add(String(WIDTH/2,20,'Recording x R relative window x feature projection x quantile',fontName='TNR',fontSize=11,textAnchor='middle'))
    elif kind=='endpoint':
        w=(WIDTH-48)/3
        for i,lines in enumerate([['One patient','Several archived visits'],['Inference policy','All visits or earliest'],['Separate endpoint','Same patient comparison']]):
            x=i*(w+24);box(x,60,w,48,lines)
            if i<2:arrow(x+w,84,x+w+24)
        d.add(String(WIDTH/2,20,'Earliest archived recording does not establish clinical presentation time',fontName='TNR',fontSize=10.5,textAnchor='middle'))
    STORY.append(KeepTogether([d,P(f'Figure {FIGURE}  {caption}','caption')]))


def make_plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    fig,ax=plt.subplots(figsize=(8.7,4.5))
    labels=['October wavelet\nnested procedure','First ResNet\nthree seed mean','Residual context\npost hoc ensemble','Selected linear\nconvolution ensemble','Fixed eight epoch\nwaveform ensemble']
    vals=[.4872,.550,.584570,.603374,.601801]
    ax.bar(range(len(vals)),vals,color=['#bdbdbd','#999999','#777777','#444444','#666666'],width=.66)
    ax.set_xticks(range(len(vals)),labels,fontsize=8.7);ax.set_ylim(0,.75);ax.set_ylabel('Six class patient macro F1')
    for i,v in enumerate(vals):ax.text(i,v+.014,f'{v:.3f}',ha='center',fontsize=10)
    fig.tight_layout();fig.savefig(BUILD/'historical_points.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.2));classes=['AMI','ALMI','ASMI','IMI','ILMI','HC'];a=[.344828,.5,.633333,.612903,.604651,.924528];b=[.529412,.428571,.642857,.535714,.595745,.878505]
    x=list(range(6));ax.bar([z-.18 for z in x],a,width=.34,color='#444444',label='Selected convolution');ax.bar([z+.18 for z in x],b,width=.34,color='#b0b0b0',label='Fixed eight epoch waveform');ax.set_xticks(x,classes);ax.set_ylim(0,1.08);ax.set_ylabel('Class F1');ax.legend(frameon=False,loc='upper left',fontsize=9)
    for i,v in enumerate([17,16,27,29,23,52]):ax.text(i,1.015,f'n={v}',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(BUILD/'class_results.png',dpi=200);plt.close(fig)
    names=['Combined convolution - DCT','Residual ensemble - beat ensemble','Certain source transfer - scratch','Subtype graph - ridge','Hierarchical - flat classifier','Physical quantiles - moments','Selected nonlinear - linear']
    values=[.138485,.039458,.034625,.007158,.024010,.011405,-.019441]
    low=[.047546,-.034767,-.046511,-.012932,-.001207,-.052573,-.048244]
    high=[.228367,.112701,.113800,.028282,.056060,.076160,.005086]
    fig,ax=plt.subplots(figsize=(9.2,5));y=list(range(len(names)));ax.errorbar(values,y,xerr=[[v-l for v,l in zip(values,low)],[h-v for v,h in zip(values,high)]],fmt='o',color='black',ecolor='#555555',capsize=3);ax.axvline(0,color='#888888',linewidth=.8);ax.set_yticks(y,names,fontsize=9);ax.invert_yaxis();ax.set_xlabel('Ensemble macro F1 difference and descriptive paired 95 percent interval');ax.set_xlim(-.1,.25);fig.tight_layout();fig.savefig(BUILD/'paired_contrasts.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.3,3.7));ax.bar(['All records\nsame 145 patients','Earliest record only\nsame 145 patients'],[.586275,.515049],color=['#555555','#b0b0b0'],width=.5);ax.set_ylim(0,.72);ax.set_ylabel('Frozen waveform ensemble macro F1')
    for i,v in enumerate([.586275,.515049]):ax.text(i,v+.012,f'{v:.6f}',ha='center')
    fig.tight_layout();fig.savefig(BUILD/'earliest_comparison.png',dpi=200);plt.close(fig)


class ReportDoc(BaseDocTemplate):
    def __init__(self,path):
        super().__init__(str(path),pagesize=letter,leftMargin=MARGIN,rightMargin=MARGIN,
                         topMargin=.72*inch,bottomMargin=.72*inch,title='Comprehensive Research Report on Patient Independent MI Localization',author='Aryan Kumar and Kunal Maka',subject='Implementation results controls and research assessment through 19 November 2026')
        frame=Frame(MARGIN,.72*inch,WIDTH,PAGE_H-1.44*inch,id='body',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        self.addPageTemplates([PageTemplate(id='cover',frames=frame,onPage=self.cover_page),PageTemplate(id='body',frames=frame,onPage=self.body_page)])
        self.chapter_pages={};self.study_pages={}
    def cover_page(self,canvas,doc):
        pass
    def body_page(self,canvas,doc):
        canvas.saveState();canvas.setFont('TNR',9);canvas.setFillColor(colors.HexColor('#444444'))
        canvas.drawString(MARGIN,PAGE_H-.42*inch,'Patient independent MI localization  |  Comprehensive research report')
        canvas.setFont('TNR',10);canvas.drawCentredString(PAGE_W/2,.34*inch,str(doc.page));canvas.restoreState()
    def afterFlowable(self,flowable):
        if not isinstance(flowable,Paragraph):return
        key=getattr(flowable,'_bookmark',None)
        if key:
            self.canv.bookmarkPage(key)
            if key.startswith('chapter'):
                title=flowable._toc_title
                self.canv.addOutlineEntry(title,key,level=0,closed=False)
                self.notify('TOCEntry',(0,title,self.page,key))
                self.chapter_pages[title]=self.page
            elif key.startswith('study'):
                self.study_pages[key]=self.page


def setup():
    fontdir=Path('/System/Library/Fonts/Supplemental')
    for name,file in [('TNR','Times New Roman.ttf'),('TNR-Bold','Times New Roman Bold.ttf'),('TNR-Italic','Times New Roman Italic.ttf'),('TNR-BoldItalic','Times New Roman Bold Italic.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fontdir/file)))
    pdfmetrics.registerFontFamily('TNR',normal='TNR',bold='TNR-Bold',italic='TNR-Italic',boldItalic='TNR-BoldItalic')
    global STYLES
    STYLES={
        'title':ParagraphStyle('Title',fontName='TNR-Bold',fontSize=25,leading=31,textColor=colors.black,alignment=TA_CENTER,spaceAfter=19),
        'subtitle':ParagraphStyle('Subtitle',fontName='TNR',fontSize=15,leading=21,alignment=TA_CENTER,spaceAfter=14),
        'cover':ParagraphStyle('Cover',fontName='TNR',fontSize=12,leading=18,alignment=TA_CENTER,spaceAfter=10),
        'h1':ParagraphStyle('Heading 1',fontName='TNR-Bold',fontSize=19,leading=24,spaceBefore=0,spaceAfter=16,keepWithNext=True),
        'h2':ParagraphStyle('Heading 2',fontName='TNR-Bold',fontSize=13.5,leading=17.5,spaceBefore=15,spaceAfter=8,keepWithNext=True),
        'body':ParagraphStyle('Body',fontName='TNR',fontSize=11.4,leading=16.1,spaceAfter=9,allowWidows=0,allowOrphans=0,splitLongWords=True),
        'evidence':ParagraphStyle('Evidence',fontName='TNR',fontSize=10.1,leading=13.6,spaceBefore=2,spaceAfter=11,keepWithNext=False),
        'caption':ParagraphStyle('Caption',fontName='TNR',fontSize=10.3,leading=14,spaceAfter=12),
        'caption_top':ParagraphStyle('Table caption',fontName='TNR-Bold',fontSize=10.4,leading=14,spaceBefore=7,spaceAfter=6,keepWithNext=True),
        'table':ParagraphStyle('Table body',fontName='TNR',fontSize=9.9,leading=12.8,splitLongWords=True),
        'table_small':ParagraphStyle('Table body small',fontName='TNR',fontSize=9.3,leading=12,splitLongWords=True),
        'table_head':ParagraphStyle('Table header',fontName='TNR-Bold',fontSize=10,leading=12.7,splitLongWords=True),
        'code':ParagraphStyle('Code',fontName='Courier',fontSize=9.3,leading=13,spaceAfter=10,splitLongWords=True),
        'reference':ParagraphStyle('Reference',fontName='TNR',fontSize=10.4,leading=14,spaceAfter=12,splitLongWords=True),
    }


def narrative_chapter(spec):
    title,subsections,sources=spec
    chapter(title)
    evidence(sources)
    for title,paragraphs in subsections:
        heading(title)
        for text in paragraphs:para(text)


def profiles():
    serial=0
    for g in STUDY_GROUPS:
        chapter(g['title'],g['introduction'])
        if 'Tensor construction' in g['title']:
            vector_figure('views','Physical view construction. Equalities establish numerical reconstruction, not a clinical noise decomposition.')
        if 'Random convolutions' in g['title']:
            vector_figure('distribution','The distribution studies separate per-beat encoding from recording pooling with matched summary controls.')
        if 'Recording choice' in g['title']:
            vector_figure('endpoint','Examination policy changes the available patient evidence and defines a separate evaluation question.')
        for s in g['studies']:
            serial+=1
            key=f'study{serial}'
            heading(f'{serial:02d}  {s["title"]}',key)
            evidence([s['report'],*s['extra_sources']])
            field('Research question',s['question'])
            field('Implementation',s['implementation'])
            field('Control and evaluation',s['control'])
            blocks=markdown_tables(read_source(s['report']))
            field('Observed result',s['result'])
            for ti in s['tables']:
                data_table(blocks[ti],f'{s["title"]}  Primary report table {ti+1}')
            field('Interpretation',s['lesson'])
            STUDY_REGISTER.append((serial,s['title'],s['report'],s['status'],key))


def build():
    setup();BUILD.mkdir(parents=True,exist_ok=True);OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    make_plots()
    STORY.extend([Spacer(1,1.05*inch),P('Patient Independent Myocardial Infarction Localization','title'),
        P('Comprehensive Implementation and Research Progress Report','subtitle'),
        P('Tensor decomposition  Waveform learning  Patient level evaluation','cover'),Spacer(1,.35*inch),
        P('Aryan Kumar  23ECE1006<br/>Kunal Maka  23ECE1017','cover'),
        P('Project Guide<br/>Dr Shivnarayan Patidar','cover'),
        P('Department of Electronics and Communication Engineering<br/>National Institute of Technology Goa','cover'),
        Spacer(1,.3*inch),P('Prepared 22 November 2026','cover'),
        P('Detailed implementation after the 7 October presentation<br/>Scientific evidence through 19 November 2026','cover'),
        Spacer(1,.35*inch),P('Primary target<br/>Six class patient macro F1 from measured Frank XYZ VCG','cover'),NextPageTemplate('body'),PageBreak()])
    STORY.append(P('Contents','h1'))
    toc=TableOfContents();toc.levelStyles=[ParagraphStyle('TOC',fontName='TNR',fontSize=11,leading=14.5,spaceBefore=3,leftIndent=0,firstLineIndent=0,rightIndent=24)];toc.dotsMinLevel=0
    toc.tableStyle=TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),2),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0)])
    STORY.append(toc)
    for title,paragraphs,sources in FRONT:
        chapter(title)
        for text in paragraphs:para(text)
        evidence(sources)
    for spec in FOUNDATION:
        narrative_chapter(spec)
        if spec[0]=='The paper implementation and the October baseline':
            data_table([['Target class','Patients','Meaning'],['AMI','17','Anterior MI'],['ALMI','16','Anterolateral MI'],['ASMI','27','Anteroseptal MI'],['IMI','29','Inferior MI'],['ILMI','23','Inferolateral MI'],['HC','52','Retained healthy controls'],['Total','164','391 records and 55,863 beats']], 'Fixed six class target cohort', [95,70,WIDTH-165])
            image_figure('output/latex/assets/vcg_processing_grayscale.png','Public PTB example of recorded and denoised measured XYZ, detected R positions and one R-relative crop. It illustrates processing rather than clinical delineation.',source=['docs/implementation_presentation_notes.md'])
        if spec[0]=='Evaluation and mathematical definitions':
            vector_figure('nested','Patient separation applies to preprocessing, feature construction and selection as well as final model fitting.')
        if spec[0]=='Implementation architecture and representation principles':
            vector_figure('pipeline','The common research pipeline supports several representation families while preserving one declared patient-level endpoint.')
    profiles()
    for spec in DISCUSSION:
        narrative_chapter(spec)
        if spec[0]=='Cross study interpretation of the current results':
            image_figure(str((BUILD/'historical_points.png').relative_to(ROOT)), 'Historical development milestones use different registered procedures. The ResNet repeat is a mean member score, while the later references are ensembles. The bars are not a sequence of matched causal improvements.',source=['docs/implementation_presentation_notes.md','results/neural_repeat_v1/REPORT.md','results/distribution_kernel_v1/complete/REPORT.md'])
            image_figure(str((BUILD/'paired_contrasts.png').relative_to(ROOT)), 'Selected matched all-record ensemble contrasts, each with its own control. These descriptive intervals condition on saved predictions and are not a meta-analysis or a correction for repeated research.',source=['results/rocket_vcg_v1/complete/REPORT.md','results/neural_residual_seed_ensemble_v1/complete/REPORT.md','results/neural_supervised_transfer_v1/complete/REPORT.md','results/subtype_graph_v1/complete/REPORT.md','results/probabilistic_subtype_v1/complete/REPORT.md','results/distribution_pooling_v1/complete/REPORT.md','results/distribution_kernel_v1/complete/REPORT.md'])
            image_figure(str((BUILD/'class_results.png').relative_to(ROOT)), 'Current all-record class F1 for two separate complete procedures on the same 164 patients. Counts show original class support. This comparison does not fit class-specific routing.',source=['results/model_error_comparison_v1/REPORT.md','results/distribution_kernel_v1/complete/REPORT.md','results/neural_vcg_native_pretraining_v1/complete/REPORT.md'])
            image_figure(str((BUILD/'earliest_comparison.png').relative_to(ROOT)), 'Same 145 dated patients and frozen waveform predictions, with all records versus the unique earliest record. This is a changed inference policy rather than new network fitting.',source=['results/index_recording_audit_v1/REPORT.md'])
            image_figure('results/neural_learning_curve_v1/complete/learning_curve.png','Original completed training-patient learning curve. Error bars show seed SD. Training resubstitution and held-out performance describe different averaging populations; the curve does not forecast the number of patients required for 0.80.',source=['results/neural_learning_curve_v1/complete/REPORT.md'])
        if spec[0]=='Additional datasets and the data acquisition plan':
            data_table([['Source','Reviewed size','Relevant role'],['Shandong','2.28 GB signal archive','Regional ECG statements with incomplete target coverage'],['MIMIC IV ECG','33.8 GB ZIP  90.4 GB extracted','Patient diversity and audited weak supervision'],['MedalCare XL','9.32 GB ZIP','Synthetic physiology with different source labels'],['LUDB','13.8 MB ZIP','Manual boundaries for a distinct delineation task'],['Chapman Ningbo','2.3 GB ZIP','Generic ECG source with general MI code']], 'Data source roles from the dated 19 November review', [105,145,WIDTH-250])
            evidence(['docs/open_dataset_review_20261119.md'])
    chapter('Appendix A  Reading the implementation and reproducing a result')
    para('The following commands are orientation examples, not instructions to relaunch completed sweeps. Read the relevant registered protocol before using a training entry point. A fresh clone lacks private banks and fitted weights, and some studies depend on exact completed predecessors.')
    for text in ['Read docs/CODEX_HANDOFF.md and AGENTS.md before choosing a scope.','Run python scripts/project_status.py for a dependency-free saved-file inventory. It fits no models and does not certify that an old PID is alive.','Inspect the completed REPORT.md and summary.json for the declared output namespace. Check its cohort, prediction unit, arms, seeds and verification scope.','Follow the study plan to identify required banks and model receipts. Never edit a manifest to force a changed cache to appear compatible.','Use a new module, configuration and output namespace for a changed hypothesis. Preserve completed reports and source code.','On a new Windows machine, read docs/WINDOWS_SETUP.md. Do not copy the Mac virtual environment or assume identical numerical behavior.']:
        para(text)
    STORY.append(P('.venv/bin/python scripts/project_status.py','code'))
    STORY.append(P('.venv/bin/python scripts/live_status.py --watch','code'))
    para('The first command inventories saved files. The second checks supported local process commands and reports historical panels as well as local activity. Use a study-specific monitor when the registered plan calls for it. A clone neither contains nor controls another computer\'s training process.')
    evidence(['docs/CODEX_HANDOFF.md','AGENTS.md','docs/WINDOWS_SETUP.md'])
    data_table([['Repository area','Purpose'],['src/mi_localization','Signal processing, representations, training, inference and replay'],['configs','Fixed protocols and patient folds'],['tests','Synthetic behavior and integrity checks'],['docs','Plans, handoff, findings and acquisition boundaries'],['results','Aggregate reports and audit evidence'],['data and tmp','Local waveforms, caches, weights and private or temporary state'],['output','Professor-facing presentations and reports']], 'Repository reading map', [125,WIDTH-125],compact=True)
    chapter('Appendix B  Full investigation register')
    para('This register includes completed training studies, construction audits and inference-only diagnostics. Rows are not all independent training sweeps, and counts must not be summed as independent subjects or fits. Each profile earlier in the report explains its actual endpoint and completion boundary.')
    data_table([['ID','Investigation','Source']]+[[str(i),title,f'[{source_id(report)}]'] for i,title,report,_,_ in STUDY_REGISTER], 'Fifty five documented investigations', [42,WIDTH-110,68],compact=True)
    chapter('Appendix C  Glossary')
    for term,meaning in GLOSSARY:
        field(term,meaning)
    chapter('Appendix D  Literature and dataset references')
    para('These publications motivate methods or document datasets. Their reported benchmark scores and theoretical properties do not automatically apply to this project\'s bounded adaptations. The original clinical task, inputs, split, independent unit and metric must match before a numerical superiority claim is made.')
    for i,(label,desc,url) in enumerate(LITERATURE,1):
        STORY.append(Paragraph(f'<b>L{i}  {rich(label)}</b><br/>{rich(desc)}<br/><link href="{html.escape(url,quote=True)}" color="black">{html.escape(url)}</link>',STYLES['reference']))
    chapter('Appendix E  Project evidence and source custody')
    para(f'Project evidence is pinned to Git snapshot {EVIDENCE_COMMIT}. Citations below are primary repository sources used to write the report. The SHA-256 prefixes identify the source text used by this builder; they are document custody checks rather than clinical or numerical model validation. Full hashes are retained in the companion machine-readable build receipt. Source links open the committed version rather than a moving branch.')
    for relative,s in SOURCES.items():
        n=s['id'];url=f'https://github.com/Kumaryan12/major_project/blob/{EVIDENCE_COMMIT}/{relative}'
        txt=f'<a name="ref{n}"/><b>[{n}] {rich(s["title"])}</b><br/>{rich(relative)}<br/>SHA-256 prefix {s["sha256"][:16]}<br/><link href="{html.escape(url,quote=True)}" color="black">Open committed project source</link>'
        STORY.append(Paragraph(txt,STYLES['reference']))
    doc=ReportDoc(OUTPUT)
    doc.multiBuild(STORY,maxPasses=8)
    content={'prepared':'2026-11-22','evidence_through':'2026-11-19','evidence_commit':EVIDENCE_COMMIT,'investigations':len(STUDY_REGISTER),'tables':TABLE,'figures':FIGURE,'sources':SOURCES,'chapter_pages':doc.chapter_pages,'study_pages':doc.study_pages,'pages':doc.page,'output':str(OUTPUT),'sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest()}
    (BUILD/'build_receipt.json').write_text(json.dumps(content,indent=2))
    public_content = dict(content, output=str(OUTPUT.relative_to(ROOT)))
    PUBLIC_RECEIPT.write_text(json.dumps(public_content,indent=2)+'\n')
    print(json.dumps({k:content[k] for k in ['pages','investigations','tables','figures','output','sha256']}))


if __name__=='__main__':
    build()
