"""Condense the existing 65-slide PPTX, retaining native source slide objects.

Local OOXML fallback: Spaces import, the dependency loader and Artifact Tool
are unavailable on this host. No python-pptx or model-training code is used.
The source deck stays byte-for-byte unchanged. Render the saved result with
the generated Keynote AppleScript before delivery.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import posixpath
import re
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import xml.etree.ElementTree as E

from finalize_progress_update_20261120 import text_shape, position, fill

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'output/pptx/mi_complete_progress_since_october_20261120.pptx'
OUT=ROOT/'output/pptx/mi_progress_since_october_15slides_20261201.pptx'
PDF=ROOT/'output/pdf/mi_progress_since_october_15slides_20261201.pdf'
GUIDE=ROOT/'docs/progress_15slides_20261201_presenter_guide.md'
BUILD=ROOT/'tmp/presentations/progress_15slides_20261201'
SNAPSHOT='160da6dc'
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
    'p':'http://schemas.openxmlformats.org/presentationml/2006/main',
    'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'rel':'http://schemas.openxmlformats.org/package/2006/relationships',
    'ct':'http://schemas.openxmlformats.org/package/2006/content-types'}
for k,v in NS.items():E.register_namespace(k,v)
def q(name):
    p,n=name.split(':');return '{'+NS[p]+'}'+n
def xml(root):return E.tostring(root,encoding='utf-8',xml_declaration=True)

# Each original slide belongs to exactly one condensed slide's supporting notes.
SPECS=[
    dict(source=1,group=[1],title='Implementation progress',cover=True,
         cues=['Introduce this as the implementation update after the 7 October presentation. The current evidence ends with the completed 19 November studies.',
               'The talk summarizes what we built, which hypotheses survived their controls and what still requires independent validation.']),
    dict(source=2,group=[2],title='What we had completed in October',
         lines=['We reproduced the tensor method and established patient-disjoint evaluation.',
                'Nested wavelet statistics reached 0.487 patient macro F1.',
                'Neural models were proposed work at that presentation.'],
         cues=['The random-beat and grouped-patient reproduction rows report beat accuracy on the twelve-class task. The later rows concern six-class patient macro F1.',
               'The weaker external result was an early warning that reproducing a high beat score did not solve generalization.']),
    dict(source=3,group=[3,48],title='Current results in context',
         lines=['The strongest all-record development procedures now score about 0.60.',
                'These historical procedures use different recipes. External confirmation remains open.'],
         cues=['Read the Summary column before comparing numbers. The three-seed mean and a three-seed probability ensemble are different predictors.',
               'Relative to October, the selected convolution point is roughly 0.116 higher. This historical difference does not isolate a single architectural improvement.',
               'Most remaining mistakes exchange one MI subtype for another. Healthy-control classification is stronger.']),
    dict(source=5,group=[4,5,6],title='Measured XYZ and patient-level evaluation',
         lines=['164 patients\n391 recordings\n55,863 beats',
                'Six classes\nPatient macro F1',
                'Ten fixed patient folds\nTraining-only selection'],
         cues=['The public signal example shows measured XYZ, denoising, detector R peaks and the original crop. It is not a validated clinical delineation.',
               'All visits from one person stay together. Inner patients determine normalization, stopping, feature selection and any learned combination.',
               'AMI denotes anterior infarction here. Micro F1 equals accuracy and remains secondary.']),
    dict(source=7,group=[7,35,36,63],title='Learning morphology directly from XYZ',
         lines=['A compact ResNet learns a 64-feature representation from each XYZ beat.',
                'Average held-out beat probabilities to make one patient prediction.',
                'Three-seed mean: 0.550 ± 0.040. Other training variants gave no clear gain.'],
         cues=['This was actual training of the neural models proposed in October. We retained the weak seed rather than reporting only 0.586.',
               'We also tested patient bags, attention, learned Tucker factors, contrastive losses, raw input, longer crops, regularization and descriptor supervision.',
               'The learning curve rose as the training-patient budget increased. It does not predict the sample size needed for 0.80.']),
    dict(source=8,group=[8,9,10,20,37,38,40,46,58],title='Tensor construction and feature studies',
         lines=['Five views preserve recording shape, beat variation and denoising residuals.',
                'Bootstrap feature consensus improved its matched tree from 0.420 to 0.513.',
                'Geometry, reference, signature, graph and lag tensors gave no established overall gain.'],
         cues=['Raw R, denoised D, median M and both residuals form five physical views. The equations verify numerical reconstruction, not clinical meaning.',
               'Compression refinement, covariance/correlation features, geometry and TabPFN were completed controlled feature studies.',
               'Graph and signed-lag gains remained uncertain. Local timing failed its predefined coverage gate, so we deferred the full timing classifier.',
               'The older multiview neural sweep remains paused. Its completed bank audit must not be described as a completed neural sweep.']),
    dict(source=14,group=[14,15],title='Random convolutions improved the DCT control',
         lines=['Patient macro F1 for three-seed ensembles of fixed convolution features.',
                'Combined minus DCT: +0.1385, paired interval [+0.0475, +0.2284].',
                'Selecting 32 or 64 features for ridge or TabPFN reduced the ensemble score.'],
         cues=['The features are fixed random transforms, followed by a fitted ridge head with inner-selected regularization.',
               'The bank sees each recording median, which compresses beat variation. This motivated all-beat distribution tensors.',
               'Full ridge scored 0.584266, selected ridge 0.544036 and selected PFN 0.530966. The matched representation contrast is descriptive development evidence.']),
    dict(source=11,group=[11,12,13,41,42],title='Consecutive beats and residual context',
         lines=['Inner validation compared 4, 8 and 16 consecutive beats within a recording.',
                'Ordered versus shuffled beat/RR pairs showed no demonstrated ordering gain.',
                'A separate residual-context ensemble reached 0.584570 with an uncertain gain.'],
         cues=['RR timing stays attached to each beat in the shuffled control. Both arms share the symmetrically selected length.',
               'The direct-morphology residual study had mean beat-only 0.551 versus ordered+auxiliary 0.539. The later ensemble analysis is separate.',
               'The post-hoc ensemble gain was +0.039458 with interval [-0.034767,+0.112701]. Neural-tensor fusion and staged context learning also failed to establish a gain.']),
    dict(source=18,group=[17,18,43,60],title='Preserving variation across all heartbeats',
         lines=['Encode every beat, then pool mean, spread or quantiles. Table: three-seed ensembles.',
                'The convolution and learned studies kept the full original feature base.',
                'Distribution detail did not consistently improve the matched controls.'],
         cues=['Each table row is a different study. All entries are complete three-seed ensembles on the original 164 patients.',
               'The physical tensor uses matched 720-column controls. The stronger-base studies append 144 columns to 3,584 original columns.',
               'Quantile-minus-spread intervals remain uncertain or unfavorable. In the intact-base spread study, the ensemble point rose but all matched member scores fell.',
               'Frozen score corrections retained every original predicted label.']),
    dict(source=19,group=[19,22,44,47,61],title='Linear and nonlinear readouts',
         lines=['Inner validation chose one shared representation for both classifier families.',
                'The selected linear procedure gave the leading development point of 0.603374.',
                'Hierarchy, patient losses and simple model averaging gave no established gain.'],
         cues=['The 0.603374 result is a linear representation-selection procedure. It is not a nonlinear breakthrough.',
               'Selected nonlinear minus selected linear was -0.019441 with interval [-0.048244,+0.005086].',
               'The fixed convolution-waveform average scored 0.582209 despite complementary errors. We did not fit outer-label weights or class routing.',
               'Hierarchical classification, partial regional supervision and R-relative pooling retained their own matched controls.']),
    dict(source=16,group=[16,21,39,45,54,55,56,57,59,64],title='Source learning and supervised transfer',
         lines=['A separate PTB-XL task supplied diagnostic pretraining for measured-XYZ inference.',
                'Transfer minus scratch: +0.0346, interval [-0.0465, +0.1138].',
                'Native XYZ, paired ECG, ACS and STAFF pilots also gave no established target gain.'],
         cues=['The source cohort had 4,096 training and 1,942 validation patients. Both source objectives trained 15 epochs and selected epoch 13.',
               'Source AP near 0.317 is not six-class target macro F1. The target study replayed all 630 fits and 90 outer models.',
               'A recording-copy screen found no retrieved candidate among 7,246 source and 391 target recordings. Patient identity across datasets remains unresolved.',
               'Correct ECG pairing, native unlabeled XYZ, source artery labels, controlled ischemia and partial native mentions all had matched controls. Their source labels differ from PTB infarct regions.']),
    dict(source=24,group=[23,24,25,62],title='Recording choice changes the endpoint',
         lines=['The comparison uses the same 145 patients with a unique earliest dated record.',
                'Earliest-only minus all records: -0.0712, interval [-0.1470, +0.0036].',
                'Beat-count and quality checks leave the explanation unresolved.',
                'Blinded clinical and recording-timing review remains pending.'],
         cues=['This comparison reuses frozen predictions and fits no new model. All 164 all-record patients still score 0.601801.',
               'Among 93 repeated-record patients, 57 received different record-level model predictions. This is not evidence of inconsistent clinical diagnoses.',
               'On 79 patients, matched beat budgets favored later recordings in point estimate, with broad intervals. Re-decoding 158 records and quality proxies did not explain the gap.',
               'Earliest archived date does not necessarily mean first acute presentation.']),
    dict(source=28,group=[26,27,28,49,50,51],title='Latest tests on the earliest-record task',
         table=[['Same 145 earliest-record patients','Ensemble macro F1'],
                ['Supervised waveform reference, 8 epochs','0.521335'],
                ['Frozen encoder + ridge, 64 features','0.535691'],
                ['Nearest class centroid','0.507770'],
                ['Regularized Mahalanobis distance','0.507181']],
         lines=['Frozen readouts received zero encoder updates. Ridge remains the reference.',
                'Distillation, duration selection and additional temporal features gave no established gain.',
                'These scores use a different endpoint from all-record results near 0.60.'],body_y=350,
         cues=['The latest distance study completed on 19 November. It restored 420 new heads, 210 source ridge heads and 120 feature contexts.',
               'Mahalanobis-minus-ridge was -0.028510 with interval [-0.088700,+0.031304]. More elaborate distance estimation did not help.',
               'Later-record distillation gave 0.523769, inner-selected duration 0.509127, earliest-record convolutions 0.478122 and ridge256 0.501020.',
               'The 164-patient one-selected-record sensitivity is also separate from all-record inference.']),
    dict(source=30,group=[30,31,52],title='Additional data and external validation',
         lines=['Shandong: regional ECG statements. Metadata audited, waveforms pending.',
                'MIMIC-IV-ECG: broader patient diversity for source learning.',
                'LUDB: manual boundaries. MedalCare-XL: controlled synthetic ECGs.',
                'A measured-XYZ partner intake is ready. Real adjudicated data are pending.',
                'These sources need label, signal-quality and identity checks before transfer.'],
         cues=['Shandong metadata covers 25,770 records and 24,666 patients, with MI statements for 242 patients. Most refer to old MI and lack full target-region coverage.',
               'Only about 1 MB of metadata/dictionary was downloaded. A bounded pilot protects laptop storage and avoids an unaudited bulk download.',
               'Estimated vectors from ECG do not create measured Frank recordings or missing regional ground truth.',
               'The 20-30-patient partner intake is a feasibility pilot. No independent cohort or external localization score has been obtained.']),
    dict(source=34,group=[29,32,33,34,53,65],title='Completed work and the next research step',
         lines=['Implemented the paper, waveform models and controlled tensor studies.',
                'Current all-record development results are about 0.60 patient macro F1.',
                'Built reproducible protocols, model replay and tests. Latest recorded suite: 376 passed.',
                'Next: review regional evidence, then test one audited source-learning hypothesis.',
                'Independent measured-XYZ confirmation and the 0.80-0.90 target remain open.'],
         cues=['The contribution includes completed implementations, matched negative results and a clearer examination-policy question.',
               'The scientific next step combines blinded clinical review with a bounded data-feasibility audit. Register the next comparison before fitting.',
               'The older multiview sweep remains paused. This presentation revision starts no experiment.',
               'Full references and supporting experiment details are retained in the native speaker notes.']),
]


def set_text(shape,text,role=None):
    body=shape.find('p:txBody',NS)
    template=copy.deepcopy(body.find('a:p',NS))
    for p in body.findall('a:p',NS):body.remove(p)
    for line in text.split('\n'):
        p=copy.deepcopy(template)
        runs=p.findall('a:r',NS)
        found=next((r.find('a:rPr',NS) for r in runs if r.find('a:rPr',NS) is not None),None)
        rp=copy.deepcopy(found) if found is not None else E.Element(q('a:rPr'))
        for node in list(p):
            if node.tag not in {q('a:pPr'),q('a:endParaRPr')}:p.remove(node)
        end=p.find('a:endParaRPr',NS)
        if end is not None:p.remove(end)
        run=E.SubElement(p,q('a:r'));run.append(rp)
        E.SubElement(run,q('a:t')).text=line
        if end is not None:p.append(end)
        body.append(p)
    if role:shape.find('p:nvSpPr/p:cNvPr',NS).set('name',role)


def note_parts(root):
    for sp in root.findall('.//p:sp',NS):
        ph=sp.find('p:nvSpPr/p:nvPr/p:ph',NS)
        if ph is not None and ph.get('type')=='body':
            lines=[''.join(p.itertext()) for p in sp.findall('p:txBody/a:p',NS)]
            text='\n'.join(lines)
            chunks=re.split(r'Evidence and image credits|Sources',text,maxsplit=1)
            details=re.sub(r'^(MAIN PRESENTATION|APPENDIX)\s*','',chunks[0]).strip()
            urls=re.findall(r'https?://[^\s]+',chunks[1] if len(chunks)>1 else '')
            return details,urls
    raise ValueError('No notes body')


def replace_notes(root,cues,details,sources):
    for sp in root.findall('.//p:sp',NS):
        ph=sp.find('p:nvSpPr/p:nvPr/p:ph',NS)
        if ph is None or ph.get('type')!='body':continue
        body=sp.find('p:txBody',NS)
        for p in body.findall('a:p',NS):body.remove(p)
        def line(text='',heading=False,bullet=False):
            p=E.SubElement(body,q('a:p'))
            pp=E.SubElement(p,q('a:pPr'))
            if bullet:
                pp.attrib.update(marL='285750',indent='-158750')
                E.SubElement(pp,q('a:buChar'),char='•')
            else:E.SubElement(pp,q('a:buNone'))
            if text:
                r=E.SubElement(p,q('a:r'));rp=E.SubElement(r,q('a:rPr'),lang='en-US',sz='1400',b='1' if heading else '0')
                fill(rp,'000000');E.SubElement(rp,q('a:latin'),typeface='Times New Roman')
                E.SubElement(r,q('a:t')).text=text
        line('Notes',heading=True)
        for cue in cues:line(cue,bullet=True)
        line();line('Supporting experiment details',heading=True)
        for detail in details:line(detail,bullet=True)
        line();line();line('Sources',heading=True)
        for url in sources:line(url,bullet=True)
        return
    raise ValueError('No notes body')


def resolve(owner,target):return posixpath.normpath(posixpath.join(posixpath.dirname(owner),target.lstrip('/'))) if not target.startswith('/') else target[1:]
def relpath(part):return posixpath.join(posixpath.dirname(part),'_rels',posixpath.basename(part)+'.rels')


def repair_chart_workbook(raw,source_note):
    """Retain all original numeric cells and add readable styles/provenance."""
    ss='http://schemas.openxmlformats.org/spreadsheetml/2006/main';ns={'s':ss}
    tag=lambda name:'{'+ss+'}'+name
    E.register_namespace('',ss)
    with ZipFile(io.BytesIO(raw)) as z:parts={n:z.read(n) for n in z.namelist()}
    styles=E.fromstring(parts['xl/styles.xml'])
    for font in styles.findall('s:fonts/s:font',ns):
        font.find('s:name',ns).set('val','Times New Roman')
    for name in ['cellStyleXfs','cellXfs']:
        if styles.find('s:'+name,ns) is None:
            group=E.Element(tag(name),count='1')
            E.SubElement(group,tag('xf'),numFmtId='0',fontId='0',fillId='0',borderId='0',xfId='0',applyFont='1')
            insert=next((i for i,c in enumerate(styles) if c.tag.split('}')[-1] in ['dxfs','tableStyles','colors']),len(styles))
            styles.insert(insert,group)
    parts['xl/styles.xml']=xml(styles)
    sheet=E.fromstring(parts['xl/worksheets/sheet1.xml']);sd=sheet.find('s:sheetData',ns)
    before={c.get('r'):E.tostring(c.find('s:v',ns)) for c in sd.findall('s:row/s:c',ns) if c.find('s:v',ns) is not None}
    for cell in sd.findall('s:row/s:c',ns):cell.set('s','0')
    def add_string(row,ref,text):
        c=E.SubElement(row,tag('c'),r=ref,t='inlineStr',s='0')
        E.SubElement(E.SubElement(c,tag('is')),tag('t')).text=text
    row1=sd.find('s:row',ns);c=E.Element(tag('c'),r='A1',t='inlineStr',s='0')
    E.SubElement(E.SubElement(c,tag('is')),tag('t')).text='Procedure / seed';row1.insert(0,c)
    add_string(E.SubElement(sd,tag('row'),r='4'),'A4','Unit: patient macro F1 (0-1). Source-chart rounded values retained.')
    add_string(E.SubElement(sd,tag('row'),r='6'),'A6',source_note)
    cols=E.Element(tag('cols'))
    E.SubElement(cols,tag('col'),min='1',max='1',width='42',customWidth='1')
    E.SubElement(cols,tag('col'),min='2',max='5',width='21',customWidth='1')
    sheet.insert(list(sheet).index(sd),cols)
    assert before=={c.get('r'):E.tostring(c.find('s:v',ns)) for c in sd.findall('s:row/s:c',ns) if c.find('s:v',ns) is not None}
    parts['xl/worksheets/sheet1.xml']=xml(sheet)
    out=io.BytesIO()
    with ZipFile(out,'w',ZIP_DEFLATED) as z:
        for n,v in parts.items():z.writestr(n,v)
    return out.getvalue()


def main():
    BUILD.mkdir(parents=True,exist_ok=True)
    original=SOURCE.read_bytes();source_hash=hashlib.sha256(original).hexdigest()
    with ZipFile(io.BytesIO(original)) as z:data={n:z.read(n) for n in z.namelist()}
    meta=[]
    for i in range(1,66):
        slide=E.fromstring(data[f'ppt/slides/slide{i}.xml'])
        first=slide.find('p:cSld/p:spTree/p:sp',NS)
        meta.append({'title':''.join(t.text or '' for t in first.findall('.//a:t',NS))})
    assert len(meta)==65 and sorted(n for s in SPECS for n in s['group'])==list(range(1,66))
    # All design, presenter text and references come from the saved PPTX.
    allnotes={i:note_parts(E.fromstring(data[f'ppt/notesSlides/notesSlide{i}.xml'])) for i in range(1,66)}
    guide=['# Fifteen-slide implementation presentation','',
           'Prepared 1 December 2026. Scientific evidence through the completed 19 November studies. About 12-15 minutes before discussion.','',
           'This is the shortened version of the 65-slide formal deck. It retains its Times New Roman typography, white background, native exhibits and existing signal illustrations. All 65 source slides map into the supporting speaker notes. The original deck is unchanged.','']
    receipt={'prepared':'2026-12-01','evidence_through':'2026-11-19','source_deck':str(SOURCE.relative_to(ROOT)),
             'source_sha256':source_hash,'slides':[],'font_family':'Times New Roman','slide_size_emu':[12192000,6858000],
             'workflow':'Source PPTX slide reuse and OOXML edits. Spaces import, dependency loader and Artifact Tool unavailable; Keynote PDF render.'}
    for n,spec in enumerate(SPECS,1):
        src=spec['source'];part=f'ppt/slides/slide{src}.xml';root=E.fromstring(data[part])
        tree=root.find('p:cSld/p:spTree',NS);shapes=tree.findall('p:sp',NS)
        set_text(shapes[0],spec['title'],'Title')
        if spec.get('cover'):
            set_text(shapes[-1],'Progress since 7 October 2026\n1 December 2026')
        else:
            old=shapes[1:1+len(spec['lines'])];template=copy.deepcopy(old[0])
            for sp in old:tree.remove(sp)
            y=spec.get('body_y',float(template.find('p:spPr/a:xfrm/a:off',NS).get('y'))/12700)
            x=50;w=860;count=len(spec['lines']);step=(510-y)/count
            if src==5:x=685;w=225;y=105;step=120
            if src==30:x=50;w=520;y=105;step=77
            for i,line in enumerate(spec['lines']):
                sp=text_shape(tree,template,line,x,y+i*step,w,min(step-5,82 if src!=5 else 115),22 if src!=34 else 24)
                sp.find('p:nvSpPr/p:cNvPr',NS).set('name',f'Body {i+1}')
            if spec.get('table'):
                tbl=root.find('.//a:tbl',NS);oldrows=tbl.findall('a:tr',NS)
                for r in oldrows:tbl.remove(r)
                for i,row in enumerate(spec['table']):
                    tr=copy.deepcopy(oldrows[0 if i==0 else 1]);tr.set('h',str(41*12700))
                    for cell,value in zip(tr.findall('a:tc',NS),row):
                        # Cell text uses the source table's own run and paragraph styles.
                        set_text_cell(cell,value)
                    tbl.append(tr)
                frame=root.find('.//p:graphicFrame',NS)
                frame.find('p:xfrm/a:ext',NS).set('cy',str(41*12700*len(spec['table'])))
        data[part]=xml(root)
        details=[];urls=[]
        for old in spec['group']:
            detail,src_urls=allnotes[old]
            details.append(f"Source slide {old}, {meta[old-1]['title']}. {detail}")
            urls.extend(u.replace('/blob/main/',f'/blob/{SNAPSHOT}/') for u in src_urls)
        urls=list(dict.fromkeys(urls))
        note_part=f'ppt/notesSlides/notesSlide{src}.xml';notes=E.fromstring(data[note_part])
        replace_notes(notes,spec['cues'],details,urls);data[note_part]=xml(notes)
        receipt['slides'].append({'slide':n,'title':spec['title'],'source_slide':src,'supporting_source_slides':spec['group'],'sources':urls})
        guide.extend([f'## {n}. {spec["title"]}','',*['- '+c for c in spec['cues']],'',
                      'Source-deck slides: '+', '.join(map(str,spec['group']))+'.',''])
    # Select and reorder source slides by their actual relationship IDs.
    pres=E.fromstring(data['ppt/presentation.xml']);rels=E.fromstring(data['ppt/_rels/presentation.xml.rels'])
    entries=list(pres.find('p:sldIdLst',NS));by_target={resolve('ppt/presentation.xml',r.get('Target')):r for r in rels}
    by_id={e.get(q('r:id')):e for e in entries};keep_ids=[];lst=pres.find('p:sldIdLst',NS)
    for e in list(lst):lst.remove(e)
    for spec in SPECS:
        r=by_target[f'ppt/slides/slide{spec["source"]}.xml'];keep_ids.append(r.get('Id'));lst.append(by_id[r.get('Id')])
    for r in list(rels):
        if r.get('Type','').endswith('/slide') and r.get('Id') not in keep_ids:rels.remove(r)
    # Old custom slide navigation would refer to the full deck.
    for tag in ['p:custShowLst','p:extLst']:
        el=pres.find(tag,NS)
        if el is not None:pres.remove(el)
    data['ppt/presentation.xml']=xml(pres);data['ppt/_rels/presentation.xml.rels']=xml(rels)
    # Retain only package parts reachable from the root relationships. This
    # removes unused slides, notes and charts while retaining source masters.
    keep={'[Content_Types].xml','_rels/.rels'};queue=['']
    while queue:
        owner=queue.pop();rp=relpath(owner) if owner else '_rels/.rels'
        if rp not in data:continue
        keep.add(rp)
        for rel in E.fromstring(data[rp]):
            if rel.get('TargetMode')=='External':continue
            dest=resolve(owner,rel.get('Target'))
            assert dest in data,(owner,dest)
            if dest not in keep:keep.add(dest);queue.append(dest)
    data={k:v for k,v in data.items() if k in keep}
    ct=E.fromstring(data['[Content_Types].xml'])
    for el in list(ct):
        if el.tag.endswith('Override') and el.get('PartName','').lstrip('/') not in keep:ct.remove(el)
    E.register_namespace('',NS['ct'])
    data['[Content_Types].xml']=xml(ct)
    # The original Keynote snapshots lacked a default Excel cell style.
    # Repair only workbook typography/headers and add sources outside the
    # plotted ranges. Retain every original numeric cell and chart formula.
    workbook_sources={1:'results/neural_repeat_v1/REPORT.md',
                      2:'results/rocket_vcg_v1/complete/REPORT.md',
                      3:'results/index_recording_audit_v1/REPORT.md'}
    for i,path in workbook_sources.items():
        book=f'ppt/embeddings/Microsoft_Excel_Sheet{i}.xlsx'
        data[book]=repair_chart_workbook(data[book],f'Source: project report {path}; https://github.com/Kumaryan12/major_project/blob/{SNAPSHOT}/{path}')
    # Update the user-visible document statistics, preserving their other data.
    app='docProps/app.xml'
    if app in data:
        a=E.fromstring(data[app])
        for el in a.iter():
            if el.tag.split('}')[-1] in {'Slides','Notes'}:el.text='15'
        data[app]=xml(a)
    with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
        for k,v in data.items():z.writestr(k,v)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    receipt['output']=str(OUT.relative_to(ROOT));receipt['sha256']=hashlib.sha256(OUT.read_bytes()).hexdigest()
    OUT.with_suffix('.build.json').write_text(json.dumps(receipt,indent=2)+'\n')
    GUIDE.write_text('\n'.join(guide).rstrip()+'\n')
    script=f'''tell application "Keynote"
set d to open POSIX file "{OUT}"
export d to POSIX file "{BUILD/'render.pdf'}" as PDF
close d saving no
end tell
'''
    (BUILD/'export_pdf.applescript').write_text(script)
    print(json.dumps({'slides':15,'source_slides_retained_in_notes':65,'output':str(OUT),'sha256':receipt['sha256']}))


def set_text_cell(cell,text):
    body=cell.find('a:txBody',NS);p=body.find('a:p',NS);p=copy.deepcopy(p)
    for el in list(body):
        if el.tag==q('a:p'):body.remove(el)
    runs=p.findall('a:r',NS)
    found=next((r.find('a:rPr',NS) for r in runs if r.find('a:rPr',NS) is not None),None)
    rp=copy.deepcopy(found) if found is not None else E.Element(q('a:rPr'))
    for el in list(p):
        if el.tag not in {q('a:pPr')}:p.remove(el)
    run=E.SubElement(p,q('a:r'));run.append(rp);E.SubElement(run,q('a:t')).text=text
    body.append(p)


def publish_pdf():
    from pypdf import PdfReader, PdfWriter
    receipt_path=OUT.with_suffix('.build.json')
    receipt=json.loads(receipt_path.read_text())
    assert hashlib.sha256(OUT.read_bytes()).hexdigest()==receipt['sha256']
    rendered=BUILD/'render.pdf'
    reader=PdfReader(rendered)
    assert len(reader.pages)==15
    # Keynote can leave unused zero-offset cross-reference entries. Rewrite
    # the PDF structure without changing any page's decoded drawing stream.
    writer=PdfWriter();writer.clone_document_from_reader(reader)
    writer.write(PDF)
    normalized=PdfReader(PDF)
    assert all(a.get_contents().get_data()==b.get_contents().get_data()
               for a,b in zip(reader.pages,normalized.pages))
    receipt['pdf']=str(PDF.relative_to(ROOT))
    receipt['pdf_sha256']=hashlib.sha256(PDF.read_bytes()).hexdigest()
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    print('Published matching 15-page PDF: '+str(PDF))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='publish-pdf':publish_pdf()
    else:main()
