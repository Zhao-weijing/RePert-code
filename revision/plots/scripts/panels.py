"""Preserve the original vector panels and their confidence intervals."""
from pathlib import Path
import pymupdf as fitz
import re,shutil
D=Path(__file__).resolve().parents[1]
src=D/'original'
out=D/'output';out.mkdir(exist_ok=True)
def render(code,name,n):
    doc=fitz.open(src/name)
    p=doc[0]
    assert len(p.get_contents())==1
    ix=p.get_contents()[0]
    drawing=p.read_contents().decode('latin1')
    ends=[]
    if code=='S3':
        def stem(m):
            a,b,c,d=map(float,m.groups())
            y=(b+d)/2
            ends.append((c,p.rect.height-y))
            return 'n'
        drawing=re.sub(r'(250\.384252) ([\d.]+) m\s+([\d.]+) [\d.]+ l\s+[\d.]+ ([\d.]+) l\s+250\.384252 [\d.]+ l\s+h\s+B',stem,drawing)
        assert len(ends)==4
    if code in ('2','3'):
        drawing=drawing.replace('/F1 6 Tf','/F1 6.85 Tf').replace('/F1 7 Tf','/F1 7.85 Tf')
        drawing=drawing.replace('0.4196078431 g','0.29 g')
        if code=='2':drawing=drawing.replace('0.5490196078 g 1 j 1 w 0.5490196078 G 0.5490196078 g','0.407 g 1 j 1 w 0.407 G 0.407 g')
    if code=='S3':
        drawing=drawing.replace('/F1 6.3 Tf','/F1 7.1 Tf')
        def tick(v):
            a=''.join(re.findall(r'\(([^()]*)\)',v[0])).replace('\x00','')
            return v[0].replace('0 0 Td','-4 0 Td') if a=='0.15' else v[0]
        drawing=re.sub(r'BT.*?ET',tick,drawing,flags=re.S)
    if code=='S1': drawing=drawing.replace('/F1 8 Tf','/F1 9.15 Tf')
    if code=='S2': drawing=drawing.replace('/F1 8 Tf','/F1 8.95 Tf')
    if code in ('2','3'):
        def labels(match):
            z=match[0]
            plain=''.join(re.findall(r'\(((?:\\.|[^\\()])*)\)',z,re.S)).replace('\x00','').replace('\\(','(').replace('\\)',')')
            if 'Change from support' in plain:
                assert plain=='Change from support mean (Fisher z)',repr(plain)
            size=float(re.search(r'/F\d ([\d.]+) Tf',z)[1])
            dx=-(size-(6 if size==6.85 else 7 if size==7.85 else size))*.25*len(plain)
            if code=='2' and plain in ('same compound','other compounds','cpDistiller-C'): dx=0
            if code=='3' and plain in ('Target-only estimate','Condition-matched evidence','Shuffled evidence'): return z.replace('7.85 Tf','7.35 Tf')
            if code=='3' and plain in ('0.005','0.010'): return z.replace('7.85 Tf','7.25 Tf').replace('0 0 Td','-0.35 0 Td')
            if code=='3' and plain in ('condition','Matched'):
                return z.replace('0 0 Td','3 0 Td')
            if code=='3' and plain in ('compound','Same'):
                return z.replace('0 0 Td','-2.3 0 Td')
            if code=='2' and 'upport' in plain and len(plain)<42:
                label=plain.replace('Support measurements','Input replicates').replace('Support mean','Input mean').replace(' supports',' inputs').replace(' support',' input').replace('support mean','input mean')
                dx+=7 if plain=='Support measurements' else 1
                return re.sub(r'0 0 Td.*?TJ',str(dx)+' 0 Td [ <'+label.encode('utf-16-be').hex()+'> ] TJ',z,flags=re.S)
            return z.replace('0 0 Td',f'{dx:.3f} 0 Td')
        drawing=re.sub(r'BT.*?ET',labels,drawing,flags=re.S)
    doc.update_stream(ix,drawing.encode('latin1'))
    for x,y in ends:p.draw_circle((x,y),1.85,color=None,fill=(.769,.478,.216))
    if code in ('S1','S2'):
        labels=['CP → GE:','Gain from'] if code=='S1' else ['Confirmation remains','Lower specificity','Unseen compounds','Direct estimator']
        hit=0
        for x,y,u,v,t,*_ in p.get_text('blocks'):
            if any(t.startswith(a) for a in labels):
                p.add_redact_annot(fitz.Rect(x,y,u,v),fill=False);hit+=1
        assert hit==len(labels)
        p.apply_redactions(images=0,graphics=0)
        p.set_cropbox(fitz.Rect(90,44,510,255) if code=='S1' else fitz.Rect(19,18,486,243))
    if code=='S3':p.set_cropbox(fitz.Rect(82,4,413.8,177))
    if code=='3':
        obj=next(k[0] for k in p.get_xobjects() if k[1]=='OriginalCPGELoop')
        before=p.get_pixmap(matrix=fitz.Matrix(3,3)).samples
        doc.update_stream(obj,re.sub(rb'\bBT\b.*?\bET\b',b'',doc.xref_stream(obj),flags=re.S))
        assert before==p.get_pixmap(matrix=fitz.Matrix(3,3)).samples
    doc.save(out/name,garbage=4,deflate=True)
for c,n,m in [('2','2',9),('3','3',6),('S1','3_supplement_p0_conditioned',36),('S2','4_supp_transfer',24),('S3','4_supp_downstream',12)]:
    render(c,'figure'+n+'.pdf',m)
shutil.copyfile(src/'figure1.pdf',out/'figure1.pdf')
# The new S4 series use the original Raw, EB and ReCA colour keys.
doc=fitz.open(src/'figureS4.pdf')
for ix in doc[0].get_contents():
    code=doc.xref_stream(ix).decode('latin1')
    for old,new in [('0 0.4705882353 0.4156862745','0.8156862745 0.4 0.1098039216'),
                    ('0.6745098039 0.2745098039 0.1411764706','0.3098039216 0.2274509804 0.5254901961'),
                    ('0.3450980392 0.4117647059 0.4745098039','0.49 0.49 0.49'),
                    ('0.0705882353 0.1568627451 0.2431372549','0.15 0.15 0.15')]:
        code=re.sub(r'(?<![\d.])'+r'\s+'.join(re.escape(t) for t in old.split())+r'(?=\s+(?:rg|RG))',new,code)
    doc.update_stream(ix,code.encode('latin1'))
doc.save(out/'figureS4.pdf',garbage=4,deflate=True)
for name,new in [('fig4_morphology','figure4'),('fig5_predictor','figure5')]:shutil.copyfile(out/(name+'.pdf'),out/(new+'.pdf'))
