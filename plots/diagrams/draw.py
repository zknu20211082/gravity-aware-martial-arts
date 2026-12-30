"""Build the bow-stance comparison and study diagram from the supplied artwork.
Use Python 3.10+, ReportLab, Arial Regular and Bold. Unit: PostScript point.
The three pose assets are the originals embedded in the earlier manuscript.
The measured overlays are retained as paths. No pose was regenerated.
"""
from pathlib import Path
import os, base64, json, math, re
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

root=Path(__file__).resolve().parent
assets=root/'assets'
out=root/'build'
out.mkdir(exist_ok=True)
fonts=Path(os.getenv('FIGURE_FONT_DIR',r'C:\Windows\Fonts'))
for name,font in [('ar','arial.ttf'),('ab','arialbd.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/font)))
navy='#182E46'; muted='#405770'; line='#C7D3E0'; violet='#6941B8'; sea='#006F73'
white='#FFFFFF'; lavender='#F3EFFA'; mint='#E8F6F4'; blue='#F3F7FA'
def begin(n,w,h,title):
    global pdf,svg,stem,H,W
    stem='Figure'+str(n)
    W=w;H=h
    pdf=Canvas(str(out/(stem+'.pdf')),pagesize=(w,h),pdfVersion=(1,4),invariant=1)
    pdf.setTitle(title);pdf.setAuthor('');pdf.setCreator('ReportLab')
    pdf.setLineJoin(1);pdf.setLineCap(1)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}">',f'<title>{escape(title)}</title>']
    rect(0,0,W,H,white)
def group(name): svg.append(f'<g id="{name}">')
def endgroup(): svg.append('</g>')
def finish():
    pdf.showPage();pdf.save();svg.append('</svg>')
    (out/(stem+'.svg')).write_text('\n'.join(svg),encoding='utf8')
def label(x,y,s,sz=7.4,c=navy,b=False,anchor='start',rot=0):
    font='ab' if b else 'ar'
    length=pdfmetrics.stringWidth(s,font,sz)
    offset={'start':0,'end':-length,'middle':-length/2}[anchor]
    if rot==0: assert x+offset>=0 and x+offset+length<=W,(s,length,x)
    pdf.saveState();pdf.translate(x,H-y);pdf.rotate(-rot)
    pdf.setFont(font,sz);pdf.setFillColor(HexColor(c));pdf.drawString(offset,0,s);pdf.restoreState()
    svg.append(f'<text transform="translate({x} {y}) rotate({rot})" x="{offset:.4f}" y="0" font-family="Arial" font-size="{sz}" font-weight="{700 if b else 400}" fill="{c}">{escape(s)}</text>')
def rect(x,y,w,h,f,s=None,lw=.55,r=0):
    pdf.saveState()
    if s:pdf.setStrokeColor(HexColor(s));pdf.setLineWidth(lw)
    if f:pdf.setFillColor(HexColor(f))
    pdf.roundRect(x,H-y-h,w,h,r,fill=int(bool(f)),stroke=int(bool(s)));pdf.restoreState()
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f or "none"}" stroke="{s or "none"}" stroke-width="{lw}"/>')
def path(ops,s=None,w=.65,f=None,dash=(),alpha=1):
    pdf.saveState();d=pdf.beginPath();st=''
    if s:pdf.setStrokeColor(HexColor(s));pdf.setLineWidth(w)
    if f:pdf.setFillColor(HexColor(f))
    if f and alpha!=1:pdf.setFillAlpha(alpha)
    if dash:pdf.setDash(dash)
    for verb,*pts in ops:
        xy=[v if i%2==0 else H-v for i,v in enumerate(pts)]
        {'M':d.moveTo,'L':d.lineTo,'C':d.curveTo,'Z':d.close}[verb](*xy)
        st+=verb+' '.join(str(round(t,5)) for t in pts)
    pdf.drawPath(d,stroke=int(bool(s)),fill=int(bool(f)));pdf.restoreState()
    ds=' stroke-dasharray="'+' '.join(map(str,dash))+'"' if dash else ''
    svg.append(f'<path d="{st}" stroke="{s or "none"}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" fill="{f or "none"}" fill-opacity="{alpha}"{ds}/>')
def poly(pts,c=muted,w=.65,dash=(),fill=None):
    path([('M',*pts[0])]+[('L',*p) for p in pts[1:]],c,w,fill,dash)
def segment(x,y,X,Y,*args):
    poly([(x,y),(X,Y)],*args)
def dot(x,y,r=2,c=violet):
    pdf.saveState();pdf.setStrokeColor(HexColor(white));pdf.setFillColor(HexColor(c));pdf.setLineWidth(.75)
    pdf.circle(x,H-y,r,fill=1,stroke=1);pdf.restoreState()
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="#FFFFFF" stroke-width=".75"/>')
def pose(name,x,y,w,h,angle=0):
    img=out/(name+'.png')
    pdf.saveState();pdf.translate(x,H-y);pdf.rotate(-angle);pdf.drawImage(ImageReader(str(img)),0,-h,w,h,mask='auto');pdf.restoreState()
    data=base64.b64encode(img.read_bytes()).decode()
    svg.append(f'<image id="{name}_{int(x)}" width="{w}" height="{h}" transform="translate({x} {y}) rotate({angle})" preserveAspectRatio="none" xlink:href="data:image/png;base64,{data}"/>')
def overlay(nums):
    original=json.loads((assets/'original_geometry.json').read_text())
    def rgb(t):
        if t is None:return None
        return '#' + ''.join(f'{round(u*255):02x}' for u in t)
    for n in nums:
        p=original[str(n)]
        ops=[];prev=None
        for kind,a,*pts in p['items']:
            if a!=prev:ops.append(('M',*a))
            ops.append((kind.upper(),*[v for pt in pts for v in pt]));prev=pts[-1]
        if p['closePath']:ops.append(('Z',))
        dash=[float(v) for v in (p['dashes'] or '[]').split(']')[0][1:].split()]
        path(ops,rgb(p['color']),p['width'] or 0,rgb(p['fill']),dash,.24 if n in (4,7,32,35) else 1)

def bow_stance():
    begin(1,510.236,182,'Tilt and joint geometry in a bow stance')
    group('Panel_titles')
    for x,X,key,title in [(4,154,'a','Upright recording'),(161,311,'b','Recording tilted by 10°'),(318,506,'c','Effect of sagittal tilt')]:
        label(x+1,12,key,11,navy,True)
        label(x+14,12,title,9.4,navy,True)
        segment(x,17,X,17,line,.65)
    endgroup()
    group('Upright_frame')
    pose('stance',27.329216,32.136032,93.291489,121.379242)
    overlay(range(2,22))
    label(22,41,'Gravity',7.55,muted)
    endgroup()
    group('Tilted_frame')
    pose('reference',177.799362,32.136032,93.291489,121.379242)
    pose('stance',199.992950,19.465172,93.291489,121.379242,10)
    overlay([25,26,27,*range(31,51)])
    label(177,37,'Assumed',7.4,muted)
    label(177,45.5,'gravity',7.4,muted)
    label(178,61,'Upright pose',7.3,muted)
    label(207,151.5,'10°',7.3,muted)
    endgroup()
    group('Angles')
    for x,y,X,Y,angle in [(13,84,114,88,'41°'),(168,79.5,268,85,'51°')]:
        label(x,y,'Rear knee',7.55,muted)
        label(x,y+12.5,'145°',11.5,sea,True)
        label(X,Y,'Front thigh',7.4,muted)
        label(X+2,Y+12.5,angle,11.5,violet,True)
    endgroup()
    group('Tilt_dependence')
    segment(320,28,332,28,violet,1.35);label(335,30.5,'Front thigh elevation',7.3)
    segment(414,28,426,28,sea,1.15,(3,1.8));label(429,30.5,'Rear knee flexion',7.3)
    x0,x1,top,bot=342,497,42,130
    def x(t):return x0+(t+15)/30*(x1-x0)
    def y(v):return bot-v/60*(bot-top)
    rect(x0,y(45),x1-x0,bot-y(45),lavender)
    for t in range(-15,16,5):
        segment(x(t),top,x(t),bot,line,.4,(.9,1.9))
        segment(x(t),bot,x(t),bot+2,muted,.5)
        label(x(t),bot+10.5,('0' if t==0 else f'{t:+d}'.replace('-','−')),7.25,muted,False,'middle')
    for a in range(0,61,15):
        segment(x0-2,y(a),x1,y(a),('#8575A5' if a==45 else line),.55 if a==45 else .4,(2.4,1.7) if a==45 else (1,1.7))
        label(x0-4,y(a)+2.4,str(a),7.25,muted,False,'end')
    poly([(x0,top),(x0,bot),(x1,bot)],muted,.62)
    label(324,86,'Angle (°)',7.55,navy,False,'middle',-90)
    label(x(0),154,'Tilt in the sagittal plane (°)',7.6,navy,False,'middle')
    label(x0+3,y(45)-3.5,'45° limit',7.3,muted)
    label(x0+4,123,'Allowed thigh elevation  [0°, 45°)',7.3,'#574672')
    # Use every recorded value. Only the displayed labels are rounded.
    import csv
    csvpath=assets/'example_stance.csv'
    if not csvpath.exists():csvpath=root.parents[1]/'results/quality_control/example_stance.csv'
    with csvpath.open(encoding='utf8') as stream:
        rows=list(csv.DictReader(stream))
    angles={int(z['tilt']):(float(z['front_thigh_elevation']),float(z['rear_knee_angle'])) for z in rows}
    assert list(angles)==list(range(-15,16,5))
    assert angles[0]==(40.7,144.6) and angles[10]==(50.7,144.6)
    assert all(a[1]==144.6 for a in angles.values())
    flexion=180-angles[0][1]
    poly([(x(t),y(pair[0])) for t,pair in angles.items()],violet,1.45)
    poly([(x(t),y(180-pair[1])) for t,pair in angles.items()],sea,1.15,(3,1.8))
    label(x1-2,y(flexion)+9.5,'35°',8.15,sea,True,'end')
    for tilt in [0,10]:
        a=angles[tilt][0];dot(x(tilt),y(a),2.05)
        label(x(tilt)-2,y(a)-8.5 if tilt==0 else y(a)-4.2,str(round(a))+'°',8.1,violet,True,'end')
    endgroup()
    group('Interpretation')
    for x,w,f,c,txt in [(4,150,lavender,violet,'Within range   0° ≤ 41° < 45°'),(161,150,lavender,violet,'Outside range   51° ≥ 45°'),(318,188,mint,sea,'Rear knee flexion   180° − 145° = 35°')]:
        rect(x,162,w,18,f);rect(x,162,1.7,18,c)
        label(x+w/2,173.7,txt,7.9,navy,True,'middle')
    endgroup()
    finish()

def arrow(pts,c=muted,dash=()):
    x,y=pts[-1];a,b=pts[-2];m=math.hypot(x-a,y-b)
    u=(x-a)/m;v=(y-b)/m
    poly(pts[:-1]+[(x-3*u,y-3*v)],c,.9,dash)
    poly([(x,y),(x-4*u-2*v,y-4*v+2*u),(x-4*u+2*v,y-4*v-2*u),(x,y)],None,0,(),c)
def block(x,y,w,h,head,rows,fill=white,col=navy):
    rect(x,y,w,h,fill,line,.6,2.6)
    label(x+6,y+11.8,head,8.3,col,True)
    for k,s in enumerate(rows):label(x+6,y+22+k*9,s,7.35,muted)
def workflow():
    begin(3,523.276,234,'Study design and gravity-aware attention')
    group('Stages')
    for x,w,title in [(2,122,'Public sources'),(139,104,'Labels and inputs'),(264,127,'Model'),(406,115,'Outputs')]:
        label(x,11,title,9.6,navy,True)
        segment(x,16,x+w,16,line,1)
    endgroup()
    group('Data_sources')
    block(2,23,122,32,'IWUF rules (2024)',['Taijiquan codes 23, 26, 50, 59'],blue)
    rect(2,64,122,124,white,line,.6,2.6)
    label(8,76,'UMONS-TAICHI',8.5,sea,True)
    label(8,87,'12 practitioners, 13 techniques',7.35,muted)
    segment(8,94,118,94,line,.55)
    pose('taichi',5,110,36.85,47.7076)
    label(45,106,'Optical capture',8.25,navy,True)
    label(45,117,'68 markers at 179 Hz',7.35,muted)
    segment(45,126,118,126,line,.55)
    label(45,138,'Kinect v2',8.25,navy,True)
    label(45,149,'25 joints at 30 Hz',7.35,muted)
    segment(8,165,118,165,line,.55)
    label(8,179,'Paired recordings of each trial',7.35,muted)
    endgroup()
    group('Supervision')
    block(139,36,104,52,'Reference measures',['Optical marker geometry','5 gravity-dependent','measures, 2 knee angles'],blue)
    arrow([(124,39),(131.5,39),(131.5,48),(138.5,48)])
    arrow([(124,110),(131.5,110),(131.5,75),(138.5,75)])
    arrow([(243,59),(263.5,59)],violet,(2.6,2.4))
    endgroup()
    group('Tokens')
    rect(139,110,104,78,white,line,.6,2.6)
    label(145,122,'Bone tokens',8.3,sea,True)
    label(145,133,'14 bones × 32 time steps',7.35,muted)
    arrow([(124,144),(138.5,144)],sea)
    arrow([(243,144),(263.5,144)],sea)
    origin=(151,177)
    segment(151,151,172,151,'#708DA4',.65,(1,1.5))
    segment(172,152,172,177,'#708DA4',.65,(1,1.5))
    segment(151,177,173,177,line,.7)
    arrow([origin,(151,143)],muted)
    arrow([origin,(172,151)],sea)
    dot(*origin,1.75,sea)
    label(180,151,'Bone direction',7.35,muted)
    label(180,165,'Projection onto',7.35,muted)
    label(180,174,'the vertical',7.35,muted)
    endgroup()
    group('Attention')
    rect(264,23,127,165,white,line,.6,2.6)
    label(270,35,'Gravity-aware attention',8.6,navy,True)
    rect(270,42,115,51,lavender)
    label(275,53,'Attention weights',7.75,violet,True)
    label(275,64,'Bone direction, vertical',7.4,navy)
    label(275,74,'projection, time lag and',7.4,navy)
    label(275,84,'learned joint-pair bias',7.4,navy)
    label(270,106,'Symmetry',7.85,navy,True)
    label(270,116,'Invariant to rotation about gravity',7.3,muted)
    segment(270,123,385,123,line,.55)
    label(270,135,'Prediction error',7.85,navy,True)
    label(270,145,'A vertical reference can lower',7.35,muted)
    label(270,154,'error, but tilt can offset the gain.',7.35,muted)
    segment(270,161,385,161,line,.55)
    label(270,172,'Readout',7.85,navy,True)
    label(270,182,'One query per rule code',7.35,muted)
    endgroup()
    group('Prediction_and_explanation')
    arrow([(391,40),(405.5,40)])
    block(406,23,115,35,'Estimate per code',['Continuous prediction','Threshold where defined'],blue)
    block(406,66,115,35,'Prediction interval',['Hierarchical conformal','calibration on held-out data'],blue)
    block(406,109,115,35,'Evidence table',['Code, body part, time,','value, limit and half-width'],blue)
    rect(406,152,115,36,navy,None,r=2.6)
    label(412,164,'Explanation',8.3,white,True)
    label(412,174,'Language model with',7.35,white)
    label(412,183,'constrained decoding',7.35,white)
    for y in (58,101,144):arrow([(463.5,y),(463.5,y+7.7)])
    endgroup()
    group('Other_datasets')
    rect(2,196,519,36,blue)
    label(9,211,'Other public',8.1,navy,True);label(9,221,'datasets',8.1,navy,True)
    for x,head,a,b in [(78,'Karate','37 athletes','Simulated sensor error'),(222,'Diving scores','Predicting a majority vote','among three held-out judges'),(390,'CMU','Motion capture data for','numerical checks of theory')]:
        segment(x-8,202,x-8,226,line,.75)
        label(x,207,head,8.1,navy,True)
        label(x,217,a,7.3,muted);label(x,226,b,7.3,muted)
    endgroup()
    finish()


def extract_poses():
    """Read the embedded artwork from the two PDFs supplied with the repository."""
    import pymupdf as fitz
    from PIL import Image

    figures = root.parents[1] / 'figures'
    for name in ('Fig1_two_rule_types.pdf', 'Fig3_workflow.pdf'):
        with fitz.open(figures / name) as doc:
            page = doc[0]
            for xref, mask, w, h, *_ in page.get_images():
                if name == 'Fig3_workflow.pdf':
                    key = 'taichi'
                else:
                    # The foreground stance appears in both panels, the reference in one.
                    key = 'stance' if len(page.get_image_rects(xref)) == 2 else 'reference'
                # Read straight RGB and alpha separately to avoid rounding edge pixels.
                image = Image.frombytes('RGB', (w, h), doc.xref_stream(xref))
                image.putalpha(Image.frombytes('L', (w, h), doc.xref_stream(mask)))
                image.save(out / (key + '.png'), dpi=(96, 96))


if __name__=='__main__':
    extract_poses()
    bow_stance()
    workflow()
