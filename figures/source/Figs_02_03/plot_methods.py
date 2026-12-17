'''Render Figs. 2 and 3 using the editable scene descriptions.
The numerical example in Fig. 2 is illustrative. It is not measured data.
Use a licensed installation of Times New Roman (regular, bold and italic).
'''
import json
import os
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import fitz
from matplotlib.font_manager import FontProperties, findfont

O=Path(__file__).resolve().parent
for name,style,weight in [('Journal','normal','normal'),('JournalBold','normal','bold'),('JournalItalic','italic','normal')]:
    prop=FontProperties(family='Times New Roman',style=style,weight=weight)
    pdfmetrics.registerFont(TTFont(name,findfont(prop,fallback_to_default=False)))

def draw(k):
    STEM=f'Fig_{k:02}'
    obj=json.loads((O/(STEM+'.json')).read_text(encoding='utf-8'))
    PAGE_W,PAGE_H,scene=obj['width'],obj['height'],obj['objects']
    PDF=O/(STEM+'.pdf');c=canvas.Canvas(str(PDF),pagesize=(PAGE_W,PAGE_H))
    c.setTitle('Rearranging hourly price samples' if STEM.endswith('02') else 'Joint storage risk control and portfolio price feedback')
    for ob in scene:
     k=ob['kind']
     if k=='text':
      c.setFillColor(HexColor(ob['color']));c.setFont(ob['font'],ob['size'])
      fn=c.drawString if ob['anchor']=='left' else c.drawCentredString if ob['anchor']=='center' else c.drawRightString
      fn(ob['x'],PAGE_H-ob['y'],ob['text'])
     elif k in ['rect','circle']:
      c.setLineWidth(ob['lw'])
      if ob['fill']:c.setFillColor(HexColor(ob['fill']))
      if ob['stroke']:c.setStrokeColor(HexColor(ob['stroke']))
      if k=='rect':c.rect(ob['x'],PAGE_H-ob['y']-ob['h'],ob['w'],ob['h'],stroke=bool(ob['stroke']),fill=bool(ob['fill']))
      else:c.circle(ob['x'],PAGE_H-ob['y'],ob['r'],stroke=bool(ob['stroke']),fill=bool(ob['fill']))
     elif k=='line':
      c.setLineWidth(ob['lw']);c.setStrokeColor(HexColor(ob['color']));c.setDash([3,3] if ob['dash'] else [])
      c.line(ob['x'],PAGE_H-ob['y'],ob['xx'],PAGE_H-ob['yy']);c.setDash([])
     elif k=='polygon':
      c.setFillColor(HexColor(ob['fill']));p=c.beginPath();p.moveTo(ob['points'][0][0],PAGE_H-ob['points'][0][1])
      for x,y in ob['points'][1:]:p.lineTo(x,PAGE_H-y)
      p.close();c.drawPath(p,fill=1,stroke=0)
    c.showPage();c.save()
    d=fitz.open(PDF);page=d[0];assert not page.get_images()
    page.get_pixmap(matrix=fitz.Matrix(3,3)).save(O/(STEM+'.png'))
    d.close()

if __name__=='__main__':
    for i in (2,3):draw(i)
