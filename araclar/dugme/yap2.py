import base64
bg='data:image/png;base64,'+base64.b64encode(open('t0.png','rb').read()).decode()
L=lambda d,w:f'<path d="{d}" stroke-width="{w}"/>'
S=lambda s:f'<g fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round">{s}</g>'
K=lambda x,y,r:f'<circle cx="{x}" cy="{y}" r="{r}" fill="currentColor"/>'
IK={
'mermi':'<g transform="rotate(-42 32 32)"><path d="M23.5 27C23.5 15 28 6 32 1c4 5 8.500 14 8.500 26z" fill="url(#g1)"/><path d="M23 28.500h18V54H23z" fill="url(#g2)"/><path d="M24.500 55.500h15v2h-15z" fill="#aab2ba"/><path d="M22 58.500h20V63H22z" fill="url(#g2)"/><path d="M27 32v19" stroke="#fff" stroke-width="2.200" opacity=".9"/></g>',
'nisan':S('<circle cx="32" cy="32" r="19" stroke-width="3.200"/>'+L('M32 5v16M32 43v16M5 32h16M43 32h16',3.6))+K(32,32,2.6),
'kamera':'<path fill-rule="evenodd" d="M21 13h22l4 7h9a5 5 0 0 1 5 5v24a5 5 0 0 1-5 5H8a5 5 0 0 1-5-5V25a5 5 0 0 1 5-5h9zM32 24.500a12 12 0 1 0 0 24 12 12 0 0 0 0-24zM32 29.500a7 7 0 1 1 0 14 7 7 0 0 1 0-14z" fill="url(#g2)"/>',
'comel':K(31,10,6.6)+S(L('M28 22 22 41',10.5)+L('M23 43 40 36',8)+L('M40 36 38 55 45 56',6.4)+L('M22 45 31 52 17 57',7)+L('M30 23 38 31 47 27',5)),
'zipla':K(33,11,6)+S(L('M32 23 30 36',9.5)+L('M36 22 46 15 47 5',4.8)+L('M28 22 18 17 16 7',4.8)+L('M32 38 43 42 40 54',6.4)+L('M28 38 21 47 24 58',6.4)),
'kos':K(41,9,5.8)+S(L('M37 20 30 34',9)+L('M31 36 41 43 37 56',6)+L('M28 36 22 47 9 46',6)+L('M36 20 25 20 19 29',4.8)+L('M39 21 45 30 54 27',4.8)),
'yuru':K(33,8,5.6)+S(L('M32 19 31 35',9)+L('M32 36 39 46 41 58',6)+L('M30 36 27 47 19 57',6)+L('M31 19 23 25 20 34',4.6)+L('M34 19 40 28 46 32',4.6)),
'sarjor':'<g transform="rotate(8 32 32)"><path d="M19 9h26v47H19z" fill="none" stroke="currentColor" stroke-width="3.600" stroke-linejoin="round"/><path d="M16 7h32M17 58h30" stroke="currentColor" stroke-width="4.500" stroke-linecap="round"/><path d="M25 17h9c4 0 5 2 5 5M25 26h9c4 0 5 2 5 5M25 35h9c4 0 5 2 5 5M25 44h9c4 0 5 2 5 5" stroke="currentColor" stroke-width="3.200" fill="none"/></g>'}
DEF='<svg width="0" height="0" style="position:absolute"><linearGradient id="g1" x1="0" x2="1"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#aeb6be"/></linearGradient><linearGradient id="g2" x1="0" y1="0" x2="1" y2=".3"><stop offset="0" stop-color="#fff"/><stop offset=".55" stop-color="#eef1f4"/><stop offset="1" stop-color="#b9c1c9"/></linearGradient></svg>'
R64=lambda f:'data:image/png;base64,'+base64.b64encode(open(f,'rb').read()).decode()
RES={'comel':('ik-comel.png',0,0,64),'ayak':('ik-ayak.png',0,0,64),'zipla':('ik-z0.png',10,0,55),'kos':('ik-kos.png',0,0,64),'yuru':('ik-yuru.png',0,0,64)}
EK={'zipla':S(L('M5 26l6-7 6 7',4)+L('M5 37l6-7 6 7',4))+'<ellipse cx="36" cy="60" rx="15" ry="2.6" fill="currentColor" opacity=".55"/>'}
ik=lambda n,s:f'<svg viewBox="0 0 64 64" width="{s}" height="{s}"><image href="{R64(RES[n][0])}" x="{RES[n][1]}" y="{RES[n][2]}" width="{RES[n][3]}" height="{RES[n][3]}"/>{EK.get(n,"")}</svg>' if n in RES else f'<svg viewBox="0 0 64 64" width="{s}" height="{s}">{IK[n]}</svg>'
tuf='<svg viewBox="0 0 120 50" width="72" height="30"><g fill="url(#g2)"><path d="M2 17h20v4H2zM20 13h34v11H20zM52 10h34v17H52zM56 5h26v4H56zM86 13h6l22-2v22l-9 1-9-10H86z"/><path d="M56 27h12l3 19-11 2c-2-7-4-14-4-21zM76 27h9l5 14-9 2z"/><path d="M27 24h7v9h-7z"/></g></svg>'
CSS=f'''*{{box-sizing:border-box;margin:0}}body{{font-family:Roboto;color:#fff;width:936px}}.e{{position:relative;width:936px;height:421px;overflow:hidden;background:url({bg})}}
.b{{position:absolute;display:grid;place-items:center;border-radius:50%;border:1.800px solid #ffffffd9;background:radial-gradient(circle at 50% 35%,#2a323b99,#0b1118a6);box-shadow:0 1px 5px #0007,inset 0 0 0 3px #0000002e}}.b svg{{filter:drop-shadow(0 1px 1.500px #000b)}}
.k{{position:absolute;display:flex;align-items:center;background:#0b1118a6;border:1.500px solid #ffffffc4;border-radius:6px;box-shadow:0 1px 5px #0007}}'''
def ekran(kos,deg):
    dy=-45 if kos else 0;R=62;c=6.283*70
    j=f'''<svg style="position:absolute;left:14px;top:206px" width="196" height="196" viewBox="-98 -98 196 196"><defs><radialGradient id="t"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#c3c9cf"/></radialGradient></defs><circle r="68" fill="#0b111873" stroke="#ffffffbf" stroke-width="1.600"/><circle r="38" fill="#0b11184d" stroke="#ffffff6b" stroke-width="1.200"/><circle r="75" fill="none" stroke="#0006" stroke-width="4"/><circle r="75" fill="none" stroke="#6fe04a" stroke-width="4" stroke-linecap="round" stroke-dasharray="{6.283*75*(.72 if kos else 1)} 999" transform="rotate(-90)"/>
<path d="M-7 -52l7-6 7 6M-7 52l7 6 7-6" fill="none" stroke="#fff" stroke-width="2.400" opacity=".75"/><circle cy="{dy}" r="21" fill="url(#t)" stroke="#0004"/></svg>
<div class="b" style="left:164px;top:281px;width:46px;height:46px;{'border-color:#6fe04a;color:#8df06a' if kos else ''}">{ik('kos' if kos else 'yuru',38)}</div>'''
    o=''
    for n,x,y,s,q in(('kamera',782,138,54,32),('nisan',850,138,54,37),('mermi',790,206,86,60),('comel',748,300,64,54),('zipla',836,296,68,55)):o+=f'<div class="b" style="left:{x}px;top:{y}px;width:{s}px;height:{s}px">{ik(n,q)}</div>'
    say='<b style="font-size:25px;color:#ff6a5c">0</b>' if deg else '<b style="font-size:25px">20</b>'
    o+=f'<div class="k" style="left:400px;top:362px;width:172px;height:46px;padding:0 12px;justify-content:space-between">{tuf}<span>{say}<span style="font-size:15px;opacity:.85"> / 100</span></span></div><div class="k" style="left:270px;top:380px;height:26px;padding:0 9px;gap:7px;font:600 15px Roboto;border-width:1px"><b style="font-size:19px">+</b>100<span style="width:44px;height:6px;border-radius:3px;background:#6fd03c"></span></div>'
    o+=f'<div class="b" style="left:592px;top:356px;width:54px;height:54px;{"border-color:#f4c12e;color:#ffd75e" if deg else ""}">{ik("sarjor",33)}</div>'
    if deg:o+='<svg style="position:absolute;left:586px;top:350px" width="66" height="66" viewBox="-33 -33 66 66"><circle r="30" fill="none" stroke="#f4c12e" stroke-width="4" stroke-dasharray="110 999" transform="rotate(-90)" stroke-linecap="round"/></svg>'
    et='Koşarken, şarjör değişirken' if kos else 'Normal durum';return f'<div class="e">{j}{o}<div style="position:absolute;left:50%;top:44px;transform:translateX(-50%);background:#000a;padding:4px 12px;border-radius:7px;font:600 14px Roboto">{et}</div></div>'
open('n.html','w').write(f'<!doctype html><meta charset=utf8><style>{CSS}</style>{DEF}{ekran(0,0)}<div style="height:8px;background:#111"></div>{ekran(1,1)}<div style="background:#0e1722;height:200px;padding-top:16px;display:flex;justify-content:space-around">{"".join(f'<div style="text-align:center;font:600 17px Roboto"><div class="b" style="position:relative;width:128px;height:128px;margin-bottom:9px">{ik(n,106)}</div>{t}</div>' for n,t in(("comel","Siper al"),("ayak","Ayağa kalk"),("zipla","Zıpla"),("yuru","Yürüme"),("kos","Koşma")))}</div>')
