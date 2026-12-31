from PIL import Image
D='/home/claude/carkci/urfa-city/'
a=Image.new('RGB',(1500,900),(60,70,90))
for i in range(4):
    m=Image.open(f'kisi{i}.png').convert('RGBA');x0,y0,x1,y1=m.getbbox();b=m.crop((x0-8,y0-8,x1+8,y1+4));b.save(D+f'kisi-{i}.webp',quality=86);cx=(x0+x1)//2;h=m.crop((cx-150,y0-14,cx+150,y0+236));h.save(D+f'kisi-{i}-yuz.webp',quality=86);b.thumbnail((370,560));a.paste(b,(i*370,0),b);a.paste(h,(i*370,600),h)
a.save('/tmp/w/k.png')
