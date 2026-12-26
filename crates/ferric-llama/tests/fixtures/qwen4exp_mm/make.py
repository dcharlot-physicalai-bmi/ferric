#!/usr/bin/env python3
"""The pictures scripts/qwen4exp_mm_vs_reference.sh asks about, drawn with nothing but the standard library:
circle (a red disc on white, 320x320, shown as it is), words (two lines of a 5x7 pixel font on cream, 500x220,
which has to be resized) and blank (white, 320x320). Each as PPM for the comparison and PNG for a request.

  make.py <output dir>
"""
import struct,zlib,sys,os
F={' ':["00000"]*7,
'A':["01110","10001","10001","11111","10001","10001","10001"],
'B':["11110","10001","10001","11110","10001","10001","11110"],
'E':["11111","10000","10000","11110","10000","10000","11111"],
'G':["01110","10001","10000","10111","10001","10001","01110"],
'H':["10001","10001","10001","11111","10001","10001","10001"],
'I':["11111","00100","00100","00100","00100","00100","11111"],
'K':["10001","10010","10100","11000","10100","10010","10001"],
'L':["10000","10000","10000","10000","10000","10000","11111"],
'N':["10001","11001","10101","10101","10011","10001","10001"],
'O':["01110","10001","10001","10001","10001","10001","01110"],
'P':["11110","10001","10001","11110","10000","10000","10000"],
'R':["11110","10001","10001","11110","10100","10010","10001"],
'S':["01111","10000","10000","01110","00001","00001","11110"],
'T':["11111","00100","00100","00100","00100","00100","00100"],
'2':["01110","10001","00001","00110","01000","10000","11111"],
'4':["00010","00110","01010","10010","11111","00010","00010"],
'7':["11111","00001","00010","00100","01000","01000","01000"]}
class Img:
    def __init__(s,w,h,bg=(255,255,255)): s.w,s.h=w,h; s.p=bytearray(bytes(bg)*(w*h))
    def set(s,x,y,c):
        if 0<=x<s.w and 0<=y<s.h: i=(y*s.w+x)*3; s.p[i:i+3]=bytes(c)
    def text(s,x,y,t,k,c):
        for ch in t:
            for r,row in enumerate(F[ch]):
                for q,b in enumerate(row):
                    if b=='1':
                        for dy in range(k):
                            for dx in range(k): s.set(x+q*k+dx,y+r*k+dy,c)
            x+=6*k
    def png(s,p):
        raw=b''.join(b'\0'+bytes(s.p[y*s.w*3:(y+1)*s.w*3]) for y in range(s.h))
        ck=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
        open(p,'wb').write(b'\x89PNG\r\n\x1a\n'+ck(b'IHDR',struct.pack('>IIBBBBB',s.w,s.h,8,2,0,0,0))+ck(b'IDAT',zlib.compress(raw,9))+ck(b'IEND',b''))
    def ppm(s,p): open(p,'wb').write(b'P6\n%d %d\n255\n'%(s.w,s.h)+bytes(s.p))
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
c=Img(320,320)
for y in range(320):
    for x in range(320):
        if (x-160)**2+(y-160)**2<=100**2: c.set(x,y,(220,20,30))
c.png(out+'/circle.png'); c.ppm(out+'/circle.ppm')
t=Img(500,220,(250,248,240))
t.text(34,40,"OPEN KILN",8,(20,20,30)); t.text(130,140,"TAKE 247",5,(30,60,160))
t.png(out+'/words.png'); t.ppm(out+'/words.ppm')
Img(320,320).ppm(out+'/blank.ppm')
