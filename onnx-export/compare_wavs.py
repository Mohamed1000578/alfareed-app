#!/usr/bin/env python3
"""SNR / correlation between two wav files (int16 or float32), per channel and per 0.5 s."""
import sys, struct
import numpy as np

def read_wav(path):
    d=open(path,'rb').read(); i=12; ch=2; bits=32; data=b''; sr=44100; tag=3
    while i < len(d)-8:
        cid=d[i:i+4]; sz=struct.unpack('<I',d[i+4:i+8])[0]
        if cid==b'fmt ':
            tag,ch,sr,_br,_ba,bits=struct.unpack('<HHIIHH',d[i+8:i+24])
        elif cid==b'data':
            data=d[i+8:i+8+sz]; break
        i+=8+sz+(sz&1)
    if bits==16:
        a=np.frombuffer(data,dtype='<i2').astype(np.float64)/32768.0
    elif bits==32 and tag==3:
        a=np.frombuffer(data,dtype='<f4').astype(np.float64)
    else:
        raise SystemExit('bits=%d tag=%d'%(bits,tag))
    return a.reshape(-1,ch).T, sr

def snr(a,b):
    e=np.sum((a-b)**2); s=np.sum(b**2)
    return 10*np.log10(s/e) if e>0 else float('inf')

def main():
    a_path,b_path=sys.argv[1],sys.argv[2]
    a,sr=read_wav(a_path); b,_=read_wav(b_path)
    n=min(a.shape[1],b.shape[1]); a=a[:,:n]; b=b[:,:n]
    print('files %s vs %s  frames=%d (%.2f s)'%(a_path,b_path,n,n/sr))
    for c in range(a.shape[0]):
        x,y=a[c],b[c]
        corr=np.corrcoef(x,y)[0,1] if np.std(x)>0 and np.std(y)>0 else float('nan')
        print('CH %d snr=%7.3f dB corr=%.6f rms_a=%.6e rms_b=%.6e maxdiff=%.3e'
              %(c,snr(x,y),corr,np.sqrt((x**2).mean()),np.sqrt((y**2).mean()),np.abs(x-y).max()))
    corr=np.corrcoef(a.ravel(),b.ravel())[0,1]
    print('ALL   snr=%7.3f dB corr=%.6f rms_a=%.6e rms_b=%.6e'%(snr(a,b),corr,
          np.sqrt((a**2).mean()),np.sqrt((b**2).mean())))
    # segmented
    seg=int(sr*0.5)
    for s in range(0,n,seg):
        e=min(s+seg,n)
        print('SEG %5.2fs snr=%7.3f'%(s/sr,snr(a[:,s:e],b[:,s:e])))
main()
