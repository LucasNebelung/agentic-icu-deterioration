"""circEWS-style feature set: summary_all (mean, median, trend, min, max, std, iqr)
+ rmssd/delta (1-min resolution lets us; circEWS ran on 5-min grids)
+ per-variable horizons by coverage class
+ time_to_critical (circEWS's `remove_time_to_critical` block = "instability history"),
  computed INSIDE the 24 h window so the lookback rule holds
NO measurement-intensity counts.

Chunked over ROWS (2026-09-17): the previous version sliced one vital's 1,440 columns at a time,
and since rows are contiguous in raw_X.npy each pass touched every page of the file. At n=3,000
(4.1 GB) the page cache absorbed it; at n=5,916 (27.8 GB on a 15 GB box) it thrashed - 693 GB read,
3.4 GB swapped, no progress in 49 min. Row chunks read the file exactly once and hold ~2 GB.
The arithmetic is per row, so the output is bit-identical (verified against the n=3,000 matrix).
"""
from pathlib import Path
import numpy as np, pandas as pd
import os
SCR = Path(os.environ.get("EWS_DIR") or Path(__file__).parent)  # EWS_DIR: data/work dir
LB=1440
CONT=["HR","PULSE","SPO2","RESP","SBP","DBP","MAP","CVP"]   # continuous when present
INTER=["NBPS","NBPD","NBPM"]                                 # cuff, intermittent
VITALS=CONT+INTER
HOR={**{v:[("h1",60),("h4",240),("h12",720),("h24",1440)] for v in CONT},
     **{v:[("h4",240),("h8",480),("h16",960),("h24",1440)] for v in INTER}}
ORDER=["HR","PULSE","SBP","DBP","MAP","NBPS","NBPD","NBPM","SPO2","RESP","CVP"]
# pathological thresholds -> instability history (device values + fixed cutoff only)
CRIT={"MAP":("lt",65),"SPO2":("lt",90),"HR":("gt",130),"RESP":("gt",30)}

X=np.load(SCR/"raw_X.npy",mmap_mode="r"); n=X.shape[0]
CHUNK=int(os.environ.get("CIRCEWS_CHUNK",20000))

names=[]
for v in ORDER:
    for wn,W in HOR[v]:
        names+= [f"{v}_{wn}_{nm}" for nm in ("mean","median","trend","min","max","std","iqr","last","delta","rmssd")]
    if v in CRIT:
        names+= [f"{v}_crit_frac24",f"{v}_crit_min_since"]
names+= [f"shock_index_{wn}" for wn in ("h1","h4","h12","h24")]

out=np.lib.format.open_memmap(SCR/"circews_X.npy",mode="w+",dtype="float32",shape=(n,len(names)))
for s0 in range(0,n,CHUNK):
    s1=min(n,s0+CHUNK); m=s1-s0
    R=np.asarray(X[s0:s1],dtype=np.float32)        # one sequential read of this row block
    blocks,store=[],{}
    for v in ORDER:
        vi=ORDER.index(v)
        B=R[:,vi*LB:(vi+1)*LB]
        F=np.isfinite(B)
        for wn,W in HOR[v]:
            S=B[:,:W]; Fw=F[:,:W]
            with np.errstate(all="ignore"):
                mean=np.nanmean(S,1); med=np.nanmedian(S,1); std=np.nanstd(S,1)
                q1=np.nanpercentile(S,25,axis=1); q3=np.nanpercentile(S,75,axis=1)
                mn=np.nanmin(S,1); mx=np.nanmax(S,1)
            any_=Fw.any(1)
            li=np.where(any_,Fw.argmax(1),0); fi=np.where(any_,W-1-Fw[:,::-1].argmax(1),0)
            last=np.where(any_,S[np.arange(m),li],np.nan).astype(np.float32)
            first=np.where(any_,S[np.arange(m),fi],np.nan).astype(np.float32)
            x=(-np.arange(W,dtype=np.float32))[None,:]
            Z=np.where(Fw,S,0.0); Xm=np.where(Fw,x,0.0); cnt=Fw.sum(1).astype(np.float32)
            Sx=Xm.sum(1); Sy=Z.sum(1); Sxy=(Xm*Z).sum(1); Sxx=(Xm*Xm).sum(1)
            with np.errstate(all="ignore"):
                den=cnt*Sxx-Sx*Sx
                trend=np.where(cnt>2,(cnt*Sxy-Sx*Sy)/np.where(den==0,np.nan,den),np.nan)
            d=np.diff(S,1); pr=Fw[:,1:]&Fw[:,:-1]; npr=pr.sum(1).astype(np.float32)
            with np.errstate(all="ignore"):
                rmssd=np.sqrt(np.where(npr>0,np.nansum(np.where(pr,d*d,0),1)/np.maximum(npr,1),np.nan))
            for arr in (mean,med,trend,mn,mx,std,q3-q1,last,last-first,rmssd):
                blocks.append(np.asarray(arr,dtype=np.float32))
            store[(v,wn)]=dict(min=mn,max=mx)
        if v in CRIT:
            op,thr=CRIT[v]
            bad=(B<thr)&F if op=="lt" else (B>thr)&F
            frac=bad.sum(1)/np.maximum(F.sum(1),1)
            ever=bad.any(1); tsl=np.where(ever,bad.argmax(1).astype(np.float32),np.nan)
            blocks += [frac.astype(np.float32),tsl.astype(np.float32)]
    for wn in ("h1","h4","h12","h24"):
        hr=store[("HR",wn)]["max"]; sb=store[("SBP",wn)]["min"]
        with np.errstate(all="ignore"): si=np.where(sb>0,hr/sb,np.nan)
        blocks.append(si.astype(np.float32))
    M=np.column_stack(blocks); M[~np.isfinite(M)]=np.nan
    out[s0:s1]=M
    del R,blocks,store,M
    print(f"  rows {s1:,}/{n:,}",flush=True)

out.flush()
pd.Series(names).to_frame("feature").to_parquet(SCR/"circews_cols.parquet")
print(f"\nwrote circews_X.npy {out.shape} ({len(names)} features) non-NaN {np.isfinite(out[::37]).mean()*100:.1f}%")
