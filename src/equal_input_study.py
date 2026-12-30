#!/usr/bin/env python3
"""Tables 6-9: quantum and classical kernels on IDENTICAL inputs, k by cross-validation.

Every kernel on principal component scores receives the same scaled and clipped
scores. For linear entanglement and one layer the quantum kernel is evaluated
exactly in O(k) per pair by transfer matrices. The core (equal_input_core.c) is
compiled on first use; without a C compiler a slower NumPy version is used.

  python src/equal_input_study.py --n-reps 100 --n-jobs 10
  python src/equal_input_study.py --report-only
  python src/equal_input_study.py --lambda-check --n-jobs 10

The "unscaled" rows of Tables 8 and 9 and the full-spectrum baselines are read
from results/edf_full_selected.csv, written by edf_study_v3.py.
"""
import os,sys
for v in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ.setdefault(v,"1")
import argparse,ctypes,subprocess,tempfile,warnings
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold,train_test_split
warnings.filterwarnings("ignore")
HERE=os.path.dirname(os.path.abspath(__file__))
def _lib():
    """Compile the C core; return None if no compiler works (NumPy is used instead)."""
    win=os.name=="nt";d=tempfile.mkdtemp();so=os.path.join(d,"core.dll" if win else "core.so")
    src=os.path.join(HERE,"equal_input_core.c")
    if os.environ.get("EQUAL_INPUT_NUMPY"):return None
    for cc in("cc","gcc","clang"):
        for opt in(["-march=native","-fopenmp-simd","-lmvec"],["-march=native","-fopenmp-simd"],["-fopenmp-simd"],[]):
            libs=[o for o in opt if o.startswith("-l")];opt=[o for o in opt if o not in libs]
            try:ok=subprocess.run([cc,"-O3","-ffast-math","-shared","-fPIC",*opt,src,"-o",so,"-lm",*libs],capture_output=True).returncode==0
            except OSError:break
            if ok:
                try:return ctypes.CDLL(so)
                except OSError:pass
    return None
P=np.ctypeslib.ndpointer(float,flags='C');I=np.ctypeslib.ndpointer(np.int32,flags='C');c=ctypes.c_int
L=_lib()
if L is not None:
    L.chain.argtypes=[P,c,P,c,c,P];L.krr.argtypes=[P,c,P,c,P,P,c,P,c,I,c,P];L.chain.restype=L.krr.restype=None
def krr(K,Kt,Y,Yt,lam,fold,nf,out):
    """Ridge path with nf-fold CV; per target: CV error, lambda index, test error."""
    n,m,nt=len(K),len(Kt),len(Y)
    if L is not None:return L.krr(np.ascontiguousarray(K),n,np.ascontiguousarray(Kt),m,Y,Yt,nt,lam,len(lam),fold,nf,out)
    def pred(A,R,Z):
        w,V=np.linalg.eigh(A);b=Z.mean(1);q=(Z-b[:,None])@V
        return np.einsum("rj,tj,jl->tlr",R@V,q,1/(np.maximum(w,0)[:,None]+lam))+b[:,None,None]
    cv=np.zeros((nt,len(lam)))
    for f in range(nf):
        a,b=fold!=f,fold==f;cv+=((pred(K[np.ix_(a,a)],K[np.ix_(b,a)],Y[:,a])-Y[:,None,b])**2).mean(2)/nf
    te=((pred(K,Kt,Y)-Yt[:,None])**2).mean(2);j=cv.argmin(1);t=np.arange(nt);out[:]=np.c_[cv[t,j],j,te[t,j]]
PREP=['raw','snv','sg1','sg2','sg2s'];LAM=np.logspace(-10,2,40);BW=np.logspace(-4,0,36)
FAM=['Quantum','Twin','PQK','ARD-RBF','RBF','Matern','LinPC','Poly']
def snv(X):return (X-X.mean(1,keepdims=True))/(X.std(1,keepdims=True)+1e-12)
def prep(X,m):
    if m=='raw':return X
    if m=='snv':return snv(X)
    return savgol_filter(snv(X) if m=='sg2s' else X,11,2,deriv=1 if m=='sg1' else 2,axis=1)
def sq(A,B):return np.maximum((A**2).sum(1)[:,None]+(B**2).sum(1)[None]-2*A@B.T,0)
def chain(A,B):
    """Exact fidelity kernel, one-layer ZZ map on a path graph (transfer matrices)."""
    if L is not None:
        o=np.empty((len(A),len(B)));L.chain(np.ascontiguousarray(A),len(A),np.ascontiguousarray(B),len(B),A.shape[1],o);return o
    d=A[:,None]-B[None];p=.5*np.exp(1j*d[...,0]);q=.5*np.exp(-1j*d[...,0])
    for i in range(1,A.shape[1]):
        h=np.exp(1j*(((np.pi-A[:,i-1])*(np.pi-A[:,i]))[:,None]-((np.pi-B[:,i-1])*(np.pi-B[:,i]))[None]))
        e=np.exp(1j*d[...,i]);p,q=.5*e*(p*h+q/h),.5/e*(p/h+q*h)
    return np.abs(p+q)**2
def bloch(Y):
    k=Y.shape[1];r=np.ones_like(Y);f=2*(np.pi-Y[:,:-1])*(np.pi-Y[:,1:]);C=np.cos(f);r[:,:-1]*=C;r[:,1:]*=C
    return np.hstack([r*np.cos(2*Y),r*np.sin(2*Y)])
def kernels(Z,Ze,N,Ne,fams):
    k=Z.shape[1]
    d=sq(Z,Z);de=sq(Ze,Z);med=np.sqrt(np.median(d[d>0]));sg=Z.std(0)+1e-12
    M=np.eye(k);Q=np.zeros((k,k))
    for i in range(k-1):Q[i,i]+=1;Q[i+1,i+1]+=1;Q[i,i+1]=Q[i+1,i]=1
    M=M+np.pi**2*Q;Lc=np.linalg.cholesky(M);T,Te=sq(N@Lc,N@Lc),sq(Ne@Lc,N@Lc)
    if 'Quantum' in fams:
        for j,s in enumerate(BW):yield 0,j,chain(N*s,N*s),chain(Ne*s,N*s)
    if 'Twin' in fams:
        for j,s in enumerate(BW):yield 1,j,np.exp(-s*s*T),np.exp(-s*s*Te)
    if 'PQK' in fams:
        for a,s in enumerate(BW[::6]):
            B=bloch(N*s);dt,dv=sq(B,B),sq(bloch(Ne*s),B);m=np.median(dt[dt>0])+1e-300
            for b,g in enumerate(np.logspace(-1.5,1.5,6)/m):yield 2,a*6+b,np.exp(-g*dt),np.exp(-g*dv)
    if 'ARD-RBF' in fams:
        for a,al in enumerate(np.linspace(0,1,6)):
            w=sg**al;p,q=sq(Z/w,Z/w),sq(Ze/w,Z/w)
            for b,cc in enumerate(med*np.logspace(-1.5,1.5,6)):yield 3,a*6+b,np.exp(-p/2/cc**2),np.exp(-q/2/cc**2)
    for j,l in enumerate(med*np.logspace(-1.5,1.5,36)):
        yield 4,j,np.exp(-d/2/l**2),np.exp(-de/2/l**2)
        if "RBF-only" in fams:continue
        a,b=np.sqrt(5*d)/l,np.sqrt(5*de)/l;yield 5,j,(1+a+a*a/3)*np.exp(-a),(1+b+b*b/3)*np.exp(-b)
    if "RBF-only" in fams:return
    G,Ge=Z@Z.T,Ze@Z.T;yield 6,0,G,Ge
    for j in(2,3):yield 7,j-2,(1+G/k)**j,(1+Ge/k)**j
def task(X,ys,rep,m,ks,inp,fams=FAM):
    tr,te=train_test_split(np.arange(len(X)),test_size=.3,random_state=1000+rep)
    X=prep(X,m);sx=StandardScaler().fit(X[tr]);A,B=sx.transform(X[tr]),sx.transform(X[te])
    pc=PCA(n_components=max(ks)).fit(A) if len(ks)>1 else PCA(n_components=ks[0]).fit(A)
    ZZ,ZE=pc.transform(A),pc.transform(B);n,mm=len(tr),len(te);nt=len(ys)
    Y=np.ascontiguousarray([v[tr] for v in ys.values()]);Yt=np.ascontiguousarray([v[te] for v in ys.values()])
    fold=np.zeros(n,np.int32)
    for f,(a,b) in enumerate(KFold(5,shuffle=True,random_state=0).split(np.arange(n))):fold[b]=f
    res=np.full((len(ks),8,36,nt,3),np.nan)
    off=~np.eye(n,dtype=bool);o=np.empty((nt,3))
    for ik,k in enumerate(ks):
        Z,Ze=ZZ[:,:k],ZE[:,:k];s=np.abs(Z).max(0)+1e-12;N,Ne=np.clip(Z/s,-1,1),np.clip(Ze/s,-1,1)
        if inp=='eq':U,Ue=N,Ne
        elif inp=='noclip':N,Ne=Z/s,Ze/s;U,Ue=N,Ne
        else:U,Ue=Z,Ze
        U,Ue=np.ascontiguousarray(U),np.ascontiguousarray(Ue)
        for f,j,K,Kt in kernels(U,Ue,N,Ne,fams):
            if K[off].std()<1e-12:continue
            krr(K,Kt,Y,Yt,LAM,fold,5,o);res[ik,f,j]=o
    return res

KS=[4,6,8,10,12,16,20];S_STAR=0.0725
NAMES=["Quantum","Twin","PQK","ARD-RBF","RBF (isotropic)","Matern 5/2","Linear (PC)","Polynomial (PC)"]
def rows_from(res,targets,rep,prep,ks,inp):
    out=[]
    for ik,k in enumerate(ks):
        for f,fam in enumerate(NAMES):
            for t,tg in enumerate(targets):
                a=res[ik,f,:,t];cv=np.where(np.isfinite(a[:,0]),a[:,0],np.inf);j=int(cv.argmin());fin=cv[np.isfinite(cv)]
                d=dict(input=inp,target=tg,rep=rep,prep=prep,k=k,family=fam,setting=j,lam=LAM[int(a[j,1])],cv_mse=cv[j],test_mse=a[j,2])
                if f<2:lo=cv[BW<=S_STAR].min();hi=cv[BW>S_STAR].min();d.update(flatness=(fin.max()-fin.min())/fin.min(),arm_ratio=hi/lo,upper=int(BW[j]>S_STAR))
                out.append(d)
    return out
def job(X,ys,rep,prep):
    return rows_from(task(X,ys,rep,prep,KS,"eq"),list(ys),rep,prep,KS,"scaled_clipped")+rows_from(task(X,ys,rep,prep,[6],"noclip"),list(ys),rep,prep,[6],"scaled_unclipped")
def boot(x,n=20000):
    r=np.random.default_rng(0);return np.percentile(x[r.integers(0,len(x),(n,len(x)))].mean(1),[2.5,97.5])
OLD={"Kuantum":"Quantum","İkiz":"Twin","Matérn 5/2":"Matern 5/2","RBF (izotropik)":"RBF (isotropic)","Doğrusal (PC)":"Linear (PC)","Doğrusal (tam spektrum)":"Linear (full)","Polinom (PC)":"Polynomial (PC)","PLS (tam spektrum)":"PLS (full)"}
def report(path,oldpath):
    a=pd.read_csv(path);d=a[a.input=="scaled_clipped"]
    print("\nTABLE 6 (quantum kernel, pooled over pipelines)");q=d[(d.family=="Quantum")&(d.target!="Octane")]
    for c,fn in(("flatness","median"),("arm_ratio","median"),("upper","mean"),("test_mse","mean")):print(c);print(q.pivot_table(index="target",columns="k",values=c,aggfunc=fn).round(3).to_string())
    pick=lambda x,by:x.loc[x.groupby(by).cv_mse.idxmin()]
    old=pd.read_csv(oldpath) if os.path.exists(oldpath) else None
    if old is not None:old["family"]=old.family.replace(OLD);old=old[old.rep.isin(d.rep.unique())]
    ck=pick(d,["target","family","rep"]);c6=pick(d[d.k==6],["target","family","rep"])
    print("\nTABLE 7")
    for tg in["Fat","Water","Protein","Octane"]:
        P=ck[ck.target==tg].pivot(index="rep",columns="family",values="test_mse")
        if old is not None:
            o=pick(old[(old.target==tg)&old.family.isin(["Linear (full)","PLS (full)"])],["family","rep"]).pivot(index="rep",columns="family",values="test_mse");P=P.join(o)
        m6=c6[c6.target==tg].groupby("family").test_mse.mean();mk=ck[ck.target==tg].groupby("family").k.median();print(tg)
        for f in P.mean().sort_values().index:
            x=(P["Quantum"]-P[f]).values;lo,hi=boot(x);print(f"  {f:18}{m6.get(f,np.nan):9.4f}{P[f].mean():9.4f}{P[f].std()/len(P)**.5:9.4f}{np.sqrt(P[f]).mean():8.3f}{mk.get(f,np.nan):6.0f}{x.mean():+9.4f} [{lo:+.3f}, {hi:+.3f}]")
    if old is None:return print("results/edf_full_selected.csv not found: Tables 8 and 9 skipped")
    full=old[old.family.isin(["Linear (full)","PLS (full)"])];same=pd.concat([d[d.k==6],full],ignore_index=True)
    print("\nTABLE 8")
    for tg in["Fat","Water","Protein","Octane"]:
        for lab,z in(("unscaled",old),("same",same)):
            z=z[z.target==tg];r=[]
            for p in PREP+["CV"]:
                m=(pick(z,["family","rep"]) if p=="CV" else z[z["prep"]==p]).groupby("family").test_mse.mean().sort_values();r.append(f"{list(m.index).index('Quantum')+1} ({m.index[0]})")
            print(f"  {tg:8}{lab:9}"," | ".join(r))
    print("\nTABLE 9 (fat)");T={}
    for lab,z in(("unscaled",old),("same",same)):
        z=z[z.target=="Fat"];T["raw "+lab]=z[z["prep"]=="raw"].groupby("family").test_mse.mean();T["CV "+lab]=pick(z,["family","rep"]).groupby("family").test_mse.mean()
    print(pd.DataFrame(T).round(3).to_string())
def textnumbers(path):
    """Numbers quoted in the running text of the paper that are not in Tables 6-9."""
    a=pd.read_csv(path);d=a[a.input=="scaled_clipped"];u=a[a.input=="scaled_unclipped"];T=["Fat","Water","Protein","Octane"]
    pick=lambda x:x.loc[x.groupby(["target","family","rep"]).cv_mse.idxmin()].set_index(["target","family","rep"])
    c6,ck,cu=pick(d[d.k==6]),pick(d),pick(u);print("\nIN-TEXT NUMBERS")
    print("Protein, k=6: % of splits selecting raw / sg2s")
    for f in["Quantum","Twin","ARD-RBF","RBF (isotropic)","Matern 5/2"]:
        v=c6.loc[("Protein",f)]["prep"];print(f"  {f:16}{100*(v=='raw').mean():5.0f}{100*(v=='sg2s').mean():5.0f}")
    print("Quantum vs twin, k by CV: % same pipeline / % same k")
    for t in T:
        q,w=ck.loc[(t,"Quantum")],ck.loc[(t,"Twin")];print(f"  {t:8}{100*(q['prep']==w['prep']).mean():5.0f}{100*(q.k==w.k).mean():5.0f}")
    print("Excess MSE over isotropic RBF, k by CV")
    for f in["Quantum","Twin"]:
        for t in T:
            x,y=ck.loc[(t,f)].test_mse,ck.loc[(t,"RBF (isotropic)")].test_mse;lo,hi=boot((x-y).values);print(f"  {f:8}{t:8}{100*(x.mean()/y.mean()-1):5.0f}%  diff [{lo:+.4f}, {hi:+.4f}]")
    n=e=m=0
    for t in T:
        for q in PREP:
            z=d[(d.k==6)&(d.target==t)&(d["prep"]==q)].pivot(index="rep",columns="family",values="test_mse");x=(z["Quantum"]-z["RBF (isotropic)"]).values;lo,hi=boot(x);n+=1;m+=x.mean()>0;e+=lo>0
            if t=="Fat" and q=="raw":print(f"Fat, raw spectra, same input: quantum - RBF {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"k=6: quantum worse than RBF in {m} of {n} cells, interval excludes zero in {e}")
    print("Without clipping, k=6, octane:",", ".join(f"{f} {cu.loc[('Octane',f)].test_mse.mean():.3f}" for f in["Quantum","RBF (isotropic)"]))
    print(f"Fat, k=6, quantum: smallest lambda selected in {100*(c6.loc[('Fat','Quantum')].lam<1.01e-10).mean():.0f}% of splits")
    q=d[(d.family=="Quantum")&(d.target=="Protein")];print("Protein: % upper regime by pipeline and k");print((100*q.pivot_table(index="prep",columns="k",values="upper")).round(0).astype(int).to_string())
def floorjob(X,ys,rep,prep,lam_min):
    """k=6, same input, ridge grid restricted to lambda >= lam_min; quantum, twin and RBF."""
    global LAM
    keep=LAM;LAM=keep[keep>=lam_min]
    try:r=task(X,ys,rep,prep,[6],"eq",["Quantum","Twin","RBF-only"])[0]
    finally:LAM=keep
    out=[]
    for f in(0,1,4):
        for t,tg in enumerate(ys):
            c=np.where(np.isfinite(r[f,:,t,0]),r[f,:,t,0],np.inf);j=int(c.argmin());out.append((tg,NAMES[f],rep,c[j],r[f,j,t,2]))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--n-reps",type=int,default=100);p.add_argument("--n-jobs",type=int,default=1);p.add_argument("--outdir",default="results");p.add_argument("--report-only",action="store_true");p.add_argument("--lambda-check",action="store_true",help="raise the lower limit of the ridge grid to 1.4e-8 (Tecator, k=6)");a=p.parse_args()
    out=os.path.join(a.outdir,"equal_input_selected.csv");os.makedirs(a.outdir,exist_ok=True)
    if a.lambda_check:
        sys.path.insert(0,HERE);from edf_study_v3 import load_tecator
        import equal_input_study as me
        X,ys=load_tecator();r=pd.DataFrame([z for q in Parallel(n_jobs=a.n_jobs)(delayed(me.floorjob)(X,ys,rep,m,1.4e-8) for rep in range(a.n_reps) for m in PREP) for z in q],columns=["target","family","rep","cv","mse"])
        print("Tecator, k=6, ridge grid from 1.4e-8 upwards: mean test MSE")
        return print(r.loc[r.groupby(["target","family","rep"]).cv.idxmin()].pivot_table(index="target",columns="family",values="mse").round(4).to_string())
    if not a.report_only:
        sys.path.insert(0,HERE);from edf_study_v3 import load_tecator,load_gasoline
        import equal_input_study as me  # workers import the module, so the C library is never pickled
        print("core:","C" if L is not None else "NumPy (no C compiler found; several times slower)")
        data=[load_tecator(),load_gasoline()]
        r=Parallel(n_jobs=a.n_jobs,verbose=5)(delayed(me.job)(X,ys,rep,m) for X,ys in data for rep in range(a.n_reps) for m in PREP)
        pd.DataFrame([x for c in r for x in c]).to_csv(out,index=False,float_format="%.7g")
    report(out,os.path.join(a.outdir,"edf_full_selected.csv"));textnumbers(out)
if __name__=="__main__":main()
