"""Prototype (T only, phi = 0): full-sky Wiener filter on HEALPix with ring blocks swept around overlapping tiles, for
irregular masks; results in iterative_map_p8_flat_precond.md, Sec. 0e.
  python proto_curved_tiles.py nside lmax noise_muKarcmin beam_arcmin straight,wavy,planck [cell size in pi / lmax]"""
import sys,time; import numpy as np, ducc0
from scipy.spatial import cKDTree
from qebias import spectra
ns,lm,dT,fw=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); masks=sys.argv[5].split(","); cell=float(sys.argv[6]) if len(sys.argv)>6 else 8.; NT=2
hb=ducc0.healpix.Healpix_Base(ns,"RING"); npix=hb.npix(); geom=hb.sht_info(); ang=hb.pix2ang(np.arange(npix)); xyz=hb.pix2vec(np.arange(npix)); dA=4*np.pi/npix
b=90-np.degrees(ang[:,0]); l=np.degrees(ang[:,1]); l=np.where(l>180,l-360,l)
import qebias as qb
rng=np.random.default_rng(1); a=qb.maps.gaussian_alm(np.array([np.diag([1/(1+(x/12.)**2)**1.7,0,0]) for x in range(65)]),64,rng=rng)[0]
g=ducc0.sht.synthesis(alm=a[None],spin=0,lmax=64,nthreads=NT,**geom)[0]; g/=g.std()
M=dict(straight=np.abs(b)>20, wavy=np.abs(b)>20+6*g, planck=(np.abs(b)>8+20*np.exp(-(l/60.)**2)+7*np.abs(g))&~((np.abs(b)<45)&(g>2.0)))
C=spectra.camb_spectra(3000)["len_TT"][:lm+1].copy(); C[:2]=0; L=np.arange(lm+1); beam=np.exp(-.5*L*(L+1)*(fw*np.pi/10800)**2/(8*np.log(2)))
G=C*beam**2; wsr=1/(dT*np.pi/10800)**2; snr=G*wsr; F=1/(1+snr); s=np.sqrt(G)
li=np.concatenate([np.arange(m,lm+1) for m in range(lm+1)]); mi=np.repeat(np.arange(lm+1),lm+1-np.arange(lm+1)); mul=np.where(mi>0,2.,1.)
dot=lambda x,y: float(np.sum(mul*(x.conj()*y).real))
Y=lambda x: ducc0.sht.synthesis(alm=x[None],spin=0,lmax=lm,nthreads=NT,**geom)[0]
Yt=lambda p: ducc0.sht.adjoint_synthesis(map=p[None],spin=0,lmax=lm,nthreads=NT,**geom)[0]
class Ring:
    def __init__(self,w,mode="peak"):
        th,nph,r0=geom["theta"],geom["nphi"].astype(int),geom["ringstart"].astype(int)
        W=np.array([(w[r0[i]:r0[i]+nph[i]].max() if mode=="peak" else w[r0[i]:r0[i]+nph[i]].mean())*nph[i] for i in range(len(th))]); k=W>0; ct,st,W=np.cos(th[k]),np.sin(th[k]),W[k]
        self.inv=[]; pmm=np.full(k.sum(),np.sqrt(1/(4*np.pi)))
        for m in range(lm+1):
            if m: pmm=-np.sqrt((2*m+1)/(2.*m))*st*pmm
            P=np.zeros((lm+1-m,len(ct))); P[0]=pmm
            if m<lm: P[1]=np.sqrt(2*m+3)*ct*pmm
            for q in range(m+2,lm+1):
                A=np.sqrt((4.*q*q-1)/(q*q-m*m)); P[q-m]=A*(ct*P[q-m-1]-np.sqrt(((q-1.)**2-m*m)/(4*(q-1.)**2-1))*P[q-m-2])
            H=(P*np.sqrt(W))*s[m:,None]; H=H@H.T; H[np.diag_indices_from(H)]+=1; self.inv.append(np.linalg.inv(H))
        self.st=np.concatenate([[0],np.cumsum(lm+1-np.arange(lm+1))])
    def __call__(self,x): return np.concatenate([self.inv[m]@x[self.st[m]:self.st[m+1]] for m in range(lm+1)])
def vertex_tiles():
    nc=2**int(round(np.log2(max(1,np.sqrt(np.pi/3)/(cell*np.pi/lm))))); f=ns//nc; hn=ducc0.healpix.Healpix_Base(ns,"NEST"); nest=hb.ring2nest(np.arange(npix)); cl=nest//f**2
    hc=ducc0.healpix.Healpix_Base(nc*256,"NEST"); hcc=ducc0.healpix.Healpix_Base(nc,"NEST"); xyf=hcc.pix2xyf(np.arange(12*nc*nc)); pts=[]
    for dx in (0,255):
        for dy in (0,255):
            q=xyf.copy(); q[:,0]=q[:,0]*256+dx; q[:,1]=q[:,1]*256+dy; pts.append(hc.pix2vec(hc.xyf2pix(q)))
    p=np.concatenate(pts); own=np.tile(np.arange(12*nc*nc),4); t=cKDTree(p); seen=np.zeros(len(p),bool); order=np.argsort(cl); start=np.searchsorted(cl[order],np.arange(12*nc*nc+1)); out=[]
    for i in range(len(p)):
        if seen[i]: continue
        j=t.query_ball_point(p[i],.05/nc); seen[j]=True; out.append(np.concatenate([order[start[c]:start[c+1]] for c in own[j]]))
    assert np.all(np.bincount(np.concatenate(out),minlength=npix)==4); return out,nc
class Tiles:
    def __init__(self,w,galerkin=True,drop=.3):
        wp=wsr*dA; self.d=np.sqrt(np.where(w<.3*wp,wp-w,0)); cs=np.cos(np.linspace(0,np.pi,60001))
        leg=lambda f: np.polynomial.legendre.legval(cs,(2*L+1)/(4*np.pi)*f)
        K1,K2=leg(G*F),leg(G*F*F); look=lambda K,A,B: np.interp(2*np.arcsin(np.clip(.5*np.sqrt(np.maximum(2-2*A@B.T,0)),0,1)),np.linspace(0,np.pi,60001),K)
        tiles,self.nc=vertex_tiles(); self.t=[]; tr=cKDTree(xyz); cut=drop/(1+drop); self.nb=0; self.rank=0
        obs=w>0
        for p in tiles:
            p=p[self.d[p]>0]
            if not len(p): continue
            d=self.d[p]; B=d[:,None]*look(K1,xyz[p],xyz[p])*d; ev,U=np.linalg.eigh(B); k=ev>cut; Q=U[:,k]; e=ev[k]
            if not k.any(): continue
            if galerkin:
                c=xyz[p].mean(0); c/=np.linalg.norm(c); rad=np.sqrt(np.max(np.sum((xyz[p]-c)**2,1)))+8*np.pi/lm; nb=np.array(tr.query_ball_point(c,rad)); nb=nb[obs[nb]]; dQ=d[:,None]*Q
                Z=np.sqrt(w[nb])[:,None]*(look(K1,xyz[nb],xyz[p])@dQ) if len(nb) else np.zeros((0,k.sum()))
                H=dQ.T@look(K2,xyz[p],xyz[p])@dQ+Z.T@Z; ch=np.linalg.cholesky(H+1e-13*np.trace(H)*np.eye(len(H))); V=np.linalg.solve(ch,Q.T).T
            else: V=Q*np.sqrt(e/np.maximum(1-e,1e-14))
            self.t.append((p,V)); self.nb+=V.nbytes; self.rank=max(self.rank,V.shape[1])
        self.gal=galerkin
    def __call__(self,r):
        z=F[li]*r; m=self.d*Y(s[li]*z); y=np.zeros(npix)
        for p,V in self.t: y[p]+=V@(V.T@m[p])+(0 if self.gal else m[p])
        return z+F[li]*(s[li]*Yt(self.d*y*.25))
def pcg(A,Mi,bb,tol=1e-6,mx=300):
    x=0*bb; r=bb.copy(); z=Mi(r); p=z; rz=rz0=dot(r,z)
    for i in range(1,mx+1):
        q=A(p); al=rz/dot(p,q); x=x+al*p; r=r-al*q; z=Mi(r); n=dot(r,z)
        if n<tol**2*rz0 and np.sqrt(dot(r,r)/dot(x,x))<5*tol: return i,np.sqrt(n/rz0),x
        p=z+n/rz*p; rz=n
    return -i,np.sqrt(rz/rz0),x
if __name__=="__main__":
  for k in masks:
    w=M[k]*wsr*dA; A=lambda x: x+s[li]*Yt(w*Y(s[li]*x)); rg=np.random.default_rng(3); n=lambda: (lambda v: np.where(mi==0,v.real*np.sqrt(2),v))((rg.standard_normal(len(li))+1j*rg.standard_normal(len(li)))/np.sqrt(2))
    bb=s[li]*Yt(w*Y(np.sqrt(G[li])*n())+np.sqrt(w)*rg.standard_normal(npix)); t=time.time(); Rm,Rp=Ring(w,"mean"),Ring(w,"peak"); tr=time.time()-t
    out=[]
    t=time.time(); i,e,x0=pcg(A,Rm,bb); out.append(f"ring mean {i} ({e:.0e}) {time.time()-t:.0f}s")
    for gal in (True,False):
        t=time.time(); T=Tiles(w,gal); ts=time.time()-t
        def sweep(r):
            x=Rp(r); x=x+T(r-A(x)); return x+Rp(r-A(x))
        t=time.time(); i,e,x=pcg(A,sweep,bb,mx=120); out.append(f"{'galerkin' if gal else 'woodbury'} tiles {i} ({e:.0e}) {time.time()-t:.0f}s [setup {ts:.0f}s, {len(T.t)} tiles nc={T.nc}, rank<{T.rank}, {T.nb/1e6:.0f}MB]")
    print(k,"fsky %.2f snr max %.1e cut %.1e |"%(M[k].mean(),snr.max(),snr[-1])," | ".join(out),flush=True)
