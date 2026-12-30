#include <math.h>
#include <string.h>
#include <stdlib.h>
// exact fidelity kernel, one-layer ZZ map on a path graph, by transfer matrices: O(k) per pair
void chain(const double*A,int n,const double*B,int m,int k,double*out){
  double *b=malloc(sizeof(double)*m*k); for(int j=0;j<m;j++)for(int d=0;d<k;d++)b[d*m+j]=B[j*k+d];
  double *w=malloc(sizeof(double)*m*4);
  for(int i=0;i<n;i++){ const double*x=A+i*k; double*pr=w,*pi=w+m,*qr=w+2*m,*qi=w+3*m; // p: z=+1, q: z=-1
    for(int j=0;j<m;j++){double a=x[0]-b[j],c=cos(a),s=sin(a);pr[j]=c*.5;pi[j]=s*.5;qr[j]=c*.5;qi[j]=-s*.5;}
    for(int d=1;d<k;d++){const double*b0=b+(d-1)*m,*b1=b+d*m;
      #pragma omp simd
      for(int j=0;j<m;j++){
        double a=x[d]-b1[j],u0=x[d-1]-b0[j],h=-M_PI*(u0+a)+x[d-1]*x[d]-b0[j]*b1[j];
        double ca=cos(a),sa=sin(a),ch=cos(h),sh=sin(h);
        // s=p+q, t=p-q : p'=.5*e^{ia}(ch*s+i sh*t), q'=.5*e^{-ia}(ch*s-i sh*t)
        double sr=pr[j]+qr[j],si=pi[j]+qi[j],tr=pr[j]-qr[j],ti=pi[j]-qi[j];
        double ur=ch*sr-sh*ti,ui=ch*si+sh*tr,vr=ch*sr+sh*ti,vi=ch*si-sh*tr;
        pr[j]=.5*(ca*ur-sa*ui);pi[j]=.5*(ca*ui+sa*ur);qr[j]=.5*(ca*vr+sa*vi);qi[j]=.5*(ca*vi-sa*vr);}
    }
    for(int j=0;j<m;j++){double r=pr[j]+qr[j],s=pi[j]+qi[j];out[i*m+j]=r*r+s*s;}
  } free(b);free(w);}
// Householder tridiagonalisation applied to rhs rows; ridge path via tridiagonal solves
static void path(double*A,int n,double*R,int nr,double*Y,int nt,const double*lam,int nl,double*pred){
  double*d=malloc(8*n),*e=malloc(8*n),*v=malloc(8*n),*p=malloc(8*n);
  for(int c=0;c<n-2;c++){ double s=0;for(int i=c+1;i<n;i++){v[i]=A[c*n+i];s+=v[i]*v[i];}
    double al=sqrt(s);d[c]=A[c*n+c]; if(al<1e-300){e[c]=0;continue;}
    if(v[c+1]>0)al=-al; e[c]=al; double h=s-v[c+1]*al; v[c+1]-=al; if(h<=0)continue;
    for(int i=c+1;i<n;i++){double t=0;double*a=A+i*n;
      #pragma omp simd reduction(+:t)
      for(int j=c+1;j<n;j++)t+=a[j]*v[j]; p[i]=t/h;}
    double g=0;for(int i=c+1;i<n;i++)g+=p[i]*v[i]; g/=2*h; for(int i=c+1;i<n;i++)p[i]-=g*v[i];
    for(int i=c+1;i<n;i++){double*a=A+i*n,vi=v[i],pi_=p[i];
      #pragma omp simd
      for(int j=c+1;j<n;j++)a[j]-=vi*p[j]+pi_*v[j];}
    for(int r=0;r<nr+nt;r++){double*a=r<nr?R+r*n:Y+(r-nr)*n;double t=0;
      #pragma omp simd reduction(+:t)
      for(int j=c+1;j<n;j++)t+=a[j]*v[j]; t/=h;
      #pragma omp simd
      for(int j=c+1;j<n;j++)a[j]-=t*v[j];}
  }
  d[n-2]=A[(n-2)*n+n-2];d[n-1]=A[(n-1)*n+n-1];e[n-2]=A[(n-2)*n+n-1];
  double*q=malloc(8*n),*x=malloc(8*n);
  for(int l=0;l<nl;l++){ q[0]=d[0]+lam[l]; for(int i=1;i<n;i++){double m=e[i-1]/q[i-1];p[i]=m;q[i]=d[i]+lam[l]-m*e[i-1];}
    for(int t=0;t<nt;t++){double*y=Y+t*n;x[0]=y[0];for(int i=1;i<n;i++)x[i]=y[i]-p[i]*x[i-1];
      x[n-1]/=q[n-1];for(int i=n-2;i>=0;i--)x[i]=(x[i]-e[i]*x[i+1])/q[i];
      for(int r=0;r<nr;r++){double s=0;double*a=R+r*n;
        #pragma omp simd reduction(+:s)
        for(int j=0;j<n;j++)s+=a[j]*x[j]; pred[(t*nl+l)*nr+r]=s;}}}
  free(d);free(e);free(v);free(p);free(q);free(x);}
// K n*n, Kt m*n, Y nt*n, Yt nt*m, fold[n]; returns per target: cv min, lambda index, test mse there
void krr(const double*K,int n,const double*Kt,int m,const double*Y,const double*Yt,int nt,const double*lam,int nl,const int*fold,int nf,double*out){
  double*tot=calloc(nt*nl,8),*A=malloc(8*n*n),*R=malloc(8*n*(n>m?n:m)),*Z=malloc(8*nt*n),*P=malloc(8*nt*nl*(n>m?n:m));int*tr=malloc(4*n),*va=malloc(4*n);
  double yb[16];
  for(int f=0;f<=nf;f++){int a=0,b=0;if(f<nf){for(int i=0;i<n;i++)if(fold[i]==f)va[b++]=i;else tr[a++]=i;}else{for(int i=0;i<n;i++)tr[a++]=i;b=m;}
    for(int i=0;i<a;i++)for(int j=0;j<a;j++)A[i*a+j]=K[tr[i]*n+tr[j]];
    for(int i=0;i<b;i++)for(int j=0;j<a;j++)R[i*a+j]=f<nf?K[va[i]*n+tr[j]]:Kt[i*n+tr[j]];
    for(int t=0;t<nt;t++){double s=0;for(int i=0;i<a;i++)s+=Y[t*n+tr[i]];yb[t]=s/a;for(int i=0;i<a;i++)Z[t*a+i]=Y[t*n+tr[i]]-yb[t];}
    path(A,a,R,b,Z,nt,lam,nl,P);
    for(int t=0;t<nt;t++){int best=0;if(f==nf)for(int l=1;l<nl;l++)if(tot[t*nl+l]<tot[t*nl+best])best=l;
      for(int l=0;l<nl;l++){if(f==nf&&l!=best)continue;double s=0;for(int r=0;r<b;r++){double u=P[(t*nl+l)*b+r]+yb[t]-(f<nf?Y[t*n+va[r]]:Yt[t*m+r]);s+=u*u;}s/=b;
        if(f<nf)tot[t*nl+l]+=s/nf;else{out[t*3]=tot[t*nl+l];out[t*3+1]=l;out[t*3+2]=s;}}}
  } free(tot);free(A);free(R);free(Z);free(P);free(tr);free(va);}
