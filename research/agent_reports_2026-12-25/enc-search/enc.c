// Trellis search in the metric R'R, R lower triangular. Paths carry their error feedback.
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define D 128
#define PM 4096
typedef struct{float c;int p,w;}Cand; // cost, parent path, window index
static float FA[PM][D] __attribute__((aligned(64))),FB[PM][D] __attribute__((aligned(64)));
static int par[D][PM];static short win[D][PM];static Cand cand[PM*32],tmp[PM*32];
static void nth(Cand*a,int n,int k){int l=0,r=n-1;while(l<r){float x=a[(l+r)/2].c;int i=l,j=r;while(i<=j){while(a[i].c<x)i++;while(a[j].c>x)j--;if(i<=j){Cand t=a[i];a[i]=a[j];a[j]=t;i++;j--;}}if(k<=j)r=j;else if(k>=i)l=i;else break;}}
// mode 0: the best P paths of every state; mode 1: the best P paths of all. start<0: free start state, else fixed.
// end>=0: final state fixed. lin: extra shift already in z. n = length (<=D). U[j*n+i] = R[i][j]/R[i][i], i>j. tab[b] has 2^(m+b) levels.
float search(const float*z,int n,int m,const int*width,const float**tab,const float*U,const float*dg,int mode,int P,int start,int end,short*out){
  int S=1<<m,mask=S-1,np=0;static float ca[PM],cb[PM];static int sa[PM],sb[PM];float*c0=ca,*c1=cb;int*s0=sa,*s1=sb;float(*f0)[D]=FA,(*f1)[D]=FB;
  for(int s=0;s<S;s++)if(start<0||s==start){c0[np]=0;s0[np]=s;memset(f0[np],0,n*sizeof(float));np++;}
  for(int j=0;j<n;j++){int b=width[j],B=1<<b,nc=0,k=0;const float*T=tab[b];float g=dg[j];
    int must=end>=0&&n-j-1<m; // the last m coded bits are the end state
    if(mode==0){ // bucket per new state: first the best uncoded bits for P==1
      static Cand buck[256][PM/4];static int bn[256];memset(bn,0,sizeof(int)*S);
      for(int p=0;p<np;p++){float t=z[j]+f0[p][j];const float*L=T+(s0[p]<<b);
        for(int c=0;c<2;c++){int ns=((s0[p]<<1)|c)&mask;if(must&&((end>>(n-j-1))&1)!=c)continue;
          if(P==1){float bst=1e30f;int bw=0;for(int u=c;u<B;u+=2){float e=t-L[u];e*=e;if(e<bst){bst=e;bw=u;}}Cand q={c0[p]+bst*g,p,(s0[p]<<b)+bw};if(!bn[ns]||q.c<buck[ns][0].c)buck[ns][0]=q;bn[ns]=1;}
          else for(int u=c;u<B;u+=2){float e=t-L[u];Cand q={c0[p]+e*e*g,p,(s0[p]<<b)+u};buck[ns][bn[ns]++]=q;}}}
      for(int s=0;s<S;s++){int q=bn[s];if(q>P){nth(buck[s],q,P-1);q=P;}memcpy(cand+k,buck[s],q*sizeof(Cand));k+=q;}
    }else{
      for(int p=0;p<np;p++){float t=z[j]+f0[p][j];const float*L=T+(s0[p]<<b);
        for(int u=0;u<B;u++){if(must&&((end>>(n-j-1))&1)!=(u&1))continue;float e=t-L[u];Cand q={c0[p]+e*e*g,p,(s0[p]<<b)+u};cand[nc++]=q;}}
      if(nc>P){nth(cand,nc,P-1);nc=P;}k=nc;}
    const float*w=U+j*n;
    for(int q=0;q<k;q++){int p=cand[q].p,x=cand[q].w;float r=z[j]-T[x];c1[q]=cand[q].c;s1[q]=(((x>>b)<<1)|(x&1))&mask;par[j][q]=p;win[j][q]=x;
      const float*a=f0[p];float*o=f1[q];for(int i=j+1;i<n;i++)o[i]=a[i]+r*w[i];}
    np=k;void*t;t=c0;c0=c1;c1=t;t=s0;s0=s1;s1=t;t=f0;f0=f1;f1=t;}
  int q=0;for(int p=1;p<np;p++)if(c0[p]<c0[q])q=p;float r=c0[q];
  for(int j=n-1;j>=0;j--){out[j]=win[j][q];q=par[j][q];}
  return r;}
void batch(const float*z,int N,int m,const int*width,const float**tab,const float*U,const float*dg,int mode,int P,int start,short*out,float*cost){
  for(int i=0;i<N;i++)cost[i]=search(z+i*D,D,m,width,tab,U,dg,mode,P,start,-1,out+i*D);}
// Descent after the search. t[D]: target in units of the scale; A = full metric; w[D]: window indices, changed in place. Returns the change of the cost.
static float gr[D],yy[D];
static void bump(const float*A,int i,float dl){const float*a=A+i*D;for(int k=0;k<D;k++)gr[k]+=dl*a[k];yy[i]+=dl;}
static double icm(const float*A,int m,const int*width,const float**tab,int passes,short*w){
  double tot=0;
  for(int q=0;q<passes;q++){int moved=0;
    for(int j=0;j<D;j++){int b=width[j],B=1<<b,base=w[j]&~(B-1),bu=-1;float bst=-1e-6f;float a=A[j*D+j];
      for(int u=w[j]&1;u<B;u+=2){float dl=tab[b][base+u]-yy[j],g=dl*(2*gr[j]+a*dl);if(g<bst){bst=g;bu=u;}}
      if(bu>=0){bump(A,j,tab[b][base+bu]-yy[j]);w[j]=base+bu;tot+=bst;moved++;}
      int e=j+m<D-1?j+m:D-1;float dl[16],sum=0;short nw[16]; // flip the coded bit of j: windows j..j+m change
      for(int i=j;i<=e;i++){int bi=width[i],Bi=1<<bi,x=w[i]^(i==j?1:(1<<(bi+i-j-1)));float g=gr[i];for(int k=j;k<i;k++)g+=A[i*D+k]*dl[k-j];
        float be=1e30f;int bw=0;int bs=x&~(Bi-1);for(int u=x&1;u<Bi;u+=2){float dd=tab[bi][bs+u]-yy[i],c=dd*(2*g+A[i*D+i]*dd);if(c<be){be=c;bw=bs+u;dl[i-j]=dd;}}
        nw[i-j]=bw;sum+=be;}
      if(sum<-1e-6f){for(int i=j;i<=e;i++){bump(A,i,dl[i-j]);w[i]=nw[i-j];}tot+=sum;moved++;}}
    if(!moved)break;}
  return tot;}
// segments: list of (start, length); per segment U (n*n), dg (n), inverse (n*n), packed one after the other
void polish(const float*T,int N,const float*A,int m,const int*width,const float**tab,int passes,int nseg,const int*seg,const float*pack,int mode,int P,int sweeps,short*W,float*gain){
  for(int v=0;v<N;v++){const float*t=T+v*D;short*w=W+v*D;double tot=0;
    for(int i=0;i<D;i++){yy[i]=tab[width[i]][w[i]];gr[i]=0;}
    for(int i=0;i<D;i++){float e=yy[i]-t[i];const float*a=A+i*D;for(int k=0;k<D;k++)gr[k]+=e*a[k];}
    if(passes)tot+=icm(A,m,width,tab,passes,w);
    for(int r=0;r<sweeps;r++){const float*p=pack;for(int s=0;s<nseg;s++){int a=seg[2*s],n=seg[2*s+1];const float*U=p,*dg=U+n*n,*inv=dg+n;p=inv+n*n;
      float rest[D],z[D],old=0;short nw[D];
      for(int i=0;i<n;i++){rest[i]=gr[a+i];const float*q=A+(a+i)*D+a;for(int k=0;k<n;k++)rest[i]-=q[k]*(yy[a+k]-t[a+k]);}
      for(int i=0;i<n;i++){float x=0;for(int k=0;k<n;k++)x+=inv[i*n+k]*rest[k];z[i]=t[a+i]-x;}
      for(int j=0;j<n;j++){float x=yy[a+j]-z[j];for(int k=0;k<j;k++)x+=U[k*n+j]*(yy[a+k]-z[k]);old+=x*x*dg[j];}
      int st=a==0?-1:w[a]>>width[a],L=w[a+n-1],en=a+n==D?-1:(((L>>width[a+n-1])<<1)|(L&1))&((1<<m)-1);
      float c=search(z,n,m,width+a,tab,U,dg,mode,P,st,en,nw);
      if(c<old*(1-1e-6f)){tot+=c-old;for(int i=0;i<n;i++){int x=nw[i];float dl=tab[width[a+i]][x]-yy[a+i];w[a+i]=x;if(dl!=0)bump(A,a+i,dl);}}}
      if(passes)tot+=icm(A,m,width,tab,passes,w);}
    gain[v]=tot;}}
