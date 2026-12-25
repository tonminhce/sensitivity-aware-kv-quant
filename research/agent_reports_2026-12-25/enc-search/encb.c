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
// Block feedback: decide a block of B channels, then feed its error forward. G[b]: (n x a) optimal shift by the finished channels 0..a-1.
// U, dg: metric inside a block (zero and one = plain Viterbi). The state at a block border is decided with the block.
void blocks(const float*z,int N,int m,const int*width,const float**tab,int B,const float*G,const float*U,const float*dg,short*out){
  for(int v=0;v<N;v++){const float*t=z+v*D;short*w=out+v*D;float e[D],x[D];int st=-1;const float*g=G,*u=U;
    for(int a=0;a<D;a+=B){
      for(int i=0;i<B;i++){float s=t[a+i];for(int k=0;k<a;k++)s+=g[i*a+k]*e[k];x[i]=s;}
      search(x,B,m,width+a,tab,u,dg+a,0,1,st,-1,w+a);
      for(int i=0;i<B;i++)e[a+i]=t[a+i]-tab[width[a+i]][w[a+i]];
      int l=w[a+B-1];st=(((l>>width[a+B-1])<<1)|(l&1))&((1<<m)-1);g+=B*a;u+=B*B;}}}
