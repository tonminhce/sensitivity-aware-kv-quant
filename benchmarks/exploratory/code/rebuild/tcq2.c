// Independent 16-state trellis coded quantizer, 2 bits per element, noise-feedback search (per-survivor processing).
// Ungerboeck 1-D 16-state code, parity checks h0 = 23 (octal), h1 = 04. Level l = z0 + 2 z1 + 4 z2, value (l - 3.5) * step.
// Minimizes |U (x - y)|^2, U upper triangular, elements taken from the last to the first; error history kept per survivor.
#include <string.h>
#include <math.h>
#define S 16
static int nxt[S][2]; static int z0_[S];
void init(void){ int h0[5]={1,1,0,0,1}, h1[5]={0,0,1,0,0};
  for(int s=0;s<S;s++){ int w[5]={0,s&1,(s>>1)&1,(s>>2)&1,(s>>3)&1}; int z0=w[1]; z0_[s]=z0;
    for(int z1=0;z1<2;z1++){ int n[5]; for(int k=1;k<4;k++) n[k]=w[k+1]^(h0[k]&z0)^(h1[k]&z1); n[4]=(h0[4]&z0)^(h1[4]&z1);
      nxt[s][z1]=n[1]|n[2]<<1|n[3]<<2|n[4]<<3; } } }
int next_state(int s,int z1){return nxt[s][z1];}
// decoder: the only thing the reader needs: symbols (z1 + 2 z2), start state, step
void decode(const unsigned char*sym,int d,int start,float step,float*y,const float*const*lev){ int s=start;
  for(int t=d-1;t>=0;t--){ int z1=sym[t]&1,z2=sym[t]>>1; y[t]=lev[t][z0_[s]+2*z1+4*z2]*step; s=nxt[s][z1]; } }
// one vector. free_start = 1: any start state (costs 4 bits). Returns the weighted error.
static float enc1(const float*x,const float*U,int d,float step,int free_start,unsigned char*sym,int*start,float*err,const int*nb,const float*const*lev){
  float eA[S][512],eB[S][512]; float (*e)[512]=eA,(*g)[512]=eB; float c[S],cn[S]; int st[S],stn[S];
  static unsigned char from[512][S], sy[512][S];
  for(int s=0;s<S;s++){ c[s]=(free_start||s==0)?0:1e30f; st[s]=s; }
  for(int t=d-1;t>=0;t--){ const float*u=U+(size_t)t*d; float ut=u[t]; float be[S];
    for(int s=0;s<S;s++) cn[s]=1e30f;
    for(int s=0;s<S;s++){ if(c[s]>=1e30f) continue; float f=0; const float*es=e[s];
      for(int k=t+1;k<d;k++) f+=u[k]*es[k];
      f/=ut; float target=(x[t]+f)/step; const float*lv=lev[t]; int Z=nb[t]/2;              // want x - y + f = 0
      for(int z1=0;z1<2;z1++){ int base=z0_[s]+2*z1; int z2=0; float bd=1e30f; for(int z=0;z<Z;z++){ float g0=target-lv[base+4*z]; g0*=g0; if(g0<bd){bd=g0;z2=z;} } float y=lv[base+4*z2]*step;
        float er=x[t]-y, q=ut*(er+f), m=c[s]+q*q; int n=nxt[s][z1];
        if(m<cn[n]){ cn[n]=m; from[t][n]=s; sy[t][n]=z1|z2<<1; be[n]=er; stn[n]=st[s]; } } }
    for(int n=0;n<S;n++) if(cn[n]<1e30f){ memcpy(g[n]+t+1,e[from[t][n]]+t+1,sizeof(float)*(d-t-1)); g[n][t]=be[n]; }
    float (*tmp)[512]=e; e=g; g=tmp; memcpy(c,cn,sizeof c); memcpy(st,stn,sizeof st); }
  int b=0; for(int s=1;s<S;s++) if(c[s]<c[b]) b=s;
  *start=st[b]; memcpy(err,e[b],sizeof(float)*d); int s=b; for(int t=0;t<d;t++){ sym[t]=sy[t][s]; s=from[t][s]; }
  return c[b]; }
// n vectors; U is one matrix (many=0) or one per vector (many=1); ns step candidates per vector, the best by weighted error wins
void encode(const float*x,const float*U,int many,int n,int d,const float*steps,int ns,int free_start,unsigned char*sym,int*start,int*pick,float*y,int extra,const float*l2,const float*l3){
  int nb[512]; const float*lev[512]; for(int t=0;t<d;t++){ nb[t]=t<extra?8:4; lev[t]=t<extra?l3:l2; }
  float er[512]; unsigned char sm[512]; int s0;
  for(int i=0;i<n;i++){ float best=1e38f; const float*Ui=U+(many?(size_t)i*d*d:0);
    for(int k=0;k<ns;k++){ float m=enc1(x+(size_t)i*d,Ui,d,steps[i*ns+k],free_start,sm,&s0,er,nb,lev);
      if(m<best){ best=m; memcpy(sym+(size_t)i*d,sm,d); start[i]=s0; pick[i]=k; } }
    decode(sym+(size_t)i*d,d,start[i],steps[i*ns+pick[i]],y+(size_t)i*d,lev); } }
