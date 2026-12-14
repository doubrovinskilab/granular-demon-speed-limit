/* Two-compartment granular gas, rules of Marconi & Puglisi (cond-mat/0306403):
   2D inelastic hard disks (restitution alpha), DSMC with pair selection proportional to |g|
   (No-Time-Counter), Ornstein-Uhlenbeck bath (tau_b, Tb), exchange: a particle with
   E = v^2/2 > Ts moves to the other compartment with probability dt/tau_s per step; velocity unchanged.
   Collision frequency per particle omega = 2 sqrt(pi) n sigma sqrt(T) (their formula), i.e. the
   pair rate is Ccol*|g|/V with Ccol = 2 sigma.

   Usage:
     mp sweep  N alpha Ts V tau_b tau_s dt seed hold avg  Tb1 Tb2 ...   (prints Tb, <eps>, <|eps|>, TA, TB)
     mp burst  N alpha Ts V tau_b tau_s dt seed Tb eps0 T0 t1 t2 ... -R replicas
     mp long   N alpha Ts V tau_b tau_s dt seed Tb eps0 T0 Ttot every   (prints t eps)
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned long long s[2];
static inline unsigned long long xr(void){unsigned long long s1=s[0];const unsigned long long s0=s[1];s[0]=s0;s1^=s1<<23;s[1]=s1^s0^(s1>>17)^(s0>>26);return s[1]+s0;}
static inline double U(void){return (xr()>>11)*(1.0/9007199254740992.0);}
static inline double G(void){double u1=U(),u2=U();if(u1<1e-300)u1=1e-300;return sqrt(-2*log(u1))*cos(2*M_PI*u2);}
static void seed(unsigned long long x){s[0]=x*0x9E3779B97F4A7C15ULL+1;s[1]=(x+7)*0xBF58476D1CE4E5B9ULL+3;for(int i=0;i<20;i++)xr();}

typedef struct{int N;double alpha,Ts,V,tau_b,tau_s,dt,Tb;double *vx,*vy;char *c;int *idx;double gmax[2],rem[2];} Sys;
static const double Ccol=2.0;

static void init(Sys*S,int N){S->N=N;S->vx=malloc(N*sizeof(double));S->vy=malloc(N*sizeof(double));S->c=malloc(N);S->idx=malloc(N*sizeof(int));S->gmax[0]=S->gmax[1]=8;S->rem[0]=S->rem[1]=0;}
static void lift(Sys*S,double eps,double T0){int NA=(int)lround(S->N*(1+eps)/2);for(int i=0;i<S->N;i++){S->c[i]=(i<NA)?0:1;S->vx[i]=G()*sqrt(T0);S->vy[i]=G()*sqrt(T0);}}
static double epsof(Sys*S){int NA=0;for(int i=0;i<S->N;i++)NA+=(S->c[i]==0);return (2.0*NA-S->N)/S->N;}

static void step(Sys*S){
  int N=S->N; double Vc=S->V/2;
  for(int comp=0;comp<2;comp++){
    int Nc=0; for(int i=0;i<N;i++) if(S->c[i]==comp) S->idx[Nc++]=i;
    if(Nc<2) continue;
    double cand=0.5*Nc*(Nc-1)*Ccol*S->gmax[comp]*S->dt/Vc + S->rem[comp];
    int M=(int)cand; S->rem[comp]=cand-M;
    for(int m=0;m<M;m++){
      int a=S->idx[(int)(U()*Nc)], b; do{b=S->idx[(int)(U()*Nc)];}while(b==a);
      double gx=S->vx[a]-S->vx[b], gy=S->vy[a]-S->vy[b], g=sqrt(gx*gx+gy*gy);
      if(g>S->gmax[comp]) S->gmax[comp]=g;
      if(U()*S->gmax[comp] > g) continue;
      double bb=2*U()-1, cphi=sqrt(1-bb*bb), ux=gx/g, uy=gy/g;
      double nx=cphi*ux - bb*uy, ny=cphi*uy + bb*ux;          /* rotate g^ by phi, sin(phi)=bb */
      double gn=gx*nx+gy*ny, f=0.5*(1+S->alpha)*gn;
      S->vx[a]-=f*nx; S->vy[a]-=f*ny; S->vx[b]+=f*nx; S->vy[b]+=f*ny;
    }
  }
  double fd=exp(-S->dt/S->tau_b), sd=sqrt(S->Tb*(1-fd*fd)), ph=S->dt/S->tau_s;
  for(int i=0;i<N;i++){
    S->vx[i]=S->vx[i]*fd+sd*G(); S->vy[i]=S->vy[i]*fd+sd*G();
    double E=0.5*(S->vx[i]*S->vx[i]+S->vy[i]*S->vy[i]);
    if(E>S->Ts && U()<ph) S->c[i]^=1;
  }
}
static void temps(Sys*S,double*TA,double*TB){double e[2]={0,0};int n[2]={0,0};for(int i=0;i<S->N;i++){int k=S->c[i];e[k]+=0.5*(S->vx[i]*S->vx[i]+S->vy[i]*S->vy[i]);n[k]++;}*TA=n[0]?e[0]/n[0]:0;*TB=n[1]?e[1]/n[1]:0;}

int main(int argc,char**argv){
  if(argc<10){fprintf(stderr,"see header\n");return 1;}
  const char*mode=argv[1]; Sys S; int N=atoi(argv[2]); init(&S,N);
  S.alpha=atof(argv[3]);S.Ts=atof(argv[4]);S.V=atof(argv[5]);S.tau_b=atof(argv[6]);S.tau_s=atof(argv[7]);S.dt=atof(argv[8]);seed(atoll(argv[9]));
  if(!strcmp(mode,"sweep")){
    double hold=atof(argv[10]), avg=atof(argv[11]); int nT=argc-12;
    S.Tb=atof(argv[12]); lift(&S,0.0,S.Tb*0.4);
    double e0=getenv("EPS0")?atof(getenv("EPS0")):0.0; if(e0!=0) lift(&S,e0,S.Tb*0.4);
    for(int k=0;k<nT;k++){
      S.Tb=atof(argv[12+k]);
      long ns=(long)(hold/S.dt), na=(long)(avg/S.dt); double se=0,sa=0,sTA=0,sTB=0; long cnt=0;
      for(long t=0;t<ns;t++) step(&S);
      for(long t=0;t<na;t++){ step(&S); if(t%100==0){double e=epsof(&S),a,b;temps(&S,&a,&b);se+=e;sa+=fabs(e);sTA+=a;sTB+=b;cnt++;} }
      printf("%.5f %.5f %.5f %.5f %.5f\n",S.Tb,se/cnt,sa/cnt,sTA/cnt,sTB/cnt); fflush(stdout);
    }
  } else if(!strcmp(mode,"burst")){
    S.Tb=atof(argv[10]); double eps0=atof(argv[11]), T0=atof(argv[12]); int R=1; int nt=0; double ts[64];
    for(int k=13;k<argc;k++){ if(!strcmp(argv[k],"-R")){R=atoi(argv[k+1]);break;} ts[nt++]=atof(argv[k]); }
    for(int r=0;r<R;r++){
      lift(&S,eps0,T0); S.gmax[0]=S.gmax[1]=8; S.rem[0]=S.rem[1]=0; double t=0;
      for(int k=0;k<nt;k++){ long ns=(long)llround((ts[k]-t)/S.dt); for(long q=0;q<ns;q++) step(&S); t=ts[k]; printf("%.6f%c",epsof(&S),k==nt-1?'\n':' '); }
    }
  } else if(!strcmp(mode,"long")){
    S.Tb=atof(argv[10]); double eps0=atof(argv[11]), T0=atof(argv[12]), Tt=atof(argv[13]), every=atof(argv[14]);
    lift(&S,eps0,T0); long ns=(long)(Tt/S.dt), ev=(long)(every/S.dt);
    for(long t=0;t<ns;t++){ step(&S); if(t%ev==0) printf("%.3f %.5f\n",t*S.dt,epsof(&S)); }
  }
  return 0;
}
