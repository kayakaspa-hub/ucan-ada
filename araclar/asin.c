#include <stdlib.h>
#include <math.h>
static double rn(unsigned*s){*s^=*s<<13;*s^=*s>>17;*s^=*s<<5;return *s/4294967296.0;}
// damla aşınması: su yamaçtan toprağı alır, düzde bırakır. m: dokunulabilirlik
void asin_(float*h,const float*m,int W,int H,int n,unsigned s){
 for(int d=0;d<n;d++){double x=rn(&s)*(W-3)+1,y=rn(&s)*(H-3)+1,dx=0,dy=0,v=1,w=1,c=0;
  for(int k=0;k<70;k++){int i=x,j=y;if(i<1||j<1||i>W-3||j>H-3)break;double a=x-i,b=y-j;int q=j*W+i;double A=h[q],B=h[q+1],C=h[q+W],D=h[q+W+1];
   double gx=(B-A)*(1-b)+(D-C)*b,gy=(C-A)*(1-a)+(D-B)*a,z=A*(1-a)*(1-b)+B*a*(1-b)+C*(1-a)*b+D*a*b;
   dx=dx*.25-gx*.75;dy=dy*.25-gy*.75;double l=sqrt(dx*dx+dy*dy);if(l<1e-6)break;dx/=l;dy/=l;x+=dx;y+=dy;int i2=x,j2=y;if(i2<1||j2<1||i2>W-3||j2>H-3)break;
   double a2=x-i2,b2=y-j2;int q2=j2*W+i2;double z2=h[q2]*(1-a2)*(1-b2)+h[q2+1]*a2*(1-b2)+h[q2+W]*(1-a2)*b2+h[q2+W+1]*a2*b2,dz=z2-z;if(z<0)break;
   double cap=fmax(-dz,.04)*v*w*3.2;
   if(c>cap||dz>0){double e=dz>0?fmin(dz,c):(c-cap)*.25;c-=e;e*=m[q];h[q]+=e*(1-a)*(1-b);h[q+1]+=e*a*(1-b);h[q+W]+=e*(1-a)*b;h[q+W+1]+=e*a*b;}
   else{double e=fmin((cap-c)*.22,-dz)*m[q];c+=e;for(int jj=-1;jj<=2;jj++)for(int ii=-1;ii<=2;ii++){double r=fmax(0,1.9-hypot(ii-a,jj-b));h[(j+jj)*W+i+ii]-=e*r/9.2;}}
   v=sqrt(fmax(0,v*v-dz*.6));if(v>6)v=6;w*=.985;}}}
// ısıl aşınma: aşırı dik yerler akar
void isil(float*h,const float*m,int W,int H,int n,float t){int o[8]={1,W+1,W,W-1,-1,-W-1,-W,-W+1};for(int k=0;k<n;k++)for(int j=1;j<H-1;j++)for(int ii=1;ii<W-1;ii++){int i=k&1?W-1-ii:ii,q=(k&2?H-1-j:j)*W+i;float mx=0;int b=-1;for(int e=0;e<8;e++){float d=(h[q]-h[q+o[e]])/(e&1?1.414f:1.f)-t;if(d>mx){mx=d;b=o[e];}}if(b!=-1||mx>0){if(mx>0){float f=mx*.45f*m[q];h[q]-=f;h[q+b]+=f;}}}}
