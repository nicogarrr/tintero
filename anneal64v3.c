#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#define MAXN 128
int n; int adj[MAXN][3]; int isedge[MAXN][MAXN];
static uint64_t rngstate;
static uint64_t rnd(void){rngstate^=rngstate<<13;rngstate^=rngstate>>7;rngstate^=rngstate<<17;return rngstate;}
static int ri(int m){return rnd()%m;}
// count cycles length L, canonical: start s = min vertex, second vertex < last vertex
long long cntL; int Lglob; int pathv[MAXN]; char used[MAXN]; int cycles16[20000][16]; long long ncyc16store;
void dfs(int s,int v,int depth){
 if(depth==Lglob){ if(isedge[v][s] && pathv[1]<v){ if(Lglob==16&&cntL<20000){memcpy(cycles16[cntL],pathv,16*sizeof(int));} cntL++; } return; }
 for(int i=0;i<3;i++){int w=adj[v][i]; if(w<s||used[w]) continue; used[w]=1; pathv[depth]=w; dfs(s,w,depth+1); used[w]=0;}
}
long long count_cycles(int L){cntL=0;Lglob=L; for(int s=0;s<n;s++){memset(used,0,n);used[s]=1;pathv[0]=s;dfs(s,s,1);} return cntL;}
void rebuild_edges(void){memset(isedge,0,sizeof isedge); for(int v=0;v<n;v++)for(int i=0;i<3;i++)isedge[v][adj[v][i]]=1;}
int random_cubic(void){
 int stubs[MAXN*3];
 for(int attempt=0;attempt<10000;attempt++){
  for(int i=0;i<3*n;i++)stubs[i]=i/3;
  for(int i=3*n-1;i>0;i--){int j=ri(i+1);int t=stubs[i];stubs[i]=stubs[j];stubs[j]=t;}
  memset(isedge,0,sizeof isedge); int deg[MAXN]={0}; int ok=1;
  for(int i=0;i<3*n;i+=2){int a=stubs[i],b=stubs[i+1]; if(a==b||isedge[a][b]){ok=0;break;} isedge[a][b]=isedge[b][a]=1; adj[a][deg[a]++]=b; adj[b][deg[b]++]=a;}
  if(ok) return 1;
 } return 0;
}
int connected(void){char seen[MAXN]={0};int q[MAXN],qh=0,qt=0;seen[0]=1;q[qt++]=0;while(qh<qt){int v=q[qh++];for(int i=0;i<3;i++){int w=adj[v][i];if(!seen[w]){seen[w]=1;q[qt++]=w;}}}return qt==n;}
void replace_adj(int v,int old,int nw){for(int i=0;i<3;i++)if(adj[v][i]==old){adj[v][i]=nw;return;}}
int main(int argc,char**argv){
 n=argc>1?atoi(argv[1]):56; int iters=argc>2?atoi(argv[2]):20000; rngstate=argc>3?strtoull(argv[3],0,10):88172645463325252ULL;
 if(!random_cubic()){fprintf(stderr,"no cubic\n");return 1;}
 long long c4=count_cycles(4),c8=count_cycles(8),c16=count_cycles(16);
 double E=100000.0*c4+10000.0*c8+c16;
 long long best16=c16,best8=c8,best4=c4; int bestadj[MAXN][3]; memcpy(bestadj,adj,sizeof adj);
 printf("start n=%d c4=%lld c8=%lld c16=%lld E=%.0f conn=%d\n",n,c4,c8,c16,E,connected()); fflush(stdout);
 struct timespec t0;clock_gettime(CLOCK_MONOTONIC,&t0);
 for(int it=0;it<iters;it++){
  int a,b,c,d;
  if(c16>0 && c16<20000 && ri(10)<8){ long long ci=ri((int)c16); int ei=ri(16); a=cycles16[ci][ei]; b=cycles16[ci][(ei+1)%16]; c=ri(n); d=adj[c][ri(3)]; }
  else { a=ri(n); b=adj[a][ri(3)]; c=ri(n); d=adj[c][ri(3)]; }
  if(a==c||a==d||b==c||b==d) continue;
  int mode=ri(2); int x1=a,y1=mode?d:c,x2=b,y2=mode?c:d;
  if(x1==y1||x2==y2||isedge[x1][y1]||isedge[x2][y2]) continue;
  // apply swap a-b,c-d -> x1-y1,x2-y2 (mode0: a-c,b-d ; mode1: a-d,b-c)
  replace_adj(a,b,x1==a?y1:x1); // careful below generic rebuild from edge set instead
  // Generic: rebuild adjacency from isedge after toggling
  isedge[a][b]=isedge[b][a]=0; isedge[c][d]=isedge[d][c]=0; isedge[x1][y1]=isedge[y1][x1]=1; isedge[x2][y2]=isedge[y2][x2]=1;
  int deg[MAXN]={0}; for(int v=0;v<n;v++)for(int w=0;w<n;w++)if(isedge[v][w])adj[v][deg[v]++]=w;
  long long nc4=count_cycles(4),nc8=count_cycles(8),nc16=count_cycles(16);
  double nE=100000.0*nc4+10000.0*nc8+nc16;
  double T=200.0*pow(0.1/200.0,(double)it/iters);
  if(nE<=E || (double)ri(1000000)/1000000.0 < exp(-(nE-E)/T)){
    E=nE;c4=nc4;c8=nc8;c16=nc16;
    if(c4<best4||(c4==best4&&(c8<best8||(c8==best8&&c16<best16)))){best4=c4;best8=c8;best16=c16;memcpy(bestadj,adj,sizeof adj);
      struct timespec tn;clock_gettime(CLOCK_MONOTONIC,&tn);double el=tn.tv_sec-t0.tv_sec+(tn.tv_nsec-t0.tv_nsec)/1e9;
      printf("it=%d t=%.1fs c4=%lld c8=%lld c16=%lld conn=%d\n",it,el,c4,c8,c16,connected());fflush(stdout);
      if(c4==0&&c8==0&&c16==0) break;
    }
  } else {
    isedge[x1][y1]=isedge[y1][x1]=0; isedge[x2][y2]=isedge[y2][x2]=0; isedge[a][b]=isedge[b][a]=1; isedge[c][d]=isedge[d][c]=1;
    int deg2[MAXN]={0}; for(int v=0;v<n;v++)for(int w=0;w<n;w++)if(isedge[v][w])adj[v][deg2[v]++]=w; count_cycles(16);
  }
 }
 memcpy(adj,bestadj,sizeof adj); rebuild_edges();
 printf("BEST n=%d c4=%lld c8=%lld c16=%lld conn=%d\nEDGES",n,best4,best8,best16,connected());
 for(int v=0;v<n;v++)for(int i=0;i<3;i++)if(v<adj[v][i])printf(" %d-%d",v,adj[v][i]);
 printf("\n"); return 0;
}
