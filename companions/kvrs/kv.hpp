// Cheetah GRS coordinates, reliability-weighted Hasse
// interpolation and formal power series root extraction (characteristic 2).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <vector>
#ifdef __AVX512BW__
#include <immintrin.h>
#endif
namespace cheetah_soft_rs {
using F=uint16_t;
using Poly=std::vector<F>;
using Q=std::vector<Poly>; // ascending powers of Y, then of X
inline void require(bool ok,const char *reason){if(!ok) throw std::runtime_error(reason);}
constexpr F byte_mul(F a,F b){
    F z=0;
    for(;b;b>>=1){
        if(b&1) z^=a;
        a=(a<<1)^((a&128)?0x11d:0);
    }
    return z;
}
constexpr F product(F x,F y){
    F a=x&255,b=x>>8,c=y&255,d=y>>8;
    return (byte_mul(a,c)^byte_mul(32,byte_mul(b,d))) |
           ((byte_mul(a,d)^byte_mul(b,c^d))<<8);
}
inline F point(int index){
    constexpr F b[]={1,0xd7,0x4e,0xa,0xc5,0x48,9,0xfa};
    F x=0;
    for(int i=0;i<16;i++) if((index>>i)&1) x^=b[i%8]<<(i&8);
    return x;
}
inline void trim(Poly &p){while(!p.empty() && !p.back()) p.pop_back();}
struct GF;
size_t axpy16(const GF &gf, F *dst, const F *src, F scale, size_t n);
struct GF {
    int size;
    Poly log,exp;
    std::array<std::array<unsigned char,32>,256> tab{};
    explicit GF(int size):size(size),log(size),exp(2*size){
        int order=size-1;
        for(int gen=size==256?2:256;;gen++){
            F x=1;
            for(int i=0;i<order;i++){
                log[x]=i;
                exp[i+order]=exp[i]=x;
                x=product(x,gen);
                if(x==1 && i+1!=order) break;
                if(i+1==order){
                    require(x==1,"field generator");
                    for(int j=0;j<256;j++) for(int k=0;k<16;k++){
                        tab[j][k]=byte_mul(j,k);
                        tab[j][k+16]=byte_mul(j,k<<4);
                    }
                    return;
                }
            }
        }
    }
    F mul(F a,F b) const {return a && b?exp[log[a]+log[b]]:0;}
    F div(F a,F b) const {require(b,"division by zero");return a?exp[log[a]+size-1-log[b]]:0;}
    F eval(const Poly &p,F x) const{
        F v=0;
        for(auto i=p.rbegin();i!=p.rend();++i) v=mul(v,x)^*i;
        return v;
    }
    // a += m b X^offset. GF256 SIMD uses two nibble lookups per byte.
    void axpy(Poly &a,const Poly &b,F m,int offset=0) const{
        if(!m || b.empty()) return;
        if(a.size()<b.size()+offset) a.resize(b.size()+offset);
        size_t i=0;
        auto dst=a.data()+offset;
        if(size==65536 && b.size()>=32) i=axpy16(*this,dst,b.data(),m,b.size());
#ifdef __AVX512BW__
        if(size==256 && b.size()>=32){
            auto t=tab[m].data();
            auto lo=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)t));
            auto hi=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(t+16)));
            auto mask=_mm512_set1_epi16(15);
            for(;i+32<=b.size();i+=32){
                auto x=_mm512_loadu_si512(b.data()+i);
                auto v=_mm512_shuffle_epi8(lo,x&mask)^_mm512_shuffle_epi8(hi,_mm512_srli_epi16(x,4));
                _mm512_storeu_si512(dst+i,v^_mm512_loadu_si512(dst+i));
            }
        }
#endif
        for(;i<b.size();i++) dst[i]^=mul(m,b[i]);
        trim(a);
    }
    void factor(Poly &a,F x) const{
        if(a.empty()) return;
        a.push_back(a.back());
        for(int i=int(a.size())-2;i>=0;i--) a[i]=mul(a[i],x)^(i?a[i-1]:0);
    }
    Poly interpolate(const Poly &x,const Poly &y,const std::vector<int> &idx) const{
        Poly p,h{1};
        for(int i:idx){
            axpy(p,h,div(y[i]^eval(p,x[i]),eval(h,x[i])));
            factor(h,x[i]);
        }
        return p;
    }
};
struct Entry{F symbol;double probability;};
using Matrix=std::vector<std::vector<Entry>>;
struct Constraint{int i;F y;int m;};
struct Result {
    std::vector<Poly> words;
    int cost=0,degree=0,ell=0,skipped=0,score=0;
};
struct RS:GF {
    int n,k;
    Poly x,v;
    RS(int n,int k):GF(n<=256?256:65536),n(n),k(k),x(n),v(n){
        // Use the non-spilling transform profiles.
        int r=n-k,t=1;
        while(t<std::min(k,r)) t*=2;
        require(std::min(k,r)>4 && std::max(k,r)+t<=size,"unsupported geometry");
        Poly a(n);
        for(int i=0;i<n;i++){
            bool bulk=(i<k)==(k>=r);
            x[i]=point((i<k?i:i-k)+(bulk?t:0));
            F b=x[i];
            for(int j=1;j<t;j*=2) b^=mul(b,b);
            a[i]=bulk?b:1;
        }
        for(int i=0;i<n;i++){
            F d=1;
            for(int j=0;j<k;j++) if(i!=j) d=mul(d,x[i]^x[j]);
            v[i]=i<k?div(1,mul(d,a[i])):div(a[i],d);
        }
    }
    Poly encode(const Poly &data) const{
        require(int(data.size())>=k,"short message");
        for(int i=0;i<k;i++) require(data[i]<size,"message symbol");
        std::vector<int> idx(k);std::iota(idx.begin(),idx.end(),0);
        Poly y(n);
        for(int i=0;i<k;i++) y[i]=div(data[i],v[i]);
        Poly p=interpolate(x,y,idx);
        for(int i=0;i<n;i++) y[i]=mul(v[i],eval(p,x[i]));
        return y;
    }
    // KV greedy increments. Sparse input omits zero or unused posterior mass.
    std::vector<Constraint> assign(const Matrix &pi,int budget,int &cost) const{
        struct Node{
            double p;int i,j,m;
            bool operator<(const Node &b) const{
                double u=p*(b.m+1),w=b.p*(m+1);
                return u!=w?u<w:(i!=b.i?i>b.i:j>b.j);
            }
        };
        std::priority_queue<Node> heap;
        for(int i=0;i<n;i++) for(int j=0;j<int(pi[i].size());j++)
            if(pi[i][j].probability>0) heap.push({pi[i][j].probability,i,j,0});
        cost=0;
        while(!heap.empty()){
            Node a=heap.top();
            if(cost+a.m+1>budget) break;
            heap.pop();
            cost+=++a.m;
            heap.push(a);
        }
        std::vector<Constraint> c;
        while(!heap.empty()){
            Node a=heap.top();heap.pop();
            if(a.m) c.push_back({a.i,div(pi[a.i][a.j].symbol,v[a.i]),a.m});
        }
        return c;
    }
    int bound(int cost) const{
        int d=0;
        while(true){
            int l=d/(k-1);
            if((l+1)*(d+1)-(k-1)*l*(l+1)/2>cost) return d;
            d++;
        }
    }
    // Lucas' rule: binom(u,w) is odd iff w is a bit subset of u.
    F hasse(const Q &q,F a,F b,int dx,int dy) const{
        F y=0;
        for(int j=int(q.size())-1;j>=dy;j--){
            F z=0;
            if((j&dy)==dy)
                for(int h=int(q[j].size())-1;h>=dx;h--)
                    z=mul(z,a)^(((h&dx)==dx)?q[j][h]:0);
            y=mul(y,b)^z;
        }
        return y;
    }
    Q kotter(const std::vector<Constraint> &c,Result &res) const{
        int L=res.ell+1;
        std::vector<Q> basis(L,Q(L));
        std::vector<int> rank(L);
        for(int j=0;j<L;j++){
            auto &h=basis[j][j]; h={1};
            // After re-encoding, all (x_i,0) constraints are diagonal.
            for(auto [i,y,m]:c) if(!y) for(int u=j;u<m;u++) factor(h,x[i]);
            rank[j]=(int(h.size())-1+j*(k-1))*L+j;
        }
        Poly delta(L);
        for(auto [i,y,m]:c){
            if(!y){res.skipped+=m*(m+1)/2;continue;}
            for(int d=0;d<m;d++) for(int dx=0;dx<=d;dx++){
                int pivot=-1;
                for(int j=0;j<L;j++){
                    delta[j]=hasse(basis[j],x[i],y,dx,d-dx);
                    if(delta[j] && (pivot<0 || rank[j]<rank[pivot])) pivot=j;
                }
                if(pivot<0) continue;
                for(int j=0;j<L;j++) if(j!=pivot && delta[j]){
                    F ratio=div(delta[j],delta[pivot]);
                    for(int h=0;h<L;h++) axpy(basis[j][h],basis[pivot][h],ratio);
                }
                for(auto &p:basis[pivot]) factor(p,x[i]);
                rank[pivot]+=L;
            }
        }
        auto best=std::min_element(rank.begin(),rank.end());
        res.degree=*best/L;
        require(res.degree<=bound(res.cost),"interpolation degree");
        return std::move(basis[best-rank.begin()]);
    }
    // Exhaust all branches. At depth k, Q(X,0)=0 is the exact polynomial
    // composition test, even after removing common powers of X.
    void roots(Q &q,Poly &prefix,std::vector<Poly> &found) const{
        if(int(prefix.size())==k){
            if(q[0].empty()) found.push_back(prefix);
            return;
        }
        int low=INT32_MAX;
        for(auto &p:q) for(int i=0;i<int(p.size()) && i<low;i++) if(p[i]){low=i;break;}
        require(low<INT32_MAX,"zero Q");
        Poly at(q.size());
        for(size_t i=0;i<q.size();i++) if(!q[i].empty()){
            q[i].erase(q[i].begin(),q[i].begin()+low);
            at[i]=q[i][0];
        }
        trim(at);
        if(at.size()<2) return;
        auto descend=[&](F u){
            Q next(q.size());
            Poly powers(q.size(),1);
            for(size_t j=1;j<q.size();j++) powers[j]=mul(u,powers[j-1]);
            for(int j=0;j<int(q.size());j++)
                for(int i=j;;i=(i-1)&j){
                    axpy(next[i],q[j],powers[j-i],i);
                    if(!i) break;
                }
            prefix.push_back(u);
            roots(next,prefix,found);
            prefix.pop_back();
        };
        if(at.size()==2) descend(div(at[0],at[1]));
        else for(int u=0;u<size;u++) if(!eval(at,u)) descend(u);
    }
    Result decode(const Matrix &pi,int budget,const Poly *truth=nullptr,bool audit=false) const{
        require(int(pi.size())==n && budget>=k && budget<=1000000,"matrix dimensions");
        require(!truth || int(truth->size())==n,"truth length");
        std::vector<int> idx(n);std::iota(idx.begin(),idx.end(),0);
        Poly y(n);
        for(int i=0;i<n;i++){
            require(!pi[i].empty(),"empty posterior");
            for(auto a:pi[i]) require(a.symbol<size && a.probability>=0 && a.probability<=pi[i][0].probability
                                      && a.probability<=1,"invalid posterior");
            double mass=0;
            for(size_t a=0;a<pi[i].size();a++){
                mass+=pi[i][a].probability;
                for(size_t b=0;b<a;b++) require(pi[i][a].symbol!=pi[i][b].symbol,"duplicate symbol");
            }
            require(mass<=1+1e-10 && mass>0,"posterior mass");
            y[i]=div(pi[i][0].symbol,v[i]);
        }
        std::stable_sort(idx.begin(),idx.end(),[&](int i,int j){
            return pi[i][0].probability>pi[j][0].probability;
        });
        idx.resize(k);
        auto shift=interpolate(x,y,idx);
        Result res;
        auto c=assign(pi,budget,res.cost);
        for(auto &[i,b,m]:c){
            if(truth && mul(v[i],b)==(*truth)[i]) res.score+=m;
            b^=eval(shift,x[i]);
        }
        res.ell=bound(res.cost)/(k-1);
        auto q=kotter(c,res);
        if(audit) for(auto [i,b,m]:c) for(int dx=0;dx<m;dx++)
            for(int dy=0;dy<m-dx;dy++) require(!hasse(q,x[i],b,dx,dy),"Hasse constraint");
        Poly prefix;
        std::vector<Poly> found;
        roots(q,prefix,found);
        for(auto &p:found){
            axpy(p,shift,1);
            Poly word(n);
            for(int i=0;i<n;i++) word[i]=mul(v[i],eval(p,x[i]));
            if(std::find(res.words.begin(),res.words.end(),word)==res.words.end()) res.words.push_back(word);
        }
        if(truth && res.score>res.degree)
            require(std::find(res.words.begin(),res.words.end(),*truth)!=res.words.end(),"lost guaranteed word");
        return res;
    }
};
} // namespace cheetah_soft_rs
