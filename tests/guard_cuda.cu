// Run against the same kernel installed in TensorFold. No weights required.
#include <cuda_runtime.h>
#include <cstdio>
#include "mg_guard.cuh"

#define CHECK(op) do { auto err=(op); if(err!=cudaSuccess) { \
    fprintf(stderr,"%s: %s\n",#op,cudaGetErrorString(err)); return 2; } } while(0)

int main() {
    constexpr unsigned N=8,V=256;
    MgEvidence *ev;
    MgResult *result;
    __nv_bfloat16 *z;
    unsigned *draw;
    uint2 *argmax;
    CHECK(cudaMallocManaged(&ev,N*sizeof(*ev)));
    CHECK(cudaMallocManaged(&result,N*sizeof(*result)));
    CHECK(cudaMallocManaged(&z,N*V*sizeof(*z)));
    CHECK(cudaMallocManaged(&draw,N*sizeof(*draw)));
    CHECK(cudaMallocManaged(&argmax,N*sizeof(*argmax)));
    for(unsigned i=0; i<N; ++i) {
        auto &r=ev[i];
        r.input=100+i; r.parent=0; r.n=2;
        r.ids[0]=3; r.ids[1]=4; r.z[0]=8; r.z[1]=0;
        draw[i]=4; argmax[i]=make_uint2(4,0);
        for(unsigned j=0; j<V; ++j) z[i*V+j]=__float2bfloat16(-12.f);
        z[i*V+4]=__float2bfloat16(2.f);
        z[i*V+3]=__float2bfloat16(1.75f);
    }
    ev[1].z[0]=1;                   // drafter weak
    z[2*V+3]=__float2bfloat16(0.f); // too far behind target
    ev[3].n=0;                      // unexpanded leaf
    ev[4].ids[1]=5;                 // missing, very strong draft
    ev[5].ids[1]=5; ev[5].z[0]=2;   // missing, under .95
    ev[7].z[0]=NAN;
    for(int run=0;run<4;++run) {
        if (run==1) z[6*V+9]=__float2bfloat16(5.f); // tail sample vs target maximum
        tf_mg_crosscheck<<<N,256>>>(ev,z,draw,argmax,result,V,run!=0,.85f,5.f,.5f,
            1.f,run==3?.25f:1.f,-100.f,run==2?1:20);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        for(unsigned i=0;i<N;++i) {
            const bool change=run<2 && (i==0 || i==4 || (i==6 && run==0));
            if(result[i].alt!=(change?3u:4u) || (i==4 && result[i].known)) {
                fprintf(stderr,"Unexpected guard verdict run %d row %u\n",run,i);
                return 1;
            }
        }
    }
    CHECK(cudaFree(argmax)); CHECK(cudaFree(draw)); CHECK(cudaFree(z));
    CHECK(cudaFree(result)); CHECK(cudaFree(ev));
    puts("32 CUDA checks passed");
}
