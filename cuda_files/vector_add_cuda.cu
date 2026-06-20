
#include <iostream>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cmath>
#include <cstdio>

#define CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

__global__ void vec_add(float *A, float *B, float *C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) C[idx] = A[idx] + B[idx];
}

int main(int argc, char *argv[]) {
    int N = (argc > 1) ? atoi(argv[1]) : 10000000;
    int TPB = (argc > 2) ? atoi(argv[2]) : 256;
    size_t bytes = N * sizeof(float);

    float *h_A = new float[N], *h_B = new float[N], *h_C = new float[N];
    srand(42);
    for (int i = 0; i < N; i++) {
        h_A[i] = (float)rand() / RAND_MAX;
        h_B[i] = (float)rand() / RAND_MAX;
    }

    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc((void**)&d_A, bytes));
    CHECK(cudaMalloc((void**)&d_B, bytes));
    CHECK(cudaMalloc((void**)&d_C, bytes));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float t_htod = 0.0f, t_kernel = 0.0f, t_dtoh = 0.0f;

    // Host to Device
    CHECK(cudaEventRecord(start));
    CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaEventElapsedTime(&t_htod, start, stop));

    // Kernel
    int blocks = (N + TPB - 1) / TPB;
    CHECK(cudaEventRecord(start));
    vec_add<<<blocks, TPB>>>(d_A, d_B, d_C, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaEventElapsedTime(&t_kernel, start, stop));

    // Device to Host
    CHECK(cudaEventRecord(start));
    CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaEventElapsedTime(&t_dtoh, start, stop));

    // Validation
    bool correct = true;
    for (int i = 0; i < 10; i++) {
        float expected = h_A[i] + h_B[i];
        if (fabs(h_C[i] - expected) > 1e-6) { correct = false; break; }
    }
    float total = t_htod + t_kernel + t_dtoh;
    printf("N=%d TPB=%d BLOCKS=%d HTOD=%.4f ms KERNEL=%.4f ms DTOH=%.4f ms TOTAL=%.4f ms CORRECT=%d\n",
           N, TPB, blocks, t_htod, t_kernel, t_dtoh, total, (int)correct);

    delete[] h_A; delete[] h_B; delete[] h_C;
    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));

    return 0;
}
