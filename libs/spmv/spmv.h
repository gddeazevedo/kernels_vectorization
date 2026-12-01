#pragma once

#include <stdlib.h>
#include <immintrin.h>
#include <hwy/highway.h>
#include <bcsr.h>
#include <functional>
#include <mkl.h>
#include <mkl_spblas.h>
#include <stdexcept>
#include <string>

#define MASK_ZERO_SLOT_3 0x8  // 0b1000
#define MASK_SUM_FIRST_3 0x07 // 0b00000111
#define MASK_SUM_MID_3   0x38 // 0b00111000
#define MASK_SUM_LAST_2  0xC0 // 0b11000000

namespace hn = hwy::HWY_NAMESPACE;

using spmv_func_t = std::function<void(
    const BlockCSR &,
    const double *,
    double *
)>;

static double hadd_256(__m256d v);

void spmv(const BlockCSR &A, const double * __restrict__ x, double * __restrict__ y);
void spmv_omp(const BlockCSR &A, const double * __restrict__ x, double * __restrict__ y);
void spmv_avx2(const BlockCSR &A, const double * __restrict__ x, double * __restrict__ y);
void spmv_avx512(const BlockCSR &A, const double * __restrict__ x, double * __restrict__ y);
void spmv_hwy(const BlockCSR &A, const double * __restrict__ x, double * __restrict__ y);

sparse_matrix_t spmv_mkl_init(const BlockCSR &A, int expected_calls);

void spmv_mkl(
    sparse_matrix_t A,
    const double * __restrict__ x,
    double * __restrict__ y
);

void spmv_mkl_destroy(sparse_matrix_t A);