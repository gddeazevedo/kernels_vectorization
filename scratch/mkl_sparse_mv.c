#include <stdio.h>
#include <mkl.h>

int main()
{
    MKL_INT rows = 3;
    MKL_INT cols = 3;

    // CSR representation
    MKL_INT row_ptr[] = {0, 2, 3, 5};
    MKL_INT col_idx[] = {0, 2, 1, 0, 2};
    float values[] = {1, 2, 3, 4, 5};

    float x[] = {1, 2, 3};
    float y[] = {0, 0, 0};

    sparse_matrix_t A;

    struct matrix_descr descr = {
        SPARSE_MATRIX_TYPE_GENERAL,
        SPARSE_FILL_MODE_FULL,
        SPARSE_DIAG_NON_UNIT
    };

    // Create sparse matrix
    mkl_sparse_s_create_csr(
        &A,
        SPARSE_INDEX_BASE_ZERO,
        rows,
        cols,
        row_ptr,
        row_ptr + 1,
        col_idx,
        values
    );

    // Optimize sparse matrix
    mkl_sparse_optimize(A);

    // Compute y = alpha * A * x + beta * y
    mkl_sparse_s_mv(
        SPARSE_OPERATION_NON_TRANSPOSE,
        1.0f,
        A,
        descr,
        x,
        0.0f,
        y
    );

    for (int i = 0; i < rows; i++) {
        printf("%.2f\n", y[i]);
    }

    mkl_sparse_destroy(A);

    return 0;
}