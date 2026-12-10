import sys


n_max_default = 20
n_max = int(sys.argv[1]) if len(sys.argv) > 1 else n_max_default


def get_spmv_size_bytes(n):
    nnzb = (3 * n - 2) ** 3
    N = n * n * n
    return 76 * nnzb + 4 * (N + 1) + 48 * N


Mi = 2**20

for n in range(2, n_max + 1):
    size = get_spmv_size_bytes(n)
    size_mi = size / Mi
    print(f"Malha {n}: {size_mi:.2f} MiB")
