#include <cli.h>
#include <omp.h>
#include <mkl.h>

int main(int argc, char **argv)
{
    constexpr int num_threads = 4;

    omp_set_num_threads(num_threads);
    omp_set_dynamic(0);

    mkl_set_num_threads(num_threads);
    mkl_set_dynamic(0);

    CLI cli(argc, argv);
    return cli.run();
}