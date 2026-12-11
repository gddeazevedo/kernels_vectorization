#include <cli.h>

CLI::CLI(int argc, char **argv) : argc(argc), argv(argv) {}

void CLI::print_usage(const char *prog)
{
    printf("Uso: %s <operacao> <ini> <inc> <fim> <K> <R> <compilador>\n\n", prog);
    printf("Operacoes disponiveis:\n");
    printf("  spmv\n");
    printf("  ilu0\n");
}

int CLI::run()
{
    if (argc != EXPECTED_ARGC) {
        print_usage(argv[0]);
        return 1;
    }

    operation = argv[1];
    ini = std::atoi(argv[2]);
    inc = std::atoi(argv[3]);
    fim = std::atoi(argv[4]);
    K   = std::atoi(argv[5]);
    R   = std::atoi(argv[6]);
    compiler = argv[7];

    if (ini <= 0 || inc <= 0 || fim < ini || K <= 0 || R <= 0) {
        print_usage(argv[0]);
        return 1;
    }

    if (operation == "spmv") {
        return run_spmv();
    } else if (operation == "ilu0") {
        return run_ilu0();
    } else {
        fprintf(stderr, "Operacao desconhecida: %s\n\n", operation.c_str());
        print_usage(argv[0]);
        return 1;
    }
}

int CLI::run_spmv()
{
    SpmvBenchmark benchmark(ini, fim, inc, K, R, compiler);
    return benchmark.run();
}

int CLI::run_ilu0()
{
    Ilu0Benchmark benchmark(ini, fim, inc, K, R, compiler);
    return benchmark.run();
}
