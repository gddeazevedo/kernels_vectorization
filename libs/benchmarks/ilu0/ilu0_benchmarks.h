#pragma once

#include <benchmark_base.h>
#include <ilu0.h>
#include <unistd.h>

struct Ilu0Variant
{
    const std::string name;
    ilu0_func_t func;
};

class Ilu0Benchmark : public BenchmarkBase
{
    private:
        const std::vector<Ilu0Variant> variants = {
            {"Base",        ilu0_decomposition},
            {"OpenMP",      ilu0_decomposition_omp},
            {"AVX2",        ilu0_decomposition_avx2},
            {"AVX512",      ilu0_decomposition_avx512},
            {"Highway",     ilu0_decomposition_hwy}
        };

        void evaluate(int nx, int ny, int nz, FILE *runs_csv) override;
        const char *benchmark_name() const override;
        const char *csv_prefix() const override;
        int variant_count() const override;
        const std::string &variant_name(int v) const override;

    public:
        Ilu0Benchmark(int ini, int fim, int inc, int K, int R, const std::string &compiler);
};
