import argparse
import os
import sys
import pandas as pd
from plots.speedup import plot_speedup, plot_speedup_general, plot_compiler_comparison
from plots.runs import plot_runs_metric


def operation_config(name, label):
    return {
        "runs_csv": f"{name}_runs.csv",
        "general_csv": f"{name}_general.csv",
        "plots": [
            {
                "metric": "speedup_mean",
                "title": f"{label} — Speedup Médio por Variante",
                "filename": f"{name}_speedup_mean.png",
            },
            {
                "metric": "speedup_median",
                "title": f"{label} — Mediana do Speedup por Variante",
                "filename": f"{name}_speedup_median.png",
            },
        ],
        "time_plots": [
            {
                "metric": "media_s",
                "ylabel": "Tempo (s)",
                "title": f"{label} — Tempo Médio por Variante",
                "filename": f"{name}_tempo_mean.png",
            },
            {
                "metric": "mediana_s",
                "ylabel": "Tempo (s)",
                "title": f"{label} — Mediana do Tempo por Variante",
                "filename": f"{name}_tempo_median.png",
            },
        ],
        "error_plots": [
            {
                "metric": "erro_max",
                "ylabel": "Erro máximo",
                "title": f"{label} — Erro Máximo por Variante",
                "filename": f"{name}_erro_max.png",
                "vary_linestyle": True,
                "sci_yticks": True,
            },
        ],
        "general_plot": {
            "metrics": ["speedup_geral_mean", "speedup_geral_median"],
            "labels": ["Speedup Médio", "Mediana do Speedup"],
            "title": f"{label} — Speedup por Variante (Geral)",
            "filename": f"{name}_speedup_general.png",
        },
        "comparison": [
            {
                "metric": "speedup_geral_mean",
                "label": "Speedup Médio",
                "title": f"{label} — Comparação de Speedup Médio (GCC vs ICX)",
                "filename": f"{name}_comparison_mean.png",
            },
            {
                "metric": "speedup_geral_median",
                "label": "Mediana do Speedup",
                "title": f"{label} — Comparação da Mediana do Speedup (GCC vs ICX)",
                "filename": f"{name}_comparison_median.png",
            },
        ],
    }


OPERATIONS = {
    "spmv": operation_config("spmv", "SpMV"),
    "ilu0":  operation_config("ilu0", "ilu0"),
}

COMPILER_LABELS = {
    "gcc": "GCC",
    "icx": "ICX",
}


def resolve_base_dir(operation):
    base_dir = os.path.join(os.path.dirname(__file__), "..", "experiments", operation)
    return os.path.normpath(base_dir)


def list_compiler_dirs(base_dir):
    return [
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ]


def compiler_label(compiler):
    return COMPILER_LABELS.get(compiler, compiler.upper())


def read_results(path):
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()

    if df.empty:
        print(f"    Aviso: {path} está vazio ou sem resultados")
        return None

    return df


def generate_per_compiler_plots(compiler_path, compiler, config, only_tempos=False):
    compiler_general_df = None
    suffix = f" ({compiler_label(compiler)})"

    runs_csv = os.path.join(compiler_path, config["runs_csv"])
    if os.path.isfile(runs_csv):
        df_runs = read_results(runs_csv)
        if df_runs is None:
            return None

        if not only_tempos:
            for plot in config["plots"]:
                out = os.path.join(compiler_path, plot["filename"])
                plot_speedup(df_runs, plot["metric"], plot["title"] + suffix, out)
                print(f"    -> {out}")

        runs_plots = list(config["time_plots"])
        if not only_tempos:
            runs_plots += config["error_plots"]

        for plot in runs_plots:
            out = os.path.join(compiler_path, plot["filename"])
            plot_runs_metric(
                df_runs,
                plot["metric"],
                plot["ylabel"],
                plot["title"] + suffix,
                out,
                vary_linestyle=plot.get("vary_linestyle", False),
                sci_yticks=plot.get("sci_yticks", False),
            )
            print(f"    -> {out}")
    else:
        print(f"    Aviso: {runs_csv} não encontrado")

    if only_tempos:
        return None

    general_csv = os.path.join(compiler_path, config["general_csv"])
    if os.path.isfile(general_csv):
        compiler_general_df = read_results(general_csv)
        if compiler_general_df is None:
            return None
        gp = config["general_plot"]
        out = os.path.join(compiler_path, gp["filename"])
        plot_speedup_general(compiler_general_df, gp["metrics"], gp["labels"], gp["title"] + suffix, out)
        print(f"    -> {out}")
    else:
        print(f"    Aviso: {general_csv} não encontrado")

    return compiler_general_df


def generate_comparison_plots(base_dir, config, compiler_general_data):
    if len(compiler_general_data) < 2 or "comparison" not in config:
        return

    print("  Gerando gráficos de comparação entre compiladores...")
    for comp in config["comparison"]:
        out = os.path.join(base_dir, comp["filename"])
        plot_compiler_comparison(
            compiler_general_data,
            comp["metric"],
            comp["label"],
            comp["title"],
            out,
        )
        print(f"    -> {out}")


def generate_plots(operation, only_tempos=False):
    config   = OPERATIONS[operation]
    base_dir = resolve_base_dir(operation)

    if not os.path.isdir(base_dir):
        print(f"Diretório não encontrado: {base_dir}")
        sys.exit(1)

    compiler_dirs = list_compiler_dirs(base_dir)
    if not compiler_dirs:
        print(f"Nenhum subdiretório encontrado em {base_dir}")
        sys.exit(1)

    compiler_general_data = {}

    for compiler in compiler_dirs:
        compiler_path = os.path.join(base_dir, compiler)

        if not os.listdir(compiler_path):
            print(f"  Pulando {compiler}/ (vazio)")
            continue

        print(f"  Gerando gráficos para {compiler}")
        df_general = generate_per_compiler_plots(compiler_path, compiler, config, only_tempos)
        if df_general is not None:
            compiler_general_data[compiler] = df_general

    generate_comparison_plots(base_dir, config, compiler_general_data)
    print("Concluído!")


def main():
    parser = argparse.ArgumentParser(description="Geração de gráficos dos experimentos")
    parser.add_argument(
        "operation",
        choices=OPERATIONS.keys(),
        help="Operação para gerar gráficos (spmv ou ilu0)",
    )
    parser.add_argument(
        "--tempos",
        action="store_true",
        help="Gerar somente os gráficos de tempo por variante",
    )
    args = parser.parse_args()

    print(f"Gerando gráficos para: {args.operation}")
    generate_plots(args.operation, args.tempos)


if __name__ == "__main__":
    main()
