#!/usr/bin/env bash
set -euo pipefail

usage()
{
    printf 'Uso: %s --compiler <gcc|icx> --operation <spmv|ilu0> --ini N1 --inc N2 --fim N3 --k K --r R\n' "$0"
}

fail()
{
    printf '%s\n' "$1" >&2
    usage >&2
    exit 1
}

compiler= operation= ini= inc= fim= K= R=

while (( $# > 0 )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
    esac
    [[ $# -ge 2 && $2 != --* ]] || fail "Informe um valor para $1."

    case "$1" in
        --compiler) compiler=$2 ;;
        --operation) operation=$2 ;;
        --ini) ini=$2 ;;
        --inc) inc=$2 ;;
        --fim) fim=$2 ;;
        --k) K=$2 ;;
        --r) R=$2 ;;
        *) fail "Opção desconhecida: $1" ;;
    esac
    shift 2
done

[[ $compiler == gcc || $compiler == icx ]] || fail "Informe --compiler gcc ou icx."
[[ $operation == spmv || $operation == ilu0 ]] || fail "Informe --operation spmv ou ilu0."
for value in "$ini" "$inc" "$fim" "$K" "$R"; do
    [[ $value =~ ^[1-9][0-9]{0,9}$ ]] && (( value <= 2147483647 )) \
        || fail "Informe --ini, --inc, --fim, --k e --r como inteiros positivos."
done
(( ini <= fim )) || fail "--ini deve ser menor ou igual a --fim."

cd "$(dirname "$0")"
image=$(docker compose config --images kernels_vectorization)
if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker compose build kernels_vectorization
fi

container=$(docker compose run --pull never --detach --interactive=false --no-deps -T \
    --user "$(id -u):$(id -g)" \
    kernels_vectorization bash -ec '
        make "$@" BUILD_DIR=../tmp/kernels-vectorization-build
        venv=plots/.docker-venv
        if [[ ! -x "$venv/bin/python" ]] || ! cmp -s plots/requirements.txt "$venv/requirements.txt"; then
            python3 -m venv "$venv"
            "$venv/bin/python" -m pip install -r plots/requirements.txt
            cp plots/requirements.txt "$venv/requirements.txt"
        fi
        MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib "$venv/bin/python" plots/main.py "$2"
    ' bash "$compiler" "$operation" "$ini" "$inc" "$fim" "$K" "$R")

input_pid=
cleanup()
{
    if [[ -n $input_pid ]]; then
        kill "$input_pid" 2>/dev/null || true
    fi
    docker rm --force "$container" >/dev/null
}
trap cleanup EXIT
trap 'printf "\nExecução cancelada.\n" >&2; exit 130' INT
trap 'exit 143' TERM

if [[ -t 0 ]]; then
    (
        while IFS= read -r; do :; done
        kill -INT "$$"
    ) </dev/tty &
    input_pid=$!
fi

docker logs --follow "$container" &
wait "$!"
exit "$(docker wait "$container")"
