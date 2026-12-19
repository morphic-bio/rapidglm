#!/usr/bin/env bash
# Package a clean, public checkout. Keep the CPU archive usable without CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
tag=${1:?usage: package_release.sh TAG CPU_BUILD CUDA_BUILD NEW_OUTPUT_DIRECTORY}
cpu=${2:?}
cuda=${3:?}
dist=${4:?}
python3 scripts/check_release_version.py "$tag"
git diff --quiet HEAD -- || { echo 'Release must use committed sources' >&2; exit 1; }
if [[ -e scripts/public_exclude.txt ]]; then
    echo 'Create the public checkout before packaging' >&2
    exit 1
fi
version=${tag#v}
name="rapidglm-$version"
mkdir "$dist"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
for variant in cpu cuda; do
    pkg="$name-linux-x86_64"
    if [[ $variant == cuda ]]; then pkg+=-cuda12; fi
    prefix="$stage/$pkg"
    build=$cpu
    if [[ $variant == cuda ]]; then build=$cuda; fi
    cmake --install "$build" --prefix "$prefix"
    if [[ $variant == cuda ]]; then
        cmake --install "$cuda" --prefix "$prefix" --component gpu_de
        test -x "$prefix/bin/rapidglm_gpu_de"
    fi
    test -x "$prefix/bin/rapidglm"
    if [[ $variant == cpu ]]; then
        test "$("$prefix/bin/rapidglm" --version)" = "${version%%-*}"
    fi
    test "$prefix/lib/librapidglm_c.so" -ef "$prefix/lib/librapidglm_c.so.${version%%-*}"
    for file in "$prefix"/bin/* "$prefix"/lib/librapidglm_c.so; do
        links=$(readelf -d "$file")
        if grep -Eq 'RPATH|RUNPATH' <<< "$links"; then
            echo "Unexpected runtime path in $file" >&2
            exit 1
        fi
        if [[ $variant == cpu ]]; then
            if grep -Eq 'lib(cuda|cublas|nvrtc)' <<< "$links"; then
                echo "Unexpected CUDA dependency in $file" >&2
                exit 1
            fi
        elif [[ $file != */rapidglm_gpu_de ]]; then
            for lib in libcuda.so.1 libcudart.so.12 libcublas.so.12 libnvrtc.so.12; do
                grep -Fq "[$lib]" <<< "$links" || { echo "$file lacks $lib" >&2; exit 1; }
            done
        fi
    done
    cp -r LICENSE LICENSES README.md CHANGELOG.md DEPENDENCIES.md "$prefix/"
    tar -C "$stage" -czf "$dist/$pkg.tar.gz" "$pkg"
done
git archive --format=tar.gz --prefix="$name/" -o "$dist/$name-source.tar.gz" HEAD
(cd "$dist" && sha256sum ./*.tar.gz > SHA256SUMS && sha256sum --check SHA256SUMS)
