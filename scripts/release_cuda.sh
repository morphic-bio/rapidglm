#!/usr/bin/env bash
# Extract only the Linux x86_64 build dependencies into a fresh local toolkit.
# Checksums from NVIDIA's compute/cuda/redist/redistrib_12.6.3.json.
set -euo pipefail
dest=${1:?usage: release_cuda.sh NEW_TOOLKIT_DIRECTORY}
mkdir "$dest"
base=https://developer.download.nvidia.com/compute/cuda/redist
while read -r digest path; do
    archive="$dest/${path##*/}"
    curl --fail --silent --show-error --retry 3 "$base/$path" -o "$archive"
    printf '%s  %s\n' "$digest" "$archive" | sha256sum --check
    tar -xf "$archive" -C "$dest" --strip-components=1 --no-same-owner
done < "$(dirname "$0")/cuda-12.6.3.sha256"
ln -s lib "$dest/lib64"
"$dest/bin/nvcc" --version
