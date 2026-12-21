#!/usr/bin/env bash
# Gets CIFAR-10-C and CIFAR-100-C into /content/data (local disk, fast).
# The archives are kept in Drive (artifacts/downloads), so the slow download happens only once.
set -euo pipefail
cd "$(dirname "$0")"
PROJECT=$(pwd)
CACHE="$PROJECT/artifacts/downloads"
DATA=/content/data
mkdir -p "$CACHE" "$DATA"

get () {
  name="$1"
  url="$2"
  if [ -f "$DATA/$name/.done" ]; then
    echo "$name is already ready"
    return 0
  fi
  if [ ! -f "$CACHE/$name.tar.done" ]; then
    echo "downloading $name (can be resumed if it stops) ..."
    curl -L -C - --retry 10 --retry-delay 5 -s -o "$CACHE/$name.tar" "$url"
    touch "$CACHE/$name.tar.done"
  fi
  echo "unpacking $name ..."
  tar -xf "$CACHE/$name.tar" -C "$DATA"
  touch "$DATA/$name/.done"
  echo "$name ready"
}

get CIFAR-10-C  "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1" &
p1=$!
get CIFAR-100-C "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1" &
p2=$!
wait $p1
wait $p2
echo "done"
ls "$DATA"
