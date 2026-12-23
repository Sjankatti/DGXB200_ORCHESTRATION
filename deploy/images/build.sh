#!/usr/bin/env bash
# Build the custom environments and push them to your registry, then set their image in GPU policies.
#   REGISTRY=registry.dsu.edu.in/aif NGC_TAG=26.11 ./build.sh
set -euo pipefail
: "${REGISTRY:?}" ; TAG="${NGC_TAG:-26.11}"
for e in pytorch-vscode cv genai; do
  docker build --build-arg NGC_TAG="$TAG" -t "$REGISTRY/$e:$TAG" "$(dirname "$0")/$e"
  docker push "$REGISTRY/$e:$TAG"
done
