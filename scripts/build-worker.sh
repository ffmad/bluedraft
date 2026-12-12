#!/bin/sh
# Build a minimal offline worker for the local Docker daemon's architecture.
set -eu
here=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
sculta=${SCULTA_ROOT:-"$here/../sculta"}
if [ -z "${SCULTA_ROOT:-}" ] && [ ! -f "$sculta/Cargo.toml" ]; then
  sculta="$HOME/.local/share/sculta"
fi
case "${BD_WORKER_ARCH:-$(uname -m)}" in
  arm64|aarch64) target=aarch64-unknown-linux-musl ;;
  x86_64|amd64) target=x86_64-unknown-linux-musl ;;
  *) echo "Use arm64 or amd64" >&2; exit 2 ;;
esac
cache=${BD_BUILD_CACHE:-"$here/target/worker"}
mkdir -p "$cache"
context=$(mktemp -d "$cache/image.XXXXXX")
trap 'rm -f "$context/Dockerfile" "$context/bluedraft" "$context/sculta"; rmdir "$context"' EXIT
compile() {
  cargo build --manifest-path "$1/Cargo.toml" --release --locked --offline --target "$target" \
    --target-dir "$cache/$2" --config "target.$target.linker=\"rust-lld\"" --bin "$2"
  cp "$cache/$2/$target/release/$2" "$context/$2"
}
compile "$here" bluedraft
compile "$sculta" sculta
cp "$here/Dockerfile.worker" "$context/Dockerfile"
docker build --network=none --pull=false -q "$context"
