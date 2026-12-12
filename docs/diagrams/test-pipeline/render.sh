#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <git-revision>" >&2
    exit 2
fi

cd "$(git rev-parse --show-toplevel)"
revision=$(git rev-parse --verify --end-of-options "$1^{commit}")
source_dir=docs/diagrams/test-pipeline
definition=.github/projections/test-pipeline
mkdir -p .github/projections
mkdir "$definition"
output=$(mktemp -d)
trap 'rm -f "$definition/projection.json"; rmdir "$definition"; rmdir .github/projections 2>/dev/null || true; rm -r "$output"' EXIT
cp "$source_dir/projection.json" "$definition/projection.json"
projections show "$revision" -p test-pipeline --definition-revision working-tree --theme dark \
    --png "$output/overview-dark.png" --output "$output/overview.json"
install -m 644 "$output/overview-dark.png" "$source_dir"
jq -r '.extraction | .entities[] | [.kind,.label] | @tsv' "$output/overview.json"
