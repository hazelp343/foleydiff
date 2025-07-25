#!/usr/bin/env bash
# Tag a release. Reads the version from foleydiff/version.py and creates an
# annotated git tag; pushing the tag triggers the release workflow.
#
#   scripts/release.sh          # tag the current version
#   scripts/release.sh --push   # tag and push the tag to origin
set -euo pipefail

cd "$(dirname "$0")/.."

version="$(python -c 'import foleydiff; print(foleydiff.__version__)')"
tag="v${version}"

if git rev-parse "$tag" >/dev/null 2>&1; then
  echo "tag $tag already exists" >&2
  exit 1
fi

echo "creating tag $tag"
git tag -a "$tag" -m "Release $tag"

if [[ "${1:-}" == "--push" ]]; then
  git push origin "$tag"
  echo "pushed $tag"
else
  echo "created $tag locally; run 'git push origin $tag' to release"
fi
