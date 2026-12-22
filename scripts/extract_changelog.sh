#!/usr/bin/env bash
# Extract the changelog section for the current git tag from CHANGELOG.md.
# Outputs the section body (without the ## header line) to stdout.
#
# Usage: ./scripts/extract_changelog.sh [CHANGELOG] [VERSION]
#   CHANGELOG: path to the changelog (default: CHANGELOG.md)
#   VERSION:   version tag (e.g., v0.10.1)
#              Falls back to GITHUB_REF_NAME, then git describe.
#
set -euo pipefail

CHANGELOG="${1:-CHANGELOG.md}"
VERSION="${2:-${GITHUB_REF_NAME:-$(git describe --tags --exact-match 2>/dev/null || true)}}"

if [[ -z "$VERSION" ]]; then
    echo "Error: no tag found (GITHUB_REF_NAME unset and git describe failed)" >&2
    exit 1
fi

# Extract lines between the header matching the tag and the next ## header
# of any kind (e.g. "## [Unreleased]"). The header's version token is compared
# exactly, after an optional "[" and an optional "v" are stripped from both
# sides, so "v0.10.1" never matches "v0.10.10" and "0.10.1" matches "[v0.10.1]".
# Matches "## [v0.10.1] - July 2026", "## v0.10.1" and "## [0.10.1]".
NOTES=$(awk -v tag="$VERSION" '
    BEGIN { bare = tag; sub(/^v/, "", bare) }
    /^## / {
        if (found) exit
        h = substr($0, 4)
        sub(/^\[/, "", h)
        sub(/[] ].*$/, "", h)
        sub(/^v/, "", h)
        if (h == bare) found = 1
        next
    }
    found { print }
' "$CHANGELOG")

# Trim leading/trailing blank lines
NOTES=$(echo "$NOTES" | sed -e '/./,/^$/!d')

if [[ -z "$NOTES" ]]; then
    echo "Release $VERSION"
else
    echo "$NOTES"
fi
