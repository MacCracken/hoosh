#!/usr/bin/env bash
# Version bump for hoosh — VERSION is the single source of truth.
# cyrius.cyml carries `version = "${file:VERSION}"`, so the manifest
# tracks the bump automatically (nothing to edit there).
#
# This script:
#   1. writes VERSION
#   2. updates the `- **Version**:` line in CLAUDE.md
#   3. bumps the HOOSH_VERSION constant in src/lib/types.cyr so the
#      running binary reports the right version
#   4. adds a CHANGELOG.md stub for the new version (if missing)
#   5. makes the client bundle again (dist/hoosh-client.cyr, 2.13.2), which
#      carries the version; CI fails on a stale one
#
# Tag and push after bumping.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
NEW="${1:-}"
# Before anything is written: `--help` was once taken for the version (2.15.5).
if [ $# -ne 1 ] || ! [[ "$NEW" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]]; then
    echo "Usage: $0 <version>, as in 2.15.5  (current: $(cat VERSION))"
    exit 1
fi
OLD="$(tr -d '[:space:]' < VERSION)"

# 1. VERSION file (source of truth)
echo "$NEW" > VERSION
echo "  VERSION: $OLD -> $NEW"

# 2. CLAUDE.md `- **Version**:` line
if [ -f CLAUDE.md ] && grep -q '^- \*\*Version\*\*:' CLAUDE.md; then
    sed -i "s/^- \*\*Version\*\*:.*/- **Version**: SemVer ${NEW} stable/" CLAUDE.md
    echo "  CLAUDE.md version line updated"
fi

# 3. HOOSH_VERSION constant in source
if [ -f src/lib/types.cyr ]; then
    sed -i "s/^var HOOSH_VERSION = \".*\";/var HOOSH_VERSION = \"${NEW}\";/" src/lib/types.cyr
    echo "  src/lib/types.cyr HOOSH_VERSION updated"
fi

# 4. CHANGELOG.md — add a stub if there is no entry for $NEW yet
if [ -f CHANGELOG.md ] && ! grep -q "## \[$NEW\]" CHANGELOG.md; then
    TODAY=$(date -u +%Y-%m-%d)
    awk -v v="$NEW" -v d="$TODAY" '
        /^## \[/ && !done {
            print "## [" v "] — " d "\n\n**TODO:** describe this release.\n"
            done = 1
        }
        { print }
    ' CHANGELOG.md > CHANGELOG.md.tmp && mv CHANGELOG.md.tmp CHANGELOG.md
    echo "  CHANGELOG.md stub added for $NEW"
fi

# 5. the client bundle, stamped with VERSION, by the pinned toolchain when it is here
PIN="$(grep -E '^cyrius[[:space:]]*=' cyrius.cyml | sed -E 's/.*"([^"]+)".*/\1/')"
CYBIN="$HOME/.cyrius/versions/${PIN}/bin/cyrius"
[ -x "$CYBIN" ] || CYBIN="cyrius"
"$CYBIN" distlib client > /dev/null
echo "  dist/hoosh-client.cyr made for $NEW"

echo "Bumped to ${NEW}. Fill in CHANGELOG.md, run ./scripts/bench-history.sh, then tag and push."
