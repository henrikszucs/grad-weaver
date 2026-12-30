#!/usr/bin/env bash
# Whether a package's tarball holds git's files: each file in it, byte for byte, as a commit has it
# (dist/'s bundles are committed, and the build is reproducible). Prints each file that differs or
# that the commit does not have, then how many matched; exits with 1 where any did not. Usage:
#
#     bash .github/scripts/same-as-git.sh gradweaver-0.2.0.tgz v0.2.0
#
# The publishing workflow (.github/workflows/publish.yml) runs it on the tarball it packs, and again
# before it stages that tarball on npm; it serves a tarball packed by hand too.
set -euo pipefail
tarball="$1"
commit="$2"
unpacked="$(mktemp -d)"
trap 'rm -rf "$unpacked"' EXIT
tar -xzf "$tarball" -C "$unpacked"
same=0
other=0
while IFS= read -r -d "" file; do
    path="${file#"$unpacked/package/"}"
    if ! git cat-file -e "$commit:$path" 2>/dev/null; then
        echo "not in git: $path"
        other=$((other + 1))
    elif ! git show "$commit:$path" | cmp -s - "$file"; then
        echo "differs: $path"
        other=$((other + 1))
    else
        same=$((same + 1))
    fi
done < <(find "$unpacked/package" -type f -print0)
echo "$tarball: $same files equal to git's at $commit, $other not"
[ "$other" -eq 0 ] && [ "$same" -gt 0 ]
