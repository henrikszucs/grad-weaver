#!/usr/bin/env bash
# The shell of ci.yml's run steps (its defaults.run.shell: `bash .github/scripts/annotate.sh {0}`,
# {0} being the step's script): runs the script as GitHub's bash does, and where it fails, posts
# what failed as an error annotation. The run's page lists annotations, and GitHub's API gives them
# to anyone, where a job's log needs a login. What it posts: the failures node --test lists at the
# end of a run ("✖ failing tests:"), their stack frames left out, or else the output's last lines.

log="$(mktemp)"
bash --noprofile --norc -eo pipefail "$1" 2>&1 | tee "$log"
status="${PIPESTATUS[0]}"
if [ "$status" -ne 0 ]; then
    if grep -q "failing tests:" "$log"; then
        lines="$(sed -n "/failing tests:/,\$p" "$log" | grep -v -E "^[[:space:]]+at " | head -n 150)"
    else
        lines="$(tail -n 60 "$log")"
    fi
    # A workflow command's message is one line: "%", carriage returns and line ends are escaped.
    message="$(printf "%s\n" "$lines" | cut -c1-240 | awk '{ gsub(/%/, "%25"); gsub(/\r/, "%0D"); printf "%s%%0A", $0 }')"
    echo "::error title=Failed with exit code ${status}::${message}"
fi
exit "$status"
