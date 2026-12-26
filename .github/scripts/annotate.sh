#!/usr/bin/env bash
# The shell of ci.yml's run steps (its defaults.run.shell: `bash .github/scripts/annotate.sh {0}`,
# {0} being the step's script): runs the script as GitHub's bash does, and where it fails, posts
# what failed as an error annotation. The run's page lists annotations, and GitHub's API gives them
# to anyone, where a job's log needs a login. What it posts: the failures node --test lists at the
# end of a run ("✖ failing tests:"), their stack frames left out, or else the output's last lines.
# A step with ANNOTATE_NOTICE in its environment posts its output's last lines where it succeeds
# too, as a notice titled with that variable's value: a report, such as what the runner has.

log="$(mktemp)"
bash --noprofile --norc -eo pipefail "$1" 2>&1 | tee "$log"
status="${PIPESTATUS[0]}"

# Posts lines as a workflow command's message, which is one line: "%", carriage returns and line
# ends are escaped.
post() {
    message="$(printf "%s\n" "$3" | cut -c1-240 | awk '{ gsub(/%/, "%25"); gsub(/\r/, "%0D"); printf "%s%%0A", $0 }')"
    echo "::$1 title=$2::${message}"
}

if [ "$status" -ne 0 ]; then
    if grep -q "failing tests:" "$log"; then
        lines="$(sed -n "/failing tests:/,\$p" "$log" | grep -v -E "^[[:space:]]+at " | head -n 150)"
    else
        lines="$(tail -n 60 "$log")"
    fi
    post error "Failed with exit code ${status}" "$lines"
elif [ -n "${ANNOTATE_NOTICE:-}" ]; then
    post notice "$ANNOTATE_NOTICE" "$(tail -n 100 "$log")"
fi
exit "$status"
