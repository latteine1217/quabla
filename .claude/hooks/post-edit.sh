#!/usr/bin/env bash
# PostToolUse hook (Edit|Write): immediate feedback on the edited file.
#
# A Rust file is formatted in place with rustfmt, using the edition of the
# workspace manifest. Only the edited file changes: rustfmt given a path also
# rewrites every file its `mod` declarations reach, which may hold someone
# else's uncommitted work, so the file goes through stdin instead (cargo fmt
# would format the whole workspace). Python files are linted with ruff check,
# without --fix: an import added in one edit and used in the next would
# otherwise be removed in between. Python is not formatted, because ruff
# format reflows unrelated lines.
# Workflow files are checked with actionlint.
#
# Never blocks: findings go back to Claude as additionalContext and the script
# always exits 0. The blocking gates live in check.sh (Stop hook). Needs jq to
# read the hook JSON; without it the hook does nothing.
set -u

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"

f=$(jq -r '.tool_input.file_path // .tool_response.filePath // empty')
[ -n "$f" ] && [ -f "$f" ] || exit 0

out=""
case "$f" in
    *.rs)
        root=${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null)}
        edition=$(sed -n 's/^edition = "\(.*\)"$/\1/p' "$root/Cargo.toml" 2>/dev/null)
        formatted=$(mktemp)
        # stderr goes to $out, stdout to the temporary file; a file that does
        # not parse is left as it is and the error is reported.
        if out=$(rustfmt --edition "${edition:-2021}" <"$f" 2>&1 >"$formatted"); then
            cmp -s "$formatted" "$f" || cat "$formatted" >"$f"
        fi
        rm -f "$formatted" ;;
    *.py | *.pyi)
        out=$(uvx --from 'ruff>=0.15,<0.16' ruff check --quiet "$f" 2>&1) ;;
    */.github/workflows/*.yml | */.github/workflows/*.yaml)
        out=$(actionlint "$f" 2>&1) ;;
    *) exit 0 ;;
esac

if [ -n "$out" ]; then
    jq -n --arg file "$f" --arg out "$out" '{
        hookSpecificOutput: {
            hookEventName: "PostToolUse",
            additionalContext: ("post-edit check on " + $file + ":\n" + $out)
        }
    }'
fi
exit 0
