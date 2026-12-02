"""Point the manifest and the submission note at the published adapter and writeup, then push.

    python competition/ft_invoice_id/finalize_submission.py --repo-id you/gpt-oss-20b-invoice-id-lora \
        --space-url https://huggingface.co/spaces/you/invoice-reconciliation --dry-run
    ... same without --dry-run to commit and push.

Refuses to write a value that is not a plausible public URL or repo id. Trains nothing.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / 'competition' / 'submission.yaml'
NOTE = REPO / 'competition' / 'SUBMISSION.md'

def set_line(text: str, prefix: str, value: str) -> str:
    lines = text.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    if len(hits) != 1:
        raise SystemExit(f'expected exactly one line starting with {prefix!r}, found {len(hits)}')
    newline = '\n'
    lines[hits[0]] = f'{prefix}{" " if prefix.endswith(":") else ""}{value}{newline}'
    return ''.join(lines)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-id', required=True, help='Hugging Face model repo id, user/name')
    ap.add_argument('--space-url', required=True, help='https://huggingface.co/spaces/<user>/<name> or a Lovable URL')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-push', action='store_true')
    args = ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*', args.repo_id):
        raise SystemExit(f'{args.repo_id!r} is not a user/name repo id')
    if not re.match(r'https://(huggingface\.co/spaces/[\w.-]+/[\w.-]+|[\w.-]+\.lovable\.app/?.*)$', args.space_url):
        raise SystemExit(f'{args.space_url!r} is not a public writeup URL')
    yaml_before = MANIFEST.read_text()
    note_before = NOTE.read_text()
    yaml_after = set_line(set_line(yaml_before, '  checkpoint:', f'"{args.repo_id}"'), 'writeup:', f'"{args.space_url}"')
    pattern = re.compile(r'The adapter is not yet published.*?the only remaining steps\.', re.S)
    if len(pattern.findall(note_before)) != 1:
        raise SystemExit('SUBMISSION.md no longer holds the unpublished-adapter sentence; edit it by hand')
    note_after = pattern.sub(
        f'The adapter is published at https://huggingface.co/{args.repo_id} and this writeup at {args.space_url}.', note_before)
    assert yaml_after != yaml_before and note_after != note_before
    print(yaml_after.split('finetune:')[1].split('post:')[0].strip())
    if args.dry_run:
        print('\ndry run: files unchanged')
        return 0
    MANIFEST.write_text(yaml_after); NOTE.write_text(note_after)
    subprocess.run(['git', 'add', str(MANIFEST.relative_to(REPO)), str(NOTE.relative_to(REPO))], check=True, cwd=REPO)
    subprocess.run(['git', 'commit', '-m', f'Point the submission at the published adapter and writeup'], check=True, cwd=REPO)
    if not args.no_push:
        head = subprocess.run(['git', '-c', 'credential.helper=', '-c', 'credential.helper=!gh auth git-credential',
                               'push', 'origin', 'ft-gpt-oss:refs/heads/ft-gpt-oss'], cwd=REPO, text=True,
                              capture_output=True, check=True)
        print((head.stderr or head.stdout).strip().splitlines()[-1])
    print(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip())
    return 0

if __name__ == '__main__':
    sys.exit(main())
