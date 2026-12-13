"""Checks that a release tag, DSH.__version__, CITATION.cff and CHANGELOG.md give the same version,
and writes the release notes (the section of the version in CHANGELOG.md).

Usage (from the repository root):
    python .github/scripts/release_check.py v1.2                     # check only
    python .github/scripts/release_check.py v1.2 --notes notes.md    # check, and write the release notes

Run by .github/workflows/release.yml when a tag v* is pushed: the release is not created if the check fails.
"""
import argparse
import datetime
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read(fname):
    with open(os.path.join(ROOT, fname), encoding='utf-8') as fin:
        return fin.read()


def package_version():
    match = re.search(r'''^__version__\s*=\s*['"]([^'"]+)['"]''', read(os.path.join('DSH', '__init__.py')), re.M)
    return match.group(1) if match else None


def citation_version_date():
    text = read('CITATION.cff')
    version = re.search(r'''^version:\s*['"]?([^'"\s]+)['"]?\s*$''', text, re.M)
    date = re.search(r'''^date-released:\s*['"]?([0-9-]+)['"]?\s*$''', text, re.M)
    return (version.group(1) if version else None), (date.group(1) if date else None)


def changelog_section(version):
    """Date and body of the section '## [version] - date' of CHANGELOG.md (None, None if not found)"""
    text = read('CHANGELOG.md')
    match = re.search(r'^## \[' + re.escape(version) + r'\] - ([0-9-]+)[ \t]*\n(.*?)(?=^## |^\[[^\]]+\]: |\Z)',
                      text, re.M | re.S)
    if match is None:
        return None, None
    return match.group(1), match.group(2).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('tag', help='release tag, e.g. v1.2')
    parser.add_argument('--notes', help='write the release notes to this file')
    args = parser.parse_args()

    errors = []
    if not args.tag.startswith('v'):
        errors.append('tag {0} does not start with v'.format(args.tag))
    version = args.tag[1:]
    pkg = package_version()
    if pkg != version:
        errors.append('DSH.__version__ is {0}, the tag is {1}'.format(pkg, args.tag))
    cff_version, cff_date = citation_version_date()
    if cff_version != version:
        errors.append('CITATION.cff has version {0}, the tag is {1}'.format(cff_version, args.tag))
    log_date, notes = changelog_section(version)
    if notes is None:
        errors.append('CHANGELOG.md has no section "## [{0}] - <date>"'.format(version))
    elif log_date != cff_date:
        errors.append('release date {0} in CHANGELOG.md, {1} in CITATION.cff'.format(log_date, cff_date))
    else:
        try:
            datetime.date.fromisoformat(log_date)
        except ValueError:
            errors.append('release date {0} is not a date (YYYY-MM-DD)'.format(log_date))
    if '[' + version + ']: ' not in read('CHANGELOG.md'):
        errors.append('CHANGELOG.md has no link [{0}]: at the end'.format(version))

    if errors:
        for err in errors:
            print('ERROR: ' + err, file=sys.stderr)
        return 1
    print('Version {0}, released {1}: tag, DSH.__version__, CITATION.cff and CHANGELOG.md agree'.format(version, log_date))
    if args.notes:
        with open(args.notes, 'w', encoding='utf-8') as fout:
            fout.write(notes + '\n\nFull list of changes: [CHANGELOG.md](https://github.com/steaime/DSHpy/blob/'
                       + args.tag + '/CHANGELOG.md)\n')
        print('Release notes written to ' + args.notes)
    return 0


if __name__ == '__main__':
    sys.exit(main())
