#!/usr/bin/env python3
"""Safely restore the separate resource ZIP into a clean code checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

MANIFEST = 'deployment/RESOURCE_MANIFEST.json'
DATASETS = {'UIEB', 'seahi_dataset_dev'}
CODE_EXTENSIONS = {'.py', '.sh', '.js', '.css', '.so', '.pyd', '.exe'}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def allowed_member(name):
    path = PurePosixPath(name)
    if (path.is_absolute() or '..' in path.parts or '\\' in name or '\0' in name
            or not name or path.suffix.lower() in CODE_EXTENSIONS):
        return False
    if any(part in {'.git', '.ssh', 'private', 'envs', 'packs', '.venv-hhc'} for part in path.parts):
        return False
    if name.startswith('uies_eval/datasets/'):
        return len(path.parts) > 3 and path.parts[2] in DATASETS
    if name.startswith(('uies_eval/methods/', 'uies_eval/metrics/', 'runtime/cache/torch/')):
        return True
    if name == 'annotation_ui/annotators.json':
        return True
    for app in ('annotation_ui', 'annotation_ui/multi_user', 'annotation_ui/multi_user_largescale'):
        for state in ('annotation_results', 'method_mappings', 'task2_scene_mappings', 'task2_method_mappings'):
            prefix = f'{app}/{state}/'
            if name.startswith(prefix):
                first = name[len(prefix):].split('/')[0]
                return (first in DATASETS or first in {f'{dataset}.json' for dataset in DATASETS})
    return name in {'annotation_ui/multi_user_largescale/task_1_complete.json',
                    'annotation_ui/multi_user_largescale/task2_config.json'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--destination', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--sha256', help='Expected archive SHA256; otherwise uses an adjacent .sha256 file if present')
    parser.add_argument('--overwrite', action='store_true', help='Replace differing resource files, never source code')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    destination = args.destination.resolve()
    if destination in {Path('/'), Path.home().resolve()}:
        parser.error('Destination must be a project directory, not / or your home directory')
    runtime = destination / 'runtime'
    provenance = runtime / 'restored_resource_manifest.json'
    if (not runtime.resolve().is_relative_to(destination)
            or provenance.is_symlink()
            or not provenance.resolve().is_relative_to(destination)):
        raise ValueError('Refusing a runtime/provenance symlink outside the project')
    expected = args.sha256
    sidecar = Path(str(args.archive) + '.sha256')
    if expected is None and sidecar.is_file():
        expected = sidecar.read_text().strip().split()[0]
    if expected:
        print('[验证] ZIP SHA256...', flush=True)
        if sha256_file(args.archive).lower() != expected.lower():
            raise ValueError('Archive SHA256 mismatch; do not restore this download')
    with zipfile.ZipFile(args.archive) as archive:
        metadata = json.loads(archive.read(MANIFEST))
        if metadata.get('schema_version') != 1 or set(metadata.get('datasets', [])) != DATASETS:
            raise ValueError('Unsupported release manifest or dataset selection')
        members = metadata['files']
        names = archive.namelist()
        if (len(names) != len(set(names)) or len(members) != len({item['path'] for item in members})
                or set(names) != {MANIFEST, *(item['path'] for item in members)}):
            raise ValueError('ZIP has duplicate or undeclared entries')
        pending, identical, conflicts = [], [], []
        for item in members:
            name = item['path']
            if not allowed_member(name):
                raise ValueError(f'Refusing non-resource or unsafe path: {name}')
            info = archive.getinfo(name)
            if stat.S_ISLNK(info.external_attr >> 16) or info.is_dir() or info.file_size != item['size']:
                raise ValueError(f'Invalid resource ZIP entry: {name}')
            target = destination / name
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f'Resource escapes destination through a symlink: {name}')
            if target.is_file() and sha256_file(target) == item['sha256']:
                identical.append(item)
            elif target.exists() and not args.overwrite:
                conflicts.append(name)
            else:
                pending.append(item)
        if conflicts:
            raise ValueError(f'{len(conflicts)} existing resource files differ; use a clean checkout or explicitly --overwrite. Examples: {conflicts[:5]}')
        needed = sum(item['size'] for item in pending)
        ancestor = destination
        while not ancestor.exists():
            ancestor = ancestor.parent
        if shutil.disk_usage(ancestor).free < needed:
            raise ValueError(f'Insufficient disk space for {needed} uncompressed resource bytes')
        print(f'[计划] {len(members)} resources; {len(identical)} identical, {len(pending)} to restore; {needed / 1024**3:.2f} GiB', flush=True)
        if args.dry_run:
            return 0
        for index, item in enumerate(pending, 1):
            target = destination / item['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix='.restore_', dir=target.parent)
            try:
                digest = hashlib.sha256()
                with os.fdopen(fd, 'wb') as output, archive.open(item['path']) as source:
                    for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
                        digest.update(chunk)
                        output.write(chunk)
                if digest.hexdigest() != item['sha256']:
                    raise ValueError(f'Resource SHA256 mismatch: {item["path"]}')
                os.replace(temporary, target)
                timestamp = item.get('mtime_ns')
                if isinstance(timestamp, int):
                    os.utime(target, ns=(timestamp, timestamp))
            finally:
                Path(temporary).unlink(missing_ok=True)
            if index == 1 or index % 500 == 0 or index == len(pending):
                print(f'[恢复] {index}/{len(pending)}', flush=True)
        runtime.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.resource_manifest_', dir=runtime)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(metadata, handle, ensure_ascii=False, indent=2)
                handle.write('\n')
            os.replace(temporary, provenance)
        finally:
            Path(temporary).unlink(missing_ok=True)
    print('[完成] 模型、图片、指标和标注已恢复；请重新初始化登录账号（使用原用户名续标）。', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        raise SystemExit(f'[错误] {error}')
