"""Regenerate and verify source-only human packets on a private remote worker."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile

from qualification_runtime_smoke import helpers


def main():
    helper = helpers()
    out = Path('/kaggle/working/review-packets')
    out.mkdir(exist_ok=False)
    receipt = {'schema':'planproof-source-packet-build-v1', 'qualified':False,
               'human_reviews_created':0, 'final_inference_performed':False, 'new_paid_eur':0}
    try:
        source = helper.source_tree()
        roots = helper.mounted('qualification-results/packet-instructions.json', kind='notebooks')
        if not roots:
            raise FileNotFoundError('Attach completed source-only data preparation output')
        data = roots[0].parent
        origin = json.loads((data/'receipt.json').read_text())
        if origin.get('status') != 'completed' or origin.get('final_inference_performed') is not False:
            raise ValueError('Data preparation did not close successfully without final inference')
        helper.command([sys.executable, '-m', 'pip', 'install', 'PyMuPDF>=1.26,<2', 'Pillow==12.3.0'],
                       Path('/tmp'), out/'dependencies.log', timeout=300)
        sys.path.insert(0, str(source/'tools'))
        from qualification.review import build_review
        from qualification.records import source_path
        receipt['source_data_receipt_sha256'] = helper.digest(data/'receipt.json')
        helper.dump(out/'source-preparation-receipt.json', origin)
        receipt['packets'] = []
        for split in ('development', 'validation', 'final'):
            path = data/(split+'-draft.json')
            manifest = json.loads(path.read_text())
            helper.dump(out/path.name, manifest)
            for case in manifest['cases']:
                original = source_path(case, data)
                if helper.digest(original) != case['source_sha256']:
                    raise ValueError('Original review source changed')
                target = out/case['source_path']
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copyfile(original, target)
            if not manifest['cases']:
                continue
            for role in ('annotation', 'review'):
                result = build_review(manifest, data, out/f'{split}-{role}.html', role=role)
                receipt['packets'].append({'split':split, **result})
        if not receipt['packets']:
            raise ValueError('No source cases available for independent human review')
        subprocess.run([sys.executable, str(source/'tools/qualification_packet_browser.py'),
                        '--packet-root', str(out), '--out', '/kaggle/working/packet-browser',
                        '--source-root', str(source), '--require-packets'], check=True, timeout=900)
        receipt['browser_verification'] = json.loads(Path('/kaggle/working/packet-browser/packet-browser-receipt.json').read_text())
        browser = Path('/kaggle/working/packet-browser')
        for path in browser.iterdir():
            if path.is_file() and path.suffix in ('.png', '.json'):
                shutil.copyfile(path, out/('browser-'+path.name))
        helper.dump(out/'packet-instructions.json', json.loads((data/'packet-instructions.json').read_text()))
        if (data/'source-notices').is_dir():
            shutil.copytree(data/'source-notices', out/'source-notices')
        (out/'START-HERE.txt').write_text(
            'PlanProof independent source review packet\n\n'
            'These are unsealed proposals, not a qualified benchmark. No answer keys or human reviews are prefilled.\n'
            'Open final-annotation.html in a browser for the first independent annotator.\n'
            'A different competent reviewer opens final-review.html separately. Each reads the original drawing,\n'
            'records the answer or missing fact, draws the required source anchors, and exports a draft JSON.\n'
            'Neither reviewer should see model predictions or the other review before independent export.\n'
            'Original files are in sources/ under the exact filename shown by each case. Use the originals\n'
            'for small details: the embedded browser page is a bounded preview, not the original resolution.\n'
            'Keep source-notices/ with the drawings for their credit and licensing information.\n'
            'Save each export outside this packet and retain reviewer identity and language attestations.\n'
            'Development and validation packets are separate; keep final sources reserved from inference.\n'
            'Rights, freshness, language quotas, answerability and label disagreements still require adjudication.\n'
            'Read source-preparation-receipt.json for the exact quota deficits, language excesses and inherited\n'
            'group audit. Family counts alone do not satisfy the qualification protocol. The required16genuine\n'
            'unanswerable cases and reviewed zero cases must be established before freezing the final cohort.\n'
            'See packet-instructions.json and the project docs/qualification/README.md for merge/seal commands.\n'
            'Browser verification checks the packet software; it does not certify drawing answers.\n', encoding='utf-8')
        receipt['status'] = 'pending_human_review'
    except Exception as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:300])
        (out/'failure.txt').write_text(traceback.format_exc())
    helper.dump(out/'receipt.json', receipt)
    if receipt['status'] == 'pending_human_review':
        with zipfile.ZipFile(out/'review-packets.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(out.rglob('*')):
                if path.is_file() and path != out/'review-packets.zip':
                    archive.write(path, path.relative_to(out).as_posix())
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
