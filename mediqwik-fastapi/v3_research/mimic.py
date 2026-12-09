"""Convert credentialed MIMIC-IV-Ext CSV extracts in an approved local workspace."""
import argparse
import csv
import hashlib
import hmac
from pathlib import Path

from .schema import Case, Diagnosis

SOURCE = 'https://physionet.org/content/mimic-iv-ext-cds/1.0.2/'


def adapt(source: Path, output: Path, *, hpi: str, label: str, subject: str,
          stay: str, key: bytes) -> int:
    if not source.is_file():
        raise FileNotFoundError('Supply a local approved extract after completing PhysioNet access requirements.')
    if len(key) < 16:
        raise ValueError('Use a local pseudonymization key of at least 16 bytes.')

    def pseudonym(value):
        return hmac.new(key,value.encode(),hashlib.sha256).hexdigest()

    count = 0
    with source.open(encoding='utf-8-sig',newline='') as stream:
        reader = csv.DictReader(stream)
        if not {hpi,label,subject,stay}.issubset(reader.fieldnames or []):
            raise ValueError('Required reviewed HPI, diagnosis, subject and stay columns are missing')
        with output.open('x',encoding='utf-8') as sink:
            for row in reader:
                if not all((row[field] or '').strip() for field in (hpi,label,subject,stay)):
                    continue
                group=pseudonym(row[subject])
                fold=int(group[:8],16)%10
                case=Case(case_id='mimic:'+pseudonym(row[stay]),group_id=group,source=SOURCE,
                          revision='1.0.2',split='test' if fold==0 else 'validation' if fold==1 else 'train',
                          synthetic=False,diagnosis_verification='dataset_label',
                          label_quality='Credentialed research. HPI and target columns require local clinical review.',
                          presentation=row[hpi].strip(),diagnosis=Diagnosis(name=row[label].strip()))
                sink.write(case.model_dump_json()+'\n')
                count += 1
    return count


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--key-file',required=True,type=Path)
    for field in ('hpi','label','subject','stay'):
        parser.add_argument(f'--{field}-column',required=True)
    args=parser.parse_args()
    n=adapt(args.source,args.out,hpi=args.hpi_column,label=args.label_column,
            subject=args.subject_column,stay=args.stay_column,key=args.key_file.read_bytes())
    print('Locally normalized records:',n)
