"""Prepare graded DDXPlus pairs and train optional research checkpoints.

The simulator's differential weights provide relative preferences only.
Unlisted diagnoses are left unlabelled.
"""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import random

from .download import CACHE
from .schema import Case


def make_pairs(path: Path, limit: int) -> list[tuple[str,str,str]]:
    rows = [Case.model_validate_json(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if any(row.split!='train' for row in rows):
        raise ValueError('Training accepts only the train split')
    counts = defaultdict(Counter)
    for row in rows:
        if row.case_id.startswith('ddxplus:'):
            counts[row.diagnosis.name.casefold()].update(sorted({
                obs.description for obs in row.observations if obs.status == 'present' and not obs.is_history
            }))
    profiles = {label: ' '.join(description for description, _ in obs.most_common(10))
                for label, obs in counts.items() if obs}
    random.Random(42).shuffle(rows)
    pairs = []
    for case in rows:
        labels = [(d.source_weight,d.name) for d in case.differential
                  if d.source_weight is not None and d.name.casefold() in profiles]
        if len(labels) < 2:
            continue
        higher, lower = max(labels), min(labels)
        if higher[0] <= lower[0] or higher[1].casefold()==lower[1].casefold():
            continue
        positive = higher[1]+'. '+profiles[higher[1].casefold()]
        comparison = lower[1]+'. '+profiles[lower[1].casefold()]
        pairs.append((case.presentation,positive,comparison))
        if len(pairs)==limit:
            break
    if not pairs:
        raise ValueError('No source-graded comparison pairs')
    return pairs


def fit(pairs, mode, checkpoint, output, batch_size, epochs, layers):
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    if output.exists():
        raise FileExistsError('Choose a new output directory for a versioned experiment')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    factory=AutoModel if mode=='embeddings' else AutoModelForSequenceClassification
    model=factory.from_pretrained(checkpoint,local_files_only=True)
    backbone = model.base_model
    encoder_layers = backbone.encoder.layer
    if layers > len(encoder_layers):
        raise ValueError('Requested more layers than the checkpoint contains')
    backbone.requires_grad_(False)
    for layer in encoder_layers[-layers:]:
        layer.requires_grad_(True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
    model.train()

    def embedding(texts):
        tokens=tok(texts,padding=True,truncation=True,max_length=256,return_tensors='pt')
        hidden=model(**tokens).last_hidden_state
        mask=tokens.attention_mask.unsqueeze(-1)
        return functional.normalize((hidden*mask).sum(1)/mask.sum(1),dim=-1)

    def score(queries, documents):
        tokens=tok(queries,documents,padding=True,truncation=True,max_length=256,return_tensors='pt')
        return model(**tokens).logits.squeeze(-1)

    for epoch in range(epochs):
        total = 0.0
        for start in range(0,len(pairs),batch_size):
            q,pos,comp=map(list,zip(*pairs[start:start+batch_size]))
            if mode=='embeddings':
                margin = functional.triplet_margin_with_distance_loss(
                    embedding(q),embedding(pos),embedding(comp),
                    distance_function=lambda x,y:1-functional.cosine_similarity(x,y),margin=.15)
            else:
                margin = functional.softplus(score(q,comp)-score(q,pos)).mean()
            if not torch.isfinite(margin):
                raise ValueError('Non-finite training loss')
            optimizer.zero_grad()
            margin.backward()
            optimizer.step()
            total += float(margin.detach())
        print(f'Epoch {epoch+1}: mean training loss {total/math.ceil(len(pairs)/batch_size):.4f}',flush=True)
    model.save_pretrained(output)
    tok.save_pretrained(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['embeddings','reranker'])
    parser.add_argument('--train',type=Path,default=CACHE/'cases-train.jsonl')
    parser.add_argument('--limit',type=int,default=512)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--layers',type=int,default=2)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if min(args.limit,args.batch_size,args.epochs,args.layers)<1:
        parser.error('limit, batch size, epochs and layers must be positive')
    pairs=make_pairs(args.train,args.limit)
    print(f'Prepared {len(pairs)} train-only source-graded pairs',flush=True)
    if not args.prepare_only:
        if args.checkpoint is None or args.out is None:
            parser.error('--checkpoint and --out are needed for training')
        fit(pairs,args.mode,args.checkpoint,args.out,args.batch_size,args.epochs,args.layers)
