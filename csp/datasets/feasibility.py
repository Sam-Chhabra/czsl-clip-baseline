import argparse
import os
import sys
import time
from itertools import product

# [patch] make the repo root importable, so `python datasets/feasibility.py` works
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import clip
import torch
import torch.nn.functional as F
from clip_modules.model_loader import load

from datasets.composition_dataset import CompositionDataset
from datasets.read_datasets import DATASET_PATHS

DIR_PATH = os.path.dirname(os.path.realpath(__file__))

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def compute_cosine_similarity(names, weights, return_dict=True):
    pairing_names = list(product(names, names))
    normed_weights = F.normalize(weights,dim=1)
    similarity = torch.mm(normed_weights, normed_weights.t())
    if return_dict:
        dict_sim = {}
        for i,n in enumerate(names):
            for j,m in enumerate(names):
                dict_sim[(n,m)]=similarity[i,j].item()
        return dict_sim
    return pairing_names, similarity.to(device)


def load_glove_embeddings(vocab):
    '''
    Inputs
        emb_file: Text file with word embedding pairs e.g. Glove, Processed in lower case.
        vocab: List of words
    Returns
        Embedding Matrix
    '''
    vocab = [v.lower() for v in vocab]
    emb_file = os.path.join(REPO_ROOT, 'data/glove.6B.300d.txt')  # [patch] was datasets/data/
    model = {}  # populating a dictionary of word and embeddings
    for line in open(emb_file, 'r'):
        line = line.strip().split(' ')  # Word-embedding
        wvec = torch.FloatTensor(list(map(float, line[1:])))
        model[line[0]] = wvec

    # Adding some vectors for UT Zappos
    custom_map = {
        'faux.fur': 'fake_fur',
        'faux.leather': 'fake_leather',
        'full.grain.leather': 'thick_leather',
        'hair.calf': 'hair_leather',
        'patent.leather': 'shiny_leather',
        'boots.ankle': 'ankle_boots',
        'boots.knee.high': 'knee_high_boots',
        'boots.mid-calf': 'midcalf_boots',
        'shoes.boat.shoes': 'boat_shoes',
        'shoes.clogs.and.mules': 'clogs_shoes',
        'shoes.flats': 'flats_shoes',
        'shoes.heels': 'heels',
        'shoes.loafers': 'loafers',
        'shoes.oxfords': 'oxford_shoes',
        'shoes.sneakers.and.athletic.shoes': 'sneakers',
        'traffic_light': 'traffic_light',
        'trash_can': 'trashcan',
        'dry-erase_board' : 'dry_erase_board',
        'black_and_white' : 'black_white',
        'eiffel_tower' : 'tower',
        'nubuck' : 'grainy_leather',
    }

    embeds = []
    for k in vocab:
        if k in custom_map:
            k = custom_map[k]
        if '_' in k:
            ks = k.split('_')
            emb = torch.stack([model[it] for it in ks]).mean(dim=0)
        else:
            emb = model[k]
        embeds.append(emb)
    embeds = torch.stack(embeds)
    print('Glove Embeddings loaded, total embeddings: {}'.format(embeds.size()))
    return embeds


def clip_embeddings(model, words_list):
    words_list = [word.replace(".", " ").lower() for word in words_list]
    prompts = [f"a photo of {word}" for word in words_list]

    tokenized_prompts = clip.tokenize(prompts)
    with torch.no_grad():
        _text_features = model.text_encoder(tokenized_prompts, enable_pos_emb=True)
        text_features = _text_features / _text_features.norm(
            dim=-1, keepdim=True
        )
        return text_features

def get_pair_scores_objs(attr, obj, all_objs, attrs_by_obj_train, obj_embedding_sim):
    score = -1.
    for o in all_objs:
        if o!=obj and attr in attrs_by_obj_train[o]:
            temp_score = obj_embedding_sim[(obj,o)]
            if temp_score>score:
                score=temp_score
    return score

def get_pair_scores_attrs(attr, obj, all_attrs, obj_by_attrs_train, attr_embedding_sim):
    score = -1.
    for a in all_attrs:
        if a != attr and obj in obj_by_attrs_train[a]:
            temp_score = attr_embedding_sim[(attr, a)]
            if temp_score > score:
                score = temp_score
    return score

def compute_feasibility(dataset):
    objs = dataset.objs
    attrs = dataset.attrs

    print('computing the obj embeddings')
    obj_embeddings = load_glove_embeddings(objs).to(device)
    obj_embedding_sim = compute_cosine_similarity(objs, obj_embeddings,
                                                        return_dict=True)

    print('computing the attr embeddings')
    attr_embeddings = load_glove_embeddings(attrs).to(device)
    attr_embedding_sim = compute_cosine_similarity(attrs, attr_embeddings,
                                                        return_dict=True)

    print('computing the feasibilty score')
    feasibility_scores = dataset.seen_mask.clone().float()
    for a in attrs:
        print('Attribute', a)
        for o in objs:
            if (a, o) not in dataset.train_pairs:
                idx = dataset.pair2idx[(a, o)]
                score_obj = get_pair_scores_objs(
                    a,
                    o,
                    dataset.objs,
                    dataset.attrs_by_obj_train,
                    obj_embedding_sim
                )
                score_attr = get_pair_scores_attrs(
                    a,
                    o,
                    dataset.attrs,
                    dataset.obj_by_attrs_train,
                    attr_embedding_sim
                )
                score = (score_obj + score_attr) / 2
                feasibility_scores[idx] = score

    # feasibility_scores = feasibility_scores

    return feasibility_scores * (1 - dataset.seen_mask.float())

def compute_feasibility_fast(dataset):
    """[patch] Same scores as compute_feasibility, with matrix operations instead
    of nested Python loops (C-GQA: 278k pairs x 1087 candidates took hours).

    For an unseen pair (a, o):
      score_obj  = max cos(o, o') over objects o' != o such that (a, o') is a training pair
      score_attr = max cos(a, a') over attributes a' != a such that (a', o) is a training pair
      (-1 when there is no such o' / a'), feasibility = (score_obj + score_attr) / 2.
    Seen pairs get 0, exactly as in the original. The averaging is done in float64 and
    rounded to float32 once, like the original's Python floats, so the values match bit
    for bit (checked by --check on the small datasets).
    """
    objs, attrs = dataset.objs, dataset.attrs
    A, O = len(attrs), len(objs)

    print('computing the obj embeddings')
    _, obj_sim = compute_cosine_similarity(objs, load_glove_embeddings(objs).to(device), return_dict=False)
    print('computing the attr embeddings')
    _, attr_sim = compute_cosine_similarity(attrs, load_glove_embeddings(attrs).to(device), return_dict=False)
    obj_sim, attr_sim = obj_sim.float().cpu(), attr_sim.float().cpu()

    a2i = {a: i for i, a in enumerate(attrs)}
    o2i = {o: i for i, o in enumerate(objs)}
    train = torch.zeros(A, O, dtype=torch.bool)
    for a, o in dataset.train_pairs:
        train[a2i[a], o2i[o]] = True

    print('computing the feasibility score (vectorised)')
    not_self_o = ~torch.eye(O, dtype=torch.bool)
    not_self_a = ~torch.eye(A, dtype=torch.bool)
    score_obj = torch.empty(A, O)
    for ai in range(A):                     # candidates o' with (a, o') seen, o' != o
        cand = train[ai].unsqueeze(0) & not_self_o          # [o, o']
        score_obj[ai] = obj_sim.masked_fill(~cand, -2.0).max(dim=1).values.clamp(min=-1.0)
    score_attr = torch.empty(A, O)
    for oi in range(O):                     # candidates a' with (a', o) seen, a' != a
        cand = train[:, oi].unsqueeze(0) & not_self_a       # [a, a']
        score_attr[:, oi] = attr_sim.masked_fill(~cand, -2.0).max(dim=1).values.clamp(min=-1.0)
    score = ((score_obj.double() + score_attr.double()) / 2).float()

    feasibility_scores = dataset.seen_mask.clone().float()
    idx = torch.tensor([dataset.pair2idx[(a, o)] for a in attrs for o in objs])
    ai = torch.arange(A).repeat_interleave(O)
    oi = torch.arange(O).repeat(A)
    unseen = ~train[ai, oi]
    feasibility_scores[idx[unseen]] = score[ai[unseen], oi[unseen]]
    return feasibility_scores * (1 - dataset.seen_mask.float())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", help="name of the dataset", type=str)
    parser.add_argument(
        "--clip_model", help="clip model type", type=str, default="ViT-B/32"
    )
    parser.add_argument("--slow", action="store_true",
                        help="[patch] use the original loop implementation")
    parser.add_argument("--check", action="store_true",
                        help="[patch] run both implementations and compare (small datasets only)")
    config = parser.parse_args()

    dataset_path = DATASET_PATHS[config.dataset]
    dataset =  CompositionDataset(dataset_path,
                                    phase='test',
                                    split='compositional-split-natural',
                                    open_world=True)

    t0 = time.time()
    if config.slow:
        feasibility = compute_feasibility(dataset)
    else:
        feasibility = compute_feasibility_fast(dataset)
    print(f'feasibility computed in {time.time() - t0:.1f}s')
    if config.check:
        reference = compute_feasibility(dataset)
        same = torch.equal(reference, feasibility)
        print('CHECK fast == original:', same, '| max abs diff:', float((reference - feasibility).abs().max()))
        if not same:
            raise SystemExit('feasibility check failed')

    save_path = os.path.join(REPO_ROOT, f'data/feasibility_{config.dataset}.pt')  # [patch] evaluate.py reads it from data/
    torch.save({
        'feasibility': feasibility,
    }, save_path)

    print('done!')
