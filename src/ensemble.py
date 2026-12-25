"""Five prompts per class from the second experiment."""
import torch
import torch.nn.functional as F

V2 = {

    'civilian': [
        'A medieval fantasy civilian wearing ordinary clothes.',
        'A peaceful villager or merchant in a fantasy video game.',
        'A fantasy character wearing casual everyday clothing.',
        'A medieval artisan, farmer or shopkeeper.',
        'A fantasy noble or town resident in traditional clothing.'
    ],

    'combatant': [
        'A fantasy warrior equipped with weapons and armor.',
        'A medieval knight carrying a sword or shield.',
        'A fantasy battle mage casting powerful combat spells.',
        'A fantasy archer, rogue or assassin equipped for battle.',
        'An armed humanoid fighter from a fantasy video game.'
    ],

    'creature': [
        'A non-human fantasy monster with unusual anatomy.',
        'A mythical beast from a fantasy video game.',
        'A magical animal or supernatural creature.',
        'A dragon, giant beast or monstrous entity.',
        'A fictional non-human creature with animal-like features.'
    ]
}

def pooled(output):
    return output if isinstance(output, torch.Tensor) else output.pooler_output


@torch.inference_mode()
def text_bank(model, processor):
    vectors = []
    for prompts in V2.values():
        inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
        features = F.normalize(pooled(model.get_text_features(**inputs)), dim=-1)
        vectors.append(F.normalize(features.mean(dim=0), dim=0))
    return torch.stack(vectors)


@torch.inference_mode()
def ensemble(image, model, processor, bank):
    inputs = processor(images=image, return_tensors="pt")
    visual = F.normalize(pooled(model.get_image_features(**inputs)), dim=-1)
    logits = (visual @ bank.T) * model.logit_scale.exp()
    return sorted(zip(V2, logits.softmax(dim=-1)[0].tolist()), key=lambda pair: -pair[1])
