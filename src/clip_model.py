import torch
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
PROMPTS = {
    "civilian": "A fantasy civilian, merchant, villager or noble wearing everyday clothing without combat equipment",
    "combatant": "A fantasy warrior, knight, archer, assassin or battle mage carrying weapons, armor or combat magic",
    "creature": "A non-human fantasy creature, monster, mythical beast or dragon with non-human anatomy",
}

def load_clip():
    model = CLIPModel.from_pretrained(MODEL)
    model.eval()
    model.requires_grad_(False)
    return model, CLIPProcessor.from_pretrained(MODEL)

def predict(image, model, processor):
    inputs = processor(text=list(PROMPTS.values()), images=image,
                       return_tensors="pt", padding=True)
    with torch.inference_mode():
        scores = model(**inputs).logits_per_image.softmax(dim=1)[0].tolist()
    return sorted(zip(PROMPTS, scores), key=lambda pair: pair[1], reverse=True)

