"""Name classifier model: Belly or Miso? It takes about 0.4 seconds per cat, so the camera only asks it about a cat that sits or lies down."""
import cv2

from models import IN_USE, load_small_model

model = load_small_model(IN_USE["name_classifier"])
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


def belly_score(cat):
    """How sure it is that this is Belly, 0 to 1. Close to 0 = Miso. cat: a picture from cut_out_cat().
    More contrast first, because the room is often dark. The same steps as brighten() in train_name_classifier.py."""
    lab = cv2.cvtColor(cat, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2, (4, 4)).apply(lab[..., 0])
    return model((cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) / 255 - MEAN) / STD)[0]
