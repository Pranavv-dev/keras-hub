from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.models.moondream.moondream_presets import moondream_presets
from keras_hub.src.utils.preset_utils import register_presets

register_presets(moondream_presets, MoondreamBackbone)
