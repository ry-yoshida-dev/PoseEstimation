from image_container import ImageContainerType
from PIL import Image

type ImageInput = Image.Image | ImageContainerType
"""
An image an estimator accepts: a PIL image of any 8-bit mode, or an ``image_container`` container of any channel order.
"""
