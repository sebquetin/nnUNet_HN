from abc import ABC, abstractmethod
from typing import Type

import numpy as np
from numpy import number

oar_intensity_properties = {
    "ptv": {
        "count": 4778753,
        "mean": -40.28054661958883,
        "std": 136.52293990142414,
        "min": -1000.0,
        "max": 3071.0,
        "percentile_99_5": 865.0,
        "percentile_00_5": -173.0
    },
    "ctv": {
        "count": 537985,
        "mean": 8.612697380038476,
        "std": 143.75380181684886,
        "min": -1000.0,
        "max": 3058.0,
        "percentile_99_5": 866.0,
        "percentile_00_5": -810.0
    },
    "skin": {
        "count": 56749404,
        "mean": -125.2717894446962,
        "std": 179.8393627887927,
        "min": -1000.0,
        "max": 16607.0,
        "percentile_99_5": 103.0,
        "percentile_00_5": -841.0
    },
    "chest wall": {
        "count": 48151792,
        "mean": 72.16352164006689,
        "std": 199.5578633344831,
        "min": -1000.0,
        "max": 10056.0,
        "percentile_99_5": 879.0,
        "percentile_00_5": -346.0
    },
    "lungs": {
        "count": 95281356,
        "mean": -719.0275045099064,
        "std": 164.09677218024885,
        "min": -1000.0,
        "max": 2723.0,
        "percentile_99_5": -79.0,
        "percentile_00_5": -915.0
    },
    "heart": {
        "count": 23184240,
        "mean": 21.14093789574297,
        "std": 53.76235050235976,
        "min": -1000.0,
        "max": 10645.0,
        "percentile_99_5": 124.0,
        "percentile_00_5": -176.0
    }
}

class ImageNormalization(ABC):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = None

    def __init__(self, use_mask_for_norm: bool = None, intensityproperties: dict = None,
                 target_dtype: Type[number] = np.float32):
        assert use_mask_for_norm is None or isinstance(use_mask_for_norm, bool)
        self.use_mask_for_norm = use_mask_for_norm
        assert isinstance(intensityproperties, dict)
        self.intensityproperties = intensityproperties
        self.target_dtype = target_dtype

    @abstractmethod
    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        """
        Image and seg must have the same shape. Seg is not always used
        """
        pass


class ZScoreNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = True

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        """
        here seg is used to store the zero valued region. The value for that region in the segmentation is -1 by
        default.
        """
        image = image.astype(self.target_dtype, copy=False)
        if self.use_mask_for_norm is not None and self.use_mask_for_norm:
            # negative values in the segmentation encode the 'outside' region (think zero values around the brain as
            # in BraTS). We want to run the normalization only in the brain region, so we need to mask the image.
            # The default nnU-net sets use_mask_for_norm to True if cropping to the nonzero region substantially
            # reduced the image size.
            mask = seg >= 0
            mean = image[mask].mean()
            std = image[mask].std()
            image[mask] = (image[mask] - mean) / (max(std, 1e-8))
        else:
            mean = image.mean()
            std = image.std()
            image -= mean
            image /= (max(std, 1e-8))
        return image


class CTNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert self.intensityproperties is not None, "CTNormalization requires intensity properties"
        mean_intensity = self.intensityproperties['mean']
        std_intensity = self.intensityproperties['std']
        lower_bound = self.intensityproperties['percentile_00_5']
        upper_bound = self.intensityproperties['percentile_99_5']

        image = image.astype(self.target_dtype, copy=False)
        np.clip(image, lower_bound, upper_bound, out=image)
        image -= mean_intensity
        image /= max(std_intensity, 1e-8)
        return image


class CTNormalization_CTV(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert self.intensityproperties is not None, "CTNormalization requires intensity properties"
        mean_intensity = oar_intensity_properties['ctv']['mean']
        std_intensity = oar_intensity_properties['ctv']['std']
        lower_bound = oar_intensity_properties['ctv']['percentile_00_5']
        upper_bound = oar_intensity_properties['ctv']['percentile_99_5']

        image = image.astype(self.target_dtype, copy=False)
        np.clip(image, lower_bound, upper_bound, out=image)
        image -= mean_intensity
        image /= max(std_intensity, 1e-8)
        return image

class CTNormalization_PTV(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert self.intensityproperties is not None, "CTNormalization requires intensity properties"
        mean_intensity = oar_intensity_properties['ptv']['mean']
        std_intensity = oar_intensity_properties['ptv']['std']
        lower_bound = oar_intensity_properties['ptv']['percentile_00_5']
        upper_bound = oar_intensity_properties['ptv']['percentile_99_5']

        image = image.astype(self.target_dtype, copy=False)
        np.clip(image, lower_bound, upper_bound, out=image)
        image -= mean_intensity
        image /= max(std_intensity, 1e-8)
        return image


class NoNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        return image.astype(self.target_dtype, copy=False)


class RescaleTo01Normalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        image = image.astype(self.target_dtype, copy=False)
        image -= image.min()
        image /= np.clip(image.max(), a_min=1e-8, a_max=None)
        return image


class RGBTo01Normalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert image.min() >= 0, "RGB images are uint 8, for whatever reason I found pixel values smaller than 0. " \
                                 "Your images do not seem to be RGB images"
        assert image.max() <= 255, "RGB images are uint 8, for whatever reason I found pixel values greater than 255" \
                                   ". Your images do not seem to be RGB images"
        image = image.astype(self.target_dtype, copy=False)
        image /= 255.
        return image

