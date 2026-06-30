import numpy as np

class FeatureFusionProcessor:
    def __init__(self):
        pass

    def normalize_array(self, array):
        """Array ki values ko 0 aur 1 ke beech me scale karta hai."""
        min_val = np.min(array)
        max_val = np.max(array)
        if max_val - min_val == 0:
            return np.zeros_like(array)
        return (array - min_val) / (max_val - min_val)

    def fuse_features(self, slope, roughness, cpr):
        """
        Teeno layers ko ek stack me merge karke AI-ready 3-Channel Tensor banata hai.
        """
        norm_slope = self.normalize_array(slope)
        norm_rough = self.normalize_array(roughness)
        norm_cpr = self.normalize_array(cpr)
        
        # Stack layers along the third axis
        fused_tensor = np.dstack((norm_slope, norm_rough, norm_cpr))
        return fused_tensor