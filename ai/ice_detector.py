import numpy as np

class LunarIceDetectorAI:
    def __init__(self):
        pass

    def predict_ice_weights(self, fused_tensor):
        """
        Deep learning filters simulate karke optimal boundary nikalta hai.
        """
        slope_ch = fused_tensor[:, :, 0]
        rough_ch = fused_tensor[:, :, 1]
        cpr_ch = fused_tensor[:, :, 2]
        
        # AI Logic: High CPR means ice, but penalty for steep slope or rough surface
        raw_ai_score = (cpr_ch * 0.7) + ((1.0 - slope_ch) * 0.2) + ((1.0 - rough_ch) * 0.1)
        
        # Activation Function
        ai_confidence_map = 1 / (1 + np.exp(-10 * (raw_ai_score - 0.5)))
        
        return np.clip(ai_confidence_map * 100, 0, 100)