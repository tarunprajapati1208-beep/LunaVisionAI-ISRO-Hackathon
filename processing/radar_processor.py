import numpy as np

class RadarProcessor:
    def __init__(self):
        pass

    def calculate_cpr(self, same_polarization, cross_polarization):
        """
        Calculates Circular Polarization Ratio (CPR).
        CPR = Same-Polarization (SC) / Cross-Polarization (OC)
        
        Subsurface ice exhibits high CPR due to the Coherent Backscatter Opposition Effect (CBOE).
        """
        # Avoid division by zero by adding a minute epsilon value
        epsilon = 1e-6
        cpr = same_polarization / (cross_polarization + epsilon)
        
        # Clean extreme outliers caused by system noise
        cpr = np.clip(cpr, 0.0, 3.0)
        return cpr

    def calculate_backscatter_coefficient(self, radar_intensity):
        """
        Converts raw radar return intensity to Decibels (dB).
        This isolates structural changes under the lunar regolith.
        """
        epsilon = 1e-6
        db = 10 * np.log10(radar_intensity + epsilon)
        return db

    def extract_ice_indicators(self, cpr, db, hazard_map):
        """
        Extracts structural ice probability map. 
        True lunar ice features high CPR values coupled with high backscatter intensity 
        situated away from hazardous crater walls.
        """
        ice_probability = np.zeros_like(cpr, dtype=np.float32)
        
        # Rule-based processing: High CPR (1.0 to 2.0) and moderate backscatter implies ice
        # If it's a steep crater rim (hazard=1), high CPR might just be rocks, not ice!
        ice_condition = (cpr > 0.8) & (db > -15) & (hazard_map == 0)
        
        # Generate raw probability scores based on CPR strength
        ice_probability[ice_condition] = (cpr[ice_condition] / 3.0) * 100
        
        return np.clip(ice_probability, 0, 100)

    def process_all(self, sp_data, op_data, hazard_map):
        """Pipeline execution for Phase 3"""
        cpr = self.calculate_cpr(sp_data, op_data)
        db = self.calculate_backscatter_coefficient(sp_data)
        ice_prob = self.extract_ice_indicators(cpr, db, hazard_map)
        
        return {
            "cpr": cpr,
            "backscatter_db": db,
            "ice_probability": ice_prob
        }