import numpy as np
import cv2

class TerrainProcessor:
    def __init__(self, pixel_resolution=5.0):
        """
        pixel_resolution: Size of one pixel in meters (Chandrayaan-2 DEMs can be ~5m)
        """
        self.res = pixel_resolution

    def calculate_slope(self, dem):
        """
        Calculates surface slope in degrees using Sobel spatial gradients.
        Formula: Slope = arctan(sqrt(dz/dx^2 + dz/dy^2))
        """
        # Sobel filters for gradients
        dz_dx = cv2.Sobel(dem, cv2.CV_64F, 1, 0, ksize=3) / (8 * self.res)
        dz_dy = cv2.Sobel(dem, cv2.CV_64F, 0, 1, ksize=3) / (8 * self.res)
        
        # Calculate slope magnitude
        gradient_magnitude = np.sqrt(dz_dx**2 + dz_dy**2)
        slope_rad = np.arctan(gradient_magnitude)
        slope_deg = np.degrees(slope_rad)
        
        return slope_deg

    def calculate_roughness(self, dem, window_size=5):
        """
        Measures surface roughness as the standard deviation of elevation 
        within a moving local window. High values imply rocks/crater rims.
        """
        mean = cv2.blur(dem, (window_size, window_size))
        mean_sq = cv2.blur(dem**2, (window_size, window_size))
        variance = mean_sq - mean**2
        variance[variance < 0] = 0  # Numerical stability bug-fix
        
        roughness = np.sqrt(variance)
        return roughness

    def generate_hazard_map(self, slope, roughness, slope_threshold=15.0, roughness_threshold=1.5):
        """
        Combines slope and roughness into a binary Hazard Layer.
        1 = Hazardous zone (DO NOT LAND / DO NOT TRAVEL)
        0 = Safe zone
        """
        hazard_map = np.zeros_like(slope, dtype=np.uint8)
        
        # Flag steep slopes or high rock roughness
        hazard_map[(slope > slope_threshold) | (roughness > roughness_threshold)] = 1
        return hazard_map

    def process_all(self, dem_data):
        """Pipeline execution for Phase 2"""
        slope = self.calculate_slope(dem_data)
        roughness = self.calculate_roughness(dem_data)
        hazards = self.generate_hazard_map(slope, roughness)
        
        return {
            "slope": slope,
            "roughness": roughness,
            "hazards": hazards
        }