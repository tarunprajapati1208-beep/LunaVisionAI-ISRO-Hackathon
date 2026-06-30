import numpy as np

class LandingSiteRanker:
    def __init__(self):
        pass

    def find_best_landing_sites(self, hazard_map, ice_map, top_n=3):
        """
        Safe zone dhoondhta hai jo ice ke paas ho, par hazard se door ho.
        """
        # 1. Safe zones find karo jahan hazard 0 hai
        safe_zones = (hazard_map == 0).astype(int)
        
        # 2. Ice ki location dhoondho (Center of the highest ice probability)
        ice_y, ice_x = np.unravel_index(np.argmax(ice_map, axis=None), ice_map.shape)
        
        sites = []
        # Create a grid of coordinates
        y_indices, x_indices = np.where(safe_zones == 1)
        
        # Calculate distances from all safe points to the ice target
        distances = np.sqrt((x_indices - ice_x)**2 + (y_indices - ice_y)**2)
        
        # We want safe spots that are relatively close to the ice, but we need to ensure 
        # they have a flat radius around them. For simulation, we pick the safest closest points.
        sorted_indices = np.argsort(distances)
        
        for i in range(min(top_n, len(sorted_indices))):
            idx = sorted_indices[i*500] # Skip points that are too close to each other
            sites.append({
                "rank": i + 1,
                "x": x_indices[idx],
                "y": y_indices[idx],
                "distance_to_ice": distances[idx]
            })
            
        return sites, (ice_x, ice_y)