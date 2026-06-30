import numpy as np
import cv2

class MockDataGenerator:
    """
    Generates realistic mock lunar datasets for testing
    before integrating actual Chandrayaan-2 data.
    """

    def __init__(self, size=128, seed=42):
        self.size = size
        np.random.seed(seed)

    # -------------------------------
    # DEM (Elevation Map)
    # -------------------------------
    def generate_dem(self):
        noise = np.random.rand(self.size, self.size)
        dem = cv2.GaussianBlur(noise, (31,31), 0)
        dem = (dem - dem.min()) / (dem.max() - dem.min())
        return dem

    # -------------------------------
    # Radar Backscatter
    # -------------------------------
    def generate_radar(self):
        radar = np.random.normal(0.5, 0.15,
                                 (self.size, self.size))
        radar = np.clip(radar,0,1)
        return radar

    # -------------------------------
    # CPR Map
    # -------------------------------
    def generate_cpr(self):
        cpr = np.random.normal(1.0,0.3,
                               (self.size,self.size))
        cpr = np.clip(cpr,0,2)
        return cpr

    # -------------------------------
    # Lunar Image
    # -------------------------------
    def generate_image(self):
        image = np.random.randint(
            60,
            180,
            (self.size,self.size),
            dtype=np.uint8
        )

        image = cv2.GaussianBlur(image,(5,5),0)

        return image

    # -------------------------------
    # Ice Map
    # -------------------------------
    def generate_ice_map(self):

        ice = np.zeros((self.size,self.size))

        cx = np.random.randint(30,98)
        cy = np.random.randint(30,98)

        radius = np.random.randint(15,30)

        Y,X = np.ogrid[:self.size,:self.size]

        mask = (X-cx)**2 + (Y-cy)**2 <= radius**2

        ice[mask]=1

        return ice

    # -------------------------------
    # Hazard Map
    # -------------------------------
    def generate_hazard_map(self):

        hazards=np.zeros((self.size,self.size))

        for i in range(10):

            x=np.random.randint(0,self.size)

            y=np.random.randint(0,self.size)

            r=np.random.randint(3,10)

            cv2.circle(
                hazards,
                (x,y),
                r,
                1,
                -1
            )

        return hazards

    # -------------------------------
    # Generate Everything
    # -------------------------------
    def generate_all(self):

        return {

            "dem":self.generate_dem(),

            "radar":self.generate_radar(),

            "cpr":self.generate_cpr(),

            "image":self.generate_image(),

            "ice":self.generate_ice_map(),

            "hazards":self.generate_hazard_map()

        }


if __name__=="__main__":

    generator=MockDataGenerator()

    data=generator.generate_all()

    print("Generated Mock Data")

    for key,value in data.items():

        print(key,value.shape)