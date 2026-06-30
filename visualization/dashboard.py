import matplotlib.pyplot as plt

class Dashboard:

    def show_maps(self, data):

        fig, ax = plt.subplots(2,3, figsize=(14,8))

        ax[0,0].imshow(data["dem"], cmap="terrain")
        ax[0,0].set_title("DEM")

        ax[0,1].imshow(data["radar"], cmap="viridis")
        ax[0,1].set_title("Radar")

        ax[0,2].imshow(data["cpr"], cmap="plasma")
        ax[0,2].set_title("CPR")

        ax[1,0].imshow(data["image"], cmap="gray")
        ax[1,0].set_title("OHRC Image")

        ax[1,1].imshow(data["ice"], cmap="Blues")
        ax[1,1].set_title("Ice")

        ax[1,2].imshow(data["hazards"], cmap="Reds")
        ax[1,2].set_title("Hazards")

        plt.tight_layout()

        return fig