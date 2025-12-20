import matplotlib.pyplot as plt
import numpy as np

class TiledImageProcessor:
    def __init__(self, preprocess_function=None):
        """
        Initialize the TiledImageProcessor.
        
        Parameters:
        - preprocess_function: A function to preprocess each image. Defaults to None.
        """
        self.preprocess_function = preprocess_function if preprocess_function is not None else lambda x: x
        self.images = {}
        self.titles = {}
        self.add_colorbars = {}
        self.max_row, self.max_col = 0, 0

    def add_image(self, image, position, app, title=None, add_colorbar=False):
        """
        Add an image to the specified position in the grid.
        
        Parameters:
        - image: The image to be added.
        - position: A tuple specifying the (row, column) in the grid.
        - title: An optional title for the subplot.
        - add_colorbar: Whether to add a colorbar for this image.
        """
        row, col = position
        self.images[position] = self.preprocess_function(image, app)
        self.titles[position] = title
        self.add_colorbars[position] = add_colorbar
        
        # Update the maximum row and column indices to determine grid size
        self.max_row = max(self.max_row, row)
        self.max_col = max(self.max_col, col)

    def infer_grid_shape(self):
        """Infers the grid shape based on the maximum row and column indices."""
        return (self.max_row + 1, self.max_col + 1)

    def show_tiled_images(self, overall_title=None):
        """
        Display all the images in the inferred grid layout with optional titles and colorbars.
        
        Parameters:
        - overall_title: An optional title for the entire figure.
        """
        grid_shape = self.infer_grid_shape()
        fig, axes = plt.subplots(*grid_shape, figsize=(4 * grid_shape[1], 4 * grid_shape[0]))

        # Set the overall title if provided
        if overall_title:
            fig.suptitle(overall_title, fontsize=16)

        # Flatten axes for iteration (in case of 1xN or Nx1 grids)
        if grid_shape == (1, 1):
            axes = np.array([axes])
        axes = np.array(axes).reshape(-1)

        for i, ax in enumerate(axes):
            row, col = divmod(i, grid_shape[1])
            img = self.images.get((row, col), None)
            title = self.titles.get((row, col), None)
            add_colorbar = self.add_colorbars.get((row, col), False)
            
            if img is not None:
                # Plot the image
                im = ax.imshow(img)
                
                # Add title if provided
                if title:
                    ax.set_title(title)
                
                # Add a colorbar if requested
                if add_colorbar:
                    # Adjust colorbar size to match plot height
                    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.set_ticks([])
                
                ax.axis('off')  # Hide axes
            else:
                ax.axis('off')  # Hide empty axes
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for overall title
        plt.show()

