def make_animation(reel, filename=None):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from IPython.display import HTML

    # Function to generate a 2D image that evolves over time
    def update_image(frame, im):
        # Get the current frame data
        frame_data = reel[frame]
        
        # Update the image data
        im.set_data(frame_data)
        
        # Dynamically adjust the color scale (vmin and vmax)
        im.set_clim(vmin=np.min(reel), vmax=np.max(reel))
        
        return [im]  # Must return the image object

    # Function to create and display the animation
    def create_animation():
        # Set up the figure and axis
        fig, ax = plt.subplots()
        # Initialize imshow with the first frame and set color limits based on it
        im = ax.imshow(reel[0], cmap='grey', animated=True)
        im.set_clim(vmin=np.min(reel), vmax=np.max(reel))  # Initial scale

        # Create the animation
        ani = FuncAnimation(fig, update_image, frames=len(reel), fargs=(im,), interval=50, blit=True)

        # Display the animation inline in Jupyter Notebook
        display(HTML(ani.to_jshtml()))  # Displays inline in Jupyter notebook

        # Save the animation if a filename is provided
        if filename:
            ani.save(f'{filename}.gif', writer='imagemagick', fps=20)  # Save as GIF

        return ani

    # Call to display and save the animation
    return create_animation