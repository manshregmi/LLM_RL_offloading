import urllib.request
import numpy as np
from PIL import Image

# 1. Download if needed
url = "https://geospatial.101workbook.org/tutorials/data/peppers.png"
urllib.request.urlretrieve(url, "peppers.png")

# 2. Import as PIL Image and convert to NumPy array (H, W, C in RGB)
img = Image.open("peppers.png")
img_array = np.array(img)
print("Loaded shape:", img_array.shape)  # Expected: (384, 512, 3)

# 3. Export / Save back to PNG
Image.fromarray(img_array).save("peppers_exported.png")