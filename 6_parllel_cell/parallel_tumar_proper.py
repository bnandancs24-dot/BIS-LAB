
import cv2
import numpy as np
import matplotlib.pyplot as plt

from concurrent.futures import ThreadPoolExecutor
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects
from scipy.ndimage import label

# ==========================================
# PARALLEL CELLULAR ALGORITHM
# BRAIN MRI SUSPICIOUS REGION SEGMENTATION
# ==========================================

# STEP 1: LOAD MRI IMAGE

image = cv2.imread("brain_mri.jpg")

if image is None:
    raise FileNotFoundError(
        "Image not found! Keep brain_mri.jpg in this folder."
    )

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# STEP 2: IMAGE PREPROCESSING

gray = cv2.equalizeHist(gray)
gray = cv2.GaussianBlur(gray, (5, 5), 0)

gray = gray.astype(np.float32) / 255.0

print("MRI image loaded successfully")

# STEP 3: DIVIDE IMAGE INTO CELLS

CELL_SIZE = 32

rows, cols = gray.shape

cell_rows = (rows + CELL_SIZE - 1) // CELL_SIZE
cell_cols = (cols + CELL_SIZE - 1) // CELL_SIZE

threshold = threshold_otsu(gray)

cell_states = np.zeros(
    (cell_rows, cell_cols), dtype=int
)

positions = [
    (i, j)
    for i in range(cell_rows)
    for j in range(cell_cols)
]

print("Image divided into cells")

# STEP 4: PROCESS EACH CELL

def process_cell(position):

    i, j = position

    y1 = i * CELL_SIZE
    y2 = min(y1 + CELL_SIZE, rows)

    x1 = j * CELL_SIZE
    x2 = min(x1 + CELL_SIZE, cols)

    cell = gray[y1:y2, x1:x2]

    mean_intensity = np.mean(cell)

    high_pixels = np.mean(cell > threshold)

    # Initial cellular state
    if mean_intensity > threshold and high_pixels > 0.15:
        state = 1
    else:
        state = 0

    return i, j, state


# STEP 5: PARALLEL CELL PROCESSING

with ThreadPoolExecutor() as executor:

    results = executor.map(process_cell, positions)

    for i, j, state in results:
        cell_states[i, j] = state

print("Parallel cell processing completed")

# STEP 6: PARALLEL NEIGHBOR ANALYSIS

def update_cell(position):

    i, j = position

    neighbors = 0

    # Check eight neighboring cells
    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:

            ni = i + di
            nj = j + dj

            if (0 <= ni < cell_rows and
                0 <= nj < cell_cols and
                (di != 0 or dj != 0)):

                neighbors += cell_states[ni, nj]

    # Cellular update rule
    if cell_states[i, j] == 1 and neighbors >= 1:
        return i, j, 1

    return i, j, 0


new_states = np.zeros_like(cell_states)

with ThreadPoolExecutor() as executor:

    results = executor.map(update_cell, positions)

    for i, j, state in results:
        new_states[i, j] = state

print("Neighbor analysis completed")

# STEP 7: CREATE SUSPICIOUS REGION MASK

tumor_mask = np.zeros(gray.shape, dtype=np.uint8)

for i in range(cell_rows):
    for j in range(cell_cols):

        if new_states[i, j] == 1:

            y1 = i * CELL_SIZE
            y2 = min(y1 + CELL_SIZE, rows)

            x1 = j * CELL_SIZE
            x2 = min(x1 + CELL_SIZE, cols)

            cell = gray[y1:y2, x1:x2]

            tumor_mask[y1:y2, x1:x2] = (
                cell > threshold
            ).astype(np.uint8)

# STEP 8: REMOVE SMALL ISOLATED REGIONS

tumor_mask = remove_small_objects(
    tumor_mask.astype(bool),
    min_size=20
).astype(np.uint8)

# STEP 9: FIND CONNECTED REGIONS

labels, number = label(tumor_mask)

print("Number of suspicious regions:", number)

# STEP 10: CREATE COLORED OVERLAY

output = cv2.cvtColor(
    (gray * 255).astype(np.uint8),
    cv2.COLOR_GRAY2RGB
)

# Highlight suspicious pixels in red
output[tumor_mask == 1] = [255, 0, 0]

# Create transparent overlay
overlay = cv2.cvtColor(
    (gray * 255).astype(np.uint8),
    cv2.COLOR_GRAY2RGB
)

overlay[tumor_mask == 1] = [255, 0, 0]

final_image = cv2.addWeighted(
    cv2.cvtColor(
        (gray * 255).astype(np.uint8),
        cv2.COLOR_GRAY2RGB
    ),
    0.65,
    overlay,
    0.35,
    0
)

# STEP 11: DISPLAY CELLULAR MAP

print("\nCELLULAR STATE MAP:")
print(new_states)

# STEP 12: DISPLAY FINAL RESULTS

plt.figure(figsize=(16, 8))

plt.subplot(2, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original MRI")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(cell_states, cmap="hot")
plt.title("Initial Cell States")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(new_states, cmap="hot")
plt.title("Updated Cellular States")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(tumor_mask, cmap="gray")
plt.title("Suspicious Region Mask")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(output)
plt.title("Red Region Highlight")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(final_image)
plt.title("Final MRI Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()

# STEP 13: FINAL SUMMARY

print("\n========== FINAL RESULT ==========")
print("Image Size:", gray.shape)
print("Cell Size:", CELL_SIZE)
print("Total Cells:", len(positions))
print("Suspicious Cells:", np.sum(new_states))
print("Suspicious Regions:", number)
print("Processing: Parallel Cellular Algorithm")
print("==================================")

print("\nSegmentation completed successfully!")
