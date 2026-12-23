"""Takes the seven images of Figures 1 and 2 out of the paper's PDF, for the two figure checks. From improved/:
  python3 code/figure_images.py <the paper, draft of 13 July 2026>.pdf          needs PyMuPDF"""
import sys, fitz
d = fitz.open(sys.argv[1])
for page, n in ((18, 6), (31, 1)):
    for i, x in enumerate(d[page - 1].get_images()[:n]):
        fitz.Pixmap(d, x[0]).save(f"inputs/fig{page}_{i}.png")
