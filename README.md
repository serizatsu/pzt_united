# A unified model of domain switching in PZT: how much, and where

Mic-Hackathon 3, Challenge 2.1 (Physics of Ferroelectric Domain Dynamics)

Serzat Safaltin¹², Taradutt Pattnaik¹², Devesh N. Kale², Meltem Bolluk¹², Ralph Bulanadi³

¹ Department of Materials Science and Engineering, University of Connecticut · ² Institute of Materials Science, University of Connecticut · ³ Oak Ridge National Laboratory

Piezoresponse force microscopy (PFM) movies show how ferroelectric domains in a PZT ceramic switch while the tip bias is changed step by step. This repository contains the analysis of the movies, a phase-field model of the same areas, and one equation that combines both. It predicts **how much** of the area switches and **where**.

![Domain maps of area CC at five bias steps, measured, in the pixel model, in the phase-field model and in the unified model](figures/where_maps.png)

*Area CC, forward sweep. Red has not switched, blue has switched. The black line is the measured border, and the number is the overlap with the measured map.*

## What is in this repository

| Folder | Content |
|---|---|
| `experiment_method/` | Notebook 1. From the PFM signal to domain maps, wall motion, switching bias of grains and lamellae, memory of the first loop, KAI law, survival analysis and the pixel model |
| `phase_field_method/` | Notebook 2 in `demo/`. The phase-field model in 2D and in a 3D film, and the full theory in [`PHASE_FIELD_METHOD.md`](phase_field_method/PHASE_FIELD_METHOD.md) |
| `combined_model/` | Notebook 3. The unified equation, the comparison of the models and the controls |
| `report/` | [`two_page_report.pdf`](report/two_page_report.pdf), the two-page summary, and [`report_full.pdf`](report/report_full.pdf), the full report with all derivations and the supplementary information |

## Quick start

You need Python 3.10 or newer (tested with Python 3.11 on macOS). All data for the notebooks are included, so nothing has to be downloaded.

```bash
git clone https://github.com/serizatsu/pzt_united.git
cd pzt_united
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Then open the notebooks in this order and choose *Run > Run All Cells*. The outputs are already stored in the files, so they can also be read on GitHub without running them.

| Order | Notebook | What you see | Time on an Apple MBP M5 |
|---|---|---|---|
| 1 | [`experiment_method/experiment_pzt.ipynb`](experiment_method/experiment_pzt.ipynb) | how a raw frame becomes a domain map, how the walls move, how switching follows grains and lamellae, what the pixel model learns | 40 s |
| 2 | [`phase_field_method/demo/phase_field_pzt.ipynb`](phase_field_method/demo/phase_field_pzt.ipynb) | from the free energy to the evolution equation, the run on area HH, the memory of the first loop, a domain written by a tip in a 3D film, the switching voltage of a lamella and its test in the film | 75 s |
| 3 | [`combined_model/pixel_plus_phase_field.ipynb`](combined_model/pixel_plus_phase_field.ipynb) | the unified equation step by step, the scores of all models, the controls | 100 s |

Every notebook reads its data (`.npz` files) from its own folder. Keep the files together if you move them.

**Without Jupyter.** Each notebook is also a plain script with the same content.

```bash
cd experiment_method
MPLBACKEND=Agg python experiment_pzt.py     # prints all numbers, shows no windows
```

**In Google Colab.** Open the notebook with *File > Open notebook > GitHub*, add a new first cell, and run it before the others.

```python
!git clone https://github.com/serizatsu/pzt_united.git repo
%cd repo/experiment_method        # or repo/phase_field_method/demo, or repo/combined_model
```

## Settings worth changing

- **Notebook 2, `LIVE = 3`.** Three of the 39 frames are computed and compared with a stored run of the same code. `LIVE = 39` computes all of them in about 3.5 minutes.
- **Notebook 2, `LIVE_MEMORY` and `LIVE_FILM`.** The memory test and the bias sweeps of the 3D film are evaluated from stored runs. With `True` the first run of each is computed again and compared (about one minute and about seven minutes).
- **Notebook 3, width of the switching zone.** The controls at the end let pixels switch within 3 or 4 instead of 2 pixels of a wall. They show how much of the improvement does not need the phase field.

## How to read the maps

- Red is polarization up, blue is polarization down. Positive bias turns red into blue (forward sweep), and negative bias turns blue into red (return).
- CC is a 4 µm area with a full bias loop (0, +10.5, −9.5, 0 V). DD repeats the loop on the same area with twice the amplitude. HH is another area of 10 µm with positive bias only.
- One frame is one step of the tip bias. The bias stays on while the image is taken.
- Lamellae are ferroelastic twin domains inside the grains.

## Where to find the results of the report

The table shows where the main results of [`report/report_full.pdf`](report/report_full.pdf) and [`report/two_page_report.pdf`](report/two_page_report.pdf) are computed.

| Result | Notebook, section |
|---|---|
| Domain maps, share of up domains, overlap of two versions of the maps | 1, section 1 |
| Wall displacement per frame, new domains | 1, section 2 |
| Switching bias of the grains, switching near a grain boundary | 1, section 3 |
| Switching bias over the lamella period | 1, section 4 |
| Memory of the first loop, measured / in the model | 1, section 5 / 2, section 2 |
| KAI law, factors on the switching rate | 1, sections 6 and 7 |
| Start from the first frame, 2D run on area HH | 2, section 1 |
| Growth of a domain under a tip in the 3D film | 2, section 3 |
| Switching voltage of a lamella, checked with the full Landau energy | 2, section 4 |
| 3D film with trapped charge | 2, section 5 |
| Unified equation, scores of all models, controls | 3, sections 1 to 4 |
| Switching probability step by step | 3, section 5 |
| Aging at repeated bias | 3, section 6 |

## Limits

- Training and test frames come from the same movies, so the scores measure prediction in time and not prediction for a new sample.
- In CC, a pixel model with a slightly wider switching zone and no phase field reaches nearly the same score (error 0.032, overlap 0.79). It is not yet shown that the places proposed by the phase-field model are required.
- The pixels are 15.6 nm (CC) and 19.5 nm (HH) wide. Wall widths and distances are therefore qualitative.
- Crystal structure, composition and grain orientations of the sample are not known. PZT 60/40 is an assumption, and the orientations are drawn at random.

## Data, constants and licence

- **Data.** R. Proksch, *Time-Resolved PFM Images of Ferroelectric Domain Switching in PZT Ceramics*, Zenodo, [DOI 10.5281/zenodo.23320090](https://doi.org/10.5281/zenodo.23320090), CC BY 4.0. The `.npz` files in this repository are derived from it. The grain boundaries were drawn by hand by the authors.
- **Material constants.** M. J. Haun et al., Ferroelectrics 99, 13–25 (1989), and the PZT table of [arXiv:2011.07264](https://arxiv.org/abs/2011.07264).
- **Code.** MIT licence, see [`LICENSE`](LICENSE). The data files stay under the CC BY 4.0 licence of the dataset.
