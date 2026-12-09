# Neutrino Directionality

Python code for analyzing and post-processing simulated inverse beta decay (IBD) events from [RATPAC2](https://github.com/rat-pac/ratpac-two), developed in the University of Hawaiʻi at Mānoa neutrino physics group led by Dr. John G. Learned. It contains the initial implementation of the 2D direction algorithm and a parallel (MPI) version used to study the algorithm's angular uncertainty in segmented scintillator detectors.

Related publications:

> B. C. Crow, M. A. A. Dornfest, J. G. Learned, J. D. Seligman, N. S. Sibert, J. G. Yepez, and V. A. Li,
> "Enhancing Angular Sensitivity of Segmented Antineutrino Detectors for Reactor Monitoring,"
> *Physical Review Applied* **26**, 024019 (2026). [doi:10.1103/jrmk-r81s](https://doi.org/10.1103/jrmk-r81s)

> J. G. Yepez et al., "Algorithm to extract direction in 2D discrete distributions and a continuous Frobenius norm,"
> *AIP Advances* **16**, 025110 (2026). [doi:10.1063/5.0315079](https://doi.org/10.1063/5.0315079)

## Repository layout

| Path | Contents |
|---|---|
| `processor/main.py` | `DataProcessor` class: reads RATPAC2 positron and neutron track output, bins events onto a segmented grid, and produces analysis plots (track-length and angular distributions, bin colormaps, Frobenius norm analysis). |
| `processor/hist_doped.py` | Neutron-capture and positron track-length histograms for 0.1% and 0.5% doping levels. |
| `processor/data/` | Example processed event data (JSON). |
| `processor/history.txt` | Development log. |
| `parallel/main.py` | `ParallelProcessor` class: an MPI implementation of the direction algorithm that samples events, reconstructs direction, and estimates angular uncertainty (including von Mises fits) as segment size and event counts vary. |
| `parallel/*_plot.py` | Scripts that plot the uncertainty results. |
| `parallel/events/` | Fiducial event dataset (NumPy `.npy`) used by the parallel code. |
| `parallel/data*/` | Saved results from parameter sweeps. |

## Requirements

- Python 3
- NumPy, SciPy, Matplotlib, pandas, tqdm
- mpi4py and an MPI implementation (for example, Open MPI) for the parallel code
- A LaTeX installation, because plots use LaTeX text rendering (set the `latex` flag to `False` in the class to disable it)

```bash
pip install numpy scipy matplotlib pandas tqdm mpi4py
```

## Usage

The scripts define classes rather than running on their own. Write a short driver script, for example `run.py` in the `parallel/` directory:

```python
from main import ParallelProcessor

pp = ParallelProcessor(n=1000, dx=50)   # events per sample, segment size in mm
pp.directionAlgorithm()
```

Then run it on any number of MPI processes, or serially:

```bash
cd parallel
mpiexec -n 10 python3 run.py   # parallel
python3 run.py                 # serial
```

## License

MIT License. See [LICENSE](LICENSE).
