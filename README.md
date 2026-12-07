# LikelihoodsClusterAbundance

**Author:** Constantin Payerne
**Contact:** constantin.payerne@gmail.com

This repository is for studying cluster abundance likelihoods.

## Structure

```
LikelihoodsClusterAbundance/
├── modules/                                     # python modules for cluster abundance likelihoods
│   ├── pinocchio_analysis_testing_accuracy/     # job files of Testing_likelihood_accuracy_with_PINOCCHIO
│   └── pinocchio_analysis_unbinned_SSC/         # job files of Hybrid_likelihood_with_SSC
├── Testing_likelihood_accuracy_with_PINOCCHIO/  # Payerne et al. (2023) [not maintained]
├── Hybrid_likelihood_with_SSC/                  # Payerne et al. (2024) [not maintained]
└── Full_unbinned_likelihood_with_SSC/           # in progress
```

## Projects

- `modules/` contains the python modules for studying cluster abundance likelihoods.

- `Testing_likelihood_accuracy_with_PINOCCHIO/` **[not maintained]** contains the binned cluster abundance likelihood analysis presented in [Payerne et al. (2023)](https://ui.adsabs.harvard.edu/abs/2023MNRAS.520.6223P/abstract). `modules/pinocchio_analysis_testing_accuracy/` contains the job files. A presentation of this work, 'Testing the likelihood accuracy for cluster abundance cosmology', was given at the [GDR on Cosmology](https://indico.ijclab.in2p3.fr/event/8881/contributions/28596/).

- `Hybrid_likelihood_with_SSC/` **[not maintained]** is dedicated to including Super-Sample Covariance in the unbinned likelihood for cluster count cosmology. `modules/pinocchio_analysis_unbinned_SSC/` contains the job files. This analysis is detailed in [Payerne et al. (2024)](https://ui.adsabs.harvard.edu/abs/2024arXiv240110024P/abstract) and was also presented at the [Journées Rubin LSST France](https://indico.in2p3.fr/event/30995/contributions/131829/).

- `Full_unbinned_likelihood_with_SSC/` (in progress) is dedicated to the full unbinned likelihood for cluster count cosmology, including Super-Sample Covariance.

## Requirements

This repository uses the following dependencies:
- [NumPy](https://www.numpy.org/)
- [SciPy](https://scipy.org/)
- [Matplotlib](https://matplotlib.org/)
- [CCL](https://ccl.readthedocs.io/en/latest/)
- [PySSC](https://github.com/fabienlacasa/PySSC)
